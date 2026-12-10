from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.gtfs_schedule import load_gtfs_schedule
from src.data.schema import WEATHER_HOURLY_SCHEMA
from src.features.build_features import (
    FEATURE_COLUMNS,
    build_inference_table_at_cutoff,
    build_training_table_at_cutoff,
    compute_causal_lag_features,
    filter_clean_real,
)
from src.features.calendar import add_calendar_features, is_rush_hour_timestamp, load_cluj_calendar
from src.features.weather_align import align_weather_for_pairs
from src.ingest.config import load_config


def _make_weather_df(hours_utc: pd.DatetimeIndex, source: str = "real") -> pd.DataFrame:
    rows = []
    for h in hours_utc:
        rows.append(
            {
                "hour_utc": h,
                "temperature_2m": -2.0,
                "relative_humidity_2m": 80.0,
                "apparent_temperature": -5.0,
                "precipitation": 0.0,
                "rain": 0.0,
                "snowfall": 0.0,
                "weather_code": 1.0,
                "cloud_cover": 50.0,
                "wind_speed_10m": 3.0,
                "fc_1h_temperature_2m": -1.5,
                "fc_1h_precipitation": 0.0,
                "fc_1h_precipitation_probability": 10.0,
                "fc_1h_snowfall": 0.0,
                "fc_1h_wind_speed_10m": 3.0,
                "fc_1h_visibility": 10000.0,
                "fc_1h_weather_code": 1.0,
                "is_raining": False,
                "is_snowing": False,
                "is_freezing": True,
                "source": source,
            }
        )
    return pd.DataFrame(rows).loc[:, WEATHER_HOURLY_SCHEMA.names]


def test_mid_trip_arrival_guard_blocks_uncompleted_trip() -> None:
    """A trip departing at 07:50 UTC and arriving at 08:30 UTC must NOT leak at origin=08:00."""
    trips = pd.DataFrame(
        [
            {
                "corridor_id": "line_25",
                "departure_utc": pd.Timestamp("2026-12-08T06:20:00Z"),
                "arrival_utc": pd.Timestamp("2026-12-08T06:50:00Z"),
                "hour_local": 8,
                "dow_local": 1,
                "t_actual_sec": 1800.0,
                "t_gtfs_sec": 2040.0,
                "delay_sec": -240.0,
            },
            {
                "corridor_id": "line_25",
                "departure_utc": pd.Timestamp("2026-12-08T07:50:00Z"),
                "arrival_utc": pd.Timestamp("2026-12-08T08:30:00Z"),
                "hour_local": 9,
                "dow_local": 1,
                "t_actual_sec": 12039.0,
                "t_gtfs_sec": 2040.0,
                "delay_sec": 9999.0,
            },
        ]
    )

    pairs_0800 = pd.DataFrame(
        [
            {
                "corridor_id": "line_25",
                "origin_utc": pd.Timestamp("2026-12-08T08:00:00Z"),
                "target_hour_utc": pd.Timestamp("2026-12-08T08:00:00Z"),
                "hour_local": 10,
                "is_weekend": 0.0,
            }
        ]
    )
    out_0800 = compute_causal_lag_features(pairs_0800, trips)
    assert np.isnan(out_0800.loc[0, "origin_delay_last_1h"])
    assert out_0800.loc[0, "origin_trip_count_last_1h"] == 0.0
    assert out_0800.loc[0, "origin_delay_last_2h"] == -240.0
    assert out_0800.loc[0, "hist_corridor_hour_median"] == -240.0

    # At 09:00 UTC, arrival_utc=08:30 <= 09:00 UTC, so the completed trip becomes visible.
    pairs_0900 = pd.DataFrame(
        [
            {
                "corridor_id": "line_25",
                "origin_utc": pd.Timestamp("2026-12-08T09:00:00Z"),
                "target_hour_utc": pd.Timestamp("2026-12-08T09:00:00Z"),
                "hour_local": 11,
                "is_weekend": 0.0,
            }
        ]
    )
    out_0900 = compute_causal_lag_features(pairs_0900, trips)
    assert out_0900.loc[0, "origin_delay_last_2h"] == 9999.0


def test_future_mutation_invariance_on_inference_table() -> None:
    """Mutating trips and observed weather >= cutoff_utc must leave inference features identical."""
    cfg = load_config(Path("configs/routes.yaml"))
    schedule = load_gtfs_schedule(cfg)
    cutoff = pd.Timestamp("2026-12-08T12:00:00Z")

    hours = pd.date_range("2026-12-08T04:00:00Z", "2026-12-08T20:00:00Z", freq="1h", tz="UTC")
    weather = _make_weather_df(hours, source="real")

    trips = pd.DataFrame(
        [
            {
                "corridor_id": "line_25",
                "departure_utc": pd.Timestamp("2026-12-08T10:15:00Z"),
                "arrival_utc": pd.Timestamp("2026-12-08T10:45:00Z"),
                "departure_date_local": "2026-12-08",
                "hour_local": 12,
                "dow_local": 1,
                "t_actual_sec": 1900.0,
                "t_gtfs_sec": 2040.0,
                "delay_sec": -140.0,
            },
            {
                "corridor_id": "line_25",
                "departure_utc": pd.Timestamp("2026-12-08T13:10:00Z"),
                "arrival_utc": pd.Timestamp("2026-12-08T13:45:00Z"),
                "departure_date_local": "2026-12-08",
                "hour_local": 15,
                "dow_local": 1,
                "t_actual_sec": 2200.0,
                "t_gtfs_sec": 2040.0,
                "delay_sec": 160.0,
            },
        ]
    )

    raw_fc = pd.DataFrame(
        [
            {
                "forecast_issued_at_utc": pd.Timestamp("2026-12-08T11:10:00Z"),
                "target_time_utc": h,
                "horizon_hours": int((h - pd.Timestamp("2026-12-08T11:00:00Z")).total_seconds() // 3600),
                "temperature_2m": -2.0,
                "precipitation": 0.0,
                "precipitation_probability": 5.0,
                "snowfall": 0.0,
                "wind_speed_10m": 3.0,
                "visibility": 10000.0,
                "weather_code": 1.0,
            }
            for h in pd.date_range("2026-12-08T12:00:00Z", periods=6, freq="1h", tz="UTC")
        ]
    )

    base_inf = build_inference_table_at_cutoff(
        cutoff, 6, trips, weather, schedule, cfg, raw_forecasts_df=raw_fc
    )

    # Mutate future trips (>= cutoff), future observed weather (>= cutoff), and add future forecast shard (> cutoff).
    trips_mut = trips.copy()
    trips_mut.loc[1, "t_actual_sec"] = 99999.0
    trips_mut.loc[1, "delay_sec"] = 97959.0
    weather_mut = weather.copy()
    mask_fut = weather_mut["hour_utc"] >= cutoff
    weather_mut.loc[mask_fut, "temperature_2m"] = 45.0
    weather_mut.loc[mask_fut, "precipitation"] = 99.0
    weather_mut.loc[mask_fut, "is_raining"] = True
    raw_fc_mut = pd.concat(
        [
            raw_fc,
            pd.DataFrame(
                [
                    {
                        "forecast_issued_at_utc": pd.Timestamp("2026-12-08T12:10:00Z"),
                        "target_time_utc": pd.Timestamp("2026-12-08T14:00:00Z"),
                        "horizon_hours": 2,
                        "temperature_2m": 88.0,
                        "precipitation": 50.0,
                        "precipitation_probability": 100.0,
                        "snowfall": 0.0,
                        "wind_speed_10m": 40.0,
                        "visibility": 100.0,
                        "weather_code": 65.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    mut_inf = build_inference_table_at_cutoff(
        cutoff, 6, trips_mut, weather_mut, schedule, cfg, raw_forecasts_df=raw_fc_mut
    )
    pd.testing.assert_frame_equal(base_inf[FEATURE_COLUMNS], mut_inf[FEATURE_COLUMNS])


def test_origin_issued_weather_forecast_alignment_and_flags() -> None:
    """Weather alignment must pick forecast_issued_at_utc <= origin_utc and derive flags from forecast."""
    origin = pd.Timestamp("2026-12-08T08:00:00Z")
    target_h3 = pd.Timestamp("2026-12-08T10:00:00Z")
    hours = pd.date_range("2026-12-08T04:00:00Z", "2026-12-08T12:00:00Z", freq="1h", tz="UTC")
    weather = _make_weather_df(hours, source="real")
    # Observed weather at target hour says raining, but forecast says dry.
    weather.loc[weather["hour_utc"] == target_h3, "is_raining"] = True
    weather.loc[weather["hour_utc"] == target_h3, "precipitation"] = 5.0
    # Observed weather at origin - 1h says dry.
    weather.loc[weather["hour_utc"] == pd.Timestamp("2026-12-08T07:00:00Z"), "temperature_2m"] = -4.0

    raw_fc = pd.DataFrame(
        [
            {
                "forecast_issued_at_utc": pd.Timestamp("2026-12-08T07:10:00Z"),
                "target_time_utc": target_h3,
                "horizon_hours": 3,
                "temperature_2m": -2.0,
                "precipitation": 0.0,
                "precipitation_probability": 0.0,
                "snowfall": 0.0,
                "wind_speed_10m": 2.0,
                "visibility": 10000.0,
                "weather_code": 1.0,
            },
            {
                "forecast_issued_at_utc": pd.Timestamp("2026-12-08T09:10:00Z"),
                "target_time_utc": target_h3,
                "horizon_hours": 1,
                "temperature_2m": 99.0,
                "precipitation": 25.0,
                "precipitation_probability": 100.0,
                "snowfall": 0.0,
                "wind_speed_10m": 20.0,
                "visibility": 500.0,
                "weather_code": 65.0,
            },
        ]
    )

    pairs = pd.DataFrame([{"origin_utc": origin, "target_hour_utc": target_h3, "horizon_h": 3}])
    aligned = align_weather_for_pairs(pairs, weather, raw_forecasts_df=raw_fc)
    assert aligned.loc[0, "fc_temperature_2m"] == -2.0
    assert aligned.loc[0, "fc_is_freezing"] == 1.0
    assert aligned.loc[0, "fc_is_raining"] == 0.0
    assert aligned.loc[0, "obs_temp_last_1h"] == -4.0
    assert aligned.loc[0, "obs_is_wet_last_1h"] == 0.0

    # Real data with h > 1 and NO raw shard <= origin must NOT fall back to fc_1h_* (future leak).
    aligned_missing = align_weather_for_pairs(pairs, weather, raw_forecasts_df=raw_fc.iloc[1:])
    assert np.isnan(aligned_missing.loc[0, "fc_temperature_2m"])
    assert aligned_missing.loc[0, "fc_weather_missing"] == 1.0


def test_calendar_and_burnin_filter_and_training_table() -> None:
    """Verify Cluj calendar features, exact rush-hour helper, and burn-in filter >= 2026-12-08."""
    cal = load_cluj_calendar()
    # Dec 11 is Friday during Cluj Christmas Fair evening; Dec 1 is Romania National Day.
    df = pd.DataFrame(
        {
            "target_hour_utc": [
                pd.Timestamp("2026-12-11T16:00:00Z"),  # 18:00 EET Fri
                pd.Timestamp("2026-12-01T06:00:00Z"),  # 08:00 EET Tue holiday
                pd.Timestamp("2026-12-26T10:00:00Z"),  # UBB winter break Sat holiday
            ]
        }
    )
    out = add_calendar_features(df, calendar_df=cal)
    assert out.loc[0, "is_christmas_fair_peak"] == 1.0
    assert out.loc[0, "is_pm_rush"] == 1.0
    assert out.loc[0, "is_ubb_semester"] == 1.0
    assert out.loc[1, "is_public_holiday"] == 1.0
    assert out.loc[2, "is_ubb_semester"] == 0.0
    assert out["hour_sin"].between(-1.0, 1.0).all()
    assert out["dow_cos"].between(-1.0, 1.0).all()

    exact_rush = is_rush_hour_timestamp(
        pd.Series(
            [
                pd.Timestamp("2026-12-08 07:29:00", tz="Europe/Bucharest"),
                pd.Timestamp("2026-12-08 07:30:00", tz="Europe/Bucharest"),
                pd.Timestamp("2026-12-12 08:00:00", tz="Europe/Bucharest"),  # Sat
            ]
        )
    )
    assert exact_rush.tolist() == [False, True, False]

    trips_raw = pd.DataFrame(
        {
            "departure_date_local": ["2026-12-07", "2026-12-08"],
            "corridor_id": ["line_25", "line_25"],
            "departure_utc": [
                pd.Timestamp("2026-12-07T08:00:00Z"),
                pd.Timestamp("2026-12-08T08:00:00Z"),
            ],
            "arrival_utc": [
                pd.Timestamp("2026-12-07T08:30:00Z"),
                pd.Timestamp("2026-12-08T08:30:00Z"),
            ],
            "hour_local": [10, 10],
            "dow_local": [0, 1],
            "t_actual_sec": [1800.0, 1850.0],
            "t_gtfs_sec": [2040.0, 2040.0],
            "delay_sec": [-240.0, -190.0],
        }
    )
    hourly_raw = pd.DataFrame({"date_local": ["2026-12-07", "2026-12-08"], "corridor_id": ["line_25", "line_25"]})
    ct, ch = filter_clean_real(trips_raw, hourly_raw)
    assert len(ct) == 1 and ct.loc[0, "departure_date_local"] == "2026-12-08"
    assert len(ch) == 1 and ch.loc[0, "date_local"] == "2026-12-08"

    cfg = load_config(Path("configs/routes.yaml"))
    schedule = load_gtfs_schedule(cfg)
    hours = pd.date_range("2026-12-08T04:00:00Z", "2026-12-08T12:00:00Z", freq="1h", tz="UTC")
    weather = _make_weather_df(hours, source="synthetic")
    train_tbl = build_training_table_at_cutoff(
        pd.Timestamp("2026-12-08T10:00:00Z"), ct, weather, schedule, cfg, horizon_hours=3
    )
    assert len(train_tbl) == 3
    assert all(col in train_tbl.columns for col in FEATURE_COLUMNS)
    assert all(train_tbl[col].dtype == np.float64 for col in FEATURE_COLUMNS)
