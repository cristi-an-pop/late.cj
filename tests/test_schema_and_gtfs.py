"""Exact-math unit tests for GTFSSchedule, hourly aggregation, weather alignment, and synthetic data."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data.build_dataset import load_weather_hourly
from src.data.gtfs_schedule import GTFSSchedule
from src.data.schema import (
    HOURLY_SERIES_SCHEMA,
    TRIPS_SCHEMA,
    WEATHER_HOURLY_SCHEMA,
    aggregate_trips_to_hourly,
)
from src.data.synthetic import generate_synthetic_dataset
from tests.conftest import make_straight_corridor_schedule

EET = ZoneInfo("Europe/Bucharest")


def _make_nonconstant_schedule() -> GTFSSchedule:
    geom, _ = make_straight_corridor_schedule(corridor_id="toy")
    trips_df = pd.DataFrame(
        [
            {"corridor_id": "toy", "service_id": "LV", "trip_id": "t7", "dep_sec_of_day": 7 * 3600, "arr_sec_of_day": 7 * 3600 + 1000, "t_gtfs_sec": 1000.0, "dep_hour": 7},
            {"corridor_id": "toy", "service_id": "LV", "trip_id": "t8a", "dep_sec_of_day": 8 * 3600, "arr_sec_of_day": 8 * 3600 + 1800, "t_gtfs_sec": 1800.0, "dep_hour": 8},
            {"corridor_id": "toy", "service_id": "LV", "trip_id": "t8b", "dep_sec_of_day": 8 * 3600 + 1800, "arr_sec_of_day": 8 * 3600 + 3600, "t_gtfs_sec": 1800.0, "dep_hour": 8},
            {"corridor_id": "toy", "service_id": "LV", "trip_id": "t12", "dep_sec_of_day": 12 * 3600, "arr_sec_of_day": 12 * 3600 + 1200, "t_gtfs_sec": 1200.0, "dep_hour": 12},
            {"corridor_id": "toy", "service_id": "S", "trip_id": "s9", "dep_sec_of_day": 9 * 3600, "arr_sec_of_day": 9 * 3600 + 900, "t_gtfs_sec": 900.0, "dep_hour": 9},
            {"corridor_id": "toy", "service_id": "D", "trip_id": "d10", "dep_sec_of_day": 10 * 3600, "arr_sec_of_day": 10 * 3600 + 800, "t_gtfs_sec": 800.0, "dep_hour": 10},
        ]
    )
    return GTFSSchedule(corridors={"toy": geom}, trips_df=trips_df)


def test_gtfs_schedule_service_ids_nearest_lookup_and_counts():
    sched = _make_nonconstant_schedule()

    # Weekday -> Saturday -> Sunday mapping
    assert sched.service_id_for_local_date(datetime(2026, 12, 7, 8, 0, tzinfo=EET)) == "LV"
    assert sched.service_id_for_local_date(datetime(2026, 12, 11, 8, 0, tzinfo=EET)) == "LV"
    assert sched.service_id_for_local_date(datetime(2026, 12, 12, 8, 0, tzinfo=EET)) == "S"
    assert sched.service_id_for_local_date(datetime(2026, 12, 13, 8, 0, tzinfo=EET)) == "D"

    # Nearest departure lookup on non-constant weekday schedule (t8b is 08:30 -> midpoint to 12:00 is 10:15)
    assert sched.lookup_gtfs_duration("toy", datetime(2026, 12, 7, 7, 29, tzinfo=EET).astimezone(UTC)) == 1000.0
    assert sched.lookup_gtfs_duration("toy", datetime(2026, 12, 7, 7, 31, tzinfo=EET).astimezone(UTC)) == 1800.0
    assert sched.lookup_gtfs_duration("toy", datetime(2026, 12, 7, 10, 5, tzinfo=EET).astimezone(UTC)) == 1800.0
    assert sched.lookup_gtfs_duration("toy", datetime(2026, 12, 7, 10, 25, tzinfo=EET).astimezone(UTC)) == 1200.0
    assert sched.lookup_gtfs_duration("toy", datetime(2026, 12, 12, 9, 0, tzinfo=EET).astimezone(UTC)) == 900.0
    assert sched.lookup_gtfs_duration("toy", datetime(2026, 12, 13, 10, 0, tzinfo=EET).astimezone(UTC)) == 800.0

    # Half-open [start, end) count and multi-day Fri -> Sat switch
    assert sched.scheduled_trips_in_local_hour("toy", "LV", 8) == 2
    assert sched.scheduled_trips_in_local_hour("toy", "LV", 2) == 0

    fri_start = datetime(2026, 12, 11, 8, 0, tzinfo=EET).astimezone(UTC)
    fri_end_excl = datetime(2026, 12, 11, 8, 30, tzinfo=EET).astimezone(UTC)
    assert sched.scheduled_trip_count("toy", fri_start, fri_end_excl) == 1  # only 08:00, not 08:30

    sat_end = datetime(2026, 12, 12, 10, 0, tzinfo=EET).astimezone(UTC)
    # Fri 08:00, 08:30, 12:00 (3) + Sat 09:00 (1) = 4
    assert sched.scheduled_trip_count("toy", fri_start, sat_end) == 4


def test_aggregate_trips_to_hourly_exact_stats_and_nan_empty_hours():
    geom, _ = make_straight_corridor_schedule(corridor_id="toy", t_gtfs_sec=1000.0)
    # 4 scheduled LV trips in local hour 08:00 (06:00Z), 0 scheduled in local hour 02:00
    sched_trips = pd.DataFrame(
        [
            {"corridor_id": "toy", "service_id": "LV", "trip_id": f"t{i}", "dep_sec_of_day": 8 * 3600 + i * 600, "arr_sec_of_day": 8 * 3600 + i * 600 + 1000, "t_gtfs_sec": 1000.0, "dep_hour": 8}
            for i in range(4)
        ]
        + [
            {"corridor_id": "toy", "service_id": "LV", "trip_id": "t9", "dep_sec_of_day": 9 * 3600, "arr_sec_of_day": 9 * 3600 + 1000, "t_gtfs_sec": 1000.0, "dep_hour": 9}
        ]
    )
    sched = GTFSSchedule(corridors={"toy": geom}, trips_df=sched_trips)

    # Three observed trips in 08:00 EET (06:00Z): [600, 900, 1500], 1 null trip_id
    # Hand math: median=900, mean=1000, p75=(900 + 0.5*(1500-900))=1200, delay_med=-100, cov=3/4=0.75
    dep_base = datetime(2026, 12, 7, 8, 5, tzinfo=EET).astimezone(UTC)
    trips_df = pd.DataFrame(
        [
            {"corridor_id": "toy", "departure_utc": pd.Timestamp(dep_base), "t_actual_sec": 600.0, "delay_sec": -400.0, "trip_id_was_null": False},
            {"corridor_id": "toy", "departure_utc": pd.Timestamp(dep_base), "t_actual_sec": 900.0, "delay_sec": -100.0, "trip_id_was_null": True},
            {"corridor_id": "toy", "departure_utc": pd.Timestamp(dep_base), "t_actual_sec": 1500.0, "delay_sec": 500.0, "trip_id_was_null": False},
        ]
    )

    start_utc = datetime(2026, 12, 7, 2, 0, tzinfo=EET).astimezone(UTC)
    end_utc = datetime(2026, 12, 7, 9, 0, tzinfo=EET).astimezone(UTC)
    hourly = aggregate_trips_to_hourly(trips_df, sched, rule="B", source="test", start_utc=start_utc, end_utc=end_utc)

    assert len(hourly) == 8  # hours 02..09 inclusive

    row_08 = hourly[hourly["hour_local"] == 8].iloc[0]
    assert row_08["trip_count"] == 3
    assert row_08["null_trip_id_count"] == 1
    assert row_08["scheduled_trips_in_hour"] == 4
    assert row_08["coverage_rate"] == pytest.approx(0.75)
    assert row_08["t_actual_sec_median"] == pytest.approx(900.0)
    assert row_08["t_actual_sec_mean"] == pytest.approx(1000.0)
    assert row_08["t_actual_sec_p75"] == pytest.approx(1200.0)
    assert row_08["delay_sec_median"] == pytest.approx(-100.0)

    # Empty service hour (09:00): scheduled=1, trip_count=0 -> coverage=0.0, stats must be NaN
    row_09 = hourly[hourly["hour_local"] == 9].iloc[0]
    assert row_09["trip_count"] == 0
    assert row_09["coverage_rate"] == pytest.approx(0.0)
    assert pd.isna(row_09["t_actual_sec_median"])
    assert pd.isna(row_09["delay_sec_median"])

    # Overnight hour (02:00): scheduled=0 -> coverage_rate must be NaN
    row_02 = hourly[hourly["hour_local"] == 2].iloc[0]
    assert row_02["scheduled_trips_in_hour"] == 0
    assert pd.isna(row_02["coverage_rate"])


def test_load_weather_hourly_prefers_1h_forecast_without_leakage(tmp_path: Path):
    cur_dir = tmp_path / "raw" / "weather" / "current" / "date=2026-12-07"
    fc_dir = tmp_path / "raw" / "weather" / "forecast_24h" / "date=2026-12-07"
    cur_dir.mkdir(parents=True)
    fc_dir.mkdir(parents=True)

    obs_t = pd.Timestamp("2026-12-07T06:00:00Z")
    cur_tbl = pa.Table.from_pylist(
        [
            {
                "fetched_at_utc": pd.Timestamp("2026-12-07T06:05:00Z"),
                "observation_time_utc": obs_t,
                "temperature_2m": -1.0,
                "relative_humidity_2m": 85.0,
                "apparent_temperature": -4.0,
                "precipitation": 0.4,
                "rain": 0.0,
                "snowfall": 0.4,
                "weather_code": 71.0,
                "cloud_cover": 100.0,
                "wind_speed_10m": 3.0,
            }
        ]
    )
    pq.write_table(cur_tbl, cur_dir / "hour=08.parquet")

    # Provide BOTH horizon_hours=0 (wrong contemporaneous value 99.0) and horizon_hours=1 (true 1h-ahead -1.5)
    fc_tbl = pa.Table.from_pylist(
        [
            {
                "forecast_issued_at_utc": pd.Timestamp("2026-12-07T06:05:00Z"),
                "target_time_utc": obs_t,
                "horizon_hours": 0,
                "temperature_2m": 99.0,
                "precipitation": 99.0,
                "precipitation_probability": 100.0,
                "snowfall": 0.0,
                "wind_speed_10m": 1.0,
                "visibility": 500.0,
                "weather_code": 3.0,
            },
            {
                "forecast_issued_at_utc": pd.Timestamp("2026-12-07T05:05:00Z"),
                "target_time_utc": obs_t,
                "horizon_hours": 1,
                "temperature_2m": -1.5,
                "precipitation": 0.3,
                "precipitation_probability": 70.0,
                "snowfall": 0.3,
                "wind_speed_10m": 2.5,
                "visibility": 6000.0,
                "weather_code": 71.0,
            },
        ]
    )
    pq.write_table(fc_tbl, fc_dir / "hour=08.parquet")

    wdf = load_weather_hourly(input_dir=tmp_path)
    assert len(wdf) == 1
    row = wdf.iloc[0]
    assert row["fc_1h_temperature_2m"] == pytest.approx(-1.5)
    assert row["fc_1h_precipitation"] == pytest.approx(0.3)
    assert bool(row["is_raining"]) is False
    assert bool(row["is_snowing"]) is True
    assert bool(row["is_freezing"]) is True
    assert set(wdf.columns) == set(WEATHER_HOURLY_SCHEMA.names)


def test_generate_synthetic_dataset_determinism_and_regime_realism(cluj_schedule):
    syn1 = generate_synthetic_dataset(cluj_schedule, n_days=14, seed=123)
    syn2 = generate_synthetic_dataset(cluj_schedule, n_days=14, seed=123)

    pd.testing.assert_frame_equal(syn1["trips_B"], syn2["trips_B"])
    pd.testing.assert_frame_equal(syn1["weather_hourly"], syn2["weather_hourly"])

    tb = syn1["trips_B"]
    assert set(tb.columns) == set(TRIPS_SCHEMA.names)
    assert set(syn1["hourly_B"].columns) == set(HOURLY_SERIES_SCHEMA.names)

    # Weekday AM/PM rush delay exceeds weekend delay
    rush = tb[(tb["service_id"] == "LV") & (tb["hour_local"].isin([8, 17]))]["delay_sec"]
    wknd = tb[tb["service_id"].isin(["S", "D"])]["delay_sec"]
    assert rush.mean() > wknd.mean()

    # Control line tram_102 has tighter relative delay spread than congested line_24B
    rel_102 = (tb[tb["corridor_id"] == "tram_102"]["delay_sec"] / tb[tb["corridor_id"] == "tram_102"]["t_gtfs_sec"]).std()
    rel_24b = (tb[tb["corridor_id"] == "line_24B"]["delay_sec"] / tb[tb["corridor_id"] == "line_24B"]["t_gtfs_sec"]).std()
    assert float(rel_102) < float(rel_24b)
    assert np.isfinite(float(rel_102))
