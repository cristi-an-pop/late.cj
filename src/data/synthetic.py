from __future__ import annotations
from datetime import UTC, datetime, timedelta
from typing import Any
import numpy as np
import pandas as pd

from src.data.gtfs_schedule import GTFSSchedule
from src.data.schema import (
    HOURLY_SERIES_SCHEMA,
    TRIPS_SCHEMA,
    WEATHER_HOURLY_SCHEMA,
    aggregate_trips_to_hourly,
    empty_frame_for_schema,
)

# Corridor-specific rush-hour and weather congestion sensitivity profiles
CORRIDOR_PROFILES: dict[str, dict[str, float]] = {
    "line_25": {"base_bias": 0.04, "am_rush": 0.24, "pm_rush": 0.30, "weather_mult": 0.14, "noise_sd": 0.09},
    "line_35": {"base_bias": 0.03, "am_rush": 0.28, "pm_rush": 0.26, "weather_mult": 0.18, "noise_sd": 0.10},
    "line_24B": {"base_bias": 0.06, "am_rush": 0.32, "pm_rush": 0.38, "weather_mult": 0.20, "noise_sd": 0.12},
    "tram_102": {"base_bias": 0.01, "am_rush": 0.07, "pm_rush": 0.08, "weather_mult": 0.04, "noise_sd": 0.04},
}


def _generate_synthetic_weather(
    start_local: datetime,
    n_days: int,
    rng: np.random.Generator,
    schedule: GTFSSchedule,
) -> pd.DataFrame:
    total_hours = n_days * 24
    rows: list[dict[str, Any]] = []

    rain_episode = False
    snow_episode = False
    for h in range(total_hours):
        local_dt = start_local + timedelta(hours=h)
        hour_utc = pd.Timestamp(local_dt.astimezone(UTC))

        # Markov-like December Cluj rain/snow spells
        if rng.random() < (0.12 if not rain_episode else 0.35):
            rain_episode = not rain_episode
        if rng.random() < (0.06 if not snow_episode else 0.40):
            snow_episode = not snow_episode

        diurnal = -3.2 * np.cos(2.0 * np.pi * (local_dt.hour - 3) / 24.0)
        temp_c = float(1.5 + diurnal + rng.normal(0.0, 1.4))
        precip = float(rng.exponential(0.8)) if (rain_episode or snow_episode) else 0.0
        snowfall = float(precip * 0.8) if (snow_episode and temp_c <= 1.0) else 0.0
        rain = float(max(0.0, precip - snowfall))
        wind = float(max(0.5, 4.5 + rng.normal(0.0, 2.2)))
        humidity = float(np.clip(78.0 + (12.0 if precip > 0 else 0.0) + rng.normal(0.0, 6.0), 45.0, 99.0))
        cloud = float(np.clip((92.0 if precip > 0 else 58.0) + rng.normal(0.0, 18.0), 5.0, 100.0))
        wcode = 71.0 if snowfall > 0 else (61.0 if rain > 0 else (3.0 if cloud > 70 else 1.0))

        fc_temp = float(temp_c + rng.normal(0.0, 0.5))
        fc_precip = float(max(0.0, precip + rng.normal(0.0, 0.15))) if precip > 0 else float(max(0.0, rng.normal(0.0, 0.05)))
        fc_snow = float(snowfall + rng.normal(0.0, 0.1)) if snowfall > 0 else 0.0
        fc_wind = float(max(0.5, wind + rng.normal(0.0, 0.8)))
        fc_prob = float(np.clip((80.0 if precip > 0 else 15.0) + rng.normal(0.0, 10.0), 0.0, 100.0))
        fc_vis = float(4000.0 if precip > 0.5 else 15000.0)

        rows.append(
            {
                "hour_utc": hour_utc,
                "temperature_2m": temp_c,
                "relative_humidity_2m": humidity,
                "apparent_temperature": float(temp_c - 0.4 * wind),
                "precipitation": precip,
                "rain": rain,
                "snowfall": max(0.0, snowfall),
                "weather_code": wcode,
                "cloud_cover": cloud,
                "wind_speed_10m": wind,
                "fc_1h_temperature_2m": fc_temp,
                "fc_1h_precipitation": fc_precip,
                "fc_1h_precipitation_probability": fc_prob,
                "fc_1h_snowfall": max(0.0, fc_snow),
                "fc_1h_wind_speed_10m": fc_wind,
                "fc_1h_visibility": fc_vis,
                "fc_1h_weather_code": wcode,
                "is_raining": bool(rain > 0.0 or (precip > 0.0 and snowfall <= 0.0)),
                "is_snowing": bool(snowfall > 0.0),
                "is_freezing": bool(temp_c <= 0.0),
                "source": "synthetic",
            }
        )

    df = pd.DataFrame(rows)
    return df.loc[:, WEATHER_HOURLY_SCHEMA.names]


def _gaussian_bump(hour_float: float, center: float, width: float) -> float:
    return float(np.exp(-0.5 * ((hour_float - center) / width) ** 2))


def generate_synthetic_dataset(
    schedule: GTFSSchedule,
    n_days: int = 21,
    end_date_local: str = "2026-12-06",
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate 21 days of GTFS-calibrated synthetic Cluj trips, hourly series, and weather."""
    rng = np.random.default_rng(seed)
    end_day = datetime.strptime(end_date_local, "%Y-%m-%d").date()
    start_day = end_day - timedelta(days=n_days - 1)
    start_local = datetime(start_day.year, start_day.month, start_day.day, 0, 0, tzinfo=schedule.tz)
    end_local = datetime(end_day.year, end_day.month, end_day.day, 23, 0, tzinfo=schedule.tz)

    weather_df = _generate_synthetic_weather(start_local, n_days, rng, schedule)
    weather_idx = weather_df.set_index("hour_utc")

    trips_b_rows: list[dict[str, Any]] = []
    trips_a_rows: list[dict[str, Any]] = []

    for day_offset in range(n_days):
        cur_date = start_day + timedelta(days=day_offset)
        day_midnight_local = datetime(cur_date.year, cur_date.month, cur_date.day, tzinfo=schedule.tz)
        svc = schedule.service_id_for_local_date(day_midnight_local)
        is_weekend = day_midnight_local.weekday() >= 5

        day_sched = schedule.trips_df[schedule.trips_df["service_id"] == svc]
        for row in day_sched.itertuples(index=False):
            cid = str(row.corridor_id)
            corridor = schedule.corridors[cid]
            prof = CORRIDOR_PROFILES.get(
                cid, {"base_bias": 0.03, "am_rush": 0.20, "pm_rush": 0.22, "weather_mult": 0.12, "noise_sd": 0.08}
            )

            # ~10% GPS/collection dropout rate
            if rng.random() < 0.10:
                continue

            dep_local = day_midnight_local + timedelta(seconds=int(row.dep_sec_of_day))
            dep_utc = dep_local.astimezone(UTC)
            hour_utc = pd.Timestamp(dep_utc).floor("h")

            if hour_utc in weather_idx.index:
                w = weather_idx.loc[hour_utc]
                is_wet = bool(w["is_raining"] or w["is_snowing"])
                is_cold = bool(w["is_freezing"])
            else:
                is_wet = False
                is_cold = False

            hour_f = dep_local.hour + dep_local.minute / 60.0
            if is_weekend:
                rush_mult = -0.05 + 0.06 * _gaussian_bump(hour_f, 13.0, 2.5)
            else:
                rush_mult = (
                    prof["am_rush"] * _gaussian_bump(hour_f, 8.2, 1.0)
                    + prof["pm_rush"] * _gaussian_bump(hour_f, 17.5, 1.2)
                )

            weather_pen = prof["weather_mult"] * (1.0 if is_wet else 0.0) + (0.04 if is_cold else 0.0)
            # Right-skewed log-normal congestion shock
            skew_noise = float(np.exp(rng.normal(-0.5 * prof["noise_sd"] ** 2, prof["noise_sd"])) - 1.0)
            multiplier = max(0.75, 1.0 + prof["base_bias"] + rush_mult + weather_pen + skew_noise)

            t_gtfs = float(row.t_gtfs_sec)
            t_true = round(t_gtfs * multiplier, 2)
            t_b = max(0.45 * t_gtfs, t_true + float(rng.normal(0.0, 3.0)))
            arr_b_utc = dep_utc + timedelta(seconds=t_b)

            is_null_tid = bool(rng.random() < 0.15)
            tid_val = None if is_null_tid else f"{corridor.route_id}_{corridor.direction_id}"
            veh_id = f"syn_{corridor.route_id}_{int(rng.integers(1, 20))}"
            n_pings = int(max(4, round(t_b / 30.0)))

            base_record = {
                "corridor_id": cid,
                "route_id": int(corridor.route_id),
                "route_short_name": corridor.route_short_name,
                "vehicle_id": veh_id,
                "trip_id": tid_val,
                "trip_id_was_null": is_null_tid,
                "departure_utc": pd.Timestamp(dep_utc),
                "arrival_utc": pd.Timestamp(arr_b_utc),
                "departure_date_local": f"{dep_local:%Y-%m-%d}",
                "hour_local": int(dep_local.hour),
                "dow_local": int(dep_local.weekday()),
                "service_id": svc,
                "t_actual_sec": float(t_b),
                "t_gtfs_sec": t_gtfs,
                "delay_sec": float(t_b - t_gtfs),
                "n_pings": n_pings,
                "max_gap_sec": 30.0,
                "rule": "B",
                "source": "synthetic",
            }
            trips_b_rows.append(base_record)

            # Rule A catches ~97% of Rule B trips with slight geofence interpolation jitter
            if rng.random() >= 0.03:
                dep_shift = float(rng.normal(0.0, 3.5))
                t_a = max(0.45 * t_gtfs, float(t_b + rng.normal(0.0, 6.0)))
                dep_a_utc = dep_utc + timedelta(seconds=dep_shift)
                arr_a_utc = dep_a_utc + timedelta(seconds=t_a)
                rec_a = dict(base_record)
                rec_a["departure_utc"] = pd.Timestamp(dep_a_utc)
                rec_a["arrival_utc"] = pd.Timestamp(arr_a_utc)
                rec_a["t_actual_sec"] = float(t_a)
                rec_a["delay_sec"] = float(t_a - t_gtfs)
                rec_a["rule"] = "A"
                trips_a_rows.append(rec_a)

    trips_a_df = (
        pd.DataFrame(trips_a_rows).sort_values("departure_utc").reset_index(drop=True)
        if trips_a_rows
        else empty_frame_for_schema(TRIPS_SCHEMA)
    )
    trips_b_df = (
        pd.DataFrame(trips_b_rows).sort_values("departure_utc").reset_index(drop=True)
        if trips_b_rows
        else empty_frame_for_schema(TRIPS_SCHEMA)
    )

    start_utc = start_local.astimezone(UTC)
    end_utc = end_local.astimezone(UTC)
    hourly_a = aggregate_trips_to_hourly(
        trips_a_df, schedule, rule="A", source="synthetic", start_utc=start_utc, end_utc=end_utc
    )
    hourly_b = aggregate_trips_to_hourly(
        trips_b_df, schedule, rule="B", source="synthetic", start_utc=start_utc, end_utc=end_utc
    )

    if hourly_a.empty:
        hourly_a = empty_frame_for_schema(HOURLY_SERIES_SCHEMA)
    if hourly_b.empty:
        hourly_b = empty_frame_for_schema(HOURLY_SERIES_SCHEMA)

    return {
        "trips_A": trips_a_df,
        "trips_B": trips_b_df,
        "hourly_A": hourly_a,
        "hourly_B": hourly_b,
        "weather_hourly": weather_df,
    }
