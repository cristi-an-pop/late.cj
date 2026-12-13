"""Live commuter travel-time inference using the MLflow @champion pyfunc model."""

from __future__ import annotations

import logging
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from src.constants import CORRIDOR_DISPLAY_NAMES, DEFAULT_TIMEZONE, agency_timezone
from src.data.gtfs_schedule import GTFSSchedule, load_gtfs_schedule
from src.data.schema import TRIPS_SCHEMA, WEATHER_HOURLY_SCHEMA, empty_frame_for_schema
from src.eval.metrics import QUANTILE_COLS, enforce_quantile_monotonicity
from src.features.build_features import FEATURE_COLUMNS, build_inference_table_at_cutoff
from src.features.calendar import load_cluj_calendar
from src.ingest.weather import CURRENT_VARIABLES, HOURLY_VARIABLES
from src.io_utils import ensure_utc_timestamp, write_bytes_atomic
from src.serving.model_loader import LoadedChampion

logger = logging.getLogger(__name__)


def fetch_live_open_meteo_forecast(
    cfg: dict[str, Any],
    now_utc: datetime | None = None,
    timeout: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch live Open-Meteo current and 24h hourly forecast matching the processed weather schema."""
    ref_ts = ensure_utc_timestamp(now_utc or datetime.now(UTC))

    agency = cfg["agency"]
    params = {
        "latitude": agency["city_lat"],
        "longitude": agency["city_lon"],
        "timezone": "UTC",
        "forecast_days": 2,
        "current": ",".join(CURRENT_VARIABLES),
        "hourly": ",".join(HOURLY_VARIABLES),
    }
    resp = requests.get(cfg["collector"]["open_meteo_url"], params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()

    cur = payload["current"]
    obs_ts = ensure_utc_timestamp(cur["time"]).floor("h")
    temp = float(cur["temperature_2m"]) if cur.get("temperature_2m") is not None else float("nan")
    precip = float(cur["precipitation"]) if cur.get("precipitation") is not None else 0.0
    rain = float(cur["rain"]) if cur.get("rain") is not None else 0.0
    snow = float(cur["snowfall"]) if cur.get("snowfall") is not None else 0.0
    is_snowing = bool(snow > 0.0)

    weather_row = {
        "hour_utc": obs_ts,
        "temperature_2m": temp,
        "relative_humidity_2m": cur.get("relative_humidity_2m"),
        "apparent_temperature": cur.get("apparent_temperature"),
        "precipitation": precip,
        "rain": rain,
        "snowfall": snow,
        "weather_code": cur.get("weather_code"),
        "cloud_cover": cur.get("cloud_cover"),
        "wind_speed_10m": cur.get("wind_speed_10m"),
        "fc_1h_temperature_2m": temp,
        "fc_1h_precipitation": precip,
        "fc_1h_precipitation_probability": None,
        "fc_1h_snowfall": snow,
        "fc_1h_wind_speed_10m": cur.get("wind_speed_10m"),
        "fc_1h_visibility": None,
        "fc_1h_weather_code": cur.get("weather_code"),
        "is_raining": bool((rain > 0.0) or (precip > 0.0 and not is_snowing)),
        "is_snowing": is_snowing,
        "is_freezing": bool(pd.notna(temp) and temp <= 0.0),
        "source": "live_open_meteo",
    }
    live_weather = pd.DataFrame([weather_row]).loc[:, WEATHER_HOURLY_SCHEMA.names]

    floor_hour = ref_ts.floor("h")
    # Stamp forecast_issued_at_utc at floor_hour so cutoff == floor_hour aligns cleanly.
    issued_at = floor_hour
    hourly = payload["hourly"]
    times = hourly["time"]

    fc_rows: list[dict[str, Any]] = []
    for idx, ts_str in enumerate(times):
        t_utc = ensure_utc_timestamp(ts_str).floor("h")
        h_diff = int((t_utc - floor_hour).total_seconds() // 3600)
        if 0 <= h_diff < 24:
            row: dict[str, Any] = {
                "forecast_issued_at_utc": issued_at,
                "target_time_utc": t_utc,
                "horizon_hours": h_diff,
            }
            for var in HOURLY_VARIABLES:
                vals = hourly.get(var, [])
                val = vals[idx] if idx < len(vals) else None
                row[var] = float(val) if val is not None else float("nan")
            fc_rows.append(row)

    live_forecasts = pd.DataFrame(fc_rows)
    return live_weather, live_forecasts


def load_gtfs_schedule_for_serving(
    cfg: dict[str, Any],
    bundle: LoadedChampion | None = None,
    cache_dir: Path = Path(".cache/gtfs"),
    git_ref: str = "origin/data-snapshots",
) -> GTFSSchedule:
    """Load Cluj GTFS schedule from bundle, local archive, git snapshots, or live GTFS URL."""
    if bundle is not None and bundle.gtfs_path is not None and bundle.gtfs_path.exists():
        return load_gtfs_schedule(cfg, gtfs_path=bundle.gtfs_path)

    cached_zip = cache_dir / "CLUJ.zip"
    if cached_zip.exists():
        return load_gtfs_schedule(cfg, gtfs_path=cached_zip)

    try:
        return load_gtfs_schedule(cfg, git_ref=git_ref)
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        logger.info("Local/git GTFS unavailable (%s); downloading live CLUJ.zip.", exc)

    resp = requests.get(cfg["collector"]["gtfs_url"], timeout=30)
    resp.raise_for_status()
    write_bytes_atomic(resp.content, cached_zip)
    return load_gtfs_schedule(cfg, gtfs_path=cached_zip)


def load_recent_context(
    bundle: LoadedChampion,
    processed_dir: Path = Path("data/processed"),
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load recent labelled trips and weather history for causal lag context."""
    trips_df = empty_frame_for_schema(TRIPS_SCHEMA)
    weather_df = empty_frame_for_schema(WEATHER_HOURLY_SCHEMA)
    lags_source = "cold_start_nan"

    proc_trips = processed_dir / "trips_rule_B.parquet"
    proc_weather = processed_dir / "weather_hourly.parquet"

    if bundle.recent_trips_path is not None and bundle.recent_trips_path.exists():
        trips_df = pd.read_parquet(bundle.recent_trips_path)
        lags_source = "recent_trips_tail"
    elif proc_trips.exists():
        trips_df = pd.read_parquet(proc_trips)
        lags_source = "local_processed"

    if bundle.recent_weather_path is not None and bundle.recent_weather_path.exists():
        weather_df = pd.read_parquet(bundle.recent_weather_path)
    elif proc_weather.exists():
        weather_df = pd.read_parquet(proc_weather)

    return trips_df, weather_df, lags_source


def predict_live_corridors(
    bundle: LoadedChampion,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    now_utc: datetime | None = None,
    horizon_hours: int = 6,
    fetch_live_weather: bool = True,
    trips_history_df: pd.DataFrame | None = None,
    weather_history_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build leak-free inference grid at now_utc and score with MLflow @champion pyfunc model."""
    origin_ts = ensure_utc_timestamp(now_utc or datetime.now(UTC))
    cutoff_utc = origin_ts.floor("h")

    if trips_history_df is None or weather_history_df is None:
        loaded_trips, loaded_weather, lags_source = load_recent_context(bundle)
        trips_hist = trips_history_df if trips_history_df is not None else loaded_trips
        weather_hist = weather_history_df if weather_history_df is not None else loaded_weather
    else:
        trips_hist = trips_history_df
        weather_hist = weather_history_df
        lags_source = "provided" if not trips_hist.empty else "cold_start_nan"

    raw_fc_df: pd.DataFrame | None = None
    weather_source = "cached_snapshot" if not weather_hist.empty else "missing_fallback"

    if fetch_live_weather:
        try:
            live_w, live_fc = fetch_live_open_meteo_forecast(cfg, now_utc=origin_ts.to_pydatetime())
            if not weather_hist.empty:
                weather_hist = (
                    pd.concat([weather_hist, live_w], ignore_index=True)
                    .drop_duplicates(subset=["hour_utc"], keep="last")
                    .sort_values("hour_utc")
                    .reset_index(drop=True)
                )
            else:
                weather_hist = live_w
            raw_fc_df = live_fc
            weather_source = "live_open_meteo"
        except (requests.RequestException, KeyError, ValueError) as exc:
            logger.warning("Live Open-Meteo fetch failed (%s); falling back to cached weather.", exc)

    cal = load_cluj_calendar()
    inf_df = build_inference_table_at_cutoff(
        cutoff_utc=cutoff_utc,
        horizon_hours=horizon_hours,
        trips_history_df=trips_hist,
        weather_hourly_df=weather_hist,
        schedule=schedule,
        cfg=cfg,
        raw_forecasts_df=raw_fc_df,
        calendar_df=cal,
    )

    preds_raw = bundle.model.predict(inf_df[FEATURE_COLUMNS])
    preds = enforce_quantile_monotonicity(preds_raw[QUANTILE_COLS], QUANTILE_COLS, min_sec=60.0)

    tz = ZoneInfo(agency_timezone(cfg))
    out = pd.concat(
        [
            inf_df[
                [
                    "corridor_id",
                    "origin_utc",
                    "target_hour_utc",
                    "horizon_h",
                    "hour_local",
                    "t_gtfs_sec",
                    "is_rush_hour",
                    "fc_temperature_2m",
                    "fc_precipitation",
                    "fc_snowfall",
                    "fc_is_raining",
                    "fc_is_snowing",
                    "fc_is_freezing",
                    "fc_weather_missing",
                    "origin_delay_last_1h",
                    "hist_corridor_hour_median",
                ]
            ].reset_index(drop=True),
            preds.reset_index(drop=True),
        ],
        axis=1,
    )
    out["target_local_str"] = (
        pd.to_datetime(out["target_hour_utc"], utc=True).dt.tz_convert(tz).dt.strftime("%H:%M")
    )

    lag_age_hours: float | None = None
    if not trips_hist.empty and "departure_utc" in trips_hist.columns:
        latest_dep = pd.to_datetime(trips_hist["departure_utc"], utc=True).max()
        lag_age_hours = round(float((origin_ts - latest_dep).total_seconds() / 3600.0), 2)

    return {
        "origin_utc": cutoff_utc.isoformat(),
        "origin_local": cutoff_utc.tz_convert(tz).strftime("%Y-%m-%d %H:%M %Z"),
        "weather_source": weather_source,
        "lags_source": lags_source,
        "lag_age_hours": lag_age_hours,
        "forecasts": out,
    }


def build_commuter_advice(
    forecast_df: pd.DataFrame,
    corridor_id: str,
    risk_quantile: str = "q75",
    horizon_h: int = 1,
    arrive_by_local: datetime | None = None,
    tz_name: str = DEFAULT_TIMEZONE,
) -> dict[str, Any]:
    """Turn quantile predictions into an actionable commuter leave-by recommendation."""
    sub = forecast_df[forecast_df["corridor_id"] == corridor_id].sort_values("horizon_h")
    if sub.empty:
        raise ValueError(f"No forecast rows available for corridor {corridor_id!r}")

    tz = ZoneInfo(tz_name)
    if arrive_by_local is not None:
        arr_dt = arrive_by_local if arrive_by_local.tzinfo else arrive_by_local.replace(tzinfo=tz)
        # Match target hour closest to estimated departure window (arrive_by - GTFS).
        est_dep = arr_dt - timedelta(seconds=float(sub["t_gtfs_sec"].iloc[0]))
        sub_local_hrs = pd.to_datetime(sub["target_hour_utc"], utc=True).dt.tz_convert(tz)
        diffs = (sub_local_hrs - pd.Timestamp(est_dep)).abs()
        row = sub.iloc[int(diffs.argmin())]
    else:
        exact = sub[sub["horizon_h"] == float(horizon_h)]
        row = exact.iloc[0] if not exact.empty else sub.iloc[0]
        target_dt = pd.Timestamp(row["target_hour_utc"]).tz_convert(tz).to_pydatetime()
        arr_dt = target_dt + timedelta(seconds=float(row[risk_quantile]))

    rec_sec = float(row[risk_quantile])
    p50_sec = float(row["q50"])
    gtfs_sec = float(row["t_gtfs_sec"])
    leave_by_dt = arr_dt - timedelta(seconds=rec_sec)
    gtfs_leave_dt = arr_dt - timedelta(seconds=gtfs_sec)

    return {
        "corridor_id": corridor_id,
        "corridor_label": CORRIDOR_DISPLAY_NAMES.get(corridor_id, corridor_id),
        "risk_quantile": risk_quantile,
        "horizon_h": int(row["horizon_h"]),
        "target_hour_local": str(row["target_local_str"]),
        "arrive_by_str": arr_dt.strftime("%H:%M"),
        "leave_by_str": leave_by_dt.strftime("%H:%M"),
        "gtfs_leave_by_str": gtfs_leave_dt.strftime("%H:%M"),
        "recommended_min": round(rec_sec / 60.0, 1),
        "p50_min": round(p50_sec / 60.0, 1),
        "gtfs_min": round(gtfs_sec / 60.0, 1),
        "delta_vs_gtfs_min": round((rec_sec - gtfs_sec) / 60.0, 1),
        "safety_buffer_vs_p50_min": round((rec_sec - p50_sec) / 60.0, 1),
        "is_rush_hour": bool(row["is_rush_hour"] >= 0.5),
        "fc_temperature_2m": float(row["fc_temperature_2m"]) if pd.notna(row["fc_temperature_2m"]) else None,
        "fc_is_raining": bool(row["fc_is_raining"] >= 0.5),
        "fc_is_snowing": bool(row["fc_is_snowing"] >= 0.5),
        "fc_weather_missing": bool(row["fc_weather_missing"] >= 0.5),
    }
