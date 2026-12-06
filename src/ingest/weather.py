from __future__ import annotations
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from src.ingest.config import to_agency_local_time

CURRENT_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "snowfall",
    "weather_code",
    "cloud_cover",
    "wind_speed_10m",
]

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "precipitation_probability",
    "precipitation",
    "rain",
    "snowfall",
    "weather_code",
    "visibility",
    "wind_speed_10m",
]


def _parse_om_utc(ts_str: str) -> datetime:
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _write_table(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)


def collect_weather(
    output_dir: Path,
    cfg: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Fetch Open-Meteo current weather and 24h hourly forecast once per local hour."""
    now_utc = datetime.now(UTC)
    local_dt = to_agency_local_time(now_utc, cfg)
    date_part = f"date={local_dt:%Y-%m-%d}"
    hour_file = f"hour={local_dt:%H}.parquet"

    current_path = output_dir / "raw" / "weather" / "current" / date_part / hour_file
    forecast_path = output_dir / "raw" / "weather" / "forecast_24h" / date_part / hour_file

    if not force and current_path.exists() and forecast_path.exists():
        return {
            "status": "skipped_existing",
            "local_hour": f"{local_dt:%Y-%m-%d %H}",
        }

    agency = cfg["agency"]
    params = {
        "latitude": agency["city_lat"],
        "longitude": agency["city_lon"],
        "timezone": "UTC",
        "forecast_days": 2,
        "current": ",".join(CURRENT_VARIABLES),
        "hourly": ",".join(HOURLY_VARIABLES),
    }
    resp = requests.get(cfg["collector"]["open_meteo_url"], params=params, timeout=20)
    resp.raise_for_status()
    payload = resp.json()

    current_block = payload["current"]
    current_row: dict[str, Any] = {
        "fetched_at_utc": now_utc,
        "observation_time_utc": _parse_om_utc(current_block["time"]),
    }
    for var in CURRENT_VARIABLES:
        val = current_block.get(var)
        current_row[var] = float(val) if val is not None else None
    _write_table([current_row], current_path)

    floor_hour_utc = now_utc.replace(minute=0, second=0, microsecond=0)
    hourly_block = payload["hourly"]
    times = hourly_block["time"]

    forecast_rows: list[dict[str, Any]] = []
    for idx, ts_str in enumerate(times):
        target_utc = _parse_om_utc(ts_str)
        horizon_hours = int((target_utc - floor_hour_utc).total_seconds() // 3600)
        if 0 <= horizon_hours < 24:
            row: dict[str, Any] = {
                "forecast_issued_at_utc": now_utc,
                "target_time_utc": target_utc,
                "horizon_hours": horizon_hours,
            }
            for var in HOURLY_VARIABLES:
                vals = hourly_block.get(var, [])
                val = vals[idx] if idx < len(vals) else None
                row[var] = float(val) if val is not None else None
            forecast_rows.append(row)

    _write_table(forecast_rows, forecast_path)

    return {
        "status": "written",
        "local_hour": f"{local_dt:%Y-%m-%d %H}",
        "current_path": str(current_path),
        "forecast_path": str(forecast_path),
        "forecast_rows": len(forecast_rows),
    }
