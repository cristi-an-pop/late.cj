from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from src.data.gtfs_schedule import GTFSSchedule
from src.io_utils import write_parquet_atomic

TRIPS_SCHEMA = pa.schema(
    [
        pa.field("corridor_id", pa.string(), nullable=False),
        pa.field("route_id", pa.int64(), nullable=False),
        pa.field("route_short_name", pa.string(), nullable=False),
        pa.field("vehicle_id", pa.string(), nullable=False),
        pa.field("trip_id", pa.string(), nullable=True),
        pa.field("trip_id_was_null", pa.bool_(), nullable=False),
        pa.field("departure_utc", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("arrival_utc", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("departure_date_local", pa.string(), nullable=False),
        pa.field("hour_local", pa.int32(), nullable=False),
        pa.field("dow_local", pa.int32(), nullable=False),
        pa.field("service_id", pa.string(), nullable=False),
        pa.field("t_actual_sec", pa.float64(), nullable=False),
        pa.field("t_gtfs_sec", pa.float64(), nullable=False),
        pa.field("delay_sec", pa.float64(), nullable=False),
        pa.field("n_pings", pa.int32(), nullable=False),
        pa.field("max_gap_sec", pa.float64(), nullable=False),
        pa.field("rule", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
    ]
)

HOURLY_SERIES_SCHEMA = pa.schema(
    [
        pa.field("corridor_id", pa.string(), nullable=False),
        pa.field("route_id", pa.int64(), nullable=False),
        pa.field("hour_utc", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("date_local", pa.string(), nullable=False),
        pa.field("hour_local", pa.int32(), nullable=False),
        pa.field("dow_local", pa.int32(), nullable=False),
        pa.field("is_weekend", pa.bool_(), nullable=False),
        pa.field("service_id", pa.string(), nullable=False),
        pa.field("trip_count", pa.int32(), nullable=False),
        pa.field("null_trip_id_count", pa.int32(), nullable=False),
        pa.field("scheduled_trips_in_hour", pa.int32(), nullable=False),
        pa.field("coverage_rate", pa.float64(), nullable=True),
        pa.field("t_gtfs_sec", pa.float64(), nullable=False),
        pa.field("t_actual_sec_median", pa.float64(), nullable=True),
        pa.field("t_actual_sec_mean", pa.float64(), nullable=True),
        pa.field("t_actual_sec_p75", pa.float64(), nullable=True),
        pa.field("delay_sec_median", pa.float64(), nullable=True),
        pa.field("rule", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
    ]
)

WEATHER_HOURLY_SCHEMA = pa.schema(
    [
        pa.field("hour_utc", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("temperature_2m", pa.float64(), nullable=True),
        pa.field("relative_humidity_2m", pa.float64(), nullable=True),
        pa.field("apparent_temperature", pa.float64(), nullable=True),
        pa.field("precipitation", pa.float64(), nullable=True),
        pa.field("rain", pa.float64(), nullable=True),
        pa.field("snowfall", pa.float64(), nullable=True),
        pa.field("weather_code", pa.float64(), nullable=True),
        pa.field("cloud_cover", pa.float64(), nullable=True),
        pa.field("wind_speed_10m", pa.float64(), nullable=True),
        pa.field("fc_1h_temperature_2m", pa.float64(), nullable=True),
        pa.field("fc_1h_precipitation", pa.float64(), nullable=True),
        pa.field("fc_1h_precipitation_probability", pa.float64(), nullable=True),
        pa.field("fc_1h_snowfall", pa.float64(), nullable=True),
        pa.field("fc_1h_wind_speed_10m", pa.float64(), nullable=True),
        pa.field("fc_1h_visibility", pa.float64(), nullable=True),
        pa.field("fc_1h_weather_code", pa.float64(), nullable=True),
        pa.field("is_raining", pa.bool_(), nullable=False),
        pa.field("is_snowing", pa.bool_(), nullable=False),
        pa.field("is_freezing", pa.bool_(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
    ]
)


def empty_frame_for_schema(schema: pa.Schema) -> pd.DataFrame:
    """Return an empty pandas DataFrame matching the column names and Arrow types."""
    empty_tbl = schema.empty_table()
    return empty_tbl.to_pandas()


def write_parquet_with_schema(df: pd.DataFrame, schema: pa.Schema, out_path: Path) -> Path:
    """Atomically write a DataFrame to zstd Parquet enforcing an exact PyArrow schema."""
    if df.empty:
        table = schema.empty_table()
    else:
        ordered = df.loc[:, schema.names].copy()
        for field in schema:
            if pa.types.is_timestamp(field.type):
                ordered[field.name] = pd.to_datetime(ordered[field.name], utc=True).dt.as_unit(
                    "ms"
                )
            elif pa.types.is_int32(field.type):
                ordered[field.name] = ordered[field.name].astype("int32")
            elif pa.types.is_int64(field.type):
                ordered[field.name] = ordered[field.name].astype("int64")
            elif pa.types.is_float64(field.type):
                ordered[field.name] = ordered[field.name].astype("float64")
            elif pa.types.is_boolean(field.type):
                ordered[field.name] = ordered[field.name].astype("bool")
            elif pa.types.is_string(field.type):
                if field.nullable:
                    ordered[field.name] = ordered[field.name].where(
                        ordered[field.name].notna(), None
                    )
                else:
                    ordered[field.name] = ordered[field.name].astype(str)
        table = pa.Table.from_pandas(ordered, schema=schema, preserve_index=False)

    return write_parquet_atomic(table, out_path)


def aggregate_trips_to_hourly(
    trips_df: pd.DataFrame,
    schedule: GTFSSchedule,
    rule: str,
    source: str,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
) -> pd.DataFrame:
    """Aggregate trip events onto a regular 1-hour UTC grid across all corridors."""
    if start_utc is None or end_utc is None:
        if trips_df.empty:
            return empty_frame_for_schema(HOURLY_SERIES_SCHEMA)
        min_dt = pd.to_datetime(trips_df["departure_utc"], utc=True).min().floor("h")
        max_dt = pd.to_datetime(trips_df["departure_utc"], utc=True).max().floor("h")
    else:
        min_dt = pd.Timestamp(start_utc).tz_convert("UTC").floor("h")
        max_dt = pd.Timestamp(end_utc).tz_convert("UTC").floor("h")

    if max_dt < min_dt:
        return empty_frame_for_schema(HOURLY_SERIES_SCHEMA)

    hours_utc = pd.date_range(min_dt, max_dt, freq="1h", tz="UTC")

    grouped: dict[tuple[str, pd.Timestamp], dict[str, float | int]] = {}
    if not trips_df.empty:
        work = trips_df.copy()
        work["hour_utc"] = pd.to_datetime(work["departure_utc"], utc=True).dt.floor("h")
        for (cid, h_utc), grp in work.groupby(["corridor_id", "hour_utc"]):
            vals = grp["t_actual_sec"].to_numpy(dtype=np.float64)
            delays = grp["delay_sec"].to_numpy(dtype=np.float64)
            grouped[(str(cid), pd.Timestamp(h_utc))] = {
                "trip_count": len(grp),
                "null_trip_id_count": int(grp["trip_id_was_null"].sum()),
                "t_actual_sec_median": float(np.median(vals)),
                "t_actual_sec_mean": float(np.mean(vals)),
                "t_actual_sec_p75": float(np.percentile(vals, 75)),
                "delay_sec_median": float(np.median(delays)),
            }

    rows: list[dict[str, object]] = []
    for cid, geom in schedule.corridors.items():
        for h_utc in hours_utc:
            h_dt = h_utc.to_pydatetime().astimezone(UTC)
            local_dt = schedule.to_local(h_dt)
            svc = schedule.service_id_for_local_date(local_dt)
            sched_cnt = schedule.scheduled_trips_in_local_hour(cid, svc, local_dt.hour)
            t_gtfs = schedule.lookup_gtfs_duration(cid, h_dt)

            stats = grouped.get((cid, h_utc))
            if stats is None:
                trip_count = 0
                null_cnt = 0
                t_med = np.nan
                t_mean = np.nan
                t_p75 = np.nan
                d_med = np.nan
            else:
                trip_count = int(stats["trip_count"])
                null_cnt = int(stats["null_trip_id_count"])
                t_med = float(stats["t_actual_sec_median"])
                t_mean = float(stats["t_actual_sec_mean"])
                t_p75 = float(stats["t_actual_sec_p75"])
                d_med = float(stats["delay_sec_median"])

            cov = float(trip_count / sched_cnt) if sched_cnt > 0 else np.nan
            rows.append(
                {
                    "corridor_id": cid,
                    "route_id": int(geom.route_id),
                    "hour_utc": h_utc,
                    "date_local": f"{local_dt:%Y-%m-%d}",
                    "hour_local": int(local_dt.hour),
                    "dow_local": int(local_dt.weekday()),
                    "is_weekend": local_dt.weekday() >= 5,
                    "service_id": svc,
                    "trip_count": trip_count,
                    "null_trip_id_count": null_cnt,
                    "scheduled_trips_in_hour": int(sched_cnt),
                    "coverage_rate": cov,
                    "t_gtfs_sec": float(t_gtfs),
                    "t_actual_sec_median": t_med,
                    "t_actual_sec_mean": t_mean,
                    "t_actual_sec_p75": t_p75,
                    "delay_sec_median": d_med,
                    "rule": rule,
                    "source": source,
                }
            )

    return pd.DataFrame(rows)
