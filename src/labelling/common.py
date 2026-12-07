"""Shared trajectory cleaning and trip-record formatting helpers for labellers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.data.gtfs_schedule import CorridorGeometry, GTFSSchedule
from src.data.schema import TRIPS_SCHEMA, empty_frame_for_schema
from src.io_utils import series_to_unix_seconds
from src.labelling.geometry import latlon_to_xy

TELEPORT_SPEED_MPS = 36.0  # ~130 km/h urban impossibility threshold


def prepare_route_pings(pings_df: pd.DataFrame, route_id: int) -> pd.DataFrame:
    """Filter raw GPS pings to one route_id, clean nulls, and add local XY + unix seconds."""
    if pings_df.empty:
        return pings_df.copy()

    sub = pings_df[pings_df["route_id"] == int(route_id)].copy()
    if sub.empty:
        return sub

    sub = sub.dropna(subset=["vehicle_id", "latitude", "longitude", "timestamp_utc"])
    if sub.empty:
        return sub

    sub["timestamp_utc"] = pd.to_datetime(sub["timestamp_utc"], utc=True)
    sub = sub.sort_values(["vehicle_id", "timestamp_utc"]).drop_duplicates(
        subset=["vehicle_id", "timestamp_utc"], keep="first"
    )
    x_m, y_m = latlon_to_xy(
        sub["latitude"].to_numpy(dtype=np.float64),
        sub["longitude"].to_numpy(dtype=np.float64),
    )
    sub["x_m"] = x_m
    sub["y_m"] = y_m
    sub["t_sec"] = series_to_unix_seconds(sub["timestamp_utc"])
    return sub.reset_index(drop=True)


def remove_isolated_teleports(
    x: np.ndarray,
    y: np.ndarray,
    t_sec: np.ndarray,
    max_jump_m: float,
) -> np.ndarray:
    """Return boolean keep-mask removing single-ping GPS teleport spikes."""
    n = len(t_sec)
    keep = np.ones(n, dtype=bool)
    if n < 3:
        return keep

    for i in range(1, n - 1):
        d_prev = float(np.hypot(x[i] - x[i - 1], y[i] - y[i - 1]))
        d_next = float(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]))
        d_span = float(np.hypot(x[i + 1] - x[i - 1], y[i + 1] - y[i - 1]))
        dt_prev = max(1.0, float(t_sec[i] - t_sec[i - 1]))
        dt_next = max(1.0, float(t_sec[i + 1] - t_sec[i]))
        speed = max(d_prev / dt_prev, d_next / dt_next)
        if d_prev > max_jump_m and d_next > max_jump_m and d_span <= max_jump_m and speed > TELEPORT_SPEED_MPS:
            keep[i] = False
    return keep


def split_segment_indices(
    x: np.ndarray,
    y: np.ndarray,
    t_sec: np.ndarray,
    max_gap_sec: float,
    max_jump_m: float,
    s_m: np.ndarray | None = None,
    max_backward_s_m: float = 200.0,
) -> list[tuple[int, int]]:
    """Split a vehicle trace into contiguous [start, end) slice index ranges."""
    n = len(t_sec)
    if n < 2:
        return []

    splits = [0]
    for i in range(1, n):
        dt = float(t_sec[i] - t_sec[i - 1])
        dist = float(np.hypot(x[i] - x[i - 1], y[i] - y[i - 1]))
        back_jump = s_m is not None and float(s_m[i] - s_m[i - 1]) < -max_backward_s_m
        if dt > max_gap_sec or dist > max_jump_m or back_jump:
            splits.append(i)
    splits.append(n)
    return [(splits[k], splits[k + 1]) for k in range(len(splits) - 1) if splits[k + 1] - splits[k] >= 2]


def pair_origin_dest_events(
    origins: list[tuple[int, float]],
    dests: list[tuple[int, float]],
) -> list[tuple[int, float, int, float]]:
    """Pair each latest origin (idx, t_sec) with the earliest subsequent dest (idx, t_sec)."""
    pairs: list[tuple[int, float, int, float]] = []
    ia = 0
    ib = 0
    while ia < len(origins) and ib < len(dests):
        idx_a, t_a = origins[ia]
        idx_b, t_b = dests[ib]
        if t_b <= t_a or idx_b < idx_a:
            ib += 1
            continue
        while ia + 1 < len(origins) and origins[ia + 1][1] < t_b and origins[ia + 1][0] <= idx_b:
            ia += 1
            idx_a, t_a = origins[ia]
        pairs.append((idx_a, t_a, idx_b, t_b))
        ia += 1
        ib += 1
    return pairs


def label_all_corridors(
    pings_df: pd.DataFrame,
    schedule: GTFSSchedule,
    label_fn: Callable[[pd.DataFrame, CorridorGeometry, GTFSSchedule], tuple[pd.DataFrame, dict[str, Any]]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run a single-corridor labeller across all configured corridors and combine outputs."""
    frames: list[pd.DataFrame] = []
    diags: list[dict[str, Any]] = []
    for corridor in schedule.corridors.values():
        df, diag = label_fn(pings_df, corridor, schedule)
        if not df.empty:
            frames.append(df)
        diags.append(diag)

    if not frames:
        return empty_frame_for_schema(TRIPS_SCHEMA), diags
    combined = pd.concat(frames, ignore_index=True).sort_values("departure_utc").reset_index(drop=True)
    return combined, diags


def build_trip_record(
    corridor: CorridorGeometry,
    schedule: GTFSSchedule,
    vehicle_id: str,
    trip_ids_slice: pd.Series,
    t_dep_sec: float,
    t_arr_sec: float,
    t_pings_slice: np.ndarray,
    rule: str,
    source: str,
    min_ratio: float,
    max_ratio: float,
) -> dict[str, Any] | None:
    """Validate physical duration bounds and construct one TRIPS_SCHEMA-aligned row."""
    t_actual = float(t_arr_sec - t_dep_sec)
    if t_actual <= 0.0:
        return None

    dep_utc = datetime.fromtimestamp(t_dep_sec, tz=UTC)
    arr_utc = datetime.fromtimestamp(t_arr_sec, tz=UTC)
    t_gtfs = schedule.lookup_gtfs_duration(corridor.corridor_id, dep_utc)
    if t_actual < min_ratio * t_gtfs or t_actual > max_ratio * t_gtfs:
        return None

    local_dep = schedule.to_local(dep_utc)
    svc = schedule.service_id_for_local_date(local_dep)

    non_null_tids = [str(v) for v in trip_ids_slice.dropna() if str(v).strip()]
    trip_id_val: str | None = Counter(non_null_tids).most_common(1)[0][0] if non_null_tids else None
    trip_id_was_null = trip_id_val is None

    max_gap = float(np.max(np.diff(t_pings_slice))) if len(t_pings_slice) >= 2 else 0.0

    return {
        "corridor_id": corridor.corridor_id,
        "route_id": int(corridor.route_id),
        "route_short_name": corridor.route_short_name,
        "vehicle_id": str(vehicle_id),
        "trip_id": trip_id_val,
        "trip_id_was_null": bool(trip_id_was_null),
        "departure_utc": pd.Timestamp(dep_utc),
        "arrival_utc": pd.Timestamp(arr_utc),
        "departure_date_local": f"{local_dep:%Y-%m-%d}",
        "hour_local": int(local_dep.hour),
        "dow_local": int(local_dep.weekday()),
        "service_id": svc,
        "t_actual_sec": t_actual,
        "t_gtfs_sec": float(t_gtfs),
        "delay_sec": float(t_actual - t_gtfs),
        "n_pings": len(t_pings_slice),
        "max_gap_sec": max_gap,
        "rule": rule,
        "source": source,
    }
