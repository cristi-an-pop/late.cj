"""Rule B stop-arrival labeller: route-polyline projection & virtual cross-line."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.gtfs_schedule import CorridorGeometry, GTFSSchedule
from src.data.schema import TRIPS_SCHEMA, empty_frame_for_schema
from src.labelling.common import (
    build_trip_record,
    label_all_corridors,
    pair_origin_dest_events,
    prepare_route_pings,
    remove_isolated_teleports,
    split_segment_indices,
)
from src.labelling.geometry import project_points_onto_polyline


def _crossing_time(
    s1: float,
    s2: float,
    t1: float,
    t2: float,
    s_cross: float,
) -> float:
    frac = (s_cross - s1) / (s2 - s1)
    frac = max(0.0, min(1.0, frac))
    return float(t1 + frac * (t2 - t1))


def _detect_polyline_crossings(
    ss: np.ndarray,
    st: np.ndarray,
    corridor: CorridorGeometry,
    terminus_adjusted: bool,
    s_cross_b: float,
    s_cross_b_fallback: float,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    crossings_a: list[tuple[int, float]] = []
    crossings_b_primary: list[tuple[int, float]] = []
    crossings_b_fallback: list[tuple[int, float]] = []
    s_cross_a = corridor.s_origin_m
    eps = 1e-3

    for k in range(len(ss) - 1):
        s1, s2 = float(ss[k]), float(ss[k + 1])
        t1, t2 = float(st[k]), float(st[k + 1])
        if s2 <= s1:
            continue

        if (s1 - eps <= s_cross_a < s2) or (s1 < s_cross_a <= s2 + eps):
            crossings_a.append((k, _crossing_time(s1, s2, t1, t2, s_cross_a)))

        if s1 < s_cross_b <= s2 + eps:
            t_b = _crossing_time(s1, s2, t1, t2, s_cross_b)
            if terminus_adjusted:
                seg_speed = (s2 - s1) / max(1.0, t2 - t1)
                residual = min(10.0, max(0.0, corridor.s_dest_m - s_cross_b) / max(seg_speed, 4.0))
                t_b += residual
            crossings_b_primary.append((k, t_b))
        elif terminus_adjusted and s1 < s_cross_b_fallback <= s2 + eps:
            crossings_b_fallback.append((k, t2))

    return crossings_a, (crossings_b_primary or crossings_b_fallback)


def _label_polyline_segment(
    clean: pd.DataFrame,
    s_m: np.ndarray,
    t_sec: np.ndarray,
    seg_start: int,
    seg_end: int,
    vid: str,
    corridor: CorridorGeometry,
    schedule: GTFSSchedule,
    terminus_adjusted: bool,
    s_cross_b: float,
    s_cross_b_fallback: float,
    min_ratio: float,
    max_ratio: float,
    source: str,
) -> list[dict[str, Any]]:
    ss = s_m[seg_start:seg_end]
    st = t_sec[seg_start:seg_end]
    crossings_a, crossings_b = _detect_polyline_crossings(
        ss, st, corridor, terminus_adjusted, s_cross_b, s_cross_b_fallback
    )
    if not crossings_a or not crossings_b:
        return []

    rows: list[dict[str, Any]] = []
    for k_a, t_a, k_b, t_b in pair_origin_dest_events(crossings_a, crossings_b):
        # Guard against hidden full reversal between origin and destination crossings.
        if float(np.min(ss[k_a + 1 : k_b + 2])) < corridor.s_origin_m - 200.0:
            continue

        lo_idx = seg_start + k_a
        hi_idx = min(seg_end, seg_start + k_b + 2)
        row = build_trip_record(
            corridor=corridor,
            schedule=schedule,
            vehicle_id=vid,
            trip_ids_slice=clean["trip_id"].iloc[lo_idx:hi_idx],
            t_dep_sec=t_a,
            t_arr_sec=t_b,
            t_pings_slice=t_sec[lo_idx:hi_idx],
            rule="B",
            source=source,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
        )
        if row is not None:
            rows.append(row)
    return rows


def label_corridor_polyline(
    pings_df: pd.DataFrame,
    corridor: CorridorGeometry,
    schedule: GTFSSchedule,
    max_lateral_m: float = 60.0,
    max_gap_sec: float = 900.0,
    max_jump_m: float = 1500.0,
    min_ratio: float = 0.4,
    max_ratio: float = 4.0,
    source: str = "real",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Label A->B travel times via polyline projection s(t), keeping trip_id=null pings."""
    prepared = prepare_route_pings(pings_df, corridor.route_id)
    diag: dict[str, Any] = {
        "corridor_id": corridor.corridor_id,
        "rule": "B",
        "max_lateral_m": float(max_lateral_m),
        "total_pings": len(prepared),
        "off_route_pings": 0,
        "off_route_rate": 0.0,
        "teleports_dropped": 0,
        "segments": 0,
        "trips_labelled": 0,
        "null_trip_id_trips": 0,
        "null_trip_id_recovery_pct": 0.0,
    }
    if prepared.empty:
        return empty_frame_for_schema(TRIPS_SCHEMA), diag

    pts_xy = prepared[["x_m", "y_m"]].to_numpy(dtype=np.float64)
    s_all, lat_all = project_points_onto_polyline(pts_xy, corridor.shape_xy)
    prepared["s_m"] = s_all
    prepared["lateral_m"] = lat_all

    on_mask = lat_all <= max_lateral_m
    off_cnt = int((~on_mask).sum())
    diag["off_route_pings"] = off_cnt
    diag["off_route_rate"] = float(off_cnt / len(prepared))

    on_route = prepared.loc[on_mask].reset_index(drop=True)
    if len(on_route) < 2:
        return empty_frame_for_schema(TRIPS_SCHEMA), diag

    terminus_adjusted = corridor.s_dest_m >= corridor.total_shape_len_m - 55.0
    s_cross_b = corridor.total_shape_len_m - 25.0 if terminus_adjusted else corridor.s_dest_m
    s_cross_b_fallback = corridor.total_shape_len_m - 50.0

    trip_rows: list[dict[str, Any]] = []
    for vid, vdf in on_route.groupby("vehicle_id", sort=False):
        keep = remove_isolated_teleports(
            vdf["x_m"].to_numpy(dtype=np.float64),
            vdf["y_m"].to_numpy(dtype=np.float64),
            vdf["t_sec"].to_numpy(dtype=np.float64),
            max_jump_m=max_jump_m,
        )
        diag["teleports_dropped"] += int((~keep).sum())

        clean = vdf.loc[keep].reset_index(drop=True)
        if len(clean) < 2:
            continue

        x = clean["x_m"].to_numpy(dtype=np.float64)
        y = clean["y_m"].to_numpy(dtype=np.float64)
        t_sec = clean["t_sec"].to_numpy(dtype=np.float64)
        s_m = clean["s_m"].to_numpy(dtype=np.float64)

        segments = split_segment_indices(
            x, y, t_sec, max_gap_sec=max_gap_sec, max_jump_m=max_jump_m, s_m=s_m
        )
        diag["segments"] += len(segments)

        for seg_start, seg_end in segments:
            trip_rows.extend(
                _label_polyline_segment(
                    clean, s_m, t_sec, seg_start, seg_end, str(vid),
                    corridor, schedule, terminus_adjusted, s_cross_b, s_cross_b_fallback,
                    min_ratio, max_ratio, source,
                )
            )

    if not trip_rows:
        return empty_frame_for_schema(TRIPS_SCHEMA), diag

    trips_df = pd.DataFrame(trip_rows).sort_values("departure_utc").reset_index(drop=True)
    n_trips = len(trips_df)
    n_null = int(trips_df["trip_id_was_null"].sum())
    diag["trips_labelled"] = n_trips
    diag["null_trip_id_trips"] = n_null
    diag["null_trip_id_recovery_pct"] = float(100.0 * n_null / n_trips) if n_trips > 0 else 0.0
    return trips_df, diag


def label_all_corridors_polyline(
    pings_df: pd.DataFrame,
    schedule: GTFSSchedule,
    max_lateral_m: float = 60.0,
    source: str = "real",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run Rule B labelling across all configured corridors."""
    return label_all_corridors(
        pings_df=pings_df,
        schedule=schedule,
        label_fn=lambda df, geom, sched: label_corridor_polyline(
            df, geom, sched, max_lateral_m=max_lateral_m, source=source
        ),
    )
