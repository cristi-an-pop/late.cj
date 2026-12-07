"""Rule A stop-arrival labeller: geofence radius + closest-approach interpolation."""

from __future__ import annotations

from dataclasses import dataclass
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
from src.labelling.geometry import segment_closest_approach


@dataclass(frozen=True)
class _StopDetection:
    t_sec: float
    dist_m: float
    ping_idx: int


def _detect_stop_visits(
    x: np.ndarray,
    y: np.ndarray,
    t_sec: np.ndarray,
    target_xy: tuple[float, float],
    radius_m: float,
    pick_mode: str,
    cluster_gap_sec: float = 180.0,
) -> list[_StopDetection]:
    """Detect stop visits via pings inside radius or segment closest-approach crossings."""
    raw: list[_StopDetection] = []
    dists = np.hypot(x - target_xy[0], y - target_xy[1])
    for i in range(len(t_sec)):
        if dists[i] <= radius_m:
            raw.append(_StopDetection(t_sec=float(t_sec[i]), dist_m=float(dists[i]), ping_idx=i))

    for i in range(len(t_sec) - 1):
        t_frac, edge_dist = segment_closest_approach(
            (float(x[i]), float(y[i])),
            (float(x[i + 1]), float(y[i + 1])),
            target_xy,
        )
        if edge_dist <= radius_m:
            t_cross = float(t_sec[i] + t_frac * (t_sec[i + 1] - t_sec[i]))
            raw.append(_StopDetection(t_sec=t_cross, dist_m=float(edge_dist), ping_idx=i))

    if not raw:
        return []

    raw.sort(key=lambda d: (d.t_sec, d.ping_idx))
    clusters: list[list[_StopDetection]] = [[raw[0]]]
    for det in raw[1:]:
        if det.t_sec - clusters[-1][-1].t_sec <= cluster_gap_sec:
            clusters[-1].append(det)
        else:
            clusters.append([det])

    chosen: list[_StopDetection] = []
    for cl in clusters:
        min_d = min(d.dist_m for d in cl)
        near_min = [d for d in cl if d.dist_m <= min_d + 5.0]
        if pick_mode == "departure":
            chosen.append(near_min[-1])
        else:
            chosen.append(near_min[0])
    return chosen


def label_corridor_geofence(
    pings_df: pd.DataFrame,
    corridor: CorridorGeometry,
    schedule: GTFSSchedule,
    radius_m: float = 50.0,
    max_gap_sec: float = 900.0,
    max_jump_m: float = 1500.0,
    min_ratio: float = 0.4,
    max_ratio: float = 4.0,
    max_path_ratio: float = 1.6,
    source: str = "real",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Label A->B travel times using geofence entry and closest-approach interpolation."""
    prepared = prepare_route_pings(pings_df, corridor.route_id)
    rule_name = "A"
    diag: dict[str, Any] = {
        "corridor_id": corridor.corridor_id,
        "rule": rule_name,
        "radius_m": float(radius_m),
        "total_pings": len(prepared),
        "teleports_dropped": 0,
        "segments": 0,
        "trips_labelled": 0,
        "null_trip_id_trips": 0,
    }
    if prepared.empty:
        return empty_frame_for_schema(TRIPS_SCHEMA), diag

    trip_rows: list[dict[str, Any]] = []
    for vid, vdf in prepared.groupby("vehicle_id", sort=False):
        x_all = vdf["x_m"].to_numpy(dtype=np.float64)
        y_all = vdf["y_m"].to_numpy(dtype=np.float64)
        t_all = vdf["t_sec"].to_numpy(dtype=np.float64)
        keep = remove_isolated_teleports(x_all, y_all, t_all, max_jump_m=max_jump_m)
        diag["teleports_dropped"] += int((~keep).sum())

        clean = vdf.loc[keep].reset_index(drop=True)
        if len(clean) < 2:
            continue

        x = clean["x_m"].to_numpy(dtype=np.float64)
        y = clean["y_m"].to_numpy(dtype=np.float64)
        t_sec = clean["t_sec"].to_numpy(dtype=np.float64)
        segments = split_segment_indices(x, y, t_sec, max_gap_sec=max_gap_sec, max_jump_m=max_jump_m)
        diag["segments"] += len(segments)

        for seg_start, seg_end in segments:
            sx = x[seg_start:seg_end]
            sy = y[seg_start:seg_end]
            st = t_sec[seg_start:seg_end]

            visits_a = _detect_stop_visits(
                sx, sy, st, corridor.origin_xy, radius_m=radius_m, pick_mode="departure"
            )
            visits_b = _detect_stop_visits(
                sx, sy, st, corridor.dest_xy, radius_m=radius_m, pick_mode="arrival"
            )
            if not visits_a or not visits_b:
                continue

            origins = [(v.ping_idx, v.t_sec) for v in visits_a]
            dests = [(v.ping_idx, v.t_sec) for v in visits_b]
            for idx_a, t_a, idx_b, t_b in pair_origin_dest_events(origins, dests):
                lo_idx = seg_start + idx_a
                hi_idx = min(seg_end, seg_start + idx_b + 2)
                seg_len_m = corridor.s_dest_m - corridor.s_origin_m
                if seg_len_m > 0.0 and hi_idx - lo_idx >= 2:
                    path_m = float(np.sum(np.hypot(np.diff(x[lo_idx:hi_idx]), np.diff(y[lo_idx:hi_idx]))))
                    if path_m > max_path_ratio * seg_len_m + 500.0:
                        continue
                row = build_trip_record(
                    corridor=corridor,
                    schedule=schedule,
                    vehicle_id=str(vid),
                    trip_ids_slice=clean["trip_id"].iloc[lo_idx:hi_idx],
                    t_dep_sec=t_a,
                    t_arr_sec=t_b,
                    t_pings_slice=t_sec[lo_idx:hi_idx],
                    rule=rule_name,
                    source=source,
                    min_ratio=min_ratio,
                    max_ratio=max_ratio,
                )
                if row is not None:
                    trip_rows.append(row)

    if not trip_rows:
        return empty_frame_for_schema(TRIPS_SCHEMA), diag

    trips_df = pd.DataFrame(trip_rows).sort_values("departure_utc").reset_index(drop=True)
    diag["trips_labelled"] = len(trips_df)
    diag["null_trip_id_trips"] = int(trips_df["trip_id_was_null"].sum())
    return trips_df, diag


def label_all_corridors_geofence(
    pings_df: pd.DataFrame,
    schedule: GTFSSchedule,
    radius_m: float = 50.0,
    source: str = "real",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run Rule A labelling across all configured corridors."""
    return label_all_corridors(
        pings_df=pings_df,
        schedule=schedule,
        label_fn=lambda df, geom, sched: label_corridor_geofence(
            df, geom, sched, radius_m=radius_m, source=source
        ),
    )
