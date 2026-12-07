"""Comparison and sensitivity analysis between Rule A (geofence) and Rule B (polyline)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.gtfs_schedule import GTFSSchedule
from src.io_utils import series_to_unix_seconds
from src.labelling.rule_geofence import label_all_corridors_geofence
from src.labelling.rule_polyline import label_all_corridors_polyline


def pair_rule_trips(
    trips_a: pd.DataFrame,
    trips_b: pd.DataFrame,
    max_dep_diff_sec: float = 180.0,
) -> pd.DataFrame:
    """Match trips detected by both Rule A and Rule B on (corridor_id, vehicle_id)."""
    cols = [
        "corridor_id",
        "vehicle_id",
        "departure_utc_A",
        "departure_utc_B",
        "t_actual_sec_A",
        "t_actual_sec_B",
        "diff_sec",
        "abs_diff_sec",
        "t_gtfs_sec",
    ]
    if trips_a.empty or trips_b.empty:
        return pd.DataFrame(columns=cols)

    a_sorted = trips_a.sort_values("departure_utc").copy()
    b_sorted = trips_b.sort_values("departure_utc").copy()
    a_sorted["dep_sec"] = series_to_unix_seconds(a_sorted["departure_utc"])
    b_sorted["dep_sec"] = series_to_unix_seconds(b_sorted["departure_utc"])

    matched: list[dict[str, Any]] = []
    b_by_key = {k: grp.reset_index(drop=True) for k, grp in b_sorted.groupby(["corridor_id", "vehicle_id"])}

    for (cid, vid), grp_a in a_sorted.groupby(["corridor_id", "vehicle_id"]):
        grp_b = b_by_key.get((cid, vid))
        if grp_b is None or grp_b.empty:
            continue
        grp_a_reset = grp_a.reset_index(drop=True)
        a_deps = grp_a_reset["dep_sec"].to_numpy()
        b_deps = grp_b["dep_sec"].to_numpy()

        # Global closest-first greedy 1-to-1 matching within max_dep_diff_sec.
        candidates: list[tuple[float, int, int]] = []
        for idx_a, dep_a in enumerate(a_deps):
            for idx_b, dep_b in enumerate(b_deps):
                diff = abs(float(dep_b - dep_a))
                if diff <= max_dep_diff_sec:
                    candidates.append((diff, idx_a, idx_b))
        candidates.sort(key=lambda item: item[0])

        used_a: set[int] = set()
        used_b: set[int] = set()
        for _, idx_a, idx_b in candidates:
            if idx_a in used_a or idx_b in used_b:
                continue
            used_a.add(idx_a)
            used_b.add(idx_b)
            ra = grp_a_reset.iloc[idx_a]
            rb = grp_b.iloc[idx_b]
            diff_sec = float(rb["t_actual_sec"] - ra["t_actual_sec"])
            matched.append(
                {
                    "corridor_id": cid,
                    "vehicle_id": vid,
                    "departure_utc_A": ra["departure_utc"],
                    "departure_utc_B": rb["departure_utc"],
                    "t_actual_sec_A": float(ra["t_actual_sec"]),
                    "t_actual_sec_B": float(rb["t_actual_sec"]),
                    "diff_sec": diff_sec,
                    "abs_diff_sec": abs(diff_sec),
                    "t_gtfs_sec": float(rb["t_gtfs_sec"]),
                }
            )

    return pd.DataFrame(matched, columns=cols)


def summarize_paired_diffs(paired_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-corridor and overall Rule B minus Rule A difference statistics."""
    if paired_df.empty:
        return pd.DataFrame(
            columns=["corridor_id", "n_paired", "median_diff_sec", "p95_abs_diff_sec", "mean_abs_diff_sec"]
        )

    rows: list[dict[str, Any]] = []
    for cid, grp in paired_df.groupby("corridor_id"):
        rows.append(
            {
                "corridor_id": str(cid),
                "n_paired": len(grp),
                "median_diff_sec": float(np.median(grp["diff_sec"])),
                "p95_abs_diff_sec": float(np.percentile(grp["abs_diff_sec"], 95)),
                "mean_abs_diff_sec": float(np.mean(grp["abs_diff_sec"])),
            }
        )
    rows.append(
        {
            "corridor_id": "ALL",
            "n_paired": len(paired_df),
            "median_diff_sec": float(np.median(paired_df["diff_sec"])),
            "p95_abs_diff_sec": float(np.percentile(paired_df["abs_diff_sec"], 95)),
            "mean_abs_diff_sec": float(np.mean(paired_df["abs_diff_sec"])),
        }
    )
    return pd.DataFrame(rows)


def compare_labelling_rules(
    pings_df: pd.DataFrame,
    schedule: GTFSSchedule,
    radii_m: tuple[float, ...] = (30.0, 50.0, 80.0),
    default_radius_m: float = 50.0,
    max_lateral_m: float = 60.0,
    source: str = "real",
) -> dict[str, Any]:
    """Compare Rule A and Rule B across yield, GTFS coverage, paired diffs, and radius sweep."""
    trips_a_default, diags_a = label_all_corridors_geofence(
        pings_df, schedule, radius_m=default_radius_m, source=source
    )
    trips_b, diags_b = label_all_corridors_polyline(
        pings_df, schedule, max_lateral_m=max_lateral_m, source=source
    )

    if not pings_df.empty:
        ts = pd.to_datetime(pings_df["timestamp_utc"], utc=True)
        start_utc = ts.min().to_pydatetime()
        end_utc = ts.max().to_pydatetime()
    else:
        start_utc = end_utc = None

    corridor_rows: list[dict[str, Any]] = []
    diag_a_map = {d["corridor_id"]: d for d in diags_a}
    diag_b_map = {d["corridor_id"]: d for d in diags_b}

    for cid in schedule.corridors:
        sub_a = trips_a_default[trips_a_default["corridor_id"] == cid] if not trips_a_default.empty else trips_a_default
        sub_b = trips_b[trips_b["corridor_id"] == cid] if not trips_b.empty else trips_b
        sched_cnt = (
            schedule.scheduled_trip_count(cid, start_utc, end_utc)
            if start_utc is not None and end_utc is not None
            else 0
        )
        da = diag_a_map[cid]
        db = diag_b_map[cid]
        corridor_rows.append(
            {
                "corridor_id": cid,
                "scheduled_gtfs_trips": int(sched_cnt),
                "rule_A_trips": len(sub_a),
                "rule_B_trips": len(sub_b),
                "rule_A_yield_pct": float(100.0 * len(sub_a) / sched_cnt) if sched_cnt > 0 else np.nan,
                "rule_B_yield_pct": float(100.0 * len(sub_b) / sched_cnt) if sched_cnt > 0 else np.nan,
                "rule_A_null_trip_id_pct": (
                    float(100.0 * sub_a["trip_id_was_null"].mean()) if not sub_a.empty else np.nan
                ),
                "rule_B_null_trip_id_pct": float(db["null_trip_id_recovery_pct"]),
                "rule_B_off_route_rate_pct": float(100.0 * db["off_route_rate"]),
                "rule_A_median_sec": float(sub_a["t_actual_sec"].median()) if not sub_a.empty else np.nan,
                "rule_B_median_sec": float(sub_b["t_actual_sec"].median()) if not sub_b.empty else np.nan,
                "rule_A_teleports": int(da["teleports_dropped"]),
                "rule_B_teleports": int(db["teleports_dropped"]),
            }
        )

    paired = pair_rule_trips(trips_a_default, trips_b)
    paired_summary = summarize_paired_diffs(paired)

    sweep_rows: list[dict[str, Any]] = []
    for r in radii_m:
        ta, _ = label_all_corridors_geofence(pings_df, schedule, radius_m=r, source=source)
        p_r = pair_rule_trips(ta, trips_b)
        sweep_rows.append(
            {
                "radius_m": float(r),
                "rule_A_trips": len(ta),
                "rule_A_median_sec": float(ta["t_actual_sec"].median()) if not ta.empty else np.nan,
                "n_paired_with_B": len(p_r),
                "median_B_minus_A_sec": float(p_r["diff_sec"].median()) if not p_r.empty else np.nan,
                "p95_abs_diff_sec": float(np.percentile(p_r["abs_diff_sec"], 95)) if not p_r.empty else np.nan,
            }
        )

    return {
        "trips_A": trips_a_default,
        "trips_B": trips_b,
        "corridor_comparison": pd.DataFrame(corridor_rows),
        "paired_trips": paired,
        "paired_diffs": paired_summary,
        "radius_sensitivity": pd.DataFrame(sweep_rows),
        "diagnostics_A": diags_a,
        "diagnostics_B": diags_b,
    }
