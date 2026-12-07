"""Exact analytical, boundary, and Cluj GTFS integration tests for stop-arrival labellers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.data.build_dataset import build_dataset, load_vehicle_pings
from src.data.gtfs_schedule import load_gtfs_schedule
from src.data.schema import HOURLY_SERIES_SCHEMA, TRIPS_SCHEMA, WEATHER_HOURLY_SCHEMA
from src.ingest.config import load_config
from src.labelling.common import (
    build_trip_record,
    pair_origin_dest_events,
    remove_isolated_teleports,
    split_segment_indices,
)
from src.labelling.compare import compare_labelling_rules, pair_rule_trips, summarize_paired_diffs
from src.labelling.rule_geofence import label_corridor_geofence
from src.labelling.rule_polyline import label_corridor_polyline
from tests.conftest import (
    make_pings_df,
    make_straight_corridor_schedule,
    sample_points_along_shape,
    xy_to_latlon,
)

# ---------------------------------------------------------------------------
# 1. Exact boundary tests for src/labelling/common.py
# ---------------------------------------------------------------------------


def test_remove_isolated_teleports_exact_cases():
    # Normal 10 m/s motion (dt=30s -> 300m steps)
    t = np.array([0.0, 30.0, 60.0, 90.0])
    x = np.array([0.0, 300.0, 600.0, 900.0])
    y = np.zeros(4)
    np.testing.assert_array_equal(remove_isolated_teleports(x, y, t, max_jump_m=1500.0), [True, True, True, True])

    # Single isolated 3 km spike at index 2 -> dropped
    x_spike = np.array([0.0, 300.0, 3300.0, 900.0, 1200.0])
    t5 = np.array([0.0, 30.0, 60.0, 90.0, 120.0])
    np.testing.assert_array_equal(
        remove_isolated_teleports(x_spike, np.zeros(5), t5, max_jump_m=1500.0),
        [True, True, False, True, True],
    )

    # Sustained jump (two consecutive shifted pings) is NOT an isolated single-ping spike
    x_shift = np.array([0.0, 300.0, 3300.0, 3600.0, 3900.0])
    np.testing.assert_array_equal(
        remove_isolated_teleports(x_shift, np.zeros(5), t5, max_jump_m=1500.0),
        [True, True, True, True, True],
    )


def test_split_segment_indices_exact_thresholds():
    # Exact boundary on dt: 900.0 stays contiguous, 900.1 splits
    x = np.array([0.0, 100.0, 200.0, 300.0])
    y = np.zeros(4)
    t_exact = np.array([0.0, 30.0, 930.0, 960.0])
    assert split_segment_indices(x, y, t_exact, max_gap_sec=900.0, max_jump_m=1500.0) == [(0, 4)]

    t_split = np.array([0.0, 30.0, 930.1, 960.1])
    assert split_segment_indices(x, y, t_split, max_gap_sec=900.0, max_jump_m=1500.0) == [(0, 2), (2, 4)]

    # Exact boundary on Euclidean jump: 1500.0 stays, 1500.1 splits
    t4 = np.array([0.0, 30.0, 60.0, 90.0])
    x_exact = np.array([0.0, 100.0, 1600.0, 1700.0])
    assert split_segment_indices(x_exact, y, t4, max_gap_sec=900.0, max_jump_m=1500.0) == [(0, 4)]

    x_split = np.array([0.0, 100.0, 1600.1, 1700.1])
    assert split_segment_indices(x_split, y, t4, max_gap_sec=900.0, max_jump_m=1500.0) == [(0, 2), (2, 4)]

    # Exact boundary on backward s_m jump: -199.0 stays, -201.0 splits
    s_stay = np.array([500.0, 600.0, 401.0, 500.0])
    s_split = np.array([500.0, 600.0, 399.0, 500.0])
    assert split_segment_indices(x, y, t4, 900.0, 1500.0, s_m=s_stay) == [(0, 4)]
    assert split_segment_indices(x, y, t4, 900.0, 1500.0, s_m=s_split) == [(0, 2), (2, 4)]


def test_pair_origin_dest_events_exact_logic():
    # Dest before origin ignored; multiple origins before dest picks latest origin; two cycles pair cleanly
    origins = [(1, 100.0), (2, 120.0), (10, 500.0)]
    dests = [(0, 50.0), (5, 200.0), (14, 600.0)]
    assert pair_origin_dest_events(origins, dests) == [
        (2, 120.0, 5, 200.0),
        (10, 500.0, 14, 600.0),
    ]


def test_build_trip_record_duration_ratio_bounds():
    geom, sched = make_straight_corridor_schedule(t_gtfs_sec=100.0)
    t0 = datetime(2026, 12, 7, 8, 0, tzinfo=UTC).timestamp()
    tids = pd.Series([None, None])
    pings = np.array([t0, t0 + 40.0])

    # 0.4 * 100 = 40.0 accepted; 39.9 rejected
    assert build_trip_record(geom, sched, "v1", tids, t0, t0 + 39.9, pings, "B", "test", 0.4, 4.0) is None
    rec_lo = build_trip_record(geom, sched, "v1", tids, t0, t0 + 40.0, pings, "B", "test", 0.4, 4.0)
    assert rec_lo is not None and rec_lo["t_actual_sec"] == pytest.approx(40.0)

    # 4.0 * 100 = 400.0 accepted; 400.1 rejected
    assert build_trip_record(geom, sched, "v1", tids, t0, t0 + 400.1, pings, "B", "test", 0.4, 4.0) is None
    rec_hi = build_trip_record(geom, sched, "v1", tids, t0, t0 + 400.0, pings, "B", "test", 0.4, 4.0)
    assert rec_hi is not None and rec_hi["delay_sec"] == pytest.approx(300.0)


# ---------------------------------------------------------------------------
# 2. Exact analytical (1e-6 s) straight-corridor tests for Rule A & Rule B
# ---------------------------------------------------------------------------


def test_exact_analytical_travel_time_normal_and_straddled():
    # Stop A at x=100m, Stop B at x=900m -> 800m at 10 m/s = EXACTLY 80.0s
    geom, sched = make_straight_corridor_schedule(length_m=1200.0, s_origin=100.0, s_dest=900.0, t_gtfs_sec=80.0)

    # Case 1: Pings every 20s starting at x=0 -> hits x=100 at t=10.0s, x=900 at t=90.0s
    times1 = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]
    latlons1 = [xy_to_latlon(10.0 * t, 0.0) for t in times1]
    pings1 = make_pings_df(geom.route_id, "v_straddle", latlons1, times1, trip_id=None)

    ta1, _ = label_corridor_geofence(pings1, geom, sched, radius_m=50.0)
    tb1, _ = label_corridor_polyline(pings1, geom, sched, max_lateral_m=40.0)
    assert len(ta1) == 1 and len(tb1) == 1
    assert float(ta1.iloc[0]["t_actual_sec"]) == pytest.approx(80.0, abs=1e-5)
    assert float(tb1.iloc[0]["t_actual_sec"]) == pytest.approx(80.0, abs=1e-5)
    assert float(ta1.iloc[0]["delay_sec"]) == pytest.approx(0.0, abs=1e-5)

    # Case 2: Origin dwell (t=0, 20, 40 at x=100m) + 10 m/s drive + Dest dwell (t=120, 140, 160 at x=900m)
    xs2 = [100.0, 100.0, 100.0, 300.0, 500.0, 700.0, 900.0, 900.0, 900.0]
    times2 = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0]
    pings2 = make_pings_df(geom.route_id, "v_dwell", [xy_to_latlon(x, 0.0) for x in xs2], times2, trip_id=None)

    ta2, _ = label_corridor_geofence(pings2, geom, sched, radius_m=50.0)
    tb2, _ = label_corridor_polyline(pings2, geom, sched, max_lateral_m=40.0)
    assert len(ta2) == 1 and len(tb2) == 1
    assert float(ta2.iloc[0]["t_actual_sec"]) == pytest.approx(80.0, abs=1e-5)
    assert float(tb2.iloc[0]["t_actual_sec"]) == pytest.approx(80.0, abs=1e-5)


def test_exact_terminus_shape_end_detection():
    # Stop B right at exact shape end s_dest == total_shape_len (1000m)
    geom, sched = make_straight_corridor_schedule(length_m=1000.0, s_origin=100.0, s_dest=1000.0, t_gtfs_sec=90.0)
    # 10 m/s from x=0 to x=1000 -> true A->B time = 90.0s
    times = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0]
    xs = [0.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1000.0]
    pings = make_pings_df(geom.route_id, "v_end", [xy_to_latlon(x, 0.0) for x in xs], times, trip_id=None)

    ta, _ = label_corridor_geofence(pings, geom, sched, radius_m=50.0)
    tb, _ = label_corridor_polyline(pings, geom, sched, max_lateral_m=40.0)
    assert len(ta) == 1 and len(tb) == 1
    assert float(ta.iloc[0]["t_actual_sec"]) == pytest.approx(90.0, abs=1e-5)
    assert float(tb.iloc[0]["t_actual_sec"]) == pytest.approx(90.0, abs=1e-5)


def test_rule_b_fast_origin_crossing_not_dropped_by_reversal_guard():
    # Ping before s_origin=500m at s=200m (< s_origin - 200m) must not trigger reversal guard.
    geom, sched = make_straight_corridor_schedule(
        length_m=1800.0, s_origin=500.0, s_dest=1500.0, t_gtfs_sec=100.0
    )
    xs = [200.0, 600.0, 1000.0, 1400.0, 1600.0]
    times = [0.0, 40.0, 80.0, 120.0, 140.0]
    pings = make_pings_df(
        geom.route_id, "v_fast", [xy_to_latlon(x, 0.0) for x in xs], times, trip_id=None
    )

    tb, _ = label_corridor_polyline(pings, geom, sched)
    assert len(tb) == 1
    assert float(tb.iloc[0]["t_actual_sec"]) == pytest.approx(100.0, abs=1e-5)


def test_rule_b_terminus_shortfall_and_bay_offset_vs_detour():
    geom, sched = make_straight_corridor_schedule(
        length_m=2400.0, s_origin=100.0, s_dest=2400.0, t_gtfs_sec=230.0
    )
    # Vehicle stops short at s=2360m and pulls 50m laterally into terminus bay.
    xs = [0.0, 200.0, 700.0, 1200.0, 1700.0, 2360.0]
    ys = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
    times = [0.0, 20.0, 70.0, 120.0, 170.0, 236.0]
    pings_bay = make_pings_df(
        geom.route_id, "v_bay", [xy_to_latlon(x, y) for x, y in zip(xs, ys, strict=True)], times
    )
    tb_bay, _ = label_corridor_polyline(pings_bay, geom, sched)
    assert len(tb_bay) == 1

    # A 90m mid-route detour still gets filtered out under default max_lateral_m=60m.
    ys_detour = [0.0, 90.0, 90.0, 90.0, 90.0, 0.0]
    pings_detour = make_pings_df(
        geom.route_id,
        "v_detour",
        [xy_to_latlon(x, y) for x, y in zip(xs, ys_detour, strict=True)],
        times,
    )
    tb_detour, _ = label_corridor_polyline(pings_detour, geom, sched)
    assert len(tb_detour) == 0


def test_rule_a_round_trip_path_length_guard():
    geom, sched = make_straight_corridor_schedule(
        length_m=3000.0, s_origin=100.0, s_dest=900.0, t_gtfs_sec=100.0
    )
    # Leaves origin, misses dest geofence (y=100), drives to x=2500, and hits dest on return.
    xs = [100.0, 500.0, 900.0, 1700.0, 2500.0, 1700.0, 900.0]
    ys = [0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0]
    times = [0.0, 40.0, 80.0, 160.0, 240.0, 320.0, 400.0]
    pings = make_pings_df(
        geom.route_id,
        "v_loop",
        [xy_to_latlon(x, y) for x, y in zip(xs, ys, strict=True)],
        times,
    )
    ta, _ = label_corridor_geofence(pings, geom, sched, radius_m=50.0)
    assert len(ta) == 0


# ---------------------------------------------------------------------------
# 3. Direct tests for src/labelling/compare.py
# ---------------------------------------------------------------------------


def test_pair_rule_trips_closest_first_one_to_one_and_summary():
    t0 = pd.Timestamp("2026-12-07T08:00:00Z")
    # Two Rule A departures for v1 (08:00:00 and 08:02:00); one Rule B departure at 08:02:05.
    # Closest-first 1-to-1 matching MUST pair 08:02:00 (5s gap) rather than 08:00:00 (125s gap).
    trips_a = pd.DataFrame(
        [
            {"corridor_id": "line_25", "vehicle_id": "v1", "departure_utc": t0, "t_actual_sec": 900.0, "t_gtfs_sec": 1000.0},
            {"corridor_id": "line_25", "vehicle_id": "v1", "departure_utc": t0 + timedelta(seconds=120), "t_actual_sec": 1010.0, "t_gtfs_sec": 1000.0},
            # Rejected > 180s departure mismatch
            {"corridor_id": "line_35", "vehicle_id": "v2", "departure_utc": t0, "t_actual_sec": 500.0, "t_gtfs_sec": 600.0},
        ]
    )
    trips_b = pd.DataFrame(
        [
            {"corridor_id": "line_25", "vehicle_id": "v1", "departure_utc": t0 + timedelta(seconds=125), "t_actual_sec": 1015.0, "t_gtfs_sec": 1000.0},
            {"corridor_id": "line_35", "vehicle_id": "v2", "departure_utc": t0 + timedelta(seconds=200), "t_actual_sec": 510.0, "t_gtfs_sec": 600.0},
        ]
    )

    paired = pair_rule_trips(trips_a, trips_b, max_dep_diff_sec=180.0)
    assert len(paired) == 1
    assert paired.iloc[0]["t_actual_sec_A"] == pytest.approx(1010.0)
    assert paired.iloc[0]["diff_sec"] == pytest.approx(5.0)

    summary = summarize_paired_diffs(paired)
    all_row = summary[summary["corridor_id"] == "ALL"].iloc[0]
    assert all_row["n_paired"] == 1
    assert all_row["median_diff_sec"] == pytest.approx(5.0)
    assert all_row["p95_abs_diff_sec"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# 4. Real Cluj CLUJ.zip integration & schema parity tests
# ---------------------------------------------------------------------------


def test_gtfs_schedule_corridors_and_durations(cluj_schedule):
    assert set(cluj_schedule.corridors.keys()) == {"line_25", "line_35", "line_24B", "tram_102"}
    expected_durs = {"line_25": 2040.0, "line_35": 1200.0, "line_24B": 960.0, "tram_102": 1620.0}
    monday_utc = datetime(2026, 12, 7, 6, 30, 0, tzinfo=UTC)
    sunday_utc = datetime(2026, 12, 6, 6, 30, 0, tzinfo=UTC)

    for cid, exp_sec in expected_durs.items():
        geom = cluj_schedule.corridors[cid]
        assert geom.s_origin_m < geom.s_dest_m
        assert geom.origin_lateral_m < 25.0
        assert geom.dest_lateral_m < 25.0
        assert cluj_schedule.lookup_gtfs_duration(cid, monday_utc) == pytest.approx(exp_sec)
        assert cluj_schedule.lookup_gtfs_duration(cid, sunday_utc) == pytest.approx(exp_sec)


def test_cluj_corridor_null_trip_id_reverse_teleport_and_detour(cluj_schedule):
    geom25 = cluj_schedule.corridors["line_25"]
    speed_mps = 8.0
    s_vals = list(np.arange(geom25.s_origin_m - 200.0, geom25.s_dest_m + 220.0, speed_mps * 20.0))
    times = [20.0 * i for i in range(len(s_vals))]
    latlons = sample_points_along_shape(geom25.shape_xy, s_vals)
    pings_null = make_pings_df(geom25.route_id, "v_null", latlons, times, trip_id=None)

    expected_dur = (geom25.s_dest_m - geom25.s_origin_m) / speed_mps
    ta, diag_a = label_corridor_geofence(pings_null, geom25, cluj_schedule, radius_m=50.0)
    tb, diag_b = label_corridor_polyline(pings_null, geom25, cluj_schedule, max_lateral_m=40.0)
    assert len(ta) == 1 and diag_a["trips_labelled"] == 1
    assert len(tb) == 1 and diag_b["null_trip_id_recovery_pct"] == pytest.approx(100.0)
    assert bool(ta.iloc[0]["trip_id_was_null"]) is True
    assert bool(tb.iloc[0]["trip_id_was_null"]) is True
    assert abs(float(tb.iloc[0]["t_actual_sec"]) - expected_dur) < 10.0

    # Reversed direction yields 0 trips
    pings_rev = make_pings_df(geom25.route_id, "v_rev", list(reversed(latlons)), times, trip_id=None)
    assert len(label_corridor_geofence(pings_rev, geom25, cluj_schedule)[0]) == 0
    assert len(label_corridor_polyline(pings_rev, geom25, cluj_schedule)[0]) == 0

    # Off-route 90m detour on line_35 is filtered by Rule B
    geom35 = cluj_schedule.corridors["line_35"]
    s35 = list(np.arange(geom35.s_origin_m - 100.0, geom35.s_dest_m - 10.0, speed_mps * 20.0))
    t35 = [20.0 * i for i in range(len(s35))]
    offsets = [90.0 if 0.2 * len(s35) < i < 0.8 * len(s35) else 0.0 for i in range(len(s35))]
    pings_detour = make_pings_df(
        geom35.route_id, "v_detour", sample_points_along_shape(geom35.shape_xy, s35, offsets), t35
    )
    tb_detour, diag_detour = label_corridor_polyline(pings_detour, geom35, cluj_schedule, max_lateral_m=40.0)
    assert len(tb_detour) == 0
    assert diag_detour["off_route_rate"] > 0.4


def test_cluj_terminus_line24b_and_compare_and_schema_parity(cluj_schedule, tmp_path: Path):
    geom = cluj_schedule.corridors["line_24B"]
    speed_mps = 8.0
    travel_sec = (geom.s_dest_m - geom.s_origin_m) / speed_mps
    drive_steps = list(np.arange(0.0, travel_sec + 20.0, 20.0))
    s_vals = [geom.s_origin_m - 160.0, geom.s_origin_m - 80.0] + [
        min(geom.s_dest_m, geom.s_origin_m + speed_mps * dt) for dt in drive_steps
    ]
    times = [-20.0, -10.0] + [float(dt) for dt in drive_steps]
    # Shift base so all times >= 0
    times = [t + 20.0 for t in times]
    pings = make_pings_df(geom.route_id, "v_24b", sample_points_along_shape(geom.shape_xy, s_vals), times, trip_id=None)

    comp = compare_labelling_rules(pings, cluj_schedule, radii_m=(30.0, 50.0, 80.0))
    assert len(comp["radius_sensitivity"]) == 3
    assert len(comp["corridor_comparison"]) == 4
    assert comp["paired_diffs"].loc[comp["paired_diffs"]["corridor_id"] == "ALL", "n_paired"].iloc[0] == 1

    syn_dir = tmp_path / "syn"
    build_dataset(source="synthetic", rule="both", output_dir=syn_dir, n_days=3, seed=7)
    for r in ("A", "B"):
        assert pq.read_table(syn_dir / f"trips_rule_{r}.parquet").schema.equals(TRIPS_SCHEMA)
        assert pq.read_table(syn_dir / f"hourly_series_rule_{r}.parquet").schema.equals(HOURLY_SERIES_SCHEMA)
    assert pq.read_table(syn_dir / "weather_hourly.parquet").schema.equals(WEATHER_HOURLY_SCHEMA)

    real_in = tmp_path / "real_in"
    real_out = tmp_path / "real_out"
    (real_in / "raw" / "vehicles" / "date=2026-12-07" / "hour=08").mkdir(parents=True)
    pings.to_parquet(real_in / "raw" / "vehicles" / "date=2026-12-07" / "hour=08" / "v.parquet", index=False)
    build_dataset(source="real", rule="both", output_dir=real_out, input_dir=real_in)
    for r in ("A", "B"):
        assert pq.read_table(real_out / f"trips_rule_{r}.parquet").schema.equals(TRIPS_SCHEMA)
        assert pq.read_table(real_out / f"hourly_series_rule_{r}.parquet").schema.equals(HOURLY_SERIES_SCHEMA)
    assert pq.read_table(real_out / "weather_hourly.parquet").schema.equals(WEATHER_HOURLY_SCHEMA)


def test_snapshot_loaders_work_from_notebooks_cwd(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir("notebooks")
    cfg = load_config("../configs/routes.yaml")
    schedule = load_gtfs_schedule(cfg)
    pings = load_vehicle_pings(git_ref="origin/data-snapshots")
    assert len(schedule.corridors) == 4
    assert not pings.empty
