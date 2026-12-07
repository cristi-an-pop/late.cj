"""Exact analytical unit tests for geometry projections and atomic I/O helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.io_utils import series_to_unix_seconds, write_bytes_atomic, write_parquet_atomic
from src.labelling.geometry import (
    latlon_to_xy,
    polyline_cumulative_length,
    project_points_onto_polyline,
    segment_closest_approach,
)
from tests.conftest import xy_to_latlon


def test_latlon_xy_roundtrip():
    x_expected, y_expected = 1234.5, -678.25
    lat, lon = xy_to_latlon(x_expected, y_expected)
    x_got, y_got = latlon_to_xy(lat, lon)
    assert x_got == pytest.approx(x_expected, abs=1e-7)
    assert y_got == pytest.approx(y_expected, abs=1e-7)


def test_polyline_cumulative_length_exact_and_validation():
    # 3-4-5 right-angle bend + horizontal segment: (0,0) -> (3,4) [len 5] -> (15,4) [len 12]
    poly = np.array([[0.0, 0.0], [3.0, 4.0], [15.0, 4.0]], dtype=np.float64)
    np.testing.assert_allclose(polyline_cumulative_length(poly), [0.0, 5.0, 17.0])

    with pytest.raises(ValueError, match="N >= 2"):
        polyline_cumulative_length(np.array([[0.0, 0.0]]))


def test_project_points_onto_polyline_exact_l_shape():
    # L-shape: (0,0) -> (30,0) -> (30,40), total length = 70m
    poly = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]], dtype=np.float64)
    pts = np.array(
        [
            [15.0, 0.0],    # midpoint on leg 1 -> s=15, d=0
            [15.0, 7.0],    # 7m north of leg 1 -> s=15, d=7
            [30.0, 20.0],   # midpoint on leg 2 -> s=50, d=0
            [24.0, 20.0],   # 6m west of leg 2 -> s=50, d=6
            [-10.0, 0.0],   # before start -> clamped to s=0, d=10
            [30.0, 55.0],   # past end -> clamped to s=70, d=15
            [33.0, -4.0],   # 3-4-5 corner outside (30,0) -> s=30, d=5
        ],
        dtype=np.float64,
    )
    s_m, d_m = project_points_onto_polyline(pts, poly, chunk_size=100)
    np.testing.assert_allclose(s_m, [15.0, 15.0, 50.0, 50.0, 0.0, 70.0, 30.0], atol=1e-9)
    np.testing.assert_allclose(d_m, [0.0, 7.0, 0.0, 6.0, 10.0, 15.0, 5.0], atol=1e-9)

    # Chunk invariance & empty handling
    s_chunked, d_chunked = project_points_onto_polyline(pts, poly, chunk_size=2)
    np.testing.assert_allclose(s_chunked, s_m)
    np.testing.assert_allclose(d_chunked, d_m)

    s_empty, d_empty = project_points_onto_polyline(np.empty((0, 2)), poly)
    assert len(s_empty) == 0 and len(d_empty) == 0


def test_segment_closest_approach_exact():
    # Segment (0,0) -> (100,0)
    t, d = segment_closest_approach((0.0, 0.0), (100.0, 0.0), (25.0, 10.0))
    assert t == pytest.approx(0.25)
    assert d == pytest.approx(10.0)

    # Before start -> t=0, 3-4-5 dist=5
    t0, d0 = segment_closest_approach((0.0, 0.0), (100.0, 0.0), (-3.0, 4.0))
    assert t0 == pytest.approx(0.0)
    assert d0 == pytest.approx(5.0)

    # Past end -> t=1, dist=13
    t1, d1 = segment_closest_approach((0.0, 0.0), (100.0, 0.0), (105.0, -12.0))
    assert t1 == pytest.approx(1.0)
    assert d1 == pytest.approx(13.0)

    # Degenerate zero-length segment
    td, dd = segment_closest_approach((10.0, 10.0), (10.0, 10.0), (13.0, 14.0))
    assert td == pytest.approx(0.0)
    assert dd == pytest.approx(5.0)


def test_series_to_unix_seconds_resolution_invariance():
    ts = pd.Timestamp("2026-12-07T08:30:00Z")
    expected = ts.timestamp()
    for unit in ("ms", "us", "ns"):
        s = pd.Series([ts]).dt.as_unit(unit)
        arr = series_to_unix_seconds(s)
        assert arr.dtype == np.float64
        assert arr[0] == pytest.approx(expected, abs=1e-6)

    assert len(series_to_unix_seconds(pd.Series([], dtype="datetime64[ns, UTC]"))) == 0


def test_atomic_writes_leave_no_temp_files(tmp_path: Path):
    bin_path = tmp_path / "nested" / "blob.bin"
    write_bytes_atomic(b"hello-cluj", bin_path)
    assert bin_path.read_bytes() == b"hello-cluj"
    assert [p.name for p in bin_path.parent.iterdir()] == ["blob.bin"]

    pq_path = tmp_path / "nested_pq" / "tbl.parquet"
    tbl = pa.table({"a": [1, 2], "b": ["x", "y"]})
    write_parquet_atomic(tbl, pq_path)
    assert pq.read_table(pq_path).equals(tbl)
    assert [p.name for p in pq_path.parent.iterdir()] == ["tbl.parquet"]
