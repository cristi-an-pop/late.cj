"""Shared pytest fixtures and deterministic synthetic trajectory helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.data.gtfs_schedule import CorridorGeometry, GTFSSchedule, load_gtfs_schedule
from src.ingest.config import load_config
from src.labelling.geometry import CLUJ_LAT0, CLUJ_LON0, M_PER_DEG_LAT, M_PER_DEG_LON


@pytest.fixture(scope="module")
def cluj_schedule() -> GTFSSchedule:
    """Real Cluj-Napoca GTFS schedule loaded from local config + snapshot CLUJ.zip."""
    cfg = load_config("configs/routes.yaml")
    return load_gtfs_schedule(cfg)


def xy_to_latlon(x_m: float, y_m: float) -> tuple[float, float]:
    """Inverse of latlon_to_xy for exact synthetic GPS trajectory construction."""
    lat = CLUJ_LAT0 + y_m / M_PER_DEG_LAT
    lon = CLUJ_LON0 + x_m / M_PER_DEG_LON
    return float(lat), float(lon)


def sample_points_along_shape(
    shape_xy: np.ndarray,
    s_values_m: list[float],
    lateral_offsets_m: list[float] | None = None,
) -> list[tuple[float, float]]:
    """Interpolate (lat, lon) along shape_xy at arc-lengths s_values_m with optional lateral shift."""
    diffs = np.diff(shape_xy, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])

    out: list[tuple[float, float]] = []
    for idx, s_target in enumerate(s_values_m):
        s_clamped = float(np.clip(s_target, 0.0, cum[-1]))
        seg_i = int(np.searchsorted(cum, s_clamped, side="right") - 1)
        seg_i = max(0, min(seg_i, len(shape_xy) - 2))
        seg_len = max(1e-9, float(seg_lens[seg_i]))
        frac = (s_clamped - cum[seg_i]) / seg_len
        px = float(shape_xy[seg_i, 0] + frac * diffs[seg_i, 0])
        py = float(shape_xy[seg_i, 1] + frac * diffs[seg_i, 1])

        offset = lateral_offsets_m[idx] if lateral_offsets_m else 0.0
        if offset != 0.0:
            nx = -float(diffs[seg_i, 1]) / seg_len
            ny = float(diffs[seg_i, 0]) / seg_len
            px += offset * nx
            py += offset * ny

        out.append(xy_to_latlon(px, py))
    return out


def make_pings_df(
    route_id: int,
    vehicle_id: str,
    latlons: list[tuple[float, float]],
    times_sec: list[float],
    trip_id: str | None = "14_0",
    t0: datetime | None = None,
) -> pd.DataFrame:
    """Build a DataFrame matching Tranzy raw/vehicles columns."""
    base = t0 or datetime(2026, 12, 7, 6, 30, 0, tzinfo=UTC)
    rows = []
    for (lat, lon), dt_sec in zip(latlons, times_sec, strict=True):
        ts = base + timedelta(seconds=float(dt_sec))
        rows.append(
            {
                "vehicle_id": vehicle_id,
                "label": vehicle_id,
                "latitude": lat,
                "longitude": lon,
                "timestamp_utc": pd.Timestamp(ts),
                "poll_utc": pd.Timestamp(ts + timedelta(seconds=5)),
                "speed": 30.0,
                "route_id": int(route_id),
                "trip_id": trip_id,
                "vehicle_type": 3,
            }
        )
    return pd.DataFrame(rows)


def make_straight_corridor_schedule(
    length_m: float = 1000.0,
    s_origin: float = 100.0,
    s_dest: float = 900.0,
    t_gtfs_sec: float = 100.0,
    route_id: int = 99,
    corridor_id: str = "toy_line",
) -> tuple[CorridorGeometry, GTFSSchedule]:
    """Create a noiseless east-west straight corridor and single-corridor GTFSSchedule."""
    shape_xy = np.array([[0.0, 0.0], [length_m, 0.0]], dtype=np.float64)
    orig_lat, orig_lon = xy_to_latlon(s_origin, 0.0)
    dest_lat, dest_lon = xy_to_latlon(s_dest, 0.0)
    geom = CorridorGeometry(
        corridor_id=corridor_id,
        route_id=route_id,
        route_short_name=str(route_id),
        direction_id=0,
        shape_id=f"{route_id}_0",
        origin_stop_id=1,
        origin_stop_name="Toy Origin",
        origin_lat=orig_lat,
        origin_lon=orig_lon,
        origin_xy=(s_origin, 0.0),
        dest_stop_id=2,
        dest_stop_name="Toy Dest",
        dest_lat=dest_lat,
        dest_lon=dest_lon,
        dest_xy=(s_dest, 0.0),
        shape_xy=shape_xy,
        total_shape_len_m=length_m,
        s_origin_m=s_origin,
        s_dest_m=s_dest,
        origin_lateral_m=0.0,
        dest_lateral_m=0.0,
        role="toy",
    )
    trips_df = pd.DataFrame(
        [
            {
                "corridor_id": corridor_id,
                "service_id": svc,
                "trip_id": f"{route_id}_0_{svc}",
                "dep_sec_of_day": 8 * 3600,
                "arr_sec_of_day": int(8 * 3600 + t_gtfs_sec),
                "t_gtfs_sec": float(t_gtfs_sec),
                "dep_hour": 8,
            }
            for svc in ("LV", "S", "D")
        ]
    )
    return geom, GTFSSchedule(corridors={corridor_id: geom}, trips_df=trips_df)
