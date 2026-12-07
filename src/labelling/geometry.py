"""Local planar geometry and polyline projection helpers for Cluj-Napoca GPS traces."""

from __future__ import annotations

import math
from typing import overload

import numpy as np

CLUJ_LAT0 = 46.7712
CLUJ_LON0 = 23.6236
M_PER_DEG_LAT = 111132.92
M_PER_DEG_LON = 111412.84 * math.cos(math.radians(CLUJ_LAT0))


@overload
def latlon_to_xy(lat: float, lon: float) -> tuple[float, float]: ...


@overload
def latlon_to_xy(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


def latlon_to_xy(
    lat: float | np.ndarray,
    lon: float | np.ndarray,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Project WGS84 lat/lon coordinates into local Cluj-Napoca meters (east, north)."""
    x = (lon - CLUJ_LON0) * M_PER_DEG_LON
    y = (lat - CLUJ_LAT0) * M_PER_DEG_LAT
    return x, y


def polyline_cumulative_length(poly_xy: np.ndarray) -> np.ndarray:
    """Return cumulative arc-length in meters at each vertex of an (N, 2) polyline."""
    if poly_xy.ndim != 2 or poly_xy.shape[1] != 2 or len(poly_xy) < 2:
        raise ValueError("poly_xy must have shape (N, 2) with N >= 2")
    diffs = np.diff(poly_xy, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.zeros(len(poly_xy), dtype=np.float64)
    cum[1:] = np.cumsum(seg_lens)
    return cum


def project_points_onto_polyline(
    pts_xy: np.ndarray,
    poly_xy: np.ndarray,
    chunk_size: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (M, 2) points onto an (N, 2) polyline, returning (s_m, lateral_dist_m)."""
    if len(pts_xy) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if poly_xy.ndim != 2 or poly_xy.shape[1] != 2 or len(poly_xy) < 2:
        raise ValueError("poly_xy must have shape (N, 2) with N >= 2")

    cum_len = polyline_cumulative_length(poly_xy)
    p1 = poly_xy[:-1]  # (S, 2)
    seg_vec = poly_xy[1:] - p1  # (S, 2)
    seg_len2 = np.sum(seg_vec * seg_vec, axis=1)  # (S,)
    seg_len = np.sqrt(seg_len2)
    valid_seg = seg_len2 > 1e-9

    n_pts = len(pts_xy)
    out_s = np.empty(n_pts, dtype=np.float64)
    out_d = np.empty(n_pts, dtype=np.float64)

    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        chunk = pts_xy[start:end]  # (C, 2)
        # Broadcast: (C, 1, 2) - (1, S, 2) -> (C, S, 2)
        rel = chunk[:, None, :] - p1[None, :, :]
        dot = np.sum(rel * seg_vec[None, :, :], axis=2)  # (C, S)
        t = np.where(valid_seg[None, :], dot / np.where(valid_seg, seg_len2, 1.0)[None, :], 0.0)
        t = np.clip(t, 0.0, 1.0)
        proj = p1[None, :, :] + t[:, :, None] * seg_vec[None, :, :]
        dist2 = np.sum((chunk[:, None, :] - proj) ** 2, axis=2)  # (C, S)
        best_idx = np.argmin(dist2, axis=1)
        row_idx = np.arange(end - start)
        out_d[start:end] = np.sqrt(dist2[row_idx, best_idx])
        out_s[start:end] = cum_len[best_idx] + t[row_idx, best_idx] * seg_len[best_idx]

    return out_s, out_d


def segment_closest_approach(
    p1_xy: tuple[float, float],
    p2_xy: tuple[float, float],
    target_xy: tuple[float, float],
) -> tuple[float, float]:
    """Return (t_frac in [0, 1], dist_m) of closest approach on segment p1->p2 to target."""
    dx = p2_xy[0] - p1_xy[0]
    dy = p2_xy[1] - p1_xy[1]
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-9:
        return 0.0, math.hypot(target_xy[0] - p1_xy[0], target_xy[1] - p1_xy[1])
    t = ((target_xy[0] - p1_xy[0]) * dx + (target_xy[1] - p1_xy[1]) * dy) / seg_len2
    t = max(0.0, min(1.0, t))
    cx = p1_xy[0] + t * dx
    cy = p1_xy[1] + t * dy
    return t, math.hypot(target_xy[0] - cx, target_xy[1] - cy)
