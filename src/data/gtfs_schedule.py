from __future__ import annotations

import csv
import io
import subprocess
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.constants import DEFAULT_TIMEZONE, agency_timezone
from src.io_utils import git_repo_root
from src.labelling.geometry import (
    latlon_to_xy,
    polyline_cumulative_length,
    project_points_onto_polyline,
)


@dataclass(frozen=True)
class CorridorGeometry:
    """Static GTFS geometry and stop projections along a target corridor."""

    corridor_id: str
    route_id: int
    route_short_name: str
    direction_id: int
    shape_id: str
    origin_stop_id: int
    origin_stop_name: str
    origin_lat: float
    origin_lon: float
    origin_xy: tuple[float, float]
    dest_stop_id: int
    dest_stop_name: str
    dest_lat: float
    dest_lon: float
    dest_xy: tuple[float, float]
    shape_xy: np.ndarray
    total_shape_len_m: float
    s_origin_m: float
    s_dest_m: float
    origin_lateral_m: float
    dest_lateral_m: float
    role: str


class GTFSSchedule:
    """In-memory index of Cluj GTFS corridor geometries and scheduled A->B durations."""

    def __init__(
        self,
        corridors: dict[str, CorridorGeometry],
        trips_df: pd.DataFrame,
        timezone_name: str = DEFAULT_TIMEZONE,
    ) -> None:
        self.corridors = corridors
        self.trips_df = trips_df
        self.tz = ZoneInfo(timezone_name)
        self._median_by_corridor: dict[str, float] = (
            trips_df.groupby("corridor_id")["t_gtfs_sec"].median().to_dict()
            if not trips_df.empty
            else {}
        )
        self._dep_index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._hourly_counts: dict[tuple[str, str], dict[int, int]] = {}
        if not trips_df.empty:
            for (cid, svc), grp in trips_df.groupby(["corridor_id", "service_id"]):
                ordered = grp.sort_values("dep_sec_of_day")
                self._dep_index[(str(cid), str(svc))] = (
                    ordered["dep_sec_of_day"].to_numpy(dtype=np.float64),
                    ordered["t_gtfs_sec"].to_numpy(dtype=np.float64),
                )
                counts = ordered["dep_hour"].value_counts().to_dict()
                self._hourly_counts[(str(cid), str(svc))] = {
                    int(k): int(v) for k, v in counts.items()
                }

    @staticmethod
    def service_id_for_local_date(local_dt: datetime) -> str:
        """Map local weekday (0=Mon..6=Sun) to Cluj GTFS service_id (LV/S/D)."""
        wd = local_dt.weekday()
        if wd < 5:
            return "LV"
        if wd == 5:
            return "S"
        return "D"

    def to_local(self, dt_utc: datetime) -> datetime:
        """Convert a UTC (or naive UTC) datetime to Europe/Bucharest."""
        return dt_utc.astimezone(self.tz)

    def lookup_gtfs_duration(self, corridor_id: str, departure_utc: datetime) -> float:
        """Return scheduled A->B travel time (seconds) for the nearest GTFS trip."""
        local_dt = self.to_local(departure_utc)
        svc = self.service_id_for_local_date(local_dt)
        dep_sec = (
            local_dt.hour * 3600
            + local_dt.minute * 60
            + local_dt.second
            + local_dt.microsecond / 1e6
        )

        pair = self._dep_index.get((corridor_id, svc))
        if pair is None:
            return float(self._median_by_corridor[corridor_id])

        deps, durs = pair
        idx = int(np.searchsorted(deps, dep_sec))
        candidates: list[int] = []
        if idx < len(deps):
            candidates.append(idx)
        if idx > 0:
            candidates.append(idx - 1)
        best = min(candidates, key=lambda i: abs(deps[i] - dep_sec))
        return float(durs[best])

    def scheduled_trips_in_local_hour(
        self,
        corridor_id: str,
        service_id: str,
        hour_local: int,
    ) -> int:
        """Return number of GTFS trips scheduled to depart origin stop in that local hour."""
        return self._hourly_counts.get((corridor_id, service_id), {}).get(int(hour_local), 0)

    def scheduled_trip_count(
        self,
        corridor_id: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> int:
        """Count GTFS trips scheduled to depart origin stop within [start_utc, end_utc)."""
        if end_utc <= start_utc:
            return 0
        sub = self.trips_df[self.trips_df["corridor_id"] == corridor_id]
        if sub.empty:
            return 0

        start_local = self.to_local(start_utc)
        end_local = self.to_local(end_utc)
        day_cursor = start_local.date()
        end_date = end_local.date()
        total = 0

        while day_cursor <= end_date:
            midnight_local = datetime(
                day_cursor.year,
                day_cursor.month,
                day_cursor.day,
                tzinfo=self.tz,
            )
            svc = self.service_id_for_local_date(midnight_local)
            pair = self._dep_index.get((corridor_id, svc))
            if pair is not None:
                deps, _ = pair
                lo = max(0.0, (start_local - midnight_local).total_seconds())
                hi = (end_local - midnight_local).total_seconds()
                if hi > lo:
                    left = int(np.searchsorted(deps, lo, side="left"))
                    right = int(np.searchsorted(deps, hi, side="left"))
                    total += max(0, right - left)
            day_cursor = (midnight_local + pd.Timedelta(days=1)).date()

        return total


def _parse_gtfs_hms(hms: str) -> int:
    h, m, s = (int(part) for part in hms.strip().split(":"))
    return h * 3600 + m * 60 + s


def load_gtfs_bytes(
    gtfs_path: Path | None = None,
    git_ref: str = "origin/data-snapshots",
) -> bytes:
    """Load CLUJ.zip bytes from an explicit path, git snapshot branch, or local raw/gtfs."""
    if gtfs_path is not None:
        return Path(gtfs_path).read_bytes()

    repo_root = git_repo_root()
    local_candidates = sorted((repo_root / "data/raw/gtfs").glob("date=*/CLUJ.zip"))
    if local_candidates:
        return local_candidates[-1].read_bytes()

    ls_out = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--name-only", git_ref, "raw/gtfs"],
        text=True,
    ).splitlines()
    zip_paths = sorted(p for p in ls_out if p.endswith("CLUJ.zip"))
    if not zip_paths:
        raise FileNotFoundError(f"No CLUJ.zip found under {git_ref}:raw/gtfs or data/raw/gtfs")
    return subprocess.check_output(["git", "-C", str(repo_root), "show", f"{git_ref}:{zip_paths[-1]}"])


def _read_gtfs_stops(zf: zipfile.ZipFile, wanted_stops: set[int]) -> dict[int, tuple[str, float, float]]:
    stops: dict[int, tuple[str, float, float]] = {}
    with io.TextIOWrapper(zf.open("stops.txt"), encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            sid = int(row["stop_id"])
            if sid in wanted_stops:
                stops[sid] = (row["stop_name"], float(row["stop_lat"]), float(row["stop_lon"]))
    return stops


def _read_gtfs_shapes(zf: zipfile.ZipFile, wanted_shapes: set[str]) -> dict[str, list[tuple[int, float, float]]]:
    raw_shapes: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    with io.TextIOWrapper(zf.open("shapes.txt"), encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            shid = str(row["shape_id"])
            if shid in wanted_shapes:
                raw_shapes[shid].append(
                    (int(row["shape_pt_sequence"]), float(row["shape_pt_lat"]), float(row["shape_pt_lon"]))
                )
    return raw_shapes


def _build_corridor_geometries(
    corridors_cfg: dict[str, Any],
    stops: dict[int, tuple[str, float, float]],
    raw_shapes: dict[str, list[tuple[int, float, float]]],
) -> tuple[dict[str, CorridorGeometry], dict[str, list[CorridorGeometry]]]:
    corridors: dict[str, CorridorGeometry] = {}
    shape_to_corridors: dict[str, list[CorridorGeometry]] = defaultdict(list)

    for cid, c in corridors_cfg.items():
        shid = str(c["shape_id"])
        pts = sorted(raw_shapes[shid], key=lambda item: item[0])
        if len(pts) < 2:
            raise ValueError(f"Shape {shid} for {cid} has fewer than 2 points")
        lats = np.array([p[1] for p in pts], dtype=np.float64)
        lons = np.array([p[2] for p in pts], dtype=np.float64)
        sx, sy = latlon_to_xy(lats, lons)
        shape_xy = np.column_stack([sx, sy])
        total_len = float(polyline_cumulative_length(shape_xy)[-1])

        orig_id = int(c["origin_stop_id"])
        dest_id = int(c["dest_stop_id"])
        orig_name, orig_lat, orig_lon = stops[orig_id]
        dest_name, dest_lat, dest_lon = stops[dest_id]
        ox, oy = latlon_to_xy(orig_lat, orig_lon)
        dx, dy = latlon_to_xy(dest_lat, dest_lon)

        proj_s, proj_lat = project_points_onto_polyline(
            np.array([[ox, oy], [dx, dy]], dtype=np.float64),
            shape_xy,
        )
        geom = CorridorGeometry(
            corridor_id=str(cid),
            route_id=int(c["route_id"]),
            route_short_name=str(c["route_short_name"]),
            direction_id=int(c["direction_id"]),
            shape_id=shid,
            origin_stop_id=orig_id,
            origin_stop_name=orig_name,
            origin_lat=orig_lat,
            origin_lon=orig_lon,
            origin_xy=(float(ox), float(oy)),
            dest_stop_id=dest_id,
            dest_stop_name=dest_name,
            dest_lat=dest_lat,
            dest_lon=dest_lon,
            dest_xy=(float(dx), float(dy)),
            shape_xy=shape_xy,
            total_shape_len_m=total_len,
            s_origin_m=float(proj_s[0]),
            s_dest_m=float(proj_s[1]),
            origin_lateral_m=float(proj_lat[0]),
            dest_lateral_m=float(proj_lat[1]),
            role=str(c.get("role", "")),
        )
        corridors[str(cid)] = geom
        shape_to_corridors[shid].append(geom)

    return corridors, shape_to_corridors


def _read_gtfs_scheduled_trips(
    zf: zipfile.ZipFile,
    wanted_shapes: set[str],
    wanted_stops: set[int],
    shape_to_corridors: dict[str, list[CorridorGeometry]],
) -> pd.DataFrame:
    trips_meta: dict[str, tuple[str, str]] = {}
    with io.TextIOWrapper(zf.open("trips.txt"), encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            shid = str(row["shape_id"])
            if shid in wanted_shapes:
                trips_meta[row["trip_id"]] = (str(row["service_id"]), shid)

    stop_times_by_trip: dict[str, dict[int, tuple[int, int]]] = defaultdict(dict)
    with io.TextIOWrapper(zf.open("stop_times.txt"), encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            tid = row["trip_id"]
            if tid in trips_meta:
                sid = int(row["stop_id"])
                if sid in wanted_stops:
                    stop_times_by_trip[tid][sid] = (
                        _parse_gtfs_hms(row["departure_time"]),
                        _parse_gtfs_hms(row["arrival_time"]),
                    )

    trip_rows: list[dict[str, Any]] = []
    for tid, (svc, shid) in trips_meta.items():
        st_map = stop_times_by_trip.get(tid, {})
        for geom in shape_to_corridors[shid]:
            if geom.origin_stop_id in st_map and geom.dest_stop_id in st_map:
                dep_sec = st_map[geom.origin_stop_id][0]
                arr_sec = st_map[geom.dest_stop_id][1]
                dur_sec = arr_sec - dep_sec
                if dur_sec > 0:
                    trip_rows.append(
                        {
                            "corridor_id": geom.corridor_id,
                            "service_id": svc,
                            "trip_id": tid,
                            "dep_sec_of_day": dep_sec,
                            "arr_sec_of_day": arr_sec,
                            "t_gtfs_sec": float(dur_sec),
                            "dep_hour": (dep_sec // 3600) % 24,
                        }
                    )
    return pd.DataFrame(trip_rows)


def load_gtfs_schedule(
    cfg: dict[str, Any],
    gtfs_bytes: bytes | None = None,
    gtfs_path: Path | None = None,
    git_ref: str = "origin/data-snapshots",
) -> GTFSSchedule:
    """Parse CLUJ.zip and build corridor geometries plus scheduled A->B travel times."""
    raw = gtfs_bytes if gtfs_bytes is not None else load_gtfs_bytes(gtfs_path, git_ref=git_ref)
    corridors_cfg = cfg["corridors"]
    wanted_shapes = {str(c["shape_id"]) for c in corridors_cfg.values()}
    wanted_stops = {int(c["origin_stop_id"]) for c in corridors_cfg.values()} | {
        int(c["dest_stop_id"]) for c in corridors_cfg.values()
    }

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        stops = _read_gtfs_stops(zf, wanted_stops)
        raw_shapes = _read_gtfs_shapes(zf, wanted_shapes)
        corridors, shape_to_corridors = _build_corridor_geometries(corridors_cfg, stops, raw_shapes)
        trips_df = _read_gtfs_scheduled_trips(zf, wanted_shapes, wanted_stops, shape_to_corridors)

    return GTFSSchedule(corridors=corridors, trips_df=trips_df, timezone_name=agency_timezone(cfg))
