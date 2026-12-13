from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.constants import DEFAULT_TIMEZONE
from src.data.gtfs_schedule import GTFSSchedule
from src.eval.metrics import QUANTILE_COLS, QUANTILES, enforce_quantile_monotonicity


def _target_grid(
    cutoff_utc: pd.Timestamp,
    horizon_hours: int,
    schedule: GTFSSchedule,
    tz_name: str = DEFAULT_TIMEZONE,
) -> list[dict[str, object]]:
    tz = ZoneInfo(tz_name)
    rows: list[dict[str, object]] = []
    for cid in schedule.corridors:
        for h in range(1, horizon_hours + 1):
            t_utc = cutoff_utc + pd.Timedelta(hours=h - 1)
            local_dt = t_utc.tz_convert(tz)
            rows.append(
                {
                    "corridor_id": cid,
                    "target_hour_utc": t_utc,
                    "horizon_h": float(h),
                    "hour_local": int(local_dt.hour),
                    "is_weekend": bool(local_dt.weekday() >= 5),
                    "t_gtfs_sec": float(schedule.lookup_gtfs_duration(cid, t_utc.to_pydatetime())),
                }
            )
    return rows


def gtfs_timetable_forecast(
    cutoff_utc: pd.Timestamp,
    horizon_hours: int,
    hist_trips: pd.DataFrame,
    hist_hourly: pd.DataFrame,
    schedule: GTFSSchedule,
    tz_name: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    """Official static GTFS timetable baseline (same schedule value across all quantiles)."""
    del hist_trips, hist_hourly
    rows = _target_grid(cutoff_utc, horizon_hours, schedule, tz_name=tz_name)
    df = pd.DataFrame(rows)
    for col in QUANTILE_COLS:
        df[col] = df["t_gtfs_sec"].astype("float64")
    return enforce_quantile_monotonicity(df[["corridor_id", "target_hour_utc", "horizon_h", *QUANTILE_COLS]])


def _quantiles_from_values(vals: np.ndarray) -> dict[str, float]:
    qs = np.quantile(vals, QUANTILES)
    return dict(zip(QUANTILE_COLS, (float(x) for x in qs), strict=True))


def historical_quantile_forecast(
    cutoff_utc: pd.Timestamp,
    horizon_hours: int,
    hist_trips: pd.DataFrame,
    hist_hourly: pd.DataFrame,
    schedule: GTFSSchedule,
    tz_name: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    """Empirical quantiles grouped by (corridor, hour_local, is_weekend) with causal fallback."""
    del hist_hourly
    grid = _target_grid(cutoff_utc, horizon_hours, schedule, tz_name=tz_name)

    wknd_groups: dict[tuple[str, int, bool], np.ndarray] = {}
    hr_groups: dict[tuple[str, int], np.ndarray] = {}
    cid_groups: dict[str, np.ndarray] = {}

    if not hist_trips.empty:
        ht = hist_trips.copy()
        ht["is_weekend"] = ht["dow_local"].astype(int) >= 5
        for (cid, hr, wk), grp in ht.groupby(["corridor_id", "hour_local", "is_weekend"]):
            wknd_groups[(str(cid), int(hr), bool(wk))] = grp["t_actual_sec"].to_numpy(dtype=np.float64)
        for (cid, hr), grp in ht.groupby(["corridor_id", "hour_local"]):
            hr_groups[(str(cid), int(hr))] = grp["t_actual_sec"].to_numpy(dtype=np.float64)
        for cid, grp in ht.groupby("corridor_id"):
            cid_groups[str(cid)] = grp["t_actual_sec"].to_numpy(dtype=np.float64)

    out_rows = []
    for row in grid:
        cid = str(row["corridor_id"])
        hr = int(row["hour_local"])
        wk = bool(row["is_weekend"])
        vals = wknd_groups.get((cid, hr, wk))
        if vals is None or len(vals) < 2:
            vals = hr_groups.get((cid, hr))
        if vals is None or len(vals) == 0:
            vals = cid_groups.get(cid)
        if vals is not None and len(vals) > 0:
            q_dict = _quantiles_from_values(vals)
        else:
            q_dict = {col: float(row["t_gtfs_sec"]) for col in QUANTILE_COLS}
        out_rows.append(
            {
                "corridor_id": cid,
                "target_hour_utc": row["target_hour_utc"],
                "horizon_h": row["horizon_h"],
                **q_dict,
            }
        )
    return enforce_quantile_monotonicity(pd.DataFrame(out_rows))


def _build_seasonal_naive_indices(
    hist_trips: pd.DataFrame,
    hist_hourly: pd.DataFrame,
) -> tuple[
    dict[tuple[str, pd.Timestamp], np.ndarray],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[tuple[str, int], float],
]:
    hour_trips: dict[tuple[str, pd.Timestamp], np.ndarray] = {}
    cid_spread: dict[str, dict[str, float]] = {}
    cid_quantiles: dict[str, dict[str, float]] = {}
    hr_median: dict[tuple[str, int], float] = {}

    if not hist_trips.empty:
        ht = hist_trips.copy()
        ht["hour_utc"] = pd.to_datetime(ht["departure_utc"], utc=True).dt.floor("h")
        for (cid, h_utc), grp in ht.groupby(["corridor_id", "hour_utc"]):
            hour_trips[(str(cid), pd.Timestamp(h_utc))] = grp["t_actual_sec"].to_numpy(dtype=np.float64)
        for cid, grp in ht.groupby("corridor_id"):
            vals = grp["t_actual_sec"].to_numpy(dtype=np.float64)
            med = float(np.median(vals))
            q_map = _quantiles_from_values(vals)
            cid_quantiles[str(cid)] = q_map
            cid_spread[str(cid)] = {col: q_map[col] - med for col in QUANTILE_COLS}

    if not hist_hourly.empty:
        obs = hist_hourly[hist_hourly["t_actual_sec_median"].notna()]
        for (cid, hr), grp in obs.groupby(["corridor_id", "hour_local"]):
            hr_median[(str(cid), int(hr))] = float(grp["t_actual_sec_median"].median())

    return hour_trips, cid_spread, cid_quantiles, hr_median


def seasonal_naive_24h_forecast(
    cutoff_utc: pd.Timestamp,
    horizon_hours: int,
    hist_trips: pd.DataFrame,
    hist_hourly: pd.DataFrame,
    schedule: GTFSSchedule,
    tz_name: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    """24-hour seasonal naive baseline using observed trips at (corridor, target_hour - 24h)."""
    grid = _target_grid(cutoff_utc, horizon_hours, schedule, tz_name=tz_name)
    hour_trips, cid_spread, cid_quantiles, hr_median = _build_seasonal_naive_indices(
        hist_trips, hist_hourly
    )
    zero_spread = dict.fromkeys(QUANTILE_COLS, 0.0)

    out_rows = []
    for row in grid:
        cid = str(row["corridor_id"])
        t_utc = pd.Timestamp(row["target_hour_utc"])
        hr = int(row["hour_local"])
        lag_vals = hour_trips.get((cid, t_utc - pd.Timedelta(hours=24)))

        if lag_vals is not None and len(lag_vals) >= 2:
            q_dict = _quantiles_from_values(lag_vals)
        elif lag_vals is not None and len(lag_vals) == 1:
            pt = float(lag_vals[0])
            spread = cid_spread.get(cid, zero_spread)
            q_dict = {col: pt + spread[col] for col in QUANTILE_COLS}
        elif (cid, hr) in hr_median:
            pt = hr_median[(cid, hr)]
            spread = cid_spread.get(cid, zero_spread)
            q_dict = {col: pt + spread[col] for col in QUANTILE_COLS}
        elif cid in cid_quantiles:
            q_dict = cid_quantiles[cid]
        else:
            q_dict = dict.fromkeys(QUANTILE_COLS, float(row["t_gtfs_sec"]))

        out_rows.append(
            {
                "corridor_id": cid,
                "target_hour_utc": t_utc,
                "horizon_h": row["horizon_h"],
                **q_dict,
            }
        )
    return enforce_quantile_monotonicity(pd.DataFrame(out_rows))
