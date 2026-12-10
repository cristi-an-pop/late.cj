from __future__ import annotations

from collections.abc import Callable
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from src.eval.metrics import (
    QUANTILE_COLS,
    compute_mase_scale,
    enforce_quantile_monotonicity,
    evaluate_predictions,
)
from src.features.calendar import is_rush_hour_timestamp

ForecastFn = Callable[[pd.Timestamp, int, pd.DataFrame, pd.DataFrame], pd.DataFrame]


def _ensure_utc(ts: pd.Timestamp | str) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def split_at_cutoff(
    df: pd.DataFrame,
    cutoff_utc: pd.Timestamp | str,
    horizon_hours: int,
    ts_col: str = "hour_utc",
    arrival_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split time-indexed trips or hourly series strictly at cutoff_utc with horizon H hours."""
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame at cutoff")

    cutoff_ts = _ensure_utc(cutoff_utc)
    end_ts = cutoff_ts + pd.Timedelta(hours=horizon_hours)
    ts_series = pd.to_datetime(df[ts_col], utc=True)
    max_ts = ts_series.max()
    if cutoff_ts > max_ts:
        raise ValueError(f"Cutoff {cutoff_ts} is beyond max available timestamp {max_ts}")

    if arrival_col is not None:
        arr_series = pd.to_datetime(df[arrival_col], utc=True)
        history = df[arr_series <= cutoff_ts].copy()
    else:
        history = df[ts_series < cutoff_ts].copy()

    test = df[(ts_series >= cutoff_ts) & (ts_series < end_ts)].copy()
    return history.reset_index(drop=True), test.reset_index(drop=True)


def generate_rolling_cutoffs(
    hourly_df: pd.DataFrame,
    horizon_hours: int = 6,
    tz_name: str = "Europe/Bucharest",
    max_eval_days: int = 7,
) -> list[pd.Timestamp]:
    """Build non-overlapping rolling cutoffs (04:00/10:00/16:00 EET for H=6, 04:00 for H=24)."""
    if hourly_df.empty:
        return []

    obs = hourly_df[hourly_df["trip_count"] > 0].copy()
    if obs.empty:
        return []

    obs["hour_utc"] = pd.to_datetime(obs["hour_utc"], utc=True)
    obs_dates = sorted(obs["date_local"].unique().tolist())
    tz = ZoneInfo(tz_name)

    if len(obs_dates) >= 2:
        # Reserve Day 1 (or earlier days beyond max_eval_days) as warm-up history.
        n_warmup = max(1, len(obs_dates) - max_eval_days)
        eval_dates = obs_dates[n_warmup:]
        local_hours = [4, 10, 16] if horizon_hours <= 6 else [4]
    else:
        # Auto-fallback for single-day smoke runs.
        eval_dates = obs_dates
        local_hours = [10, 16] if horizon_hours <= 6 else []

    cutoffs: list[pd.Timestamp] = []
    for d_str in eval_dates:
        y, m, d = (int(p) for p in d_str.split("-"))
        for hr in local_hours:
            local_dt = pd.Timestamp(year=y, month=m, day=d, hour=hr, tz=tz)
            cutoff_utc = local_dt.tz_convert("UTC")
            end_utc = cutoff_utc + pd.Timedelta(hours=horizon_hours)
            has_hist = bool((obs["hour_utc"] < cutoff_utc).any())
            has_test = bool(((obs["hour_utc"] >= cutoff_utc) & (obs["hour_utc"] < end_utc)).any())
            if has_hist and has_test:
                cutoffs.append(cutoff_utc)

    return sorted(cutoffs)


def rolling_test(
    forecast_fn: ForecastFn,
    trips_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    cutoffs: list[pd.Timestamp],
    horizon_hours: int = 6,
    tz_name: str = "Europe/Bucharest",
) -> dict[str, Any]:
    """Evaluate a forecast_fn across non-overlapping rolling cutoffs in both trip and hourly views."""
    trip_frames: list[pd.DataFrame] = []
    hourly_frames: list[pd.DataFrame] = []
    trip_cutoff_rows: list[dict[str, float | str]] = []
    hourly_cutoff_rows: list[dict[str, float | str]] = []
    trip_scales: list[float] = []
    hourly_scales: list[float] = []

    for cutoff in cutoffs:
        cutoff_ts = _ensure_utc(cutoff)
        hist_trips, test_trips = split_at_cutoff(
            trips_df, cutoff_ts, horizon_hours, ts_col="departure_utc", arrival_col="arrival_utc"
        )
        hist_hourly, test_hourly = split_at_cutoff(
            hourly_df, cutoff_ts, horizon_hours, ts_col="hour_utc", arrival_col=None
        )

        pred = forecast_fn(cutoff_ts, horizon_hours, hist_trips, hist_hourly).copy()
        pred["target_hour_utc"] = pd.to_datetime(pred["target_hour_utc"], utc=True).dt.floor("h")
        pred = enforce_quantile_monotonicity(pred, QUANTILE_COLS)
        keep_cols = ["corridor_id", "target_hour_utc", "horizon_h", *QUANTILE_COLS]
        pred = pred[keep_cols]

        scale = compute_mase_scale(hist_hourly, hist_trips)
        if pd.notna(scale):
            trip_scales.append(scale)
            hourly_scales.append(scale)

        # 1. Primary view: individual held-out trips.
        if not test_trips.empty:
            tt = test_trips.copy()
            tt["departure_utc"] = pd.to_datetime(tt["departure_utc"], utc=True)
            tt["target_hour_utc"] = tt["departure_utc"].dt.floor("h")
            tt["y_actual_sec"] = tt["t_actual_sec"].astype("float64")
            dep_local = tt["departure_utc"].dt.tz_convert(tz_name)
            tt["is_rush_hour_exact"] = is_rush_hour_timestamp(dep_local)
            joined_t = tt.merge(pred, on=["corridor_id", "target_hour_utc"], how="inner")
            joined_t["cutoff_utc"] = cutoff_ts
            if not joined_t.empty:
                trip_frames.append(joined_t)
                m_t = evaluate_predictions(
                    joined_t, target_col="y_actual_sec", rush_col="is_rush_hour_exact", scale=scale
                )
                trip_cutoff_rows.append({"cutoff_utc": cutoff_ts.isoformat(), **m_t})

        # 2. Secondary view: observed hourly medians.
        obs_h = test_hourly[test_hourly["t_actual_sec_median"].notna()].copy()
        if not obs_h.empty:
            obs_h["target_hour_utc"] = pd.to_datetime(obs_h["hour_utc"], utc=True).dt.floor("h")
            obs_h["y_actual_sec"] = obs_h["t_actual_sec_median"].astype("float64")
            obs_h["is_rush_hour"] = (~obs_h["is_weekend"].astype(bool)) & obs_h["hour_local"].isin(
                [7, 8, 9, 16, 17, 18]
            )
            joined_h = obs_h.merge(pred, on=["corridor_id", "target_hour_utc"], how="inner")
            joined_h["cutoff_utc"] = cutoff_ts
            if not joined_h.empty:
                hourly_frames.append(joined_h)
                m_h = evaluate_predictions(
                    joined_h, target_col="y_actual_sec", rush_col="is_rush_hour", scale=scale
                )
                hourly_cutoff_rows.append({"cutoff_utc": cutoff_ts.isoformat(), **m_h})

    all_trips = pd.concat(trip_frames, ignore_index=True) if trip_frames else pd.DataFrame()
    all_hourly = pd.concat(hourly_frames, ignore_index=True) if hourly_frames else pd.DataFrame()

    mean_trip_scale = float(pd.Series(trip_scales).mean()) if trip_scales else None
    mean_hourly_scale = float(pd.Series(hourly_scales).mean()) if hourly_scales else None

    trip_overall = evaluate_predictions(
        all_trips, target_col="y_actual_sec", rush_col="is_rush_hour_exact", scale=mean_trip_scale
    )
    hourly_overall = evaluate_predictions(
        all_hourly, target_col="y_actual_sec", rush_col="is_rush_hour", scale=mean_hourly_scale
    )

    trip_by_horizon = _slice_metrics(all_trips, "horizon_h", "is_rush_hour_exact", mean_trip_scale)
    trip_by_corridor = _slice_metrics(all_trips, "corridor_id", "is_rush_hour_exact", mean_trip_scale)
    hourly_by_horizon = _slice_metrics(all_hourly, "horizon_h", "is_rush_hour", mean_hourly_scale)

    return {
        "trip_overall": trip_overall,
        "trip_per_cutoff": pd.DataFrame(trip_cutoff_rows),
        "trip_by_horizon": trip_by_horizon,
        "trip_by_corridor": trip_by_corridor,
        "hourly_overall": hourly_overall,
        "hourly_per_cutoff": pd.DataFrame(hourly_cutoff_rows),
        "hourly_by_horizon": hourly_by_horizon,
        "predictions_trip": all_trips,
        "predictions_hourly": all_hourly,
    }


def _slice_metrics(
    df: pd.DataFrame,
    group_col: str,
    rush_col: str,
    scale: float | None,
) -> pd.DataFrame:
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()
    rows = []
    for key, grp in df.groupby(group_col):
        m = evaluate_predictions(grp, target_col="y_actual_sec", rush_col=rush_col, scale=scale)
        rows.append({group_col: key, **m})
    return pd.DataFrame(rows).sort_values(group_col).reset_index(drop=True)
