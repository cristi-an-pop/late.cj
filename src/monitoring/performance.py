"""Delayed-label performance evaluation and pre-registered alert / retrain triggers."""

from __future__ import annotations

from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.constants import DEFAULT_TIMEZONE, agency_timezone
from src.data.gtfs_schedule import GTFSSchedule
from src.eval.metrics import (
    QUANTILE_COLS,
    compute_mase_scale,
    enforce_quantile_monotonicity,
    evaluate_predictions,
)
from src.eval.splits import split_at_cutoff
from src.features.build_features import FEATURE_COLUMNS, build_inference_table_at_cutoff
from src.features.calendar import is_rush_hour_timestamp, load_cluj_calendar

DEFAULT_ALERT_THRESHOLDS: dict[str, float] = {
    "covariate_z_warn": 1.5,
    "prediction_z_warn": 1.5,
    "late_rate_p75_upper": 0.35,
    "late_rate_p75_lower": 0.10,
    "min_trips_for_perf_alert": 50.0,
    "coverage_rate_min": 0.60,
    "gap_pct_max": 15.0,
    "weather_missing_pct_max": 20.0,
    "max_hours_stale": 6.0,
}

CONTINUOUS_DRIFT_ALERT_COLS: tuple[str, ...] = (
    "fc_temperature_2m",
    "fc_precipitation",
    "fc_snowfall",
    "fc_wind_speed_10m",
    "obs_temp_last_1h",
    "origin_delay_last_1h",
    "origin_delay_roll3h_median",
    "origin_trip_count_last_1h",
    "target_delay_lag_24h",
    "hist_corridor_hour_median",
)


def _monitoring_cutoffs_for_dates(
    hourly_df: pd.DataFrame,
    eval_dates: list[str],
    horizon_hours: int = 6,
    tz_name: str = DEFAULT_TIMEZONE,
) -> list[pd.Timestamp]:
    obs = hourly_df[hourly_df["trip_count"] > 0].copy()
    if obs.empty:
        return []
    obs["hour_utc"] = pd.to_datetime(obs["hour_utc"], utc=True)
    tz = ZoneInfo(tz_name)
    local_hours = [4, 10, 16] if horizon_hours <= 6 else [4]
    cutoffs: list[pd.Timestamp] = []
    for d_str in sorted(eval_dates):
        y, m, d = (int(part) for part in d_str.split("-"))
        for hr in local_hours:
            cutoff_utc = pd.Timestamp(year=y, month=m, day=d, hour=hr, tz=tz).tz_convert("UTC")
            end_utc = cutoff_utc + pd.Timedelta(hours=horizon_hours)
            has_hist = bool((obs["hour_utc"] < cutoff_utc).any())
            has_test = bool(((obs["hour_utc"] >= cutoff_utc) & (obs["hour_utc"] < end_utc)).any())
            if has_hist and has_test:
                cutoffs.append(cutoff_utc)
    return sorted(cutoffs)


def evaluate_champion_on_batch(
    model: Any,
    trips_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    eval_dates: list[str] | None = None,
    raw_forecasts_df: pd.DataFrame | None = None,
    calendar_df: pd.DataFrame | None = None,
    horizon_hours: int = 6,
) -> dict[str, Any]:
    """Score the MLflow pyfunc @champion model on newly completed real trips across cutoffs."""
    tz_name = agency_timezone(cfg)
    cal = calendar_df if calendar_df is not None else load_cluj_calendar()

    all_dates = sorted(trips_df["departure_date_local"].astype(str).unique().tolist())
    target_dates = eval_dates if eval_dates is not None else all_dates[-2:]
    cutoffs = _monitoring_cutoffs_for_dates(
        hourly_df, eval_dates=target_dates, horizon_hours=horizon_hours, tz_name=tz_name
    )

    joined_parts: list[pd.DataFrame] = []
    inf_parts: list[pd.DataFrame] = []
    pred_parts: list[pd.DataFrame] = []
    scales: list[float] = []

    for cutoff_ts in cutoffs:
        hist_trips, test_trips = split_at_cutoff(
            trips_df, cutoff_ts, horizon_hours, ts_col="departure_utc", arrival_col="arrival_utc"
        )
        hist_hourly, _ = split_at_cutoff(
            hourly_df, cutoff_ts, horizon_hours, ts_col="hour_utc", arrival_col=None
        )
        inf_df = build_inference_table_at_cutoff(
            cutoff_utc=cutoff_ts,
            horizon_hours=horizon_hours,
            trips_history_df=hist_trips,
            weather_hourly_df=weather_df,
            schedule=schedule,
            cfg=cfg,
            raw_forecasts_df=raw_forecasts_df,
            calendar_df=cal,
        )
        preds_raw = model.predict(inf_df[FEATURE_COLUMNS])
        preds = enforce_quantile_monotonicity(preds_raw[QUANTILE_COLS], QUANTILE_COLS)
        pred_grid = pd.concat(
            [
                inf_df[["corridor_id", "target_hour_utc", "horizon_h"]].reset_index(drop=True),
                preds.reset_index(drop=True),
            ],
            axis=1,
        )
        inf_parts.append(inf_df)
        pred_parts.append(preds)

        scale = compute_mase_scale(hist_hourly, hist_trips)
        if np.isfinite(scale):
            scales.append(scale)

        if not test_trips.empty:
            tt = test_trips.copy()
            tt["departure_utc"] = pd.to_datetime(tt["departure_utc"], utc=True)
            tt["target_hour_utc"] = tt["departure_utc"].dt.floor("h")
            tt["y_actual_sec"] = tt["t_actual_sec"].astype("float64")
            dep_local = tt["departure_utc"].dt.tz_convert(tz_name)
            tt["is_rush_hour_exact"] = is_rush_hour_timestamp(dep_local)
            tt["is_weekend_trip"] = tt["dow_local"].astype(int) >= 5
            joined = tt.merge(pred_grid, on=["corridor_id", "target_hour_utc"], how="inner")
            if not joined.empty:
                joined["cutoff_utc"] = cutoff_ts
                joined_parts.append(joined)

    all_joined = pd.concat(joined_parts, ignore_index=True) if joined_parts else pd.DataFrame()
    all_inf = pd.concat(inf_parts, ignore_index=True) if inf_parts else pd.DataFrame()
    all_preds = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    mean_scale = float(np.mean(scales)) if scales else None

    overall = evaluate_predictions(
        all_joined, target_col="y_actual_sec", rush_col="is_rush_hour_exact", scale=mean_scale
    )

    by_day: list[dict[str, Any]] = []
    by_corridor: list[dict[str, Any]] = []
    by_regime: dict[str, dict[str, float]] = {}

    if not all_joined.empty:
        for d_str, grp in all_joined.groupby("departure_date_local"):
            m = evaluate_predictions(grp, target_col="y_actual_sec", rush_col="is_rush_hour_exact", scale=mean_scale)
            by_day.append(
                {
                    "date_local": str(d_str),
                    "is_weekend": bool(grp["is_weekend_trip"].iloc[0]),
                    **m,
                }
            )
        by_day.sort(key=lambda r: r["date_local"])

        for cid, grp in all_joined.groupby("corridor_id"):
            m = evaluate_predictions(grp, target_col="y_actual_sec", rush_col="is_rush_hour_exact", scale=mean_scale)
            by_corridor.append({"corridor_id": str(cid), **m})
        by_corridor.sort(key=lambda r: r["corridor_id"])

        for regime_name, mask in (
            ("weekday", ~all_joined["is_weekend_trip"]),
            ("weekend", all_joined["is_weekend_trip"]),
        ):
            sub = all_joined[mask]
            if not sub.empty:
                by_regime[regime_name] = evaluate_predictions(
                    sub, target_col="y_actual_sec", rush_col="is_rush_hour_exact", scale=mean_scale
                )

    return {
        "eval_dates": target_dates,
        "cutoffs": [c.isoformat() for c in cutoffs],
        "overall": overall,
        "by_day": by_day,
        "by_corridor": by_corridor,
        "by_regime": by_regime,
        "incoming_features": all_inf,
        "incoming_predictions": all_preds,
    }


def _collect_drift_alerts(
    input_drift: pd.Series,
    pred_drift: pd.Series,
    cfg: dict[str, float],
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    cov_thresh = cfg["covariate_z_warn"]
    for col in CONTINUOUS_DRIFT_ALERT_COLS:
        if col in input_drift.index:
            val = float(input_drift[col])
            if np.isfinite(val) and abs(val) > cov_thresh:
                alerts.append(
                    {
                        "severity": "warning",
                        "code": "COVARIATE_DRIFT",
                        "metric": col,
                        "value": round(val, 3),
                        "threshold": cov_thresh,
                        "message": f"Feature `{col}` shifted by {val:+.2f} ref std (|z| > {cov_thresh:.1f}).",
                    }
                )

    pred_thresh = cfg["prediction_z_warn"]
    for col, val in pred_drift.items():
        fv = float(val)
        if np.isfinite(fv) and abs(fv) > pred_thresh:
            alerts.append(
                {
                    "severity": "warning",
                    "code": "PREDICTION_DRIFT",
                    "metric": str(col),
                    "value": round(fv, 3),
                    "threshold": pred_thresh,
                    "message": f"Predicted `{col}` shifted by {fv:+.2f} ref std (|z| > {pred_thresh:.1f}).",
                }
            )
    return alerts


def _collect_health_alerts(health: dict[str, Any], cfg: dict[str, float]) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    checks: tuple[tuple[str, str, float, bool, str], ...] = (
        ("LOW_COVERAGE", "mean_coverage_rate", cfg["coverage_rate_min"], True, "Service-hour trip coverage dropped to {val:.2f} (< {thr:.2f})."),
        ("POLLING_GAPS", "pct_gap_gt_250s", cfg["gap_pct_max"], False, "Trips with >250s GPS gap reached {val:.1f}% (> {thr:.1f}%)."),
        ("WEATHER_MISSING", "fc_weather_missing_pct", cfg["weather_missing_pct_max"], False, "Missing weather forecast share reached {val:.1f}% (> {thr:.1f}%)."),
        ("STALE_DATA", "hours_since_last_trip", cfg["max_hours_stale"], False, "Latest labelled trip is {val:.1f}h old (> {thr:.1f}h)."),
    )
    for code, metric, threshold, check_below, template in checks:
        val = float(health.get(metric, float("nan")))
        if not np.isfinite(val):
            continue
        triggered = (val < threshold) if check_below else (val > threshold)
        if triggered:
            alerts.append(
                {
                    "severity": "warning",
                    "code": code,
                    "metric": metric,
                    "value": round(val, 3),
                    "threshold": threshold,
                    "message": template.format(val=val, thr=threshold),
                }
            )
    return alerts


def _collect_performance_alerts(
    perf_overall: dict[str, float] | None,
    baseline_pinball_p75: float | None,
    noise_std: float | None,
    cfg: dict[str, float],
) -> tuple[list[dict[str, Any]], bool]:
    if perf_overall is None:
        return [], False
    n_rows = float(perf_overall.get("n_rows", 0.0))
    if n_rows < cfg["min_trips_for_perf_alert"]:
        return [], False

    alerts: list[dict[str, Any]] = []
    should_retrain = False
    late_p75 = float(perf_overall.get("late_rate_p75", float("nan")))
    if np.isfinite(late_p75) and late_p75 > cfg["late_rate_p75_upper"]:
        should_retrain = True
        alerts.append(
            {
                "severity": "retrain_triggered",
                "code": "HIGH_LATE_RATE",
                "metric": "late_rate_p75",
                "value": round(late_p75, 3),
                "threshold": cfg["late_rate_p75_upper"],
                "message": (
                    f"P75 late-arrival rate rose to {100 * late_p75:.1f}% "
                    f"(> {100 * cfg['late_rate_p75_upper']:.0f}% limit across {int(n_rows)} trips)."
                ),
            }
        )
    elif np.isfinite(late_p75) and late_p75 < cfg["late_rate_p75_lower"]:
        alerts.append(
            {
                "severity": "warning",
                "code": "OVER_CONSERVATIVE_P75",
                "metric": "late_rate_p75",
                "value": round(late_p75, 3),
                "threshold": cfg["late_rate_p75_lower"],
                "message": (
                    f"P75 late-arrival rate dropped to {100 * late_p75:.1f}% "
                    f"(< {100 * cfg['late_rate_p75_lower']:.0f}%; predictions may be overly conservative)."
                ),
            }
        )

    cur_p75 = float(perf_overall.get("pinball_p75", float("nan")))
    if (
        baseline_pinball_p75 is not None
        and noise_std is not None
        and np.isfinite(cur_p75)
        and np.isfinite(baseline_pinball_p75)
    ):
        limit = float(baseline_pinball_p75) + 2.0 * max(0.0, float(noise_std))
        if cur_p75 > limit:
            should_retrain = True
            alerts.append(
                {
                    "severity": "retrain_triggered",
                    "code": "PINBALL_DEGRADATION",
                    "metric": "pinball_p75",
                    "value": round(cur_p75, 2),
                    "threshold": round(limit, 2),
                    "message": (
                        f"Delayed-label Pinball P75 ({cur_p75:.1f}s) exceeded champion "
                        f"baseline + 2*std ({limit:.1f}s)."
                    ),
                }
            )
    return alerts, should_retrain


def evaluate_alert_rules(
    input_drift: pd.Series,
    pred_drift: pd.Series,
    health: dict[str, Any],
    perf_overall: dict[str, float] | None = None,
    baseline_pinball_p75: float | None = None,
    noise_std: float | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate pre-registered drift, health, and delayed-label alert & retrain rules."""
    cfg = {**DEFAULT_ALERT_THRESHOLDS, **(thresholds or {})}
    perf_alerts, should_retrain = _collect_performance_alerts(
        perf_overall, baseline_pinball_p75, noise_std, cfg
    )
    alerts = [
        *_collect_drift_alerts(input_drift, pred_drift, cfg),
        *_collect_health_alerts(health, cfg),
        *perf_alerts,
    ]
    status = "retrain_triggered" if should_retrain else ("warning" if alerts else "ok")
    return {
        "status": status,
        "should_retrain": should_retrain,
        "thresholds": cfg,
        "n_alerts": len(alerts),
        "alerts": alerts,
    }
