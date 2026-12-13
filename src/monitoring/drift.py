"""Label-free covariate drift, prediction drift, and data health monitoring."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.eval.metrics import QUANTILE_COLS
from src.features.build_features import FEATURE_COLUMNS

MONITORED_COVARIATE_COLS: list[str] = [
    "fc_temperature_2m",
    "fc_precipitation",
    "fc_snowfall",
    "fc_wind_speed_10m",
    "fc_weather_missing",
    "obs_temp_last_1h",
    "obs_precip_roll3h_sum",
    "origin_delay_last_1h",
    "origin_delay_roll3h_median",
    "origin_delay_roll3h_p75",
    "origin_trip_count_last_1h",
    "target_delay_lag_24h",
    "hist_corridor_hour_median",
    "t_gtfs_sec",
    "is_weekend",
    "is_rush_hour",
    "is_christmas_fair_peak",
]

PREDICTION_MONITOR_COLS: list[str] = ["q50", "q75", "q80", "spread_q75_q50", "spread_q90_q10"]


def _numeric_columns(df: pd.DataFrame, columns: list[str] | None = None) -> list[str]:
    if columns is not None:
        return [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def _add_prediction_spreads(preds_df: pd.DataFrame) -> pd.DataFrame:
    out = preds_df.copy()
    if {"q75", "q50"}.issubset(out.columns):
        out["spread_q75_q50"] = out["q75"].astype("float64") - out["q50"].astype("float64")
    if {"q90", "q10"}.issubset(out.columns):
        out["spread_q90_q10"] = out["q90"].astype("float64") - out["q10"].astype("float64")
    return out


def compute_reference_stats(
    reference_df: pd.DataFrame,
    predictions_df: pd.DataFrame | None = None,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    """Compute reference feature and prediction summary statistics for label-free drift checks."""
    cols = _numeric_columns(reference_df, columns or FEATURE_COLUMNS)
    feature_stats: dict[str, dict[str, float]] = {}
    for col in cols:
        series = pd.to_numeric(reference_df[col], errors="coerce").astype("float64")
        valid = series.dropna()
        feature_stats[col] = {
            "mean": float(valid.mean()) if not valid.empty else float("nan"),
            "std": float(valid.std(ddof=1)) if len(valid) >= 2 else 0.0,
            "missing_rate": float(series.isna().mean()) if len(series) > 0 else 0.0,
            "n_valid": float(len(valid)),
        }

    pred_stats: dict[str, dict[str, float]] = {}
    if predictions_df is not None and not predictions_df.empty:
        enriched = _add_prediction_spreads(predictions_df)
        for col in [c for c in [*QUANTILE_COLS, "spread_q75_q50", "spread_q90_q10"] if c in enriched.columns]:
            series = pd.to_numeric(enriched[col], errors="coerce").astype("float64").dropna()
            pred_stats[col] = {
                "mean": float(series.mean()) if not series.empty else float("nan"),
                "std": float(series.std(ddof=1)) if len(series) >= 2 else 0.0,
                "p50": float(series.median()) if not series.empty else float("nan"),
                "n_valid": float(len(series)),
            }

    return {
        "n_reference_rows": len(reference_df),
        "features": feature_stats,
        "predictions": pred_stats,
    }


def drift_report(
    reference: pd.DataFrame,
    incoming: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.Series:
    """Return standardized mean shift (incoming - reference) / ref_std, largest |shift| first."""
    ref_cols = set(_numeric_columns(reference, columns))
    inc_cols = set(_numeric_columns(incoming, columns))
    shared = [c for c in (columns or list(reference.columns)) if c in ref_cols and c in inc_cols]
    if not shared or reference.empty or incoming.empty:
        return pd.Series(dtype="float64", name="z_shift")

    shifts: dict[str, float] = {}
    for col in shared:
        ref_vals = pd.to_numeric(reference[col], errors="coerce").dropna()
        inc_vals = pd.to_numeric(incoming[col], errors="coerce").dropna()
        if ref_vals.empty or inc_vals.empty:
            continue
        ref_mean = float(ref_vals.mean())
        ref_std = float(ref_vals.std(ddof=1)) if len(ref_vals) >= 2 else 0.0
        inc_mean = float(inc_vals.mean())
        if not np.isfinite(ref_std) or ref_std <= 1e-12:
            shifts[col] = 0.0 if abs(inc_mean - ref_mean) <= 1e-12 else float(np.sign(inc_mean - ref_mean) * np.inf)
        else:
            shifts[col] = float((inc_mean - ref_mean) / ref_std)

    series = pd.Series(shifts, dtype="float64", name="z_shift")
    if series.empty:
        return series
    return series.sort_values(key=lambda s: s.abs(), ascending=False)


def drift_report_from_stats(
    reference_stats: dict[str, Any],
    incoming: pd.DataFrame,
    section: str = "features",
    columns: list[str] | None = None,
) -> pd.Series:
    """Compute standardized mean shifts against saved reference_stats.json without raw training data."""
    stats_map = reference_stats.get(section, {})
    if not stats_map or incoming.empty:
        return pd.Series(dtype="float64", name="z_shift")

    work = _add_prediction_spreads(incoming) if section == "predictions" else incoming
    target_cols = columns if columns is not None else list(stats_map.keys())

    shifts: dict[str, float] = {}
    for col in target_cols:
        if col not in stats_map or col not in work.columns:
            continue
        ref_mean = float(stats_map[col].get("mean", float("nan")))
        ref_std = float(stats_map[col].get("std", 0.0))
        inc_vals = pd.to_numeric(work[col], errors="coerce").dropna()
        if not np.isfinite(ref_mean) or inc_vals.empty:
            continue
        inc_mean = float(inc_vals.mean())
        if not np.isfinite(ref_std) or ref_std <= 1e-12:
            # Skip constant reference features unless they actually changed.
            if abs(inc_mean - ref_mean) <= 1e-12:
                shifts[col] = 0.0
            else:
                shifts[col] = float(np.sign(inc_mean - ref_mean) * 3.0)
        else:
            shifts[col] = float((inc_mean - ref_mean) / ref_std)

    series = pd.Series(shifts, dtype="float64", name="z_shift")
    if series.empty:
        return series
    return series.sort_values(key=lambda s: s.abs(), ascending=False)


def prediction_drift_report(
    reference_preds: pd.DataFrame,
    incoming_preds: pd.DataFrame,
) -> pd.Series:
    """Compare incoming predicted quantile levels and uncertainty spread against reference batch."""
    ref_e = _add_prediction_spreads(reference_preds)
    inc_e = _add_prediction_spreads(incoming_preds)
    return drift_report(ref_e, inc_e, columns=PREDICTION_MONITOR_COLS)


def data_health_report(
    trips_df: pd.DataFrame,
    hourly_df: pd.DataFrame | None = None,
    weather_df: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Compute label-free ingestion and telemetry health indicators."""
    ref_now = now_utc or datetime.now(UTC)
    health: dict[str, Any] = {
        "evaluated_at_utc": ref_now.isoformat(),
        "n_trips": len(trips_df),
        "latest_departure_utc": None,
        "hours_since_last_trip": float("nan"),
        "pct_gap_gt_250s": float("nan"),
        "null_trip_id_pct": float("nan"),
        "mean_coverage_rate": float("nan"),
        "fc_weather_missing_pct": float("nan"),
    }

    if not trips_df.empty:
        dep = pd.to_datetime(trips_df["departure_utc"], utc=True)
        latest = dep.max()
        health["latest_departure_utc"] = latest.isoformat()
        health["hours_since_last_trip"] = float((pd.Timestamp(ref_now) - latest).total_seconds() / 3600.0)
        if "max_gap_sec" in trips_df.columns:
            health["pct_gap_gt_250s"] = float(100.0 * (trips_df["max_gap_sec"] > 250.0).mean())
        if "trip_id_was_null" in trips_df.columns:
            health["null_trip_id_pct"] = float(100.0 * trips_df["trip_id_was_null"].astype(bool).mean())

    if hourly_df is not None and not hourly_df.empty:
        active = hourly_df[hourly_df["scheduled_trips_in_hour"] > 0]
        if not active.empty and "coverage_rate" in active.columns:
            health["mean_coverage_rate"] = float(active["coverage_rate"].dropna().mean())

    if weather_df is not None and not weather_df.empty:
        if "fc_1h_temperature_2m" in weather_df.columns:
            health["fc_weather_missing_pct"] = float(
                100.0 * weather_df["fc_1h_temperature_2m"].isna().mean()
            )
        elif "fc_temperature_2m" in weather_df.columns:
            health["fc_weather_missing_pct"] = float(
                100.0 * weather_df["fc_temperature_2m"].isna().mean()
            )

    return health
