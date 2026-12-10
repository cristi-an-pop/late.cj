from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.gtfs_schedule import GTFSSchedule
from src.eval.metrics import QUANTILE_COLS, QUANTILES, enforce_quantile_monotonicity
from src.features.build_features import (
    FEATURE_COLUMNS,
    build_inference_table_at_cutoff,
    build_training_table_at_cutoff,
)

DEFAULT_LGB_PARAMS: dict[str, Any] = {
    "n_estimators": 120,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 10,
    "min_data_in_bin": 3,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": 1,
}


class QuantileLightGBMForecaster:
    """Global multi-quantile LightGBM forecaster supporting raw vs. GTFS-residual targets."""

    def __init__(
        self,
        target_mode: Literal["residual", "raw"] = "residual",
        granularity: Literal["trip", "hourly"] = "trip",
        quantiles: list[float] | None = None,
        lgb_params: dict[str, Any] | None = None,
        feature_columns: list[str] | None = None,
    ) -> None:
        if target_mode not in ("residual", "raw"):
            raise ValueError(f"Unsupported target_mode: {target_mode!r}")
        if granularity not in ("trip", "hourly"):
            raise ValueError(f"Unsupported granularity: {granularity!r}")
        self.target_mode = target_mode
        self.granularity = granularity
        self.quantiles = list(quantiles or QUANTILES)
        self.lgb_params = {**DEFAULT_LGB_PARAMS, **(lgb_params or {})}
        self.feature_columns = list(feature_columns or FEATURE_COLUMNS)
        self.models: dict[float, lgb.LGBMRegressor] = {}
        self.fallback_quantiles_: dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame) -> QuantileLightGBMForecaster:
        """Fit one quantile LightGBM model per alpha on the feature table."""
        if train_df.empty:
            raise ValueError("Cannot fit QuantileLightGBMForecaster on an empty training table")

        X = train_df[self.feature_columns].astype("float64")
        target_col = "y_delay_sec" if self.target_mode == "residual" else "y_actual_sec"
        y = train_df[target_col].to_numpy(dtype=np.float64)
        sample_weight = (
            train_df["sample_weight"].to_numpy(dtype=np.float64)
            if "sample_weight" in train_df.columns
            else None
        )

        # Keep fallback quantiles in case of ultra-small training slices.
        y_actual = train_df["y_actual_sec"].to_numpy(dtype=np.float64)
        for q, col in zip(self.quantiles, QUANTILE_COLS, strict=True):
            self.fallback_quantiles_[col] = float(np.quantile(y_actual, q))

        params = dict(self.lgb_params)
        params["min_child_samples"] = min(
            int(params["min_child_samples"]),
            max(2, len(X) // 4),
        )

        self.models = {}
        for q in self.quantiles:
            reg = lgb.LGBMRegressor(objective="quantile", alpha=float(q), **params)
            reg.fit(X, y, sample_weight=sample_weight)
            self.models[float(q)] = reg
        return self

    def predict_from_features(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        """Predict monotonic travel-time quantiles (seconds) from a feature DataFrame."""
        if not self.models:
            raise RuntimeError("QuantileLightGBMForecaster must be fitted before predict")

        X = feat_df[self.feature_columns].astype("float64")
        out = pd.DataFrame(index=feat_df.index)
        for col in ("corridor_id", "target_hour_utc", "horizon_h"):
            if col in feat_df.columns:
                out[col] = feat_df[col]

        gtfs = (
            feat_df["t_gtfs_sec"].to_numpy(dtype=np.float64)
            if "t_gtfs_sec" in feat_df.columns
            else np.zeros(len(feat_df), dtype=np.float64)
        )

        for q, col in zip(self.quantiles, QUANTILE_COLS, strict=True):
            pred = self.models[float(q)].predict(X).astype(np.float64)
            if self.target_mode == "residual":
                pred = pred + gtfs
            out[col] = pred

        return enforce_quantile_monotonicity(out, QUANTILE_COLS)


def make_lgbm_forecast_fn(
    weather_hourly_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    raw_forecasts_df: pd.DataFrame | None = None,
    calendar_df: pd.DataFrame | None = None,
    target_mode: Literal["residual", "raw"] = "residual",
    granularity: Literal["trip", "hourly"] = "trip",
    lgb_params: dict[str, Any] | None = None,
) -> Callable[[pd.Timestamp, int, pd.DataFrame, pd.DataFrame], pd.DataFrame]:
    """Create a rolling-cutoff ForecastFn that trains & predicts strictly at each cutoff_utc."""

    def _forecast_fn(
        cutoff_utc: pd.Timestamp,
        horizon_hours: int,
        hist_trips: pd.DataFrame,
        hist_hourly: pd.DataFrame,
    ) -> pd.DataFrame:
        del hist_hourly
        train_df = build_training_table_at_cutoff(
            cutoff_utc=cutoff_utc,
            trips_df=hist_trips,
            weather_hourly_df=weather_hourly_df,
            schedule=schedule,
            cfg=cfg,
            horizon_hours=horizon_hours,
            raw_forecasts_df=raw_forecasts_df,
            calendar_df=calendar_df,
            granularity=granularity,
        )
        inf_df = build_inference_table_at_cutoff(
            cutoff_utc=cutoff_utc,
            horizon_hours=horizon_hours,
            trips_history_df=hist_trips,
            weather_hourly_df=weather_hourly_df,
            schedule=schedule,
            cfg=cfg,
            raw_forecasts_df=raw_forecasts_df,
            calendar_df=calendar_df,
        )
        if train_df.empty or len(train_df) < 8:
            for col in QUANTILE_COLS:
                inf_df[col] = inf_df["t_gtfs_sec"].astype("float64")
            return enforce_quantile_monotonicity(
                inf_df[["corridor_id", "target_hour_utc", "horizon_h", *QUANTILE_COLS]]
            )

        model = QuantileLightGBMForecaster(
            target_mode=target_mode,
            granularity=granularity,
            lgb_params=lgb_params,
        ).fit(train_df)
        return model.predict_from_features(inf_df)

    return _forecast_fn
