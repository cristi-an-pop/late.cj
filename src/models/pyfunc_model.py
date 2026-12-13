from __future__ import annotations

from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd

from src.constants import DEFAULT_GTFS_BY_CORRIDOR
from src.eval.metrics import QUANTILE_COLS, enforce_quantile_monotonicity
from src.features.build_features import CORRIDOR_CATEGORIES, FEATURE_COLUMNS
from src.models.lgbm_quantile import QuantileLightGBMForecaster

FEATURE_RANGE_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("horizon_h", 1.0, 24.0),
    ("hour_local", 0.0, 23.0),
    ("dow_local", 0.0, 6.0),
    ("fc_precipitation_probability", 0.0, 100.0),
)
NON_NEGATIVE_FEATURES: tuple[str, ...] = (
    "t_gtfs_sec",
    "corridor_distance_km",
    "scheduled_trips_in_hour",
)


class LateCJForecaster(mlflow.pyfunc.PythonModel):
    """MLflow pyfunc wrapper packaging QuantileLightGBMForecaster + schema/monotonicity guards."""

    def __init__(
        self,
        forecaster: QuantileLightGBMForecaster,
        feature_columns: list[str] | None = None,
        corridor_gtfs_map: dict[str, float] | None = None,
    ) -> None:
        self.forecaster = forecaster
        self.feature_columns = list(feature_columns or FEATURE_COLUMNS)
        self.corridor_gtfs_map = dict(corridor_gtfs_map or DEFAULT_GTFS_BY_CORRIDOR)
        self.fallback_gtfs_sec = float(np.median(list(self.corridor_gtfs_map.values())))

    def _coerce_numeric_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = np.nan
            try:
                df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid non-numeric value in feature column {col!r}") from exc
            if np.isinf(df[col].to_numpy(dtype=np.float64)).any():
                raise ValueError(f"Non-finite (inf/-inf) value in feature column {col!r}")
        return df

    @staticmethod
    def _validate_domain_ranges(df: pd.DataFrame) -> None:
        for col, lo, hi in FEATURE_RANGE_BOUNDS:
            vals = df[col].dropna()
            if not vals.empty and ((vals < lo).any() or (vals > hi).any()):
                raise ValueError(
                    f"Feature column {col!r} contains out-of-range values outside [{lo}, {hi}]"
                )
        for col in NON_NEGATIVE_FEATURES:
            vals = df[col].dropna()
            if not vals.empty and (vals < 0.0).any():
                raise ValueError(f"Feature column {col!r} must be non-negative")

    def _repair_degraded_features(self, df: pd.DataFrame) -> pd.DataFrame:
        bad_gtfs = df["t_gtfs_sec"].isna() | (df["t_gtfs_sec"] == 0.0)
        if bad_gtfs.any():
            code_to_gtfs = {
                float(i): self.corridor_gtfs_map.get(cid, self.fallback_gtfs_sec)
                for i, cid in enumerate(CORRIDOR_CATEGORIES)
            }
            repaired = df["corridor_cat"].map(code_to_gtfs).fillna(self.fallback_gtfs_sec)
            df.loc[bad_gtfs, "t_gtfs_sec"] = repaired.loc[bad_gtfs].astype("float64")

        missing_wx = df["fc_temperature_2m"].isna()
        if missing_wx.any():
            df.loc[missing_wx, "fc_weather_missing"] = 1.0

        has_hr = df["hour_local"].notna()
        if has_hr.any():
            hr = np.mod(df["hour_local"].to_numpy(dtype=np.float64), 24.0)
            need_sin = df["hour_sin"].isna() & has_hr
            need_cos = df["hour_cos"].isna() & has_hr
            if need_sin.any():
                df.loc[need_sin, "hour_sin"] = np.sin(2.0 * np.pi * hr[need_sin] / 24.0)
            if need_cos.any():
                df.loc[need_cos, "hour_cos"] = np.cos(2.0 * np.pi * hr[need_cos] / 24.0)
        return df

    def _prepare_features(self, model_input: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(model_input, pd.DataFrame):
            raise TypeError(f"Expected pandas.DataFrame input, got {type(model_input).__name__}")
        df = self._coerce_numeric_features(model_input.copy())
        self._validate_domain_ranges(df)
        return self._repair_degraded_features(df)[self.feature_columns]

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Predict strictly positive monotonic travel-time quantiles (q10..q90) in seconds."""
        del context, params
        if isinstance(model_input, pd.DataFrame) and model_input.empty:
            return pd.DataFrame({col: pd.Series(dtype="float64") for col in QUANTILE_COLS})
        X = self._prepare_features(model_input)
        preds = self.forecaster.predict_from_features(X)
        return enforce_quantile_monotonicity(preds[QUANTILE_COLS], QUANTILE_COLS, min_sec=60.0)
