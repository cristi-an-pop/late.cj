from __future__ import annotations

from typing import Any

import mlflow.pyfunc
import numpy as np
import pandas as pd

from src.eval.metrics import QUANTILE_COLS, enforce_quantile_monotonicity
from src.features.build_features import CORRIDOR_CATEGORIES, FEATURE_COLUMNS
from src.models.lgbm_quantile import QuantileLightGBMForecaster

DEFAULT_GTFS_BY_CORRIDOR: dict[str, float] = {
    "line_25": 2040.0,
    "line_35": 1200.0,
    "line_24B": 960.0,
    "tram_102": 1620.0,
}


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

    def _prepare_features(self, model_input: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(model_input, pd.DataFrame):
            raise TypeError(f"Expected pandas.DataFrame input, got {type(model_input).__name__}")
        df = model_input.copy()

        # Fill missing optional feature columns safely so degraded serving rows still predict.
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = np.nan

        for col in self.feature_columns:
            try:
                df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid non-numeric value in feature column {col!r}") from exc

        # Repair missing t_gtfs_sec using corridor code or global GTFS median.
        if df["t_gtfs_sec"].isna().any() or (df["t_gtfs_sec"] <= 0.0).any():
            code_to_gtfs = {
                float(i): self.corridor_gtfs_map.get(cid, self.fallback_gtfs_sec)
                for i, cid in enumerate(CORRIDOR_CATEGORIES)
            }
            repaired = df["corridor_cat"].map(code_to_gtfs).fillna(self.fallback_gtfs_sec)
            bad_mask = df["t_gtfs_sec"].isna() | (df["t_gtfs_sec"] <= 0.0)
            df.loc[bad_mask, "t_gtfs_sec"] = repaired.loc[bad_mask].astype("float64")

        # Mark fc_weather_missing if forecast temperature is NaN.
        if df["fc_temperature_2m"].isna().any():
            df.loc[df["fc_temperature_2m"].isna(), "fc_weather_missing"] = 1.0

        # Repair missing cyclical hour encodings when hour_local is available.
        if df["hour_local"].notna().any():
            hr = np.mod(df["hour_local"].to_numpy(dtype=np.float64), 24.0)
            need_sin = df["hour_sin"].isna() & df["hour_local"].notna()
            need_cos = df["hour_cos"].isna() & df["hour_local"].notna()
            if need_sin.any():
                df.loc[need_sin, "hour_sin"] = np.sin(2.0 * np.pi * hr[need_sin] / 24.0)
            if need_cos.any():
                df.loc[need_cos, "hour_cos"] = np.cos(2.0 * np.pi * hr[need_cos] / 24.0)

        return df[self.feature_columns]

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Predict strictly positive monotonic travel-time quantiles (q10..q90) in seconds."""
        del context, params
        X = self._prepare_features(model_input)
        preds = self.forecaster.predict_from_features(X)
        return enforce_quantile_monotonicity(preds[QUANTILE_COLS], QUANTILE_COLS, min_sec=60.0)
