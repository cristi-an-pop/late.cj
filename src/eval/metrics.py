from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES: list[float] = [0.1, 0.25, 0.5, 0.75, 0.8, 0.9]
QUANTILE_COLS: list[str] = ["q10", "q25", "q50", "q75", "q80", "q90"]
QUANTILE_TO_COL: dict[float, str] = dict(zip(QUANTILES, QUANTILE_COLS, strict=True))


def _valid_pair(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def pinball_loss(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series, tau: float) -> float:
    """Pinball (quantile) loss at level tau in (0, 1)."""
    yt, yp = _valid_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    err = yt - yp
    return float(np.mean(np.maximum(tau * err, (tau - 1.0) * err)))


def mae(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Mean Absolute Error."""
    yt, yp = _valid_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Root Mean Squared Error."""
    yt, yp = _valid_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def p90_abs_error(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """90th percentile of absolute error |y_true - y_pred|."""
    yt, yp = _valid_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.percentile(np.abs(yt - yp), 90))


def wpe(y_pred: np.ndarray | pd.Series, y_true: np.ndarray | pd.Series) -> float:
    """Weighted Percentage Error (signed bias): sum(forecast - actual) / sum(actual)."""
    yt, yp = _valid_pair(y_true, y_pred)
    denom = float(np.sum(yt))
    if len(yt) == 0 or denom == 0.0:
        return float("nan")
    return float(np.sum(yp - yt) / denom)


def mase(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series, scale: float | None) -> float:
    """Mean Absolute Scaled Error relative to a precomputed in-sample naive scale."""
    if scale is None or not np.isfinite(scale) or scale <= 0.0:
        return float("nan")
    val = mae(y_true, y_pred)
    return float(val / scale) if np.isfinite(val) else float("nan")


def late_arrival_rate(y_true: np.ndarray | pd.Series, y_pred_q: np.ndarray | pd.Series) -> float:
    """Fraction of arrivals exceeding the recommended quantile budget (y_true > y_pred_q)."""
    yt, yp = _valid_pair(y_true, y_pred_q)
    if len(yt) == 0:
        return float("nan")
    return float(np.mean(yt > yp))


def enforce_quantile_monotonicity(
    pred_df: pd.DataFrame,
    quantile_cols: list[str] | None = None,
    min_sec: float = 60.0,
) -> pd.DataFrame:
    """Clip predicted travel times >= min_sec and sort row-wise so q10 <= ... <= q90."""
    cols = quantile_cols or QUANTILE_COLS
    out = pred_df.copy()
    arr = out[cols].to_numpy(dtype=np.float64)
    arr = np.maximum(arr, min_sec)
    arr = np.sort(arr, axis=1)
    for i, col in enumerate(cols):
        out[col] = arr[:, i]
    return out


def compute_mase_scale(hist_hourly: pd.DataFrame, hist_trips: pd.DataFrame | None = None) -> float:
    """Compute causal MASE denominator from 24h seasonal-naive MAE on training history."""
    if not hist_hourly.empty:
        obs = hist_hourly[hist_hourly["t_actual_sec_median"].notna()].copy()
        if not obs.empty:
            obs["hour_utc"] = pd.to_datetime(obs["hour_utc"], utc=True)
            obs = obs.sort_values(["corridor_id", "hour_utc"])
            lookup = obs.set_index(["corridor_id", "hour_utc"])["t_actual_sec_median"]
            diffs = []
            for cid, h_utc, val in zip(obs["corridor_id"], obs["hour_utc"], obs["t_actual_sec_median"], strict=True):
                prev_h = h_utc - pd.Timedelta(hours=24)
                if (cid, prev_h) in lookup.index:
                    diffs.append(abs(float(val) - float(lookup.loc[(cid, prev_h)])))
            if diffs:
                return float(np.mean(diffs))

    # Fallback when history spans < 24h: in-sample corridor-median MAE.
    if hist_trips is not None and not hist_trips.empty:
        meds = hist_trips.groupby("corridor_id")["t_actual_sec"].transform("median")
        val = float(np.mean(np.abs(hist_trips["t_actual_sec"] - meds)))
        if val > 0.0:
            return val
    if not hist_hourly.empty:
        obs = hist_hourly[hist_hourly["t_actual_sec_median"].notna()]
        if not obs.empty:
            meds = obs.groupby("corridor_id")["t_actual_sec_median"].transform("median")
            val = float(np.mean(np.abs(obs["t_actual_sec_median"] - meds)))
            if val > 0.0:
                return val
    return float("nan")


def evaluate_predictions(
    eval_df: pd.DataFrame,
    target_col: str = "y_actual_sec",
    rush_col: str = "is_rush_hour_exact",
    scale: float | None = None,
) -> dict[str, float]:
    """Compute all client-aligned metrics overall and sliced by weekday rush hour."""
    if eval_df.empty:
        return {
            "n_rows": 0.0,
            "pinball_p75": float("nan"),
            "pinball_p80": float("nan"),
            "pinball_p50": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "p90_abs_error": float("nan"),
            "wpe": float("nan"),
            "mase": float("nan"),
            "late_rate_p75": float("nan"),
            "late_rate_p80": float("nan"),
            "n_rush": 0.0,
            "pinball_p75_rush": float("nan"),
            "pinball_p80_rush": float("nan"),
            "mae_rush": float("nan"),
            "rmse_rush": float("nan"),
            "wpe_rush": float("nan"),
            "late_rate_p75_rush": float("nan"),
        }

    y = eval_df[target_col].to_numpy(dtype=np.float64)
    q50 = eval_df["q50"].to_numpy(dtype=np.float64)
    q75 = eval_df["q75"].to_numpy(dtype=np.float64)
    q80 = eval_df["q80"].to_numpy(dtype=np.float64)

    metrics: dict[str, float] = {
        "n_rows": float(len(eval_df)),
        "pinball_p75": pinball_loss(y, q75, 0.75),
        "pinball_p80": pinball_loss(y, q80, 0.80),
        "pinball_p50": pinball_loss(y, q50, 0.50),
        "mae": mae(y, q50),
        "rmse": rmse(y, q50),
        "p90_abs_error": p90_abs_error(y, q50),
        "wpe": wpe(q50, y),
        "mase": mase(y, q50, scale),
        "late_rate_p75": late_arrival_rate(y, q75),
        "late_rate_p80": late_arrival_rate(y, q80),
    }

    if rush_col in eval_df.columns:
        rush_mask = eval_df[rush_col].astype(bool).to_numpy()
    else:
        rush_mask = np.zeros(len(eval_df), dtype=bool)

    if rush_mask.any():
        yr = y[rush_mask]
        metrics["n_rush"] = float(rush_mask.sum())
        metrics["pinball_p75_rush"] = pinball_loss(yr, q75[rush_mask], 0.75)
        metrics["pinball_p80_rush"] = pinball_loss(yr, q80[rush_mask], 0.80)
        metrics["mae_rush"] = mae(yr, q50[rush_mask])
        metrics["rmse_rush"] = rmse(yr, q50[rush_mask])
        metrics["wpe_rush"] = wpe(q50[rush_mask], yr)
        metrics["late_rate_p75_rush"] = late_arrival_rate(yr, q75[rush_mask])
    else:
        metrics["n_rush"] = 0.0
        metrics["pinball_p75_rush"] = float("nan")
        metrics["pinball_p80_rush"] = float("nan")
        metrics["mae_rush"] = float("nan")
        metrics["rmse_rush"] = float("nan")
        metrics["wpe_rush"] = float("nan")
        metrics["late_rate_p75_rush"] = float("nan")

    return metrics
