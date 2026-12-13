from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from src.constants import agency_timezone
from src.data.gtfs_schedule import GTFSSchedule
from src.eval.metrics import QUANTILE_COLS, QUANTILES, enforce_quantile_monotonicity
from src.features.calendar import add_calendar_features, load_cluj_calendar
from src.features.weather_align import align_weather_for_pairs

try:
    from chronos import Chronos2Pipeline

    CHRONOS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in lightweight CI/serving envs
    Chronos2Pipeline = None  # type: ignore[assignment]
    CHRONOS_AVAILABLE = False

_PIPELINE_CACHE: dict[str, Any] = {}

CHRONOS_COVARIATES = [
    "fc_temperature_2m",
    "fc_precipitation",
    "fc_snowfall",
    "is_rush_hour",
    "is_weekend",
    "is_christmas_fair_peak",
    "scheduled_trips_in_hour",
]


def get_chronos_pipeline(
    model_id: str = "amazon/chronos-2",
    device_map: str = "cpu",
) -> Any:
    """Load and cache the pretrained Chronos-2 pipeline on CPU."""
    if not CHRONOS_AVAILABLE or Chronos2Pipeline is None:
        raise ImportError(
            "chronos-forecasting is not installed. Install with `uv sync --extra foundation` "
            "or pass `--skip-chronos`."
        )
    key = f"{model_id}:{device_map}"
    if key not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[key] = Chronos2Pipeline.from_pretrained(model_id, device_map=device_map)
    return _PIPELINE_CACHE[key]


def _extract_quantile_column(pred_df: pd.DataFrame, q: float) -> np.ndarray:
    for candidate in (q, str(q), f"{q:.2f}".rstrip("0").rstrip(".")):
        if candidate in pred_df.columns:
            return pred_df[candidate].to_numpy(dtype=np.float64)
    if abs(q - 0.5) < 1e-9 and "predictions" in pred_df.columns:
        return pred_df["predictions"].to_numpy(dtype=np.float64)
    raise KeyError(f"Quantile {q!r} not found in Chronos-2 output columns: {list(pred_df.columns)}")


def _compute_causal_within_hour_offsets(
    hist_trips: pd.DataFrame,
    hist_hourly: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """Compute training-only empirical offset between trip quantiles and hourly median."""
    offsets: dict[str, dict[str, float]] = {}
    if hist_trips.empty or hist_hourly.empty:
        return offsets
    obs = hist_hourly[hist_hourly["t_actual_sec_median"].notna()][
        ["corridor_id", "hour_utc", "t_actual_sec_median"]
    ].copy()
    if obs.empty:
        return offsets
    obs["hour_utc"] = pd.to_datetime(obs["hour_utc"], utc=True).dt.floor("h")

    ht = hist_trips.copy()
    ht["hour_utc"] = pd.to_datetime(ht["departure_utc"], utc=True).dt.floor("h")
    merged = ht.merge(obs, on=["corridor_id", "hour_utc"], how="inner")
    if merged.empty:
        return offsets
    merged["within_hr_resid"] = merged["t_actual_sec"] - merged["t_actual_sec_median"]

    for cid, grp in merged.groupby("corridor_id"):
        vals = grp["within_hr_resid"].to_numpy(dtype=np.float64)
        qs = np.quantile(vals, QUANTILES)
        q50 = float(qs[QUANTILES.index(0.5)])
        offsets[str(cid)] = {
            col: float(val - q50) for col, val in zip(QUANTILE_COLS, qs, strict=True)
        }
    return offsets


def _build_chronos_frames(
    cutoff_utc: pd.Timestamp,
    horizon_hours: int,
    hist_hourly: pd.DataFrame,
    weather_hourly_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    raw_forecasts_df: pd.DataFrame | None = None,
    calendar_df: pd.DataFrame | None = None,
    use_covariates: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str]]:
    """Construct Chronos-2 context_df and optional future_df on a regular 1h grid."""
    obs = hist_hourly[hist_hourly["t_actual_sec_median"].notna()].copy()
    if obs.empty:
        return pd.DataFrame(), None, []

    obs["hour_utc"] = pd.to_datetime(obs["hour_utc"], utc=True).dt.floor("h")
    min_hour = obs["hour_utc"].min()
    max_hist_hour = cutoff_utc - pd.Timedelta(hours=1)
    if max_hist_hour < min_hour:
        return pd.DataFrame(), None, []

    context_hours = pd.date_range(min_hour, max_hist_hour, freq="1h", tz="UTC")
    future_hours = pd.date_range(
        cutoff_utc, cutoff_utc + pd.Timedelta(hours=horizon_hours - 1), freq="1h", tz="UTC"
    )

    obs_map = {
        (str(r.corridor_id), pd.Timestamp(r.hour_utc)): float(r.t_actual_sec_median)
        for r in obs.itertuples(index=False)
    }

    # Include only corridors with >= 3 observed hours in context; others fall back cleanly.
    eligible_corridors = [
        cid for cid in schedule.corridors if sum((cid, h) in obs_map for h in context_hours) >= 3
    ]
    if not eligible_corridors:
        return pd.DataFrame(), None, []

    ctx_rows = [
        {
            "item_id": cid,
            "corridor_id": cid,
            "hour_utc": h,
            "target": obs_map.get((cid, h), np.nan),
        }
        for cid in eligible_corridors
        for h in context_hours
    ]
    ctx_df = pd.DataFrame(ctx_rows)

    if not use_covariates:
        ctx_out = pd.DataFrame(
            {
                "item_id": ctx_df["item_id"],
                "timestamp": ctx_df["hour_utc"].dt.tz_localize(None),
                "target": ctx_df["target"].astype("float64"),
            }
        )
        return ctx_out, None, eligible_corridors

    cal = calendar_df if calendar_df is not None else load_cluj_calendar()
    tz_name = agency_timezone(cfg)

    # Context covariates: observed weather known <= cutoff_utc - 1h + calendar/GTFS.
    ctx_df = add_calendar_features(ctx_df, ts_col="hour_utc", tz_name=tz_name, calendar_df=cal)
    ctx_df["scheduled_trips_in_hour"] = [
        float(schedule.scheduled_trips_in_local_hour(cid, svc, int(hr)))
        for cid, svc, hr in zip(
            ctx_df["corridor_id"], ctx_df["service_id"], ctx_df["hour_local"], strict=True
        )
    ]

    wh = weather_hourly_df.copy()
    if not wh.empty:
        wh["hour_utc"] = pd.to_datetime(wh["hour_utc"], utc=True).dt.floor("h")
        wh = wh.drop_duplicates("hour_utc", keep="last")[
            ["hour_utc", "temperature_2m", "precipitation", "snowfall"]
        ]
        ctx_df = ctx_df.merge(wh, on="hour_utc", how="left")
    else:
        ctx_df["temperature_2m"] = np.nan
        ctx_df["precipitation"] = np.nan
        ctx_df["snowfall"] = np.nan

    ctx_df["fc_temperature_2m"] = (
        ctx_df.groupby("item_id")["temperature_2m"].ffill().bfill().fillna(0.0).astype("float64")
    )
    ctx_df["fc_precipitation"] = ctx_df["precipitation"].fillna(0.0).astype("float64")
    ctx_df["fc_snowfall"] = ctx_df["snowfall"].fillna(0.0).astype("float64")

    # Future covariates: strictly origin-issued weather forecasts at origin_utc = cutoff_utc.
    fut_rows = [
        {
            "item_id": cid,
            "corridor_id": cid,
            "origin_utc": cutoff_utc,
            "target_hour_utc": h,
            "horizon_h": float(i + 1),
        }
        for cid in eligible_corridors
        for i, h in enumerate(future_hours)
    ]
    fut_df = pd.DataFrame(fut_rows)
    fut_df = add_calendar_features(fut_df, ts_col="target_hour_utc", tz_name=tz_name, calendar_df=cal)
    fut_df["scheduled_trips_in_hour"] = [
        float(schedule.scheduled_trips_in_local_hour(cid, svc, int(hr)))
        for cid, svc, hr in zip(
            fut_df["corridor_id"], fut_df["service_id"], fut_df["hour_local"], strict=True
        )
    ]
    fut_df = align_weather_for_pairs(fut_df, weather_hourly_df, raw_forecasts_df=raw_forecasts_df)
    last_temp = float(ctx_df["fc_temperature_2m"].iloc[-1])
    fut_df["fc_temperature_2m"] = fut_df["fc_temperature_2m"].fillna(last_temp).astype("float64")
    fut_df["fc_precipitation"] = fut_df["fc_precipitation"].fillna(0.0).astype("float64")
    fut_df["fc_snowfall"] = fut_df["fc_snowfall"].fillna(0.0).astype("float64")

    ctx_out = pd.DataFrame(
        {
            "item_id": ctx_df["item_id"],
            "timestamp": ctx_df["hour_utc"].dt.tz_localize(None),
            "target": ctx_df["target"].astype("float64"),
            **{c: ctx_df[c].astype("float64") for c in CHRONOS_COVARIATES},
        }
    )
    fut_out = pd.DataFrame(
        {
            "item_id": fut_df["item_id"],
            "timestamp": fut_df["target_hour_utc"].dt.tz_localize(None),
            **{c: fut_df[c].astype("float64") for c in CHRONOS_COVARIATES},
        }
    )
    return ctx_out, fut_out, eligible_corridors


def make_chronos_forecast_fn(
    weather_hourly_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    raw_forecasts_df: pd.DataFrame | None = None,
    calendar_df: pd.DataFrame | None = None,
    use_covariates: bool = True,
    cross_learning: bool = False,
    calibrate_trip_spread: bool = False,
    model_id: str = "amazon/chronos-2",
    pred_cache: dict[tuple[Any, ...], dict[tuple[str, pd.Timestamp], dict[str, float]]] | None = None,
) -> Callable[[pd.Timestamp, int, pd.DataFrame, pd.DataFrame], pd.DataFrame]:
    """Create a zero-shot Chronos-2 rolling ForecastFn with optional covariates & cross-learning."""

    def _forecast_fn(
        cutoff_utc: pd.Timestamp,
        horizon_hours: int,
        hist_trips: pd.DataFrame,
        hist_hourly: pd.DataFrame,
    ) -> pd.DataFrame:
        cache_key = (pd.Timestamp(cutoff_utc), int(horizon_hours), bool(use_covariates), bool(cross_learning))
        if pred_cache is not None and cache_key in pred_cache:
            pred_map = pred_cache[cache_key]
        else:
            ctx_df, fut_df, eligible = _build_chronos_frames(
                cutoff_utc=cutoff_utc,
                horizon_hours=horizon_hours,
                hist_hourly=hist_hourly,
                weather_hourly_df=weather_hourly_df,
                schedule=schedule,
                cfg=cfg,
                raw_forecasts_df=raw_forecasts_df,
                calendar_df=calendar_df,
                use_covariates=use_covariates,
            )

            pred_map = {}
            if eligible and not ctx_df.empty:
                pipeline = get_chronos_pipeline(model_id=model_id, device_map="cpu")
                raw_pred = pipeline.predict_df(
                    ctx_df,
                    future_df=fut_df,
                    prediction_length=horizon_hours,
                    quantile_levels=QUANTILES,
                    cross_learning=cross_learning,
                    batch_size=32,
                )
                raw_pred = raw_pred.sort_values(["item_id", "timestamp"]).reset_index(drop=True)
                q_arrays = {
                    col: _extract_quantile_column(raw_pred, q)
                    for q, col in zip(QUANTILES, QUANTILE_COLS, strict=True)
                }
                for i, row in enumerate(raw_pred.itertuples(index=False)):
                    cid = str(row.item_id)
                    t_utc = pd.Timestamp(row.timestamp).tz_localize("UTC")
                    pred_map[(cid, t_utc)] = {col: float(q_arrays[col][i]) for col in QUANTILE_COLS}
            if pred_cache is not None:
                pred_cache[cache_key] = pred_map

        fallback_rows: list[dict[str, object]] = []

        offsets = (
            _compute_causal_within_hour_offsets(hist_trips, hist_hourly)
            if calibrate_trip_spread
            else {}
        )

        zero_offsets = dict.fromkeys(QUANTILE_COLS, 0.0)
        for cid in schedule.corridors:
            cid_off = offsets.get(cid, zero_offsets)
            for h in range(1, horizon_hours + 1):
                t_utc = cutoff_utc + pd.Timedelta(hours=h - 1)
                if (cid, t_utc) in pred_map:
                    q_dict = {col: pred_map[(cid, t_utc)][col] + cid_off[col] for col in QUANTILE_COLS}
                else:
                    gtfs = float(schedule.lookup_gtfs_duration(cid, t_utc.to_pydatetime()))
                    q_dict = dict.fromkeys(QUANTILE_COLS, gtfs)
                fallback_rows.append(
                    {
                        "corridor_id": cid,
                        "target_hour_utc": t_utc,
                        "horizon_h": float(h),
                        **q_dict,
                    }
                )

        return enforce_quantile_monotonicity(pd.DataFrame(fallback_rows))

    return _forecast_fn
