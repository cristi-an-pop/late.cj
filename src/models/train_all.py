from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException

from src.data.build_dataset import build_dataset
from src.data.gtfs_schedule import GTFSSchedule, load_gtfs_schedule
from src.eval.metrics import QUANTILE_COLS
from src.eval.splits import generate_rolling_cutoffs, rolling_test
from src.features.build_features import (
    CLEAN_REAL_START_DATE,
    FEATURE_COLUMNS,
    build_inference_table_at_cutoff,
    build_training_table_at_cutoff,
    filter_clean_real,
)
from src.features.calendar import load_cluj_calendar
from src.features.weather_align import load_raw_forecast_shards
from src.ingest.config import DEFAULT_CONFIG_PATH, load_config
from src.models.baselines import (
    gtfs_timetable_forecast,
    historical_quantile_forecast,
    seasonal_naive_24h_forecast,
)
from src.models.chronos_wrapper import CHRONOS_AVAILABLE, make_chronos_forecast_fn
from src.models.lgbm_quantile import QuantileLightGBMForecaster, make_lgbm_forecast_fn
from src.models.pyfunc_model import LateCJForecaster
from src.registry.promote import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_TRACKING_URI,
    HEAD_TO_HEAD_METRIC,
    compute_promotion_noise,
    configure_mlflow,
    log_forecaster_run,
    log_run_metric_latest,
    promote_if_better,
)

logger = logging.getLogger(__name__)


def _prefixed_metrics(res: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in res["trip_overall"].items():
        out[f"trip_{k}"] = float(v)
    for k, v in res["hourly_overall"].items():
        out[f"hourly_{k}"] = float(v)
    return out


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    clean = df.copy()
    for col in clean.columns:
        if isinstance(clean[col].dtype, pd.DatetimeTZDtype):
            clean[col] = clean[col].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return json.loads(clean.to_json(orient="records"))


def _build_model_suite(
    weather_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    raw_forecasts_df: pd.DataFrame | None,
    calendar_df: pd.DataFrame,
    skip_chronos: bool,
) -> list[tuple[str, str, dict[str, Any], Any]]:
    suite: list[tuple[str, str, dict[str, Any], Any]] = [
        (
            "gtfs_timetable",
            "baseline",
            {"family": "baseline", "rule_type": "gtfs_static"},
            lambda c, h, ht, hh: gtfs_timetable_forecast(c, h, ht, hh, schedule),
        ),
        (
            "historical_quantiles",
            "baseline",
            {"family": "baseline", "grouping": "corridor_hour_weekend"},
            lambda c, h, ht, hh: historical_quantile_forecast(c, h, ht, hh, schedule),
        ),
        (
            "seasonal_naive_24h",
            "baseline",
            {"family": "baseline", "lag_hours": 24},
            lambda c, h, ht, hh: seasonal_naive_24h_forecast(c, h, ht, hh, schedule),
        ),
        (
            "lgbm_trip_residual",
            "lgbm",
            {"family": "lightgbm", "target_mode": "residual", "granularity": "trip"},
            make_lgbm_forecast_fn(
                weather_df,
                schedule,
                cfg,
                raw_forecasts_df=raw_forecasts_df,
                calendar_df=calendar_df,
                target_mode="residual",
                granularity="trip",
            ),
        ),
        (
            "lgbm_trip_raw",
            "lgbm",
            {"family": "lightgbm", "target_mode": "raw", "granularity": "trip"},
            make_lgbm_forecast_fn(
                weather_df,
                schedule,
                cfg,
                raw_forecasts_df=raw_forecasts_df,
                calendar_df=calendar_df,
                target_mode="raw",
                granularity="trip",
            ),
        ),
        (
            "lgbm_hourly_residual",
            "lgbm",
            {"family": "lightgbm", "target_mode": "residual", "granularity": "hourly"},
            make_lgbm_forecast_fn(
                weather_df,
                schedule,
                cfg,
                raw_forecasts_df=raw_forecasts_df,
                calendar_df=calendar_df,
                target_mode="residual",
                granularity="hourly",
            ),
        ),
    ]

    if not skip_chronos and CHRONOS_AVAILABLE:
        chronos_cache: dict[tuple[Any, ...], dict[tuple[str, pd.Timestamp], dict[str, float]]] = {}
        suite.extend(
            [
                (
                    "chronos_univariate",
                    "chronos",
                    {"family": "chronos-2", "covariates": False, "cross_learning": False},
                    make_chronos_forecast_fn(
                        weather_df,
                        schedule,
                        cfg,
                        raw_forecasts_df=raw_forecasts_df,
                        calendar_df=calendar_df,
                        use_covariates=False,
                        cross_learning=False,
                        pred_cache=chronos_cache,
                    ),
                ),
                (
                    "chronos_covariates",
                    "chronos",
                    {"family": "chronos-2", "covariates": True, "cross_learning": False},
                    make_chronos_forecast_fn(
                        weather_df,
                        schedule,
                        cfg,
                        raw_forecasts_df=raw_forecasts_df,
                        calendar_df=calendar_df,
                        use_covariates=True,
                        cross_learning=False,
                        pred_cache=chronos_cache,
                    ),
                ),
                (
                    "chronos_cross_learning",
                    "chronos",
                    {"family": "chronos-2", "covariates": True, "cross_learning": True},
                    make_chronos_forecast_fn(
                        weather_df,
                        schedule,
                        cfg,
                        raw_forecasts_df=raw_forecasts_df,
                        calendar_df=calendar_df,
                        use_covariates=True,
                        cross_learning=True,
                        pred_cache=chronos_cache,
                    ),
                ),
                (
                    "chronos_cross_learning_calibrated",
                    "chronos",
                    {
                        "family": "chronos-2",
                        "covariates": True,
                        "cross_learning": True,
                        "within_hour_calibrated": True,
                    },
                    make_chronos_forecast_fn(
                        weather_df,
                        schedule,
                        cfg,
                        raw_forecasts_df=raw_forecasts_df,
                        calendar_df=calendar_df,
                        use_covariates=True,
                        cross_learning=True,
                        calibrate_trip_spread=True,
                        pred_cache=chronos_cache,
                    ),
                ),
            ]
        )
    elif not skip_chronos and not CHRONOS_AVAILABLE:
        logger.warning("chronos-forecasting not installed; skipping Chronos-2 benchmarks.")

    return suite


def _load_source_frames(
    source: str,
    rule: str,
    data_dir: Path,
    cfg_path: Path,
    git_ref: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    trips_path = data_dir / f"trips_rule_{rule}.parquet"
    hourly_path = data_dir / f"hourly_series_rule_{rule}.parquet"
    weather_path = data_dir / "weather_hourly.parquet"

    if not (trips_path.exists() and hourly_path.exists() and weather_path.exists()):
        if source == "synthetic":
            build_dataset(source="synthetic", rule="both", output_dir=data_dir, cfg_path=cfg_path)
        else:
            raise FileNotFoundError(
                f"Missing processed Parquet files in {data_dir}. "
                f"Run `python -m src.data.build_dataset --source {source} --rule both` first."
            )

    trips_df = pd.read_parquet(trips_path)
    hourly_df = pd.read_parquet(hourly_path)
    weather_df = pd.read_parquet(weather_path)

    if source == "real":
        trips_df, hourly_df = filter_clean_real(trips_df, hourly_df, CLEAN_REAL_START_DATE)
        try:
            raw_fc_df = load_raw_forecast_shards(git_ref=git_ref)
        except (OSError, subprocess.SubprocessError, ValueError):
            raw_fc_df = None
    else:
        raw_fc_df = None

    return trips_df, hourly_df, weather_df, raw_fc_df


def _format_benchmark_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# Benchmark Results — `late.cj` ({summary['source']} · Rule {summary['primary_rule']})",
        "",
        f"- **Cutoffs (H={summary['horizon_hours']}h):** {len(summary['cutoffs'])} "
        f"({summary['cutoffs'][0]} -> {summary['cutoffs'][-1]})"
        if summary["cutoffs"]
        else "- **Cutoffs:** none",
        f"- **Clean Trips:** {summary['n_trips']} | **Observed Corridor-Hours:** {summary['n_observed_hours']}",
        "",
        "## 1. Trip-Level Primary Benchmark (Commuter Decision View, seconds)",
        "",
        "| Model | Pinball P75 | Pinball P80 | MAE | RMSE | P90 Err | WPE | MASE | Late@P75 | Rush Pinball P75 | Rush Late@P75 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, info in summary["models"].items():
        t = info["trip_overall"]
        lines.append(
            f"| `{name}` | {t['pinball_p75']:.1f} | {t['pinball_p80']:.1f} | {t['mae']:.1f} | "
            f"{t['rmse']:.1f} | {t['p90_abs_error']:.1f} | {t['wpe']:+.3f} | {t['mase']:.3f} | "
            f"{100*t['late_rate_p75']:.1f}% | {t['pinball_p75_rush']:.1f} | {100*t['late_rate_p75_rush']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Hourly-Median Secondary Benchmark (Native Time-Series Parity, seconds)",
            "",
            "| Model | Pinball P75 | Pinball P80 | MAE | RMSE | WPE | MASE | Late@P75 | Rush Pinball P75 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, info in summary["models"].items():
        h = info["hourly_overall"]
        lines.append(
            f"| `{name}` | {h['pinball_p75']:.1f} | {h['pinball_p80']:.1f} | {h['mae']:.1f} | "
            f"{h['rmse']:.1f} | {h['wpe']:+.3f} | {h['mase']:.3f} | "
            f"{100*h['late_rate_p75']:.1f}% | {h['pinball_p75_rush']:.1f} |"
        )

    if summary.get("horizon_24h"):
        lines.extend(
            [
                "",
                "## 3. Next-Day Horizon Check (H=24h)",
                "",
                "| Model | Trip Pinball P75 | Trip MAE | Hourly Pinball P75 | Hourly MAE |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, info in summary["horizon_24h"]["models"].items():
            t = info["trip_overall"]
            h = info["hourly_overall"]
            lines.append(
                f"| `{name}` | {t['pinball_p75']:.1f} | {t['mae']:.1f} | {h['pinball_p75']:.1f} | {h['mae']:.1f} |"
            )

    if summary.get("rule_sensitivity"):
        rs = summary["rule_sensitivity"]
        lines.extend(
            [
                "",
                "## 4. Rule B vs. Rule A Sensitivity Check",
                "",
                (
                    f"- **GTFS / Top Models on Rule A vs Rule B:** median |P75_B - P75_A| across paired forecasts: "
                    f"**{rs.get('median_abs_p75_diff_sec', float('nan')):.2f} s**"
                ),
                "",
                "| Model | Rule B Trip Pinball P75 | Rule A Trip Pinball P75 | Rule B Hourly Pinball P75 | Rule A Hourly Pinball P75 |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for m_name, pair in rs["models"].items():
            lines.append(
                f"| `{m_name}` | {pair['rule_B']['trip_pinball_p75']:.1f} | {pair['rule_A']['trip_pinball_p75']:.1f} | "
                f"{pair['rule_B']['hourly_pinball_p75']:.1f} | {pair['rule_A']['hourly_pinball_p75']:.1f} |"
            )

    if summary.get("champion_gate"):
        cg = summary["champion_gate"]
        lines.extend(
            [
                "",
                "## 5. MLflow Packaging & Champion Gate",
                "",
                f"- **Selected Deployable Model:** `{cg['deployable_model']}`",
                f"- **Noise Margin (`2 * std` across cutoffs):** `{cg['min_gain']:.2f} s`",
                f"- **Gate Result:** `promoted={cg['promoted']}` ({cg['reason']})",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def _run_horizon_24h_check(
    suite: list[tuple[str, str, dict[str, Any], Any]],
    trips_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    max_eval_days: int,
) -> dict[str, Any] | None:
    cutoffs_24 = generate_rolling_cutoffs(hourly_df, horizon_hours=24, max_eval_days=max_eval_days)
    if not cutoffs_24:
        return None
    sub_names = {"gtfs_timetable", "historical_quantiles", "lgbm_trip_residual", "chronos_cross_learning"}
    h24_models: dict[str, Any] = {}
    for name, _family, _params, fn in suite:
        if name in sub_names:
            res24 = rolling_test(fn, trips_df, hourly_df, cutoffs_24, horizon_hours=24)
            h24_models[name] = {
                "trip_overall": res24["trip_overall"],
                "hourly_overall": res24["hourly_overall"],
                "trip_by_horizon": _df_to_records(res24["trip_by_horizon"]),
                "hourly_by_horizon": _df_to_records(res24["hourly_by_horizon"]),
            }
    return {"cutoffs": [c.isoformat() for c in cutoffs_24], "models": h24_models}


def _run_rule_sensitivity(
    source: str,
    data_dir: Path,
    cfg_path: Path,
    git_ref: str,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    calendar_df: pd.DataFrame,
    cutoffs: list[pd.Timestamp],
    horizon_hours: int,
    skip_chronos: bool,
    models_out: dict[str, Any],
    lgbm_b_preds: pd.DataFrame | None,
) -> dict[str, Any]:
    trips_a, hourly_a, weather_a, raw_fc_a = _load_source_frames(
        source=source, rule="A", data_dir=data_dir, cfg_path=cfg_path, git_ref=git_ref
    )
    sens_suite = _build_model_suite(
        weather_df=weather_a,
        schedule=schedule,
        cfg=cfg,
        raw_forecasts_df=raw_fc_a,
        calendar_df=calendar_df,
        skip_chronos=skip_chronos,
    )
    sens_names = {"gtfs_timetable", "lgbm_trip_residual"}
    if not skip_chronos and CHRONOS_AVAILABLE:
        sens_names.add("chronos_cross_learning")

    sens_models: dict[str, Any] = {}
    lgbm_a_preds = None
    for name, _family, _params, fn in sens_suite:
        if name in sens_names:
            res_a = rolling_test(fn, trips_a, hourly_a, cutoffs, horizon_hours=horizon_hours)
            if name == "lgbm_trip_residual":
                lgbm_a_preds = res_a["predictions_hourly"]
            sens_models[name] = {
                "rule_B": {
                    "trip_pinball_p75": models_out[name]["trip_overall"]["pinball_p75"],
                    "hourly_pinball_p75": models_out[name]["hourly_overall"]["pinball_p75"],
                },
                "rule_A": {
                    "trip_pinball_p75": res_a["trip_overall"]["pinball_p75"],
                    "hourly_pinball_p75": res_a["hourly_overall"]["pinball_p75"],
                },
            }

    med_diff = float("nan")
    if lgbm_b_preds is not None and lgbm_a_preds is not None and not lgbm_b_preds.empty and not lgbm_a_preds.empty:
        pb = lgbm_b_preds[["corridor_id", "target_hour_utc", "q75"]].drop_duplicates(
            ["corridor_id", "target_hour_utc"]
        )
        pa = lgbm_a_preds[["corridor_id", "target_hour_utc", "q75"]].drop_duplicates(
            ["corridor_id", "target_hour_utc"]
        )
        joined = pb.merge(pa, on=["corridor_id", "target_hour_utc"], suffixes=("_b", "_a"))
        if not joined.empty:
            med_diff = float(np.median(np.abs(joined["q75_b"] - joined["q75_a"])))
    return {"median_abs_p75_diff_sec": med_diff, "models": sens_models}


def _evaluate_existing_champion_on_cutoffs(
    model_name: str,
    cutoffs: list[pd.Timestamp],
    trips_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    horizon_hours: int,
    raw_fc_df: pd.DataFrame | None,
    calendar_df: pd.DataFrame,
    client: mlflow.MlflowClient | None = None,
) -> dict[str, Any] | None:
    """Load the active @champion pyfunc model and score it on the exact candidate cutoffs."""
    c = client or mlflow.MlflowClient()
    try:
        champ_mv = c.get_model_version_by_alias(model_name, "champion")
    except MlflowException:
        return None

    try:
        champ_model = mlflow.pyfunc.load_model(f"models:/{model_name}@champion")

        def _champ_forecast_fn(
            cutoff_utc: pd.Timestamp,
            h_hours: int,
            hist_trips: pd.DataFrame,
            _hist_hourly: pd.DataFrame,
        ) -> pd.DataFrame:
            inf_df = build_inference_table_at_cutoff(
                cutoff_utc=cutoff_utc,
                horizon_hours=h_hours,
                trips_history_df=hist_trips,
                weather_hourly_df=weather_df,
                schedule=schedule,
                cfg=cfg,
                raw_forecasts_df=raw_fc_df,
                calendar_df=calendar_df,
            )
            preds = champ_model.predict(inf_df[FEATURE_COLUMNS])
            out = inf_df[["corridor_id", "target_hour_utc", "horizon_h"]].reset_index(drop=True)
            return pd.concat([out, preds[QUANTILE_COLS].reset_index(drop=True)], axis=1)

        res = rolling_test(_champ_forecast_fn, trips_df, hourly_df, cutoffs, horizon_hours=horizon_hours)
    except (MlflowException, ValueError, KeyError, TypeError) as exc:
        logger.warning(
            "Existing @champion v%s could not be scored head-to-head (%s); falling back to stored metric.",
            champ_mv.version,
            exc,
        )
        return None

    p75 = res["trip_overall"].get("pinball_p75")
    per_cutoff = _df_to_records(res["trip_per_cutoff"])
    if p75 is None or not np.isfinite(float(p75)) or not per_cutoff:
        logger.warning(
            "Existing @champion v%s produced no finite trip scores on current cutoffs; falling back.",
            champ_mv.version,
        )
        return None

    return {
        "champion_version": str(champ_mv.version),
        "champion_run_id": str(champ_mv.run_id),
        "trip_pinball_p75": float(p75),
        "trip_per_cutoff": per_cutoff,
    }


def _resolve_gate_comparison(
    best_model_out: dict[str, Any],
    baseline_model_out: dict[str, Any],
    champ_eval: dict[str, Any] | None,
) -> tuple[str, float, dict[str, Any]]:
    """Select head-to-head or initial-champion gate metric and paired noise std."""
    cand_p75 = float(best_model_out["trip_overall"]["pinball_p75"])
    if champ_eval is not None:
        cand_by_cutoff = {
            str(r["cutoff_utc"]): float(r["pinball_p75"]) for r in best_model_out["trip_per_cutoff"]
        }
        champ_by_cutoff = {
            str(r["cutoff_utc"]): float(r["pinball_p75"]) for r in champ_eval["trip_per_cutoff"]
        }
        shared = [c for c in cand_by_cutoff if c in champ_by_cutoff]
        if shared:
            noise_std = compute_promotion_noise(
                [champ_by_cutoff[c] for c in shared],
                [cand_by_cutoff[c] for c in shared],
            )
            return (
                HEAD_TO_HEAD_METRIC,
                noise_std,
                {
                    "head_to_head": True,
                    "champion_eval_pinball_p75": float(champ_eval["trip_pinball_p75"]),
                    "candidate_eval_pinball_p75": cand_p75,
                    "n_shared_cutoffs": len(shared),
                },
            )

    cand_scores = [r["pinball_p75"] for r in best_model_out["trip_per_cutoff"]]
    base_scores = [r["pinball_p75"] for r in baseline_model_out["trip_per_cutoff"]]
    noise_std = compute_promotion_noise(base_scores, cand_scores)
    return "trip_pinball_p75", noise_std, {"head_to_head": False}


def _package_and_gate_champion(
    models_out: dict[str, Any],
    trips_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    cutoffs: list[pd.Timestamp],
    weather_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    horizon_hours: int,
    raw_fc_df: pd.DataFrame | None,
    calendar_df: pd.DataFrame,
    source: str,
    primary_rule: str,
    common_tags: dict[str, Any],
    model_name: str,
    register_model: bool,
) -> dict[str, Any]:
    lgbm_candidates = [k for k in ("lgbm_trip_residual", "lgbm_trip_raw", "lgbm_hourly_residual") if k in models_out]
    best_lgbm_name = min(lgbm_candidates, key=lambda k: models_out[k]["trip_overall"]["pinball_p75"])
    target_mode = "raw" if best_lgbm_name == "lgbm_trip_raw" else "residual"
    granularity = "hourly" if best_lgbm_name == "lgbm_hourly_residual" else "trip"

    max_ts = pd.to_datetime(trips_df["arrival_utc"], utc=True).max() + pd.Timedelta(seconds=1)
    full_train = build_training_table_at_cutoff(
        cutoff_utc=max_ts,
        trips_df=trips_df,
        weather_hourly_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        horizon_hours=horizon_hours,
        raw_forecasts_df=raw_fc_df,
        calendar_df=calendar_df,
        granularity=granularity,
    )
    fitted_lgbm = QuantileLightGBMForecaster(target_mode=target_mode, granularity=granularity).fit(full_train)
    corridor_gtfs = {
        cid: float(schedule.trips_df[schedule.trips_df["corridor_id"] == cid]["t_gtfs_sec"].median())
        for cid in schedule.corridors
    }
    pyfunc_model = LateCJForecaster(fitted_lgbm, corridor_gtfs_map=corridor_gtfs)

    champ_eval = (
        _evaluate_existing_champion_on_cutoffs(
            model_name=model_name,
            cutoffs=cutoffs,
            trips_df=trips_df,
            hourly_df=hourly_df,
            weather_df=weather_df,
            schedule=schedule,
            cfg=cfg,
            horizon_hours=horizon_hours,
            raw_fc_df=raw_fc_df,
            calendar_df=calendar_df,
        )
        if register_model
        else None
    )
    gate_metric, noise_std, h2h_meta = _resolve_gate_comparison(
        models_out[best_lgbm_name], models_out["historical_quantiles"], champ_eval
    )
    min_gain = 2.0 * noise_std

    deploy_metrics: dict[str, Any] = {
        "trip_pinball_p75": models_out[best_lgbm_name]["trip_overall"]["pinball_p75"],
        "trip_pinball_p80": models_out[best_lgbm_name]["trip_overall"]["pinball_p80"],
        "trip_mae": models_out[best_lgbm_name]["trip_overall"]["mae"],
        "hourly_pinball_p75": models_out[best_lgbm_name]["hourly_overall"]["pinball_p75"],
    }
    if h2h_meta["head_to_head"] and champ_eval is not None:
        deploy_metrics[HEAD_TO_HEAD_METRIC] = h2h_meta["candidate_eval_pinball_p75"]
        log_run_metric_latest(
            run_id=champ_eval["champion_run_id"],
            metric=HEAD_TO_HEAD_METRIC,
            value=champ_eval["trip_pinball_p75"],
        )

    deploy_run_id = log_forecaster_run(
        run_name=f"deployable_{best_lgbm_name}_{source}",
        metrics=deploy_metrics,
        params={
            "deployable_model": best_lgbm_name,
            "target_mode": target_mode,
            "granularity": granularity,
            "source": source,
            "rule": primary_rule,
            "quantiles": QUANTILE_COLS,
        },
        tags={**common_tags, "deployable": "true", "head_to_head_gate": str(h2h_meta["head_to_head"])},
        python_model=pyfunc_model,
        input_example=full_train[FEATURE_COLUMNS].head(5),
    )

    if register_model:
        gate_res = promote_if_better(
            candidate_run_id=deploy_run_id,
            metric=gate_metric,
            min_gain=min_gain,
            name=model_name,
            higher_is_better=False,
        )
    else:
        gate_res = {
            "promoted": False,
            "version": None,
            "reason": "registration_disabled (--no-register)",
            "min_gain": min_gain,
        }

    return {
        "deployable_model": best_lgbm_name,
        "deploy_run_id": deploy_run_id,
        "noise_std": float(noise_std),
        "min_gain": float(min_gain),
        **h2h_meta,
        **gate_res,
    }


def run_benchmark(
    source: str = "real",
    rule: str = "both",
    horizon_hours: int = 6,
    skip_chronos: bool = False,
    data_dir: Path = Path("data/processed"),
    cfg_path: Path = DEFAULT_CONFIG_PATH,
    git_ref: str = "origin/data-snapshots",
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    reports_dir: Path = Path("reports"),
    register_model: bool = True,
    max_eval_days: int = 7,
) -> dict[str, Any]:
    """Run the rolling benchmark, ablations, MLflow logging, and Champion gate."""
    cfg = load_config(cfg_path)
    schedule = load_gtfs_schedule(cfg, git_ref=git_ref)
    calendar_df = load_cluj_calendar()

    primary_rule = "B" if rule.lower() in ("b", "both") else "A"
    trips_df, hourly_df, weather_df, raw_fc_df = _load_source_frames(
        source=source, rule=primary_rule, data_dir=data_dir, cfg_path=cfg_path, git_ref=git_ref
    )

    cutoffs = generate_rolling_cutoffs(
        hourly_df, horizon_hours=horizon_hours, max_eval_days=max_eval_days
    )
    if not cutoffs:
        raise RuntimeError(f"No valid rolling cutoffs found for source={source!r}, rule={primary_rule!r}")

    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
    suite = _build_model_suite(
        weather_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        raw_forecasts_df=raw_fc_df,
        calendar_df=calendar_df,
        skip_chronos=skip_chronos,
    )

    models_out: dict[str, Any] = {}
    cached_lgbm_preds: pd.DataFrame | None = None
    common_tags = {
        "data_source": source,
        "labelling_rule": primary_rule,
        "clean_start_date": CLEAN_REAL_START_DATE if source == "real" else "synthetic_all",
        "n_cutoffs": len(cutoffs),
        "horizon_hours": horizon_hours,
    }

    for name, family, params, fn in suite:
        res = rolling_test(fn, trips_df, hourly_df, cutoffs, horizon_hours=horizon_hours)
        if name == "lgbm_trip_residual":
            cached_lgbm_preds = res["predictions_hourly"]
        run_id = log_forecaster_run(
            run_name=f"{name}_{source}_rule{primary_rule}_h{horizon_hours}",
            metrics=_prefixed_metrics(res),
            params={**params, "source": source, "rule": primary_rule, "horizon_hours": horizon_hours},
            tags={**common_tags, "model_family": family, "model_name": name},
        )
        models_out[name] = {
            "run_id": run_id,
            "trip_overall": res["trip_overall"],
            "hourly_overall": res["hourly_overall"],
            "trip_per_cutoff": _df_to_records(res["trip_per_cutoff"]),
            "hourly_per_cutoff": _df_to_records(res["hourly_per_cutoff"]),
            "trip_by_horizon": _df_to_records(res["trip_by_horizon"]),
            "trip_by_corridor": _df_to_records(res["trip_by_corridor"]),
            "hourly_by_horizon": _df_to_records(res["hourly_by_horizon"]),
        }

    horizon_24h_summary = (
        _run_horizon_24h_check(suite, trips_df, hourly_df, max_eval_days)
        if horizon_hours == 6
        else None
    )
    rule_sensitivity = (
        _run_rule_sensitivity(
            source, data_dir, cfg_path, git_ref, schedule, cfg, calendar_df,
            cutoffs, horizon_hours, skip_chronos, models_out, cached_lgbm_preds,
        )
        if rule.lower() == "both"
        else None
    )
    champion_gate = _package_and_gate_champion(
        models_out, trips_df, hourly_df, cutoffs, weather_df, schedule, cfg, horizon_hours,
        raw_fc_df, calendar_df, source, primary_rule, common_tags, model_name, register_model,
    )

    summary: dict[str, Any] = {
        "source": source,
        "primary_rule": primary_rule,
        "horizon_hours": horizon_hours,
        "n_trips": len(trips_df),
        "n_observed_hours": int(hourly_df["t_actual_sec_median"].notna().sum()),
        "cutoffs": [c.isoformat() for c in cutoffs],
        "models": models_out,
        "horizon_24h": horizon_24h_summary,
        "rule_sensitivity": rule_sensitivity,
        "champion_gate": champion_gate,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (reports_dir / "benchmark_results.md").write_text(
        _format_benchmark_markdown(summary), encoding="utf-8"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and benchmark forecasting models.")
    parser.add_argument("--source", choices=["real", "synthetic"], default="real")
    parser.add_argument("--rule", choices=["B", "A", "both"], default="both")
    parser.add_argument("--horizon", type=int, choices=[6, 24], default=6)
    parser.add_argument("--skip-chronos", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--git-ref", type=str, default="origin/data-snapshots")
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--max-eval-days", type=int, default=7)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_benchmark(
        source=args.source,
        rule=args.rule,
        horizon_hours=args.horizon,
        skip_chronos=args.skip_chronos,
        data_dir=args.data_dir,
        cfg_path=args.config,
        git_ref=args.git_ref,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        reports_dir=args.reports_dir,
        register_model=not args.no_register,
        max_eval_days=args.max_eval_days,
    )
    print(f"Benchmark complete. Deployable: {summary['champion_gate']['deployable_model']} | "
          f"Gate: {summary['champion_gate']['reason']}")
    print(f"Wrote {args.reports_dir / 'benchmark_results.md'} and {args.reports_dir / 'ablation_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
