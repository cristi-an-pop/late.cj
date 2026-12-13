"""CLI runner for post-deployment drift & delayed-label monitoring logged to MLflow."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from src.data.gtfs_schedule import load_gtfs_schedule
from src.features.build_features import (
    CLEAN_REAL_START_DATE,
    FEATURE_COLUMNS,
    build_training_table_at_cutoff,
    filter_clean_real,
)
from src.features.calendar import load_cluj_calendar
from src.features.weather_align import load_raw_forecast_shards
from src.ingest.config import DEFAULT_CONFIG_PATH, load_config
from src.io_utils import write_bytes_atomic
from src.monitoring.drift import (
    MONITORED_COVARIATE_COLS,
    PREDICTION_MONITOR_COLS,
    data_health_report,
    drift_report,
    drift_report_from_stats,
    prediction_drift_report,
)
from src.monitoring.performance import evaluate_alert_rules, evaluate_champion_on_batch
from src.registry.promote import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_MODEL_NAME,
    DEFAULT_TRACKING_URI,
    configure_mlflow,
)
from src.serving.model_loader import DEFAULT_EXPORT_DIR, load_champion_bundle


def _clean_json_floats(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json_floats(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if np.isfinite(fv) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _series_to_clean_dict(series: pd.Series) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in series.items():
        fv = float(v)
        if np.isfinite(fv):
            out[str(k)] = round(fv, 4)
    return out


def _compute_window_drift(
    bundle: Any,
    ref_trips: pd.DataFrame,
    weather_df: pd.DataFrame,
    schedule: Any,
    cfg: dict[str, Any],
    raw_fc_df: pd.DataFrame | None,
    calendar_df: pd.DataFrame,
    inc_feats: pd.DataFrame,
    inc_preds: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    if inc_feats.empty:
        return pd.Series(dtype="float64"), pd.Series(dtype="float64")

    ref_cutoff = pd.to_datetime(ref_trips["arrival_utc"], utc=True).max() + pd.Timedelta(seconds=1)
    ref_table = build_training_table_at_cutoff(
        cutoff_utc=ref_cutoff,
        trips_df=ref_trips,
        weather_hourly_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        horizon_hours=6,
        raw_forecasts_df=raw_fc_df,
        calendar_df=calendar_df,
        granularity="trip",
    )
    if not ref_table.empty:
        in_drift = drift_report(
            ref_table[FEATURE_COLUMNS], inc_feats[FEATURE_COLUMNS], columns=MONITORED_COVARIATE_COLS
        )
        ref_preds = bundle.model.predict(ref_table[FEATURE_COLUMNS])
        return in_drift, prediction_drift_report(ref_preds, inc_preds)

    if bundle.reference_stats is not None:
        in_drift = drift_report_from_stats(
            bundle.reference_stats, inc_feats, section="features", columns=MONITORED_COVARIATE_COLS
        )
        pr_drift = drift_report_from_stats(
            bundle.reference_stats, inc_preds, section="predictions", columns=PREDICTION_MONITOR_COLS
        )
        return in_drift, pr_drift

    return pd.Series(dtype="float64"), pd.Series(dtype="float64")


def _log_monitoring_to_mlflow(
    tracking_uri: str | None,
    experiment_name: str,
    bundle: Any,
    reference_dates: list[str],
    incoming_dates: list[str],
    in_drift: pd.Series,
    pr_drift: pd.Series,
    perf_overall: dict[str, float],
    health: dict[str, Any],
    decision: dict[str, Any],
) -> str:
    configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
    run_name = f"monitoring-{incoming_dates[0]}-to-{incoming_dates[-1]}"
    with mlflow.start_run(
        run_name=run_name,
        tags={
            "monitoring": "drift",
            "alert_status": decision["status"],
            "should_retrain": str(decision["should_retrain"]),
            "champion_version": str(bundle.metadata.get("version", "unknown")),
            "reference_window": f"{reference_dates[0]}..{reference_dates[-1]}",
            "incoming_window": f"{incoming_dates[0]}..{incoming_dates[-1]}",
        },
    ) as run:
        log_metrics: dict[str, float] = {
            "should_retrain": 1.0 if decision["should_retrain"] else 0.0,
            "n_alerts": float(decision["n_alerts"]),
            **{f"shift_{col}": val for col, val in _series_to_clean_dict(in_drift).items()},
            **{f"pred_shift_{col}": val for col, val in _series_to_clean_dict(pr_drift).items()},
            **{
                f"incoming_{k}": float(v)
                for k, v in perf_overall.items()
                if isinstance(v, (int, float)) and np.isfinite(v)
            },
            **{
                f"health_{k}": float(health[k])
                for k in ("hours_since_last_trip", "pct_gap_gt_250s", "mean_coverage_rate", "fc_weather_missing_pct")
                if isinstance(health.get(k), (int, float)) and np.isfinite(health[k])
            },
        }
        mlflow.log_metrics(log_metrics)
        return str(run.info.run_id)


def run_monitoring(
    data_dir: Path = Path("data/processed"),
    cfg_path: Path = DEFAULT_CONFIG_PATH,
    git_ref: str = "origin/data-snapshots",
    source: str = "real",
    rule: str = "B",
    incoming_days: int = 2,
    tracking_uri: str | None = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    model_name: str = DEFAULT_MODEL_NAME,
    export_dir: Path = DEFAULT_EXPORT_DIR,
    output_path: Path = Path("reports/monitoring_latest.json"),
    ablation_summary_path: Path = Path("reports/ablation_summary.json"),
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    """Run input/prediction drift, data health, and delayed-label checks on latest trips."""
    cfg = load_config(cfg_path)
    schedule = load_gtfs_schedule(cfg, git_ref=git_ref)
    calendar_df = load_cluj_calendar()

    trips_df = pd.read_parquet(Path(data_dir) / f"trips_rule_{rule}.parquet")
    hourly_df = pd.read_parquet(Path(data_dir) / f"hourly_series_rule_{rule}.parquet")
    weather_df = pd.read_parquet(Path(data_dir) / "weather_hourly.parquet")

    raw_fc_df = None
    if source == "real":
        trips_df, hourly_df = filter_clean_real(trips_df, hourly_df, CLEAN_REAL_START_DATE)
        try:
            raw_fc_df = load_raw_forecast_shards(git_ref=git_ref)
        except (OSError, subprocess.SubprocessError, ValueError):
            raw_fc_df = None

    all_dates = sorted(trips_df["departure_date_local"].astype(str).unique().tolist())
    if len(all_dates) < 2:
        raise ValueError("Need at least 2 distinct dates to compare reference vs. incoming batch.")

    n_inc = min(max(1, int(incoming_days)), len(all_dates) - 1)
    incoming_dates = all_dates[-n_inc:]
    reference_dates = all_dates[:-n_inc]

    bundle = load_champion_bundle(tracking_uri=tracking_uri, model_name=model_name, export_dir=export_dir)
    perf = evaluate_champion_on_batch(
        model=bundle.model,
        trips_df=trips_df,
        hourly_df=hourly_df,
        weather_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        eval_dates=incoming_dates,
        raw_forecasts_df=raw_fc_df,
        calendar_df=calendar_df,
        horizon_hours=6,
    )

    ref_trips = trips_df[trips_df["departure_date_local"].isin(reference_dates)].reset_index(drop=True)
    in_drift, pr_drift = _compute_window_drift(
        bundle, ref_trips, weather_df, schedule, cfg, raw_fc_df, calendar_df,
        perf["incoming_features"], perf["incoming_predictions"],
    )

    inc_trips = trips_df[trips_df["departure_date_local"].isin(incoming_dates)]
    inc_hourly = hourly_df[hourly_df["date_local"].isin(incoming_dates)]
    health = data_health_report(inc_trips, inc_hourly, weather_df)

    baseline_p75 = bundle.metadata.get("metrics", {}).get("trip_pinball_p75")
    noise_std = None
    if ablation_summary_path.exists():
        cg = json.loads(ablation_summary_path.read_text(encoding="utf-8")).get("champion_gate", {})
        noise_std = cg.get("noise_std")
        baseline_p75 = baseline_p75 if baseline_p75 is not None else cg.get("new_value")

    decision = evaluate_alert_rules(
        input_drift=in_drift,
        pred_drift=pr_drift,
        health=health,
        perf_overall=perf["overall"],
        baseline_pinball_p75=baseline_p75,
        noise_std=noise_std,
    )

    full_perf = evaluate_champion_on_batch(
        model=bundle.model,
        trips_df=trips_df,
        hourly_df=hourly_df,
        weather_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        eval_dates=all_dates[1:],
        raw_forecasts_df=raw_fc_df,
        calendar_df=calendar_df,
        horizon_hours=6,
    )

    mlflow_run_id = (
        _log_monitoring_to_mlflow(
            tracking_uri, experiment_name, bundle, reference_dates, incoming_dates,
            in_drift, pr_drift, perf["overall"], health, decision,
        )
        if log_to_mlflow
        else None
    )

    report: dict[str, Any] = _clean_json_floats(
        {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "mlflow_run_id": mlflow_run_id,
            "champion": {
                "model_name": bundle.metadata.get("model_name", model_name),
                "version": bundle.metadata.get("version"),
                "run_id": bundle.metadata.get("run_id"),
                "source_kind": bundle.source_kind,
                "model_uri": bundle.model_uri,
                "baseline_trip_pinball_p75": baseline_p75,
                "noise_std": noise_std,
            },
            "reference_window": {"dates": reference_dates, "n_trips": len(ref_trips)},
            "incoming_window": {"dates": incoming_dates, "n_trips": len(inc_trips), "cutoffs": perf["cutoffs"]},
            "input_drift_z": _series_to_clean_dict(in_drift),
            "prediction_drift_z": _series_to_clean_dict(pr_drift),
            "data_health": health,
            "incoming_performance": {
                "overall": perf["overall"],
                "by_day": perf["by_day"],
                "by_corridor": perf["by_corridor"],
                "by_regime": perf["by_regime"],
            },
            "full_window_performance": {
                "eval_dates": full_perf["eval_dates"],
                "overall": full_perf["overall"],
                "by_day": full_perf["by_day"],
                "by_regime": full_perf["by_regime"],
                "by_corridor": full_perf["by_corridor"],
            },
            "alert_decision": decision,
        }
    )

    payload = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    write_bytes_atomic(payload, Path(output_path))
    if Path(export_dir).exists():
        write_bytes_atomic(payload, Path(export_dir) / "monitoring_latest.json")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-deployment drift and performance monitoring.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--git-ref", type=str, default="origin/data-snapshots")
    parser.add_argument("--source", choices=["real", "synthetic"], default="real")
    parser.add_argument("--rule", choices=["B", "A"], default="B")
    parser.add_argument("--incoming-days", type=int, default=2)
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--output-path", type=Path, default=Path("reports/monitoring_latest.json"))
    parser.add_argument("--no-mlflow", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_monitoring(
        data_dir=args.data_dir,
        cfg_path=args.config,
        git_ref=args.git_ref,
        source=args.source,
        rule=args.rule,
        incoming_days=args.incoming_days,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        export_dir=args.export_dir,
        output_path=args.output_path,
        log_to_mlflow=not args.no_mlflow,
    )
    decision = report["alert_decision"]
    print(
        f"Monitoring complete: status={decision['status']} | alerts={decision['n_alerts']} | "
        f"should_retrain={decision['should_retrain']} | report={args.output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
