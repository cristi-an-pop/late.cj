"""Export the MLflow @champion pyfunc model and provenance bundle for lightweight serving."""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.artifacts
import mlflow.pyfunc
import pandas as pd

from src.data.gtfs_schedule import load_gtfs_bytes, load_gtfs_schedule
from src.data.schema import TRIPS_SCHEMA, WEATHER_HOURLY_SCHEMA, write_parquet_with_schema
from src.eval.metrics import QUANTILE_COLS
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
from src.monitoring.drift import compute_reference_stats
from src.registry.promote import DEFAULT_MODEL_NAME, DEFAULT_TRACKING_URI, configure_mlflow


def _current_git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _export_data_sidecars(
    loaded: mlflow.pyfunc.PyFuncModel,
    output_dir: Path,
    data_dir: Path | None,
    cfg_path: Path,
    git_ref: str,
    source: str,
    rule: str,
    tail_days: int,
    horizon_hours: int,
) -> tuple[dict[str, Any], bool, int]:
    if data_dir is None:
        return {}, False, 0

    trips_path = Path(data_dir) / f"trips_rule_{rule}.parquet"
    hourly_path = Path(data_dir) / f"hourly_series_rule_{rule}.parquet"
    weather_path = Path(data_dir) / "weather_hourly.parquet"
    if not (trips_path.exists() and hourly_path.exists() and weather_path.exists()):
        return {}, False, 0

    trips_df = pd.read_parquet(trips_path)
    hourly_df = pd.read_parquet(hourly_path)
    weather_df = pd.read_parquet(weather_path)
    if source == "real":
        trips_df, hourly_df = filter_clean_real(trips_df, hourly_df, CLEAN_REAL_START_DATE)
    if trips_df.empty:
        return {}, False, 0

    dep_dates = sorted(trips_df["departure_date_local"].astype(str).unique().tolist())
    data_window = {
        "source": source,
        "rule": rule,
        "start_date_local": dep_dates[0],
        "end_date_local": dep_dates[-1],
        "n_days": len(dep_dates),
        "n_clean_trips": len(trips_df),
    }

    dep_utc = pd.to_datetime(trips_df["departure_utc"], utc=True)
    tail_cutoff = dep_utc.max() - pd.Timedelta(days=tail_days)
    recent_trips = trips_df[dep_utc >= tail_cutoff].reset_index(drop=True)
    write_parquet_with_schema(recent_trips, TRIPS_SCHEMA, output_dir / "recent_trips_tail.parquet")

    w_utc = pd.to_datetime(weather_df["hour_utc"], utc=True)
    recent_weather = weather_df[w_utc >= tail_cutoff].reset_index(drop=True)
    write_parquet_with_schema(recent_weather, WEATHER_HOURLY_SCHEMA, output_dir / "recent_weather_tail.parquet")

    cfg = load_config(cfg_path)
    schedule = load_gtfs_schedule(cfg, git_ref=git_ref)
    raw_fc_df = None
    if source == "real":
        try:
            raw_fc_df = load_raw_forecast_shards(git_ref=git_ref)
        except (OSError, subprocess.SubprocessError, ValueError):
            raw_fc_df = None

    max_ts = pd.to_datetime(trips_df["arrival_utc"], utc=True).max() + pd.Timedelta(seconds=1)
    ref_table = build_training_table_at_cutoff(
        cutoff_utc=max_ts,
        trips_df=trips_df,
        weather_hourly_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        horizon_hours=horizon_hours,
        raw_forecasts_df=raw_fc_df,
        calendar_df=load_cluj_calendar(),
        granularity="trip",
    )
    if ref_table.empty:
        return data_window, False, len(recent_trips)

    ref_preds = loaded.predict(ref_table[FEATURE_COLUMNS])
    ref_stats = compute_reference_stats(
        ref_table[FEATURE_COLUMNS],
        predictions_df=ref_preds,
        columns=FEATURE_COLUMNS,
    )
    ref_stats["data_window"] = data_window
    write_bytes_atomic(
        (json.dumps(ref_stats, indent=2) + "\n").encode("utf-8"),
        output_dir / "reference_stats.json",
    )
    return data_window, True, len(recent_trips)


def export_champion_bundle(
    output_dir: Path = Path("artifacts/champion"),
    tracking_uri: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = "champion",
    data_dir: Path | None = Path("data/processed"),
    cfg_path: Path = DEFAULT_CONFIG_PATH,
    git_ref: str = "origin/data-snapshots",
    source: str = "real",
    rule: str = "B",
    tail_days: int = 7,
    horizon_hours: int = 6,
) -> dict[str, Any]:
    """Export MLflow @champion pyfunc artifacts, metadata, reference stats, and recent trip tail."""
    uri = configure_mlflow(tracking_uri=tracking_uri)
    client = mlflow.MlflowClient(tracking_uri=uri)
    mv = client.get_model_version_by_alias(model_name, alias)
    run = client.get_run(mv.run_id)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    artifact_uri = f"models:/{model_name}@{alias}"
    mlflow.artifacts.download_artifacts(artifact_uri=artifact_uri, dst_path=str(model_dir), tracking_uri=uri)
    if not (model_dir / "MLmodel").exists():
        raise FileNotFoundError(f"Exported MLflow model directory {model_dir} is missing MLmodel manifest")

    loaded = mlflow.pyfunc.load_model(str(model_dir))
    sig = loaded.metadata.signature

    with contextlib.suppress(FileNotFoundError, OSError, subprocess.SubprocessError):
        write_bytes_atomic(load_gtfs_bytes(git_ref=git_ref), output_dir / "CLUJ.zip")

    data_window, reference_stats_written, tail_rows = _export_data_sidecars(
        loaded, output_dir, data_dir, cfg_path, git_ref, source, rule, tail_days, horizon_hours
    )

    metadata: dict[str, Any] = {
        "model_name": model_name,
        "alias": alias,
        "version": str(mv.version),
        "run_id": str(mv.run_id),
        "mlflow_model_uri": artifact_uri,
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "git_sha": _current_git_sha(),
        "params": dict(run.data.params),
        "metrics": {k: float(v) for k, v in run.data.metrics.items()},
        "run_tags": {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")},
        "version_tags": dict(mv.tags),
        "feature_columns": FEATURE_COLUMNS,
        "quantiles": QUANTILE_COLS,
        "signature_inputs": sig.inputs.input_names() if sig and sig.inputs else [],
        "signature_outputs": sig.outputs.input_names() if sig and sig.outputs else [],
        "data_window": data_window,
        "reference_stats_written": reference_stats_written,
        "recent_trips_tail_rows": tail_rows,
    }
    write_bytes_atomic(
        (json.dumps(metadata, indent=2) + "\n").encode("utf-8"),
        output_dir / "champion_metadata.json",
    )
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MLflow @champion pyfunc model bundle.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/champion"))
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_TRACKING_URI)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--alias", type=str, default="champion")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--git-ref", type=str, default="origin/data-snapshots")
    parser.add_argument("--source", choices=["real", "synthetic"], default="real")
    parser.add_argument("--rule", choices=["B", "A"], default="B")
    parser.add_argument("--tail-days", type=int, default=7)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    meta = export_champion_bundle(
        output_dir=args.output_dir,
        tracking_uri=args.tracking_uri,
        model_name=args.model_name,
        alias=args.alias,
        data_dir=args.data_dir,
        cfg_path=args.config,
        git_ref=args.git_ref,
        source=args.source,
        rule=args.rule,
        tail_days=args.tail_days,
    )
    print(
        f"Exported {meta['model_name']}@{meta['alias']} (v{meta['version']}, run {meta['run_id'][:8]}) "
        f"to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
