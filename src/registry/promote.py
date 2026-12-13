from __future__ import annotations

import inspect
import logging
import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

DEFAULT_TRACKING_URI = "sqlite:///mlruns/mlflow.db"
DEFAULT_EXPERIMENT_NAME = "late-cj-phase2"
DEFAULT_MODEL_NAME = "late-cj-forecaster"
HEAD_TO_HEAD_METRIC = "eval_window_trip_pinball_p75"

logger = logging.getLogger(__name__)


def configure_mlflow(
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> str:
    """Configure local SQLite MLflow tracking URI and ensure experiment exists."""
    uri = tracking_uri or DEFAULT_TRACKING_URI
    artifact_loc: str | None = None
    if uri.startswith("sqlite:///"):
        db_path = Path(uri.removeprefix("sqlite:///")).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_dir = db_path.parent / "mlartifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_loc = artifact_dir.as_uri()
    mlflow.set_tracking_uri(uri)
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        mlflow.create_experiment(experiment_name, artifact_location=artifact_loc)
    mlflow.set_experiment(experiment_name)
    return uri


def compute_promotion_noise(
    champion_cutoff_scores: pd.Series | list[float],
    candidate_cutoff_scores: pd.Series | list[float] | None = None,
) -> float:
    """Compute std across rolling cutoffs (paired diff std when both series match, else champion std)."""
    champ = pd.Series(champion_cutoff_scores, dtype="float64").dropna()
    if candidate_cutoff_scores is not None:
        cand = pd.Series(candidate_cutoff_scores, dtype="float64").dropna()
        if len(champ) >= 2 and len(champ) == len(cand):
            diff = champ.to_numpy() - cand.to_numpy()
            return float(np.std(diff, ddof=1))
    if len(champ) >= 2:
        return float(np.std(champ.to_numpy(), ddof=1))
    return 0.0


def _sanitize_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    clean: dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            if np.isfinite(fv):
                clean[str(k)] = fv
    return clean


def log_forecaster_run(
    run_name: str,
    metrics: dict[str, Any],
    params: dict[str, Any],
    tags: dict[str, Any] | None = None,
    python_model: mlflow.pyfunc.PythonModel | None = None,
    input_example: pd.DataFrame | None = None,
    artifact_summary: dict[str, Any] | None = None,
) -> str:
    """Log metrics, params, tags, and optional pyfunc model with signature to MLflow."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({str(k): str(v) if isinstance(v, (list, dict)) else v for k, v in params.items()})
        mlflow.log_metrics(_sanitize_metrics(metrics))
        if tags:
            mlflow.set_tags({str(k): str(v) for k, v in tags.items()})
        if artifact_summary is not None:
            mlflow.log_dict(artifact_summary, "summary.json")

        if python_model is not None and input_example is not None:
            ex = input_example.head(5).copy()
            out_ex = python_model.predict(None, ex)
            sig = infer_signature(ex, out_ex)
            log_kwargs: dict[str, Any] = {
                "python_model": python_model,
                "input_example": ex,
                "signature": sig,
                "pip_requirements": [
                    "lightgbm>=4.5",
                    "scikit-learn>=1.5",
                    "pandas>=2.2",
                    "numpy>=1.26",
                    "mlflow>=2.18",
                ],
            }
            sig_params = inspect.signature(mlflow.pyfunc.log_model).parameters
            if "name" in sig_params:
                log_kwargs["name"] = "model"
            else:
                log_kwargs["artifact_path"] = "model"
            mlflow.pyfunc.log_model(**log_kwargs)

        return str(run.info.run_id)


def log_run_metric_latest(
    run_id: str,
    metric: str,
    value: float,
    client: mlflow.MlflowClient | None = None,
) -> None:
    """Log a metric to an existing MLflow run with an incrementing step so it becomes latest."""
    c = client or mlflow.MlflowClient()
    history = c.get_metric_history(run_id, metric)
    next_step = (max(int(entry.step) for entry in history) + 1) if history else 0
    c.log_metric(run_id, metric, float(value), step=next_step)


def promote_if_better(
    candidate_run_id: str,
    metric: str = "trip_pinball_p75",
    min_gain: float = 0.0,
    name: str = DEFAULT_MODEL_NAME,
    higher_is_better: bool = False,
    client: mlflow.MlflowClient | None = None,
) -> dict[str, Any]:
    """Register candidate as @challenger and promote to @champion only if gain > min_gain."""
    c = client or mlflow.MlflowClient()
    cand_run = c.get_run(candidate_run_id)
    if metric not in cand_run.data.metrics:
        raise KeyError(f"Metric {metric!r} missing from candidate run {candidate_run_id}")
    new_val = float(cand_run.data.metrics[metric])

    model_uri = f"runs:/{candidate_run_id}/model"
    if hasattr(mlflow, "search_logged_models"):
        try:
            logged = mlflow.search_logged_models(
                filter_string=f"source_run_id = '{candidate_run_id}'",
                output_format="list",
            )
            if logged:
                model_uri = f"models:/{logged[0].model_id}"
        except mlflow.exceptions.MlflowException as exc:
            logger.debug("search_logged_models fallback to runs URI: %s", exc)

    try:
        champ_mv = c.get_model_version_by_alias(name, "champion")
    except mlflow.exceptions.MlflowException:
        champ_mv = None

    if champ_mv is None:
        mv = mlflow.register_model(model_uri, name)
        ver_str = str(mv.version)
        c.set_registered_model_alias(name, "champion", ver_str)
        c.set_registered_model_alias(name, "challenger", ver_str)
        reason = f"initial_champion: {metric}={new_val:.4f}"
        c.set_model_version_tag(name, ver_str, "promoted_because", reason)
        return {
            "promoted": True,
            "version": ver_str,
            "previous_champion_version": None,
            "metric": metric,
            "new_value": new_val,
            "old_value": None,
            "gain": None,
            "min_gain": float(min_gain),
            "reason": reason,
        }

    old_run = c.get_run(champ_mv.run_id)
    if metric not in old_run.data.metrics:
        raise KeyError(f"Metric {metric!r} missing from champion run {champ_mv.run_id}")
    old_val = float(old_run.data.metrics[metric])
    gain = (new_val - old_val) if higher_is_better else (old_val - new_val)

    mv = mlflow.register_model(model_uri, name)
    ver_str = str(mv.version)
    c.set_registered_model_alias(name, "challenger", ver_str)

    if gain > float(min_gain):
        c.set_registered_model_alias(name, "champion", ver_str)
        reason = (
            f"{metric} {new_val:.3f} vs {old_val:.3f} for v{champ_mv.version}, "
            f"gain {gain:.3f} > min_gain {min_gain:.3f}"
        )
        c.set_model_version_tag(name, ver_str, "promoted_because", reason)
        return {
            "promoted": True,
            "version": ver_str,
            "previous_champion_version": str(champ_mv.version),
            "metric": metric,
            "new_value": new_val,
            "old_value": old_val,
            "gain": float(gain),
            "min_gain": float(min_gain),
            "reason": reason,
        }

    reason = (
        f"rejected: {metric} {new_val:.3f} vs {old_val:.3f} (v{champ_mv.version}), "
        f"gain {gain:.3f} <= min_gain {min_gain:.3f}"
    )
    c.set_model_version_tag(name, ver_str, "promotion_decision", reason)
    return {
        "promoted": False,
        "version": ver_str,
        "previous_champion_version": str(champ_mv.version),
        "metric": metric,
        "new_value": new_val,
        "old_value": old_val,
        "gain": float(gain),
        "min_gain": float(min_gain),
        "reason": reason,
    }
