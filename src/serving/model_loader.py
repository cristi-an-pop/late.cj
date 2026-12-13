"""Load the MLflow @champion pyfunc model from local registry, local export, or model-artifacts branch."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import requests

from src.registry.promote import DEFAULT_MODEL_NAME, DEFAULT_TRACKING_URI, configure_mlflow

logger = logging.getLogger(__name__)

DEFAULT_EXPORT_DIR = Path("artifacts/champion")
DEFAULT_CACHE_DIR = Path(".cache/model-artifacts")
DEFAULT_ARTIFACTS_BRANCH = "model-artifacts"


@dataclass
class LoadedChampion:
    """Container for a loaded MLflow pyfunc model plus its provenance and sidecar artifacts."""

    model: mlflow.pyfunc.PyFuncModel
    source_kind: str
    model_uri: str
    metadata: dict[str, Any]
    reference_stats: dict[str, Any] | None = None
    monitoring_report: dict[str, Any] | None = None
    recent_trips_path: Path | None = None
    recent_weather_path: Path | None = None
    gtfs_path: Path | None = None


def _read_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _infer_github_repo(repo_root: Path) -> str | None:
    env_repo = os.environ.get("LATE_CJ_GITHUB_REPO", "").strip()
    if env_repo:
        return env_repo
    try:
        url = subprocess.check_output(
            ["git", "-C", str(repo_root), "remote", "get-url", "origin"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None

    match = re.search(r"github\.com[:/](?P<owner>[^/]+)/(?P<name>[^/]+?)(?:\.git)?/?$", url)
    if not match:
        return None
    return f"{match.group('owner')}/{match.group('name')}"


def _extract_model_artifacts_from_git(
    cache_dir: Path,
    branch: str = DEFAULT_ARTIFACTS_BRANCH,
    repo_root: Path | None = None,
) -> Path | None:
    root = repo_root or Path.cwd()
    for ref in (f"origin/{branch}", branch):
        proc = subprocess.run(
            ["git", "-C", str(root), "archive", "--format=tar", ref, "champion"],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            target = cache_dir / "champion"
            if target.exists():
                shutil.rmtree(target)
            cache_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tf:
                tf.extractall(path=cache_dir, filter="data")
            if (target / "model" / "MLmodel").exists():
                return target
    return None


def _download_model_artifacts_from_github(
    cache_dir: Path,
    github_repo: str,
    branch: str = DEFAULT_ARTIFACTS_BRANCH,
    timeout: int = 30,
) -> Path | None:
    url = f"https://github.com/{github_repo}/archive/refs/heads/{branch}.tar.gz"
    headers: dict[str, str] = {"Accept": "application/octet-stream"}
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Could not download %s branch from %s: %s", branch, github_repo, exc)
        return None

    target = cache_dir / "champion"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
        for member in tf.getmembers():
            parts = Path(member.name).parts
            # Strip top-level "<repo>-<branch>/" archive prefix and extract "champion/...".
            if len(parts) < 2 or parts[1] != "champion":
                continue
            rel = Path(*parts[2:])
            dest = target / rel
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is not None:
                    dest.write_bytes(extracted.read())

    return target if (target / "model" / "MLmodel").exists() else None


def _load_sidecars(
    bundle_dir: Path | None,
    reports_dir: Path = Path("reports"),
) -> tuple[
    dict[str, Any],
    dict[str, Any] | None,
    dict[str, Any] | None,
    Path | None,
    Path | None,
    Path | None,
]:
    meta = _read_json_if_exists(bundle_dir / "champion_metadata.json" if bundle_dir else None) or {}
    ref_stats = _read_json_if_exists(bundle_dir / "reference_stats.json" if bundle_dir else None)
    monitoring = _read_json_if_exists(
        bundle_dir / "monitoring_latest.json" if bundle_dir else None
    ) or _read_json_if_exists(reports_dir / "monitoring_latest.json")
    recent_trips = (
        bundle_dir / "recent_trips_tail.parquet"
        if bundle_dir and (bundle_dir / "recent_trips_tail.parquet").exists()
        else None
    )
    recent_weather = (
        bundle_dir / "recent_weather_tail.parquet"
        if bundle_dir and (bundle_dir / "recent_weather_tail.parquet").exists()
        else None
    )
    gtfs_path = (
        bundle_dir / "CLUJ.zip"
        if bundle_dir and (bundle_dir / "CLUJ.zip").exists()
        else None
    )
    return meta, ref_stats, monitoring, recent_trips, recent_weather, gtfs_path


def _build_loaded_champion(
    model: mlflow.pyfunc.PyFuncModel,
    source_kind: str,
    model_uri: str,
    sidecar_dir: Path | None,
    reports_dir: Path,
    metadata_override: dict[str, Any] | None = None,
) -> LoadedChampion:
    meta, ref_stats, monitoring, recent_trips, recent_weather, gtfs_path = _load_sidecars(
        sidecar_dir, reports_dir=reports_dir
    )
    if metadata_override is None:
        merged_meta = meta
    else:
        same_run = (
            not meta.get("run_id")
            or not metadata_override.get("run_id")
            or str(meta.get("run_id")) == str(metadata_override.get("run_id"))
        )
        merged_meta = {**(meta if same_run else {}), **metadata_override}
    return LoadedChampion(
        model=model,
        source_kind=source_kind,
        model_uri=model_uri,
        metadata=merged_meta,
        reference_stats=ref_stats,
        monitoring_report=monitoring,
        recent_trips_path=recent_trips,
        recent_weather_path=recent_weather,
        gtfs_path=gtfs_path,
    )


def _try_load_from_registry(
    tracking_uri: str | None,
    model_name: str,
    alias: str,
    export_dir: Path,
    reports_dir: Path,
) -> LoadedChampion | None:
    resolved_tracking = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    local_db = Path(DEFAULT_TRACKING_URI.removeprefix("sqlite:///"))
    if not resolved_tracking and local_db.exists():
        resolved_tracking = f"sqlite:///{local_db.resolve()}"
    if not resolved_tracking:
        return None

    try:
        configure_mlflow(tracking_uri=resolved_tracking)
        client = mlflow.MlflowClient(tracking_uri=resolved_tracking)
        mv = client.get_model_version_by_alias(model_name, alias)
        run = client.get_run(mv.run_id)
        reg_uri = f"models:/{model_name}@{alias}"
        loaded = mlflow.pyfunc.load_model(reg_uri)
    except mlflow.exceptions.MlflowException as exc:
        logger.info("MLflow registry lookup skipped (%s); trying exported MLflow artifact.", exc)
        return None

    meta = {
        "model_name": model_name,
        "alias": alias,
        "version": str(mv.version),
        "run_id": str(mv.run_id),
        "mlflow_model_uri": reg_uri,
        "params": dict(run.data.params),
        "metrics": {k: float(v) for k, v in run.data.metrics.items()},
        "version_tags": dict(mv.tags),
    }
    return _build_loaded_champion(
        loaded,
        "mlflow_registry",
        reg_uri,
        export_dir if export_dir.exists() else None,
        reports_dir,
        metadata_override=meta,
    )


def load_champion_bundle(
    model_uri: str | None = None,
    tracking_uri: str | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = "champion",
    export_dir: Path = DEFAULT_EXPORT_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    artifacts_branch: str = DEFAULT_ARTIFACTS_BRANCH,
    github_repo: str | None = None,
    reports_dir: Path = Path("reports"),
) -> LoadedChampion:
    """Load the @champion LateCJForecaster strictly via mlflow.pyfunc.load_model.

    Resolution order:
    1. Explicit `model_uri` argument or `LATE_CJ_MODEL_URI` environment variable.
    2. Local MLflow SQLite/tracking registry (`models:/late-cj-forecaster@champion`).
    3. Local exported MLflow pyfunc directory (`artifacts/champion/model`).
    4. Exported MLflow pyfunc directory on the `model-artifacts` branch (git or GitHub archive).
    """
    env_uri = model_uri or os.environ.get("LATE_CJ_MODEL_URI", "").strip()
    if env_uri:
        return _build_loaded_champion(
            mlflow.pyfunc.load_model(env_uri),
            "env_uri",
            env_uri,
            export_dir if export_dir.exists() else None,
            reports_dir,
        )

    reg_bundle = _try_load_from_registry(tracking_uri, model_name, alias, export_dir, reports_dir)
    if reg_bundle is not None:
        return reg_bundle

    local_model_dir = Path(export_dir) / "model"
    if (local_model_dir / "MLmodel").exists():
        return _build_loaded_champion(
            mlflow.pyfunc.load_model(str(local_model_dir)),
            "local_export",
            str(local_model_dir),
            Path(export_dir),
            reports_dir,
        )

    bundle_dir = _extract_model_artifacts_from_git(cache_dir=cache_dir, branch=artifacts_branch)
    if bundle_dir is None:
        repo = (
            github_repo
            or _infer_github_repo(Path.cwd())
            or _infer_github_repo(Path(__file__).resolve().parents[2])
        )
        if repo:
            bundle_dir = _download_model_artifacts_from_github(
                cache_dir=cache_dir,
                github_repo=repo,
                branch=artifacts_branch,
            )

    if bundle_dir is not None and (bundle_dir / "model" / "MLmodel").exists():
        return _build_loaded_champion(
            mlflow.pyfunc.load_model(str(bundle_dir / "model")),
            "model_artifacts_branch",
            f"branch:{artifacts_branch}/champion/model",
            bundle_dir,
            reports_dir,
        )

    raise FileNotFoundError(
        "Could not locate MLflow @champion model in local MLflow registry "
        f"({DEFAULT_TRACKING_URI}), local export ({local_model_dir}), or branch "
        f"'{artifacts_branch}'. Run `uv run --extra ml python -m src.models.train_all` "
        "followed by `uv run --extra ml python -m src.registry.export_champion`."
    )
