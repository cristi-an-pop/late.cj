"""Tests for hardened pyfunc contract, MLflow champion export, HTTP /invocations, and live serving."""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
import requests

from src.data.gtfs_schedule import load_gtfs_schedule
from src.data.synthetic import generate_synthetic_dataset
from src.eval.metrics import QUANTILE_COLS
from src.features.build_features import FEATURE_COLUMNS, build_training_table_at_cutoff
from src.ingest.config import load_config
from src.ingest.weather import CURRENT_VARIABLES, HOURLY_VARIABLES
from src.models.lgbm_quantile import QuantileLightGBMForecaster
from src.models.pyfunc_model import LateCJForecaster
from src.registry.export_champion import export_champion_bundle
from src.registry.promote import configure_mlflow, log_forecaster_run, promote_if_better
from src.serving.live_predict import build_commuter_advice, predict_live_corridors
from src.serving.model_loader import _infer_github_repo, load_champion_bundle
from src.serving.serve_local import MLflowModelServer, invoke_serving_endpoint


def _build_trained_bundle(tmp_path: Path) -> tuple[Path, str, str, pd.DataFrame]:
    cfg = load_config(Path("configs/routes.yaml"))
    schedule = load_gtfs_schedule(cfg)
    syn = generate_synthetic_dataset(schedule, n_days=4, seed=19)

    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    syn["trips_B"].to_parquet(data_dir / "trips_rule_B.parquet", index=False)
    syn["hourly_B"].to_parquet(data_dir / "hourly_series_rule_B.parquet", index=False)
    syn["weather_hourly"].to_parquet(data_dir / "weather_hourly.parquet", index=False)

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="serve-test")

    cutoff = pd.Timestamp(syn["trips_B"]["arrival_utc"].max()).tz_convert("UTC") + pd.Timedelta(seconds=1)
    train_df = build_training_table_at_cutoff(
        cutoff, syn["trips_B"], syn["weather_hourly"], schedule, cfg, horizon_hours=3
    )
    lgbm = QuantileLightGBMForecaster(
        target_mode="raw", granularity="trip", lgb_params={"n_estimators": 20, "num_leaves": 7}
    ).fit(train_df)
    forecaster = LateCJForecaster(lgbm)

    sample_x = train_df[FEATURE_COLUMNS].head(5).copy().reset_index(drop=True)
    run_id = log_forecaster_run(
        run_name="serve-champ",
        metrics={"trip_pinball_p75": 42.5},
        params={"deployable_model": "lgbm_trip_raw", "target_mode": "raw"},
        python_model=forecaster,
        input_example=sample_x,
    )
    promote_if_better(run_id, metric="trip_pinball_p75", min_gain=0.0, name="serve-model")

    export_dir = tmp_path / "champion"
    export_champion_bundle(
        output_dir=export_dir,
        tracking_uri=tracking_uri,
        model_name="serve-model",
        data_dir=data_dir,
        source="synthetic",
        rule="B",
    )
    return export_dir, tracking_uri, "serve-model", sample_x


def test_pyfunc_hardened_range_and_finiteness_guards(tmp_path: Path) -> None:
    export_dir, _uri, _name, sample_x = _build_trained_bundle(tmp_path)
    loaded = mlflow.pyfunc.load_model(str(export_dir / "model"))

    empty_out = loaded.predict(sample_x.iloc[0:0])
    assert empty_out.empty
    assert list(empty_out.columns) == QUANTILE_COLS

    invalid_cases = [
        sample_x.iloc[:1].assign(horizon_h=0.0),
        sample_x.iloc[:1].assign(horizon_h=30.0),
        sample_x.iloc[:1].assign(hour_local=25.0),
        sample_x.iloc[:1].assign(dow_local=7.0),
        sample_x.iloc[:1].assign(t_gtfs_sec=-120.0),
        sample_x.iloc[:1].assign(fc_temperature_2m=np.inf),
    ]
    for bad_df in invalid_cases:
        with pytest.raises((ValueError, mlflow.exceptions.MlflowException)):
            loaded.predict(bad_df)


def test_export_champion_and_load_bundle_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export_dir, tracking_uri, model_name, sample_x = _build_trained_bundle(tmp_path)

    assert (export_dir / "model" / "MLmodel").exists()
    assert (export_dir / "champion_metadata.json").exists()
    assert (export_dir / "reference_stats.json").exists()
    assert (export_dir / "recent_trips_tail.parquet").exists()
    assert (export_dir / "CLUJ.zip").exists()

    meta = json.loads((export_dir / "champion_metadata.json").read_text(encoding="utf-8"))
    assert meta["version"] == "1"
    assert meta["signature_inputs"] == FEATURE_COLUMNS
    assert meta["signature_outputs"] == QUANTILE_COLS

    reg_bundle = load_champion_bundle(
        tracking_uri=tracking_uri,
        model_name=model_name,
        export_dir=export_dir,
    )
    assert reg_bundle.source_kind == "mlflow_registry"
    assert isinstance(reg_bundle.model, mlflow.pyfunc.PyFuncModel)
    assert reg_bundle.metadata.get("data_window", {}).get("n_clean_trips") == meta["data_window"]["n_clean_trips"]

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    exp_bundle = load_champion_bundle(
        tracking_uri=None,
        model_name=model_name,
        export_dir=export_dir,
    )
    assert exp_bundle.source_kind == "local_export"
    assert isinstance(exp_bundle.model, mlflow.pyfunc.PyFuncModel)

    preds_reg = reg_bundle.model.predict(sample_x)
    preds_exp = exp_bundle.model.predict(sample_x)
    pd.testing.assert_frame_equal(preds_reg, preds_exp)


def test_mlflow_models_serve_http_invocations_and_broken_rows(tmp_path: Path) -> None:
    export_dir, _uri, _name, sample_x = _build_trained_bundle(tmp_path)
    model_dir = str((export_dir / "model").resolve())

    with MLflowModelServer(
        model_uri=model_dir,
        startup_timeout_sec=60,
        log_path=tmp_path / "mlflow_serve.log",
    ) as server:
        resp_ok = invoke_serving_endpoint(server.invocations_url, sample_x.head(2))
        assert resp_ok.status_code == 200, resp_ok.text
        body = resp_ok.json()
        assert "predictions" in body and len(body["predictions"]) == 2
        for rec in body["predictions"]:
            vals = [rec[c] for c in QUANTILE_COLS]
            assert all(v >= 60.0 for v in vals)
            assert vals == sorted(vals)

        resp_missing = invoke_serving_endpoint(
            server.invocations_url, sample_x.head(1).drop(columns=["t_gtfs_sec"])
        )
        assert resp_missing.status_code == 400

        resp_oor = invoke_serving_endpoint(
            server.invocations_url, sample_x.head(1).assign(horizon_h=99.0)
        )
        assert resp_oor.status_code == 400


def test_live_predict_with_mocked_weather_and_offline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export_dir, _uri, model_name, _sample_x = _build_trained_bundle(tmp_path)
    cfg = load_config(Path("configs/routes.yaml"))
    schedule = load_gtfs_schedule(cfg, gtfs_path=export_dir / "CLUJ.zip")
    bundle = load_champion_bundle(tracking_uri=None, model_name=model_name, export_dir=export_dir)

    fixed_now = datetime(2026, 12, 13, 6, 15, tzinfo=UTC)
    times = [
        f"2026-12-13T{h:02d}:00" if h < 24 else f"2026-12-14T{h - 24:02d}:00"
        for h in range(5, 35)
    ]
    payload = {
        "current": {"time": "2026-12-13T06:15", **dict.fromkeys(CURRENT_VARIABLES, 1.0)},
        "hourly": {"time": times, **{k: [1.0] * len(times) for k in HOURLY_VARIABLES}},
    }
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    monkeypatch.setattr("src.serving.live_predict.requests.get", MagicMock(return_value=resp))

    live_res = predict_live_corridors(
        bundle=bundle, schedule=schedule, cfg=cfg, now_utc=fixed_now, horizon_hours=6, fetch_live_weather=True
    )
    assert live_res["weather_source"] == "live_open_meteo"
    assert len(live_res["forecasts"]) == 4 * 6
    vals = live_res["forecasts"][QUANTILE_COLS].to_numpy()
    assert np.all(vals >= 60.0)
    assert np.all(np.diff(vals, axis=1) >= 0.0)

    advice = build_commuter_advice(live_res["forecasts"], corridor_id="line_35", risk_quantile="q75", horizon_h=2)
    assert advice["recommended_min"] >= 1.0
    assert len(advice["leave_by_str"]) == 5

    monkeypatch.setattr(
        "src.serving.live_predict.requests.get",
        MagicMock(side_effect=requests.ConnectionError("offline")),
    )
    offline_res = predict_live_corridors(
        bundle=bundle, schedule=schedule, cfg=cfg, now_utc=fixed_now, horizon_hours=6, fetch_live_weather=True
    )
    assert offline_res["weather_source"] in {"cached_snapshot", "missing_fallback"}
    assert len(offline_res["forecasts"]) == 4 * 6
    off_vals = offline_res["forecasts"][QUANTILE_COLS].to_numpy()
    assert np.all(np.isfinite(off_vals))
    assert np.all(np.diff(off_vals, axis=1) >= 0.0)


def test_serving_modules_do_not_import_torch_or_chronos() -> None:
    """Guard Streamlit Cloud's 1 GB RAM budget: serving code must never import torch/chronos."""
    forbidden = {"torch", "chronos", "chronos_wrapper"}
    paths = [
        Path("app/streamlit_app.py"),
        *sorted(Path("src/serving").glob("*.py")),
    ]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                assert not (parts & forbidden), f"{path} imports from {node.module}"


def test_infer_github_repo_handles_dotted_repo_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LATE_CJ_GITHUB_REPO", raising=False)
    urls = [
        "https://github.com/cristi-an-pop/late.cj.git",
        "https://github.com/cristi-an-pop/late.cj",
        "git@github.com:cristi-an-pop/late.cj.git",
        "https://x-access-token:secret@github.com/cristi-an-pop/late.cj.git",
    ]
    for url in urls:
        monkeypatch.setattr(
            "src.serving.model_loader.subprocess.check_output",
            lambda *_args, _url=url, **_kwargs: _url,
        )
        assert _infer_github_repo(Path(".")) == "cristi-an-pop/late.cj"
