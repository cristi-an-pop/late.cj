"""Unit and integration tests for drift, data health, alert rules, and MLflow monitoring."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.data.gtfs_schedule import load_gtfs_schedule
from src.data.synthetic import generate_synthetic_dataset
from src.features.build_features import FEATURE_COLUMNS, build_training_table_at_cutoff
from src.ingest.config import load_config
from src.models.lgbm_quantile import QuantileLightGBMForecaster
from src.models.pyfunc_model import LateCJForecaster
from src.monitoring.drift import (
    compute_reference_stats,
    data_health_report,
    drift_report,
    drift_report_from_stats,
    prediction_drift_report,
)
from src.monitoring.performance import evaluate_alert_rules
from src.monitoring.run_monitor import run_monitoring
from src.registry.export_champion import export_champion_bundle
from src.registry.promote import configure_mlflow, log_forecaster_run, promote_if_better


def test_drift_report_exact_z_shift_and_sorting() -> None:
    rng = np.random.default_rng(1)
    reference = pd.DataFrame(
        {
            "corridor_id": ["line_25"] * 500,
            "a": rng.normal(0.0, 1.0, 500),
            "b": rng.normal(5.0, 2.0, 500),
            "const_col": np.zeros(500),
        }
    )
    incoming = pd.DataFrame(
        {
            "corridor_id": ["line_35"] * 300,
            "a": rng.normal(0.0, 1.0, 300),
            "b": rng.normal(1.0, 2.0, 300),
            "const_col": np.zeros(300),
        }
    )

    report = drift_report(reference, incoming)
    assert isinstance(report, pd.Series)
    assert set(report.index) == {"a", "b", "const_col"}
    assert next(iter(report.index)) == "b"
    assert abs(float(report["b"]) - (-2.0)) < 0.3
    assert abs(float(report["a"])) < 0.3
    assert float(report["const_col"]) == pytest.approx(0.0)


def test_drift_report_from_stats_matches_raw_reference() -> None:
    rng = np.random.default_rng(7)
    ref = pd.DataFrame({"x": rng.normal(10.0, 2.5, 400), "y": rng.normal(-1.0, 0.5, 400)})
    inc = pd.DataFrame({"x": rng.normal(15.0, 2.5, 200), "y": rng.normal(-1.1, 0.5, 200)})

    direct = drift_report(ref, inc, columns=["x", "y"])
    stats = compute_reference_stats(ref, columns=["x", "y"])
    from_stats = drift_report_from_stats(stats, inc, section="features", columns=["x", "y"])
    pd.testing.assert_series_equal(direct, from_stats)


def test_prediction_drift_and_data_health_report() -> None:
    ref_preds = pd.DataFrame(
        {"q10": [800.0] * 50, "q50": [1000.0 + i for i in range(50)], "q75": [1100.0 + i for i in range(50)], "q80": [1150.0 + i for i in range(50)], "q90": [1300.0] * 50}
    )
    inc_preds = ref_preds.copy()
    inc_preds["q75"] = inc_preds["q75"] + 120.0
    p_drift = prediction_drift_report(ref_preds, inc_preds)
    assert float(p_drift["q75"]) > 2.0
    assert float(p_drift["spread_q75_q50"]) > 2.0

    now = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)
    trips = pd.DataFrame(
        {
            "departure_utc": [pd.Timestamp("2026-12-13T08:00:00Z"), pd.Timestamp("2026-12-13T09:00:00Z")],
            "max_gap_sec": [30.0, 300.0],
            "trip_id_was_null": [False, True],
        }
    )
    hourly = pd.DataFrame({"scheduled_trips_in_hour": [4, 0], "coverage_rate": [0.75, np.nan]})
    weather = pd.DataFrame({"fc_1h_temperature_2m": [1.0, np.nan]})
    health = data_health_report(trips, hourly, weather, now_utc=now)
    assert health["hours_since_last_trip"] == pytest.approx(1.0)
    assert health["pct_gap_gt_250s"] == pytest.approx(50.0)
    assert health["null_trip_id_pct"] == pytest.approx(50.0)
    assert health["mean_coverage_rate"] == pytest.approx(0.75)
    assert health["fc_weather_missing_pct"] == pytest.approx(50.0)


def test_alert_rules_ok_warning_and_retrain_trigger() -> None:
    calm_in = pd.Series({"fc_temperature_2m": 0.2, "origin_delay_last_1h": -0.1})
    calm_pred = pd.Series({"q75": 0.1, "q50": 0.05})
    calm_health = {
        "mean_coverage_rate": 0.90,
        "pct_gap_gt_250s": 2.0,
        "fc_weather_missing_pct": 0.0,
        "hours_since_last_trip": 0.5,
    }
    calm_perf = {"n_rows": 120.0, "late_rate_p75": 0.24, "pinball_p75": 65.0}

    ok_res = evaluate_alert_rules(calm_in, calm_pred, calm_health, calm_perf, baseline_pinball_p75=64.0, noise_std=5.0)
    assert ok_res["status"] == "ok"
    assert ok_res["should_retrain"] is False
    assert ok_res["n_alerts"] == 0

    shifted_in = pd.Series({"fc_temperature_2m": -2.4, "origin_delay_last_1h": 0.2})
    warn_res = evaluate_alert_rules(shifted_in, calm_pred, calm_health, calm_perf, baseline_pinball_p75=64.0, noise_std=5.0)
    assert warn_res["status"] == "warning"
    assert warn_res["should_retrain"] is False
    assert any(a["code"] == "COVARIATE_DRIFT" for a in warn_res["alerts"])

    bad_perf = {"n_rows": 120.0, "late_rate_p75": 0.42, "pinball_p75": 82.0}
    retrain_res = evaluate_alert_rules(calm_in, calm_pred, calm_health, bad_perf, baseline_pinball_p75=64.0, noise_std=5.0)
    assert retrain_res["status"] == "retrain_triggered"
    assert retrain_res["should_retrain"] is True
    codes = {a["code"] for a in retrain_res["alerts"]}
    assert {"HIGH_LATE_RATE", "PINBALL_DEGRADATION"} <= codes


def test_run_monitoring_logs_mlflow_run_and_writes_report(tmp_path: Path) -> None:
    cfg = load_config(Path("configs/routes.yaml"))
    schedule = load_gtfs_schedule(cfg)
    syn = generate_synthetic_dataset(schedule, n_days=4, seed=21)

    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    syn["trips_B"].to_parquet(data_dir / "trips_rule_B.parquet", index=False)
    syn["hourly_B"].to_parquet(data_dir / "hourly_series_rule_B.parquet", index=False)
    syn["weather_hourly"].to_parquet(data_dir / "weather_hourly.parquet", index=False)

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="mon-test")

    cutoff = pd.Timestamp(syn["trips_B"]["arrival_utc"].max()).tz_convert("UTC") + pd.Timedelta(seconds=1)
    train_df = build_training_table_at_cutoff(
        cutoff, syn["trips_B"], syn["weather_hourly"], schedule, cfg, horizon_hours=3
    )
    lgbm = QuantileLightGBMForecaster(
        target_mode="raw", granularity="trip", lgb_params={"n_estimators": 15, "num_leaves": 7}
    ).fit(train_df)
    pyfunc_model = LateCJForecaster(lgbm)

    run_id = log_forecaster_run(
        run_name="mon-champ",
        metrics={"trip_pinball_p75": 45.0},
        params={"deployable_model": "lgbm_trip_raw"},
        python_model=pyfunc_model,
        input_example=train_df[FEATURE_COLUMNS].head(5),
    )
    promote_if_better(run_id, metric="trip_pinball_p75", min_gain=0.0, name="mon-model")

    export_dir = tmp_path / "champion"
    export_champion_bundle(
        output_dir=export_dir,
        tracking_uri=tracking_uri,
        model_name="mon-model",
        data_dir=data_dir,
        source="synthetic",
        rule="B",
    )

    out_json = tmp_path / "monitoring_latest.json"
    report = run_monitoring(
        data_dir=data_dir,
        source="synthetic",
        rule="B",
        incoming_days=1,
        tracking_uri=tracking_uri,
        experiment_name="mon-test",
        model_name="mon-model",
        export_dir=export_dir,
        output_path=out_json,
        ablation_summary_path=tmp_path / "no_ablation.json",
        log_to_mlflow=True,
    )
    assert out_json.exists()
    assert (export_dir / "monitoring_latest.json").exists()
    loaded_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded_json["mlflow_run_id"] is not None
    assert loaded_json["alert_decision"]["status"] in {"ok", "warning", "retrain_triggered"}

    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    mon_run = client.get_run(report["mlflow_run_id"])
    assert mon_run.data.tags["monitoring"] == "drift"
    assert "should_retrain" in mon_run.data.metrics
