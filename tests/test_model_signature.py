from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException

from src.data.gtfs_schedule import load_gtfs_schedule
from src.data.synthetic import generate_synthetic_dataset
from src.eval.metrics import QUANTILE_COLS, enforce_quantile_monotonicity, pinball_loss, wpe
from src.eval.splits import generate_rolling_cutoffs, rolling_test, split_at_cutoff
from src.features.build_features import FEATURE_COLUMNS, build_training_table_at_cutoff
from src.features.calendar import load_cluj_calendar
from src.ingest.config import load_config
from src.models.baselines import historical_quantile_forecast
from src.models.lgbm_quantile import QuantileLightGBMForecaster, make_lgbm_forecast_fn
from src.models.pyfunc_model import LateCJForecaster
from src.models.train_all import _df_to_records, _package_and_gate_champion, run_benchmark
from src.registry.promote import (
    HEAD_TO_HEAD_METRIC,
    compute_promotion_noise,
    configure_mlflow,
    log_forecaster_run,
    promote_if_better,
)


def _fit_sample_forecaster() -> tuple[LateCJForecaster, pd.DataFrame]:
    cfg = load_config(Path("configs/routes.yaml"))
    schedule = load_gtfs_schedule(cfg)
    syn = generate_synthetic_dataset(schedule, n_days=4, seed=7)
    cutoff = pd.Timestamp(syn["trips_B"]["arrival_utc"].max()).tz_convert("UTC") + pd.Timedelta(seconds=1)
    train_df = build_training_table_at_cutoff(
        cutoff, syn["trips_B"], syn["weather_hourly"], schedule, cfg, horizon_hours=3
    )
    lgbm = QuantileLightGBMForecaster(
        target_mode="residual",
        granularity="trip",
        lgb_params={"n_estimators": 20, "num_leaves": 7},
    ).fit(train_df)
    return LateCJForecaster(lgbm), train_df[FEATURE_COLUMNS].head(10).copy()


def test_pyfunc_signature_reload_monotonicity_and_broken_rows(tmp_path: Path) -> None:
    """Verify MLflow signature, @champion reload, quantile monotonicity, and broken-row probes."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="test-sig")

    forecaster, X_ex = _fit_sample_forecaster()
    run_id = log_forecaster_run(
        run_name="test-forecaster",
        metrics={"trip_pinball_p75": 45.0},
        params={"model": "lgbm_trip_residual"},
        python_model=forecaster,
        input_example=X_ex,
    )
    gate = promote_if_better(
        run_id, metric="trip_pinball_p75", min_gain=0.0, name="late-cj-test", higher_is_better=False
    )
    assert gate["promoted"] is True

    loaded = mlflow.pyfunc.load_model("models:/late-cj-test@champion")
    preds_direct = forecaster.predict(None, X_ex)
    preds_loaded = loaded.predict(X_ex)
    pd.testing.assert_frame_equal(preds_direct, preds_loaded)

    vals = preds_loaded[QUANTILE_COLS].to_numpy()
    assert np.all(vals >= 60.0)
    assert np.all(np.diff(vals, axis=1) >= 0.0)

    broken = X_ex.iloc[:3].copy().reset_index(drop=True)
    for col in broken.columns:
        if col.startswith(("fc_", "obs_", "origin_delay_", "target_delay_", "hist_")):
            broken[col] = np.nan
    broken.loc[0, "hour_local"] = 2.0
    broken.loc[0, "hour_sin"] = np.nan
    broken.loc[0, "hour_cos"] = np.nan
    broken.loc[1, "corridor_cat"] = -1.0
    broken.loc[1, "t_gtfs_sec"] = np.nan
    broken.loc[2, "service_id_cat"] = -1.0

    broken_preds = loaded.predict(broken)
    assert broken_preds.shape == (3, len(QUANTILE_COLS))
    assert np.all(np.isfinite(broken_preds.to_numpy()))
    assert np.all(broken_preds.to_numpy() >= 60.0)
    assert np.all(np.diff(broken_preds.to_numpy(), axis=1) >= 0.0)

    bad_str = X_ex.iloc[:1].copy()
    bad_str["t_gtfs_sec"] = "not_a_number"
    with pytest.raises((ValueError, MlflowException)):
        loaded.predict(bad_str)

    crossed = pd.DataFrame(
        [{"q10": 500.0, "q25": 20.0, "q50": 300.0, "q75": 250.0, "q80": 260.0, "q90": 240.0}]
    )
    fixed = enforce_quantile_monotonicity(crossed, min_sec=60.0)
    assert fixed.iloc[0].tolist() == [60.0, 240.0, 250.0, 260.0, 300.0, 500.0]


def test_promote_if_better_noise_gate_and_rollback(tmp_path: Path) -> None:
    """Verify Champion gate rejects within-noise gains, promotes larger gains, and supports rollback."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="test-gate")
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)

    forecaster, X_ex = _fit_sample_forecaster()
    noise = compute_promotion_noise([50.0, 53.0, 47.0, 52.0], [49.0, 52.0, 46.0, 51.0])
    assert noise >= 0.0

    r1 = log_forecaster_run(
        run_name="v1", metrics={"trip_pinball_p75": 50.0}, params={"v": 1}, python_model=forecaster, input_example=X_ex
    )
    res1 = promote_if_better(r1, metric="trip_pinball_p75", min_gain=5.0, name="gate-model", client=client)
    assert res1["promoted"] is True and res1["version"] == "1"

    r2 = log_forecaster_run(
        run_name="v2-noise", metrics={"trip_pinball_p75": 47.0}, params={"v": 2}, python_model=forecaster, input_example=X_ex
    )
    res2 = promote_if_better(r2, metric="trip_pinball_p75", min_gain=5.0, name="gate-model", client=client)
    assert res2["promoted"] is False
    assert str(client.get_model_version_by_alias("gate-model", "champion").version) == "1"
    assert str(client.get_model_version_by_alias("gate-model", "challenger").version) == "2"

    r3 = log_forecaster_run(
        run_name="v3-win", metrics={"trip_pinball_p75": 42.0}, params={"v": 3}, python_model=forecaster, input_example=X_ex
    )
    res3 = promote_if_better(r3, metric="trip_pinball_p75", min_gain=5.0, name="gate-model", client=client)
    assert res3["promoted"] is True
    assert str(client.get_model_version_by_alias("gate-model", "champion").version) == "3"

    client.set_registered_model_alias("gate-model", "champion", "1")
    assert str(client.get_model_version_by_alias("gate-model", "champion").version) == "1"


def test_metrics_and_split_at_cutoff_contracts() -> None:
    """Verify pinball_loss, WPE sign convention, and split_at_cutoff boundary checks."""
    assert pinball_loss([100.0], [90.0], 0.75) == pytest.approx(7.5)
    assert pinball_loss([100.0], [110.0], 0.75) == pytest.approx(2.5)
    assert wpe([110.0], [100.0]) == pytest.approx(0.10)  # positive = over-prediction

    df = pd.DataFrame(
        {
            "hour_utc": pd.date_range("2026-12-08T00:00:00Z", periods=10, freq="1h", tz="UTC"),
            "val": np.arange(10),
        }
    )
    hist, test = split_at_cutoff(df, pd.Timestamp("2026-12-08T04:00:00Z"), horizon_hours=3)
    assert len(hist) == 4 and len(test) == 3
    with pytest.raises(ValueError):
        split_at_cutoff(df, pd.Timestamp("2026-12-09T00:00:00Z"), horizon_hours=3)


def test_train_all_skip_chronos_smoke(tmp_path: Path) -> None:
    """Verify train_all runs end-to-end with --skip-chronos without touching repo artifacts."""
    cfg = load_config(Path("configs/routes.yaml"))
    schedule = load_gtfs_schedule(cfg)
    syn = generate_synthetic_dataset(schedule, n_days=4, seed=11)
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    syn["trips_B"].to_parquet(data_dir / "trips_rule_B.parquet", index=False)
    syn["trips_A"].to_parquet(data_dir / "trips_rule_A.parquet", index=False)
    syn["hourly_B"].to_parquet(data_dir / "hourly_series_rule_B.parquet", index=False)
    syn["hourly_A"].to_parquet(data_dir / "hourly_series_rule_A.parquet", index=False)
    syn["weather_hourly"].to_parquet(data_dir / "weather_hourly.parquet", index=False)

    reports_dir = tmp_path / "reports"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    summary = run_benchmark(
        source="synthetic",
        rule="both",
        horizon_hours=6,
        skip_chronos=True,
        data_dir=data_dir,
        tracking_uri=tracking_uri,
        experiment_name="smoke-test",
        model_name="smoke-forecaster",
        reports_dir=reports_dir,
        register_model=True,
    )
    assert (reports_dir / "benchmark_results.md").exists()
    assert (reports_dir / "ablation_summary.json").exists()
    assert "lgbm_trip_residual" in summary["models"]
    assert "chronos_univariate" not in summary["models"]
    assert summary["champion_gate"]["promoted"] is True


class _ConstantBiasPyfunc(mlflow.pyfunc.PythonModel):
    def __init__(self, offset_sec: float) -> None:
        self.offset_sec = float(offset_sec)

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext | None,
        model_input: pd.DataFrame,
        params: dict[str, object] | None = None,
    ) -> pd.DataFrame:
        del context, params
        base = np.maximum(model_input["t_gtfs_sec"].astype("float64").to_numpy() + self.offset_sec, 60.0)
        return pd.DataFrame({col: base for col in QUANTILE_COLS})


class _LegacySignaturePyfunc(mlflow.pyfunc.PythonModel):
    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext | None,
        model_input: pd.DataFrame,
        params: dict[str, object] | None = None,
    ) -> pd.DataFrame:
        del context, params
        base = np.full(len(model_input), 1000.0, dtype=np.float64)
        return pd.DataFrame({col: base for col in QUANTILE_COLS})


def _prepare_head_to_head_fixture(
    seed: int = 31,
) -> tuple[dict[str, object], object, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[pd.Timestamp], dict[str, object]]:
    cfg = load_config(Path("configs/routes.yaml"))
    schedule = load_gtfs_schedule(cfg)
    calendar_df = load_cluj_calendar()
    syn = generate_synthetic_dataset(schedule, n_days=4, seed=seed)
    trips_df = syn["trips_B"]
    hourly_df = syn["hourly_B"]
    weather_df = syn["weather_hourly"]
    cutoffs = generate_rolling_cutoffs(hourly_df, horizon_hours=6)

    hist_res = rolling_test(
        lambda c, h, ht, hh: historical_quantile_forecast(c, h, ht, hh, schedule),
        trips_df,
        hourly_df,
        cutoffs,
        horizon_hours=6,
    )
    lgbm_fn = make_lgbm_forecast_fn(
        weather_hourly_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        calendar_df=calendar_df,
        target_mode="raw",
        granularity="trip",
        lgb_params={"n_estimators": 15, "num_leaves": 7},
    )
    lgbm_res = rolling_test(lgbm_fn, trips_df, hourly_df, cutoffs, horizon_hours=6)

    models_out = {
        "historical_quantiles": {
            "trip_overall": hist_res["trip_overall"],
            "hourly_overall": hist_res["hourly_overall"],
            "trip_per_cutoff": _df_to_records(hist_res["trip_per_cutoff"]),
        },
        "lgbm_trip_raw": {
            "trip_overall": lgbm_res["trip_overall"],
            "hourly_overall": lgbm_res["hourly_overall"],
            "trip_per_cutoff": _df_to_records(lgbm_res["trip_per_cutoff"]),
        },
    }
    return cfg, schedule, calendar_df, trips_df, hourly_df, weather_df, cutoffs, models_out


def test_head_to_head_gate_promotes_clear_winner_and_rejects_within_noise(tmp_path: Path) -> None:
    """Verify head-to-head re-scoring on identical cutoffs promotes >2*std wins and rejects noise."""
    cfg, schedule, calendar_df, trips_df, hourly_df, weather_df, cutoffs, models_out = (
        _prepare_head_to_head_fixture(seed=31)
    )
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="h2h-test")
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)

    max_ts = pd.to_datetime(trips_df["arrival_utc"], utc=True).max() + pd.Timedelta(seconds=1)
    sample_x = build_training_table_at_cutoff(
        max_ts, trips_df, weather_df, schedule, cfg, horizon_hours=3, calendar_df=calendar_df
    )[FEATURE_COLUMNS].head(5)

    weak_run_id = log_forecaster_run(
        run_name="weak-v1",
        metrics={"trip_pinball_p75": 1.0},
        params={"kind": "biased_dummy"},
        python_model=_ConstantBiasPyfunc(offset_sec=-500.0),
        input_example=sample_x,
    )
    init_gate = promote_if_better(weak_run_id, metric="trip_pinball_p75", min_gain=0.0, name="h2h-model", client=client)
    assert init_gate["promoted"] is True and init_gate["version"] == "1"

    promote_gate = _package_and_gate_champion(
        models_out=models_out,
        trips_df=trips_df,
        hourly_df=hourly_df,
        cutoffs=cutoffs,
        weather_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        horizon_hours=6,
        raw_fc_df=None,
        calendar_df=calendar_df,
        source="synthetic",
        primary_rule="B",
        common_tags={"data_source": "synthetic"},
        model_name="h2h-model",
        register_model=True,
    )
    assert promote_gate["head_to_head"] is True
    assert promote_gate["metric"] == HEAD_TO_HEAD_METRIC
    assert promote_gate["n_shared_cutoffs"] == len(cutoffs)
    assert promote_gate["promoted"] is True
    assert promote_gate["version"] == "2"
    assert promote_gate["gain"] > promote_gate["min_gain"]
    assert HEAD_TO_HEAD_METRIC in client.get_run(weak_run_id).data.metrics
    assert HEAD_TO_HEAD_METRIC in client.get_run(promote_gate["deploy_run_id"]).data.metrics
    assert str(client.get_model_version_by_alias("h2h-model", "champion").version) == "2"

    reject_gate = _package_and_gate_champion(
        models_out=models_out,
        trips_df=trips_df,
        hourly_df=hourly_df,
        cutoffs=cutoffs,
        weather_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        horizon_hours=6,
        raw_fc_df=None,
        calendar_df=calendar_df,
        source="synthetic",
        primary_rule="B",
        common_tags={"data_source": "synthetic"},
        model_name="h2h-model",
        register_model=True,
    )
    assert reject_gate["head_to_head"] is True
    assert reject_gate["metric"] == HEAD_TO_HEAD_METRIC
    assert reject_gate["promoted"] is False
    assert str(client.get_model_version_by_alias("h2h-model", "champion").version) == "2"
    assert str(client.get_model_version_by_alias("h2h-model", "challenger").version) == "3"


def test_head_to_head_gate_falls_back_on_incompatible_signature(tmp_path: Path) -> None:
    """Verify an old @champion with an incompatible signature falls back cleanly without crashing."""
    cfg, schedule, calendar_df, trips_df, hourly_df, weather_df, cutoffs, models_out = (
        _prepare_head_to_head_fixture(seed=37)
    )
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="h2h-fallback-test")
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)

    legacy_run_id = log_forecaster_run(
        run_name="legacy-v1",
        metrics={"trip_pinball_p75": 999.0},
        params={"kind": "legacy_schema"},
        python_model=_LegacySignaturePyfunc(),
        input_example=pd.DataFrame({"legacy_col": [1.0, 2.0]}),
    )
    promote_if_better(legacy_run_id, metric="trip_pinball_p75", min_gain=0.0, name="legacy-model", client=client)

    fallback_gate = _package_and_gate_champion(
        models_out=models_out,
        trips_df=trips_df,
        hourly_df=hourly_df,
        cutoffs=cutoffs,
        weather_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        horizon_hours=6,
        raw_fc_df=None,
        calendar_df=calendar_df,
        source="synthetic",
        primary_rule="B",
        common_tags={"data_source": "synthetic"},
        model_name="legacy-model",
        register_model=True,
    )
    assert fallback_gate["head_to_head"] is False
    assert fallback_gate["metric"] == "trip_pinball_p75"
    assert fallback_gate["promoted"] is True
    assert str(client.get_model_version_by_alias("legacy-model", "champion").version) == "2"
