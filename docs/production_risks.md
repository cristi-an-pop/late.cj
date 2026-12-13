# Production Risks, Validity & Operational Runbook — `late.cj`

This document maps the operational risks of **`late.cj`** across the production MLOps lifecycle: validity boundaries, failure modes, drift detection, and rollback procedures.

---

## 1. Three Levels of Validity

| Validity Level | Core Question | How `late.cj` Addresses It | Residual Production Risk |
| :--- | :--- | :--- | :--- |
| **Internal** *(no bugs, no leakage)* | Does our evaluation reflect what is actually known at forecast time? | Strict causal completion guard (`arrival_utc <= origin_utc`), origin-issued Open-Meteo `forecast_24h` shards (`forecast_issued_at_utc <= origin_utc`), past-only `obs_*` weather, and future-mutation invariance tests ([tests/test_features_no_leakage.py](../tests/test_features_no_leakage.py)). | Silent schema drift in upstream Tranzy or Open-Meteo JSON fields; mitigated by strict PyArrow schemas and `LateCJForecaster` input contract checks. |
| **External** *(holds on new data)* | Does performance survive new days, regimes, weather, and schedule changes? | Rolling non-overlapping cutoffs (`H=6h` & `H=24h`), Rule B vs. Rule A sensitivity check, `cluj_calendar.csv` (UBB semester, holidays, Christmas Fair), and automated post-deployment drift + delayed-label monitoring ([src/monitoring](../src/monitoring)). | **High-impact regime shifts:** weekday → weekend transition, UBB winter break starting `2026-12-21`, first heavy snowstorm in Cluj, or CTP timetable / route detours. |
| **Construct** *(measures what matters)* | Does our metric match the commuter's real decision cost? | Asymmetric commuter loss (arriving late hurts ~3× more than waiting early) modeled via **Pinball Loss at $\tau=0.75$** (`P80` secondary), rush-hour `late_rate_p75` (nominal 25% target), and `WPE` signed bias. | Individual commuters differ in risk aversion; mitigated in the Streamlit UI by offering `P50 / P75 / P80 / P90` profiles while keeping `P75` as the default. |

---

## 2. Feedback Loops & Non-Stationarity

1. **Timetable Revision Feedback:** If CTP updates official GTFS durations (`t_gtfs_sec`), a residual-target model (`y - t_gtfs_sec`) shifts directly with the schedule. Our deployed `@champion` (`lgbm_trip_raw`) predicts raw travel time directly while using `t_gtfs_sec` as a feature, and `drift_report` explicitly monitors `t_gtfs_sec` for distribution shift.
2. **Seasonal & Academic Calendar Shift:** Training data collected in mid-December (`2026-12-08..13`) occurs during the active UBB semester and Cluj Christmas Fair. When UBB winter break begins (`2026-12-21`) and holidays arrive (`Dec 25–Jan 7`), morning/evening traffic drops sharply. Without scheduled retraining, the model risks becoming overly conservative (`late_rate_p75 < 10%`).
3. **Commuter Behavior Feedback:** At small student/demo adoption, commuter departure shifts do not measurably alter city-wide bus congestion. At city-wide scale, boarding demand could shift slightly earlier; delayed-label monitoring catches systematic bias via `WPE` and `late_rate_p75`.

---

## 3. Operational Failure Modes & Fallback Matrix

| Failure Mode | Detection Signal | Runtime Behavior / Mitigation | Recovery Action |
| :--- | :--- | :--- | :--- |
| **Tranzy API outage or HTTP 429 rate-limit** | `status_429` / `errors` in `collect.yml`, `hours_since_last_trip > 6h`, `mean_coverage_rate < 0.60` | Collector applies exponential backoff (`60–300s`) and ETag `304` caching. Live serving falls back to `recent_trips_tail.parquet` or `NaN` causal lags (handled natively by LightGBM + historical priors). | Verify `TRANZY_API_KEY` secret and Tranzy status; re-trigger `collect.yml` if needed. |
| **Open-Meteo API outage / timeout** | `fc_weather_missing_pct > 20%` or `weather_source != "live_open_meteo"` | `live_predict.py` falls back to `recent_weather_tail.parquet`, or sets `fc_weather_missing = 1.0`. `LateCJForecaster` predicts monotonically without crashing. | Transient; auto-recovers on next 15-minute Streamlit cache TTL refresh. |
| **Collector gaps (> 250s between pings)** | `pct_gap_gt_250s > 15%` in `data_health_report` | Rule B labeller splits trajectories at `max_gap_sec = 900s` and rejects implausible duration ratios (`< 0.4×` or `> 4.0×` GTFS). | Inspect `collect.yml` job schedule and chunk durations (`12 × 1185s`). |
| **Route detour / construction (> 60m off-shape)** | Spike in `off_route_rate` and drop in `coverage_rate` for a single corridor | Rule B filters off-route pings (`lateral_m > 60m`) so corrupted detour trips do not poison training labels; `LOW_COVERAGE` alert fires. | Inspect latest `CLUJ.zip` shapes and update `configs/routes.yaml` if CTP permanently reroutes a line. |
| **Malformed API / JSON payload to `/invocations`** | HTTP `400` response from `mlflow models serve` | MLflow signature rejects missing columns; `LateCJForecaster._prepare_features` rejects non-numeric strings, `inf/-inf`, `horizon_h` outside `[1, 24]`, `hour_local` outside `[0, 23]`, `dow_local` outside `[0, 6]`, and negative `t_gtfs_sec`. | Fix upstream caller payload; contract verified in `tests/test_serving_and_export.py`. |
| **Streamlit Community Cloud 1 GB RAM limit** | OOM restart on cloud deploy | Default dependencies in `pyproject.toml`/`uv.lock` (mirrored in `requirements.txt`) plus `packages.txt` (`libgomp1`) contain only lightweight serving dependencies (`mlflow`, `lightgbm`, `scikit-learn`, `pandas`, `pyarrow`, `streamlit`, `plotly`). PyTorch and `chronos-forecasting` stay in `[project.optional-dependencies].foundation` and are blocked by AST guardrail test (`test_serving_modules_do_not_import_torch_or_chronos`). | Keep Chronos-2 strictly in `[project.optional-dependencies].foundation` and load benchmark comparisons from `reports/ablation_summary.json`. |

---

## 4. Pre-Registered Drift Alert & Retrain Rules

Defined prior to inspecting post-deployment batches ([src/monitoring/performance.py](../src/monitoring/performance.py)):

- **Label-Free Input Covariate Drift (`WARNING`):** Any monitored continuous feature shifts by `|z| > 1.5` reference standard deviations (`drift_report`).
- **Label-Free Prediction Drift (`WARNING`):** Predicted `q50`, `q75`, `q80`, or uncertainty width (`q75 - q50`, `q90 - q10`) shifts by `|z| > 1.5` reference standard deviations.
- **Telemetry Health (`WARNING`):** `mean_coverage_rate < 0.60`, `pct_gap_gt_250s > 15%`, `fc_weather_missing_pct > 20%`, or `hours_since_last_trip > 6h`.
- **Delayed-Label Performance (`RETRAIN_TRIGGERED`):** On `>= 50` newly completed trips:
  - `late_rate_p75 > 35%` (exceeds nominal 25% target by >10 percentage points), **OR**
  - `pinball_p75 > champion_baseline_pinball_p75 + 2 * noise_std`.
- **Scheduled Cadence:** `.github/workflows/retrain.yml` runs every Monday (`03:30 UTC` / `05:30 EET`) and on manual `workflow_dispatch`.
- **Every monitoring run is logged to MLflow** with tag `monitoring=drift` so shifts and `late_rate_p75` trends are tracked alongside training runs.

---

## 5. Champion/Challenger Gate & Instant Rollback SOP

### Promotion Gate
1. When an active `@champion` already exists in the MLflow registry, `src/models/train_all.py` loads `models:/late-cj-forecaster@champion` via `mlflow.pyfunc.load_model` and re-scores it on the **exact same rolling cutoffs** used for the new candidate (via leak-free `build_inference_table_at_cutoff`), logging `eval_window_trip_pinball_p75` to both runs. If an older `@champion` has an incompatible feature signature, the gate safely falls back to the stored `trip_pinball_p75` metric.
2. Every candidate is registered under `late-cj-forecaster` with alias `@challenger`, and `promote_if_better(...)` moves `@champion` **only if `gain > 2 * std`** (where `std` is the paired standard deviation of per-cutoff differences between the existing `@champion` and the candidate), recording the exact decision in model version tag `promoted_because` or `promotion_decision`.
3. The live Streamlit app refreshes its `@st.cache_resource(ttl=21600)` runtime bundle every 6 hours so newly promoted `@champion` artifacts and `monitoring_latest.json` published to `model-artifacts` take effect automatically without manual container restarts.

### Instant Rollback Procedure (Zero Retraining, Zero Code Changes)
If a newly promoted `@champion` degrades in production:

```bash
# Inspect registered versions and their promotion tags
uv run --extra ml python -c "
import mlflow
mlflow.set_tracking_uri('sqlite:///mlruns/mlflow.db')
c = mlflow.MlflowClient()
for mv in c.search_model_versions(\"name='late-cj-forecaster'\"):
    print(f'v{mv.version} | run={mv.run_id[:8]} | aliases={mv.aliases} | tags={mv.tags}')
"

# Point @champion back to the previous healthy version (e.g., version 1)
uv run --extra ml python -c "
import mlflow
mlflow.set_tracking_uri('sqlite:///mlruns/mlflow.db')
mlflow.MlflowClient().set_registered_model_alias('late-cj-forecaster', 'champion', '1')
"

# Re-export the MLflow pyfunc bundle for serving
uv run --extra ml python -m src.registry.export_champion --output-dir artifacts/champion
```

Because both `mlflow models serve -m models:/late-cj-forecaster@champion` and the Streamlit app load strictly via `mlflow.pyfunc.load_model(...)`, moving the alias pointer and re-exporting restores the previous model cleanly.
