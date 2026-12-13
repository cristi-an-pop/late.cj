# `late.cj` — When Does the Bus Really Arrive?

Predicting real segment travel times ($A \to B$) on Cluj-Napoca public transport (CTP) better than the official static GTFS timetable across four corridors (`line_25`, `line_35`, `line_24B`, `tram_102`), using live Tranzy OpenData GPS pings, Open-Meteo weather forecasts, local Cluj calendar features, and an end-to-end MLflow MLOps lifecycle.

---

## 1. Client Story & Asymmetric Evaluation Framing

- **Target Client:** A daily Cluj-Napoca commuter (e.g., a UBB student or office worker) deciding **when to leave home** to arrive on time.
- **Asymmetric Cost & Metrics:** Arriving late hurts roughly **3× more** than arriving a few minutes early. Every model forecasts six monotonic quantiles (`P10`, `P25`, `P50`, `P75`, `P80`, `P90`). Our primary decision metric is **Pinball Loss at $\tau = 0.75$** (with $\tau = 0.80$ evaluated alongside for stricter commuters), complemented by **MAE**, **RMSE**, **P90 Absolute Error**, **WPE (signed bias)**, **MASE**, and **Late-Arrival Rate at P75** (nominal target `25%`), stratified across weekday rush hours vs. off-peak and weekday vs. weekend regimes.

---

## 2. System Architecture (End-to-End MLOps Lifecycle)

```mermaid
flowchart LR
    subgraph P1["Ingestion & Labelling"]
        C1["GitHub Actions collect.yml<br/>(every 4h: 12 x 1185s)"] --> C2["src/ingest/run_collector.py<br/>Tranzy GPS + Open-Meteo + GTFS"]
        C2 --> B1["Orphan Branch:<br/>data-snapshots"]
        B1 --> D1["src/data/build_dataset.py<br/>GTFSSchedule + Rule B / Rule A"]
    end

    subgraph P2["Features, Benchmarks & MLflow Registry"]
        D1 --> F1["src/features/build_features.py<br/>Filter >= 2026-12-08<br/>arrival_utc <= origin_utc<br/>origin-issued forecast_24h"]
        F1 --> M1["src/models/train_all.py<br/>Baselines + Quantile LGBM + Chronos-2"]
        M1 --> PFN["LateCJForecaster (mlflow.pyfunc)<br/>signature + range/monotonicity guards"]
        PFN --> REG["MLflow Registry (SQLite)<br/>@challenger -> 2*std gate -> @champion"]
    end

    subgraph P3["Serving, CI/CD & Monitoring"]
        REG --> EXP["src/registry/export_champion.py<br/>Orphan Branch: model-artifacts"]
        REG --> REST["mlflow models serve<br/>POST /invocations (JSON)"]
        EXP --> APP["Streamlit Live App<br/>mlflow.pyfunc.load_model (<1 GB RAM)"]
        D1 --> MON["src/monitoring/run_monitor.py<br/>drift_report + delayed labels -> MLflow"]
        MON -->|"alert / weekly schedule"| RET["GitHub Actions retrain.yml"]
        RET --> M1
    end
```

---

## 3. Target Corridors (`configs/routes.yaml`)

| Corridor | Line | Origin → Destination | Official GTFS | Role |
| :--- | :---: | :--- | :---: | :--- |
| `line_25` | 25 (Trolleybus) | Minerva → Iulius Mall Vest | 34.0 min | High-volume urban spine |
| `line_35` | 35 (Bus) | Spitalul Recuperare Sud → Piața Gării Sosire | 20.0 min | Student / commuter bottleneck |
| `line_24B` | 24B (Bus) | Memorandumului Nord → VIVO Sosire | 16.0 min | Western commercial bottleneck |
| `tram_102` | 102 (Tram) | Parâng → Piața Gării Vechi | 27.0 min | Separated-track control corridor |

---

## 4. Key Benchmark & Monitoring Results

### Full Model Suite (`2026-12-08` → `2026-12-10`, Rule B, `reports/benchmark_results.md`)
- **`lgbm_trip_raw` (`@champion`):** cuts Trip Pinball P75 by **~57% vs. GTFS** (`63.8 s` vs. `149.7 s`), achieves the best Trip MAE (`146.6 s`) and RMSE (`212.5 s`), and drops weekday rush-hour lateness from **71.5% down to 21.1%**.
- **Zero-shot Chronos-2 (`+covariates` / `+cross_learning`):** reaches `62.4 s` Trip Pinball P75 (`H=6h`) and leads at `H=24h` (`62.8 s`), kept in the optional `foundation` extra so live serving stays lightweight (`< 1 GB RAM`).

### Full-Week Retrain (`2026-12-08` → `2026-12-13`, `3.71M` raw pings, `2,356` clean trips, `13` cutoffs)
- **`lgbm_trip_raw` (`@champion` v1):** **Trip Pinball P75 = `61.6 s`** (vs. `132.7 s` GTFS, `72.0 s` Historical Quantiles), **Trip MAE = `144.2 s`**, **Overall Late@P75 = `24.6%`** (target `25%`), **Rush Late@P75 = `21.0%`** (vs. `65.2%` GTFS), **Rule B vs. Rule A median `|P75_B - P75_A|` = `18.96 s`**.
- **Post-Deployment Drift Monitoring (`Dec 8–11` weekdays vs. `Dec 12–13` weekend, `reports/monitoring_latest.json`):**
  - Captures real weekend regime shifts without labels (`origin_trip_count_last_1h = -0.95σ`, `origin_delay_roll3h_p75 = -0.70σ`, `is_christmas_fair_peak = +0.57σ`) alongside matching prediction shifts (`q75 = -0.86σ`), while telemetry stays healthy (`86.0%` coverage, `0.28%` >250s gaps, `0%` missing weather, `status = ok`).

---

## 5. Quickstart (Reproducible Local Workflow)

```bash
# Install lightweight dev + ML + serving dependencies (no PyTorch)
uv sync --extra dev --extra ml

# Optional: add Chronos-2 foundation benchmark extra
# uv sync --extra dev --extra ml --extra foundation

# Rebuild processed Parquet datasets from origin/data-snapshots
uv run --no-sync python -m src.data.build_dataset --source real --rule both

# Train, evaluate, log to MLflow, and run Champion/Challenger noise gate
uv run --no-sync python -m src.models.train_all --source real --rule both --skip-chronos --reports-dir reports/live_retrain

# Export the MLflow @champion pyfunc bundle (model/ + metadata + reference stats + recent tail)
uv run --no-sync python -m src.registry.export_champion --output-dir artifacts/champion

# Run drift & delayed-label monitoring (logged to MLflow + reports/monitoring_latest.json)
uv run --no-sync python -m src.monitoring.run_monitor --export-dir artifacts/champion

# Launch the interactive Commuter & MLOps Streamlit app
uv run --no-sync streamlit run app/streamlit_app.py
```

### MLflow Tracking UI & REST Serving

```bash
# Open the local MLflow UI (switch toggle from GenAI to Model training)
uv run --no-sync mlflow server --backend-store-uri sqlite:///mlruns/mlflow.db --artifacts-destination ./mlruns/mlartifacts --port 5000

# Serve @champion over HTTP POST /invocations (JSON dataframe_records in -> JSON quantiles out)
uv run --no-sync python -m src.serving.serve_local --model-uri models:/late-cj-forecaster@champion --port 5001
```

### Testing & Linting

```bash
# Lint (same gate as .github/workflows/ci.yml)
uv run --no-sync ruff check src tests app

# Fast CI suite (unit, leakage, MLflow staging, HTTP /invocations, drift monitoring)
uv run --no-sync pytest -v -m "not slow_snapshot"

# Full suite including raw origin/data-snapshots streaming test
uv run --no-sync pytest -v
```

---

## 6. CI/CD, Orphan Branches & Production Risks

- **`.github/workflows/collect.yml`:** Runs every 4 hours, writing raw Tranzy GPS, Open-Meteo, and GTFS snapshots to the orphan `data-snapshots` branch.
- **`.github/workflows/ci.yml` (Staging Gate):** Runs `ruff check` and `pytest -m "not slow_snapshot"` on every PR and push to `main` (covering feature-leakage invariants, MLflow signature & broken-row probes, live `mlflow models serve` `/invocations`, Champion/Challenger promotion + rollback, and drift monitoring).
- **`.github/workflows/retrain.yml` (Continuous Training & Publishing):** Runs weekly (or via `workflow_dispatch`), rebuilds clean real datasets, executes `train_all` + `2 * std` Champion gate + drift monitoring, and publishes the exported MLflow `pyfunc` `@champion` bundle to the orphan `model-artifacts` branch for Streamlit Community Cloud.
- **Streamlit Community Cloud Deployment:** Point Streamlit Cloud to `app/streamlit_app.py`; it syncs lightweight default serving dependencies from [pyproject.toml](pyproject.toml) / `uv.lock` (mirrored in [requirements.txt](requirements.txt)) plus `libgomp1` from [packages.txt](packages.txt) (`< 1 GB RAM`, no PyTorch/Chronos-2) and loads `LateCJForecaster` via `mlflow.pyfunc.load_model(...)` from the `model-artifacts` branch (or local MLflow SQLite registry in dev).
- **Production Risks & Rollback SOP:** See [docs/production_risks.md](docs/production_risks.md) and [DECISIONS.md](DECISIONS.md).

---

## 7. Team & Ownership

| Student | GitHub Handle | Primary Ownership |
| :--- | :--- | :--- |
| **Cristian-Andrei Pop** | [@cristi-an-pop](https://github.com/cristi-an-pop) | Ingestion, GTFS Geometry & Labelling (`src/ingest/`, `src/data/`, `src/labelling/`, `.github/workflows/collect.yml`, `notebooks/01_eda_and_labelling.ipynb`) |
| **Razvan-Gabriel Pop** | [@razvangpop](https://github.com/razvangpop) | Causal Features, Rolling Evaluation, Models & MLflow Packaging (`src/features/`, `src/eval/`, `src/models/`, `src/registry/promote.py`, `notebooks/02_modeling_and_eval.ipynb`, `reports/benchmark_results.md`) |
| **David-Gheorghe Tripon** | [@tripondavid](https://github.com/tripondavid) | MLflow Serving, Drift Monitoring, CI/CD, Streamlit App & Production Risks (`src/registry/export_champion.py`, `src/serving/`, `src/monitoring/`, `app/streamlit_app.py`, `.github/workflows/ci.yml`, `.github/workflows/retrain.yml`, `docs/production_risks.md`) |