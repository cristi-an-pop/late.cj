"""Streamlit live commuter advisor & MLOps health dashboard for late.cj.

Loads the MLflow @champion LateCJForecaster strictly via `mlflow.pyfunc.load_model`
without importing PyTorch or Chronos-2 so Streamlit Community Cloud stays under 1 GB RAM.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.constants import CORRIDOR_DISPLAY_NAMES, DEFAULT_TIMEZONE
from src.ingest.config import DEFAULT_CONFIG_PATH, load_config
from src.serving.live_predict import (
    build_commuter_advice,
    load_gtfs_schedule_for_serving,
    predict_live_corridors,
)
from src.serving.model_loader import LoadedChampion, load_champion_bundle

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
CLUJ_TZ = ZoneInfo(DEFAULT_TIMEZONE)

RISK_PROFILES: dict[str, tuple[str, str]] = {
    "Balanced P75 (Recommended · 3x late cost)": ("q75", "75% on-time target"),
    "Strict P80 (Important meeting / exam)": ("q80", "80% on-time target"),
    "Very Safe P90 (Flight / train connection)": ("q90", "90% on-time target"),
    "Median P50 (Expected travel time)": ("q50", "50% late risk"),
}


@st.cache_resource(ttl=21600, show_spinner="Loading MLflow @champion pyfunc model...")
def _get_runtime_resources() -> tuple[dict[str, Any], LoadedChampion, Any]:
    cfg = load_config(ROOT / DEFAULT_CONFIG_PATH)
    bundle = load_champion_bundle(
        export_dir=ROOT / "artifacts" / "champion",
        cache_dir=ROOT / ".cache" / "model-artifacts",
        reports_dir=REPORTS_DIR,
    )
    schedule = load_gtfs_schedule_for_serving(
        cfg,
        bundle=bundle,
        cache_dir=ROOT / ".cache" / "gtfs",
    )
    return cfg, bundle, schedule


@st.cache_data(ttl=900, show_spinner=False)
def _cached_live_forecast(_bundle_uri: str, hour_bucket: str) -> dict[str, Any]:
    del _bundle_uri, hour_bucket
    cfg, bundle, schedule = _get_runtime_resources()
    return predict_live_corridors(
        bundle=bundle,
        schedule=schedule,
        cfg=cfg,
        now_utc=datetime.now(UTC),
        horizon_hours=6,
        fetch_live_weather=True,
    )


def _load_static_benchmark() -> dict[str, Any] | None:
    path = REPORTS_DIR / "ablation_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fan_chart(corridor_df: pd.DataFrame, corridor_label: str, risk_col: str) -> go.Figure:
    df = corridor_df.sort_values("horizon_h")
    x = df["target_local_str"].tolist()
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x + x[::-1],
            y=(df["q90"] / 60.0).tolist() + (df["q10"] / 60.0).tolist()[::-1],
            fill="toself",
            fillcolor="rgba(70, 130, 180, 0.16)",
            line={"color": "rgba(255,255,255,0)"},
            hoverinfo="skip",
            name="P10–P90 range",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x + x[::-1],
            y=(df["q75"] / 60.0).tolist() + (df["q25"] / 60.0).tolist()[::-1],
            fill="toself",
            fillcolor="rgba(70, 130, 180, 0.26)",
            line={"color": "rgba(255,255,255,0)"},
            hoverinfo="skip",
            name="P25–P75 range",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["q50"] / 60.0,
            mode="lines+markers",
            name="Median (P50)",
            line={"color": "steelblue", "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df[risk_col] / 60.0,
            mode="lines+markers",
            name=f"Selected Safety Budget ({risk_col.upper()})",
            line={"color": "darkorange", "width": 3.0},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["t_gtfs_sec"] / 60.0,
            mode="lines",
            name="Official GTFS Timetable",
            line={"color": "#6e6e6e", "width": 2.0, "dash": "dash"},
        )
    )
    fig.update_layout(
        title={"text": f"{corridor_label} — Next 6 Hours Forecast", "y": 0.96, "yanchor": "top"},
        xaxis_title="Departure hour (Europe/Bucharest)",
        yaxis_title="Predicted travel time (minutes)",
        hovermode="x unified",
        height=430,
        margin={"l": 40, "r": 20, "t": 85, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def _drift_bar_chart(drift_dict: dict[str, float], title: str, threshold: float = 1.5) -> go.Figure:
    items = sorted(drift_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)[:12]
    names = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    colors = ["firebrick" if abs(v) > threshold else "steelblue" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}σ" for v in vals],
            textposition="outside",
        )
    )
    fig.add_vline(x=threshold, line_dash="dash", line_color="firebrick")
    fig.add_vline(x=-threshold, line_dash="dash", line_color="firebrick")
    fig.add_vline(x=0.0, line_color="#333333", line_width=1)
    fig.update_layout(
        title=title,
        xaxis_title="Standardized mean shift (reference standard deviations)",
        height=380,
        margin={"l": 160, "r": 40, "t": 45, "b": 40},
    )
    return fig


def _render_commuter_tab(
    live_res: dict[str, Any],
    bundle: LoadedChampion,
) -> None:
    forecast_df: pd.DataFrame = live_res["forecasts"]
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2.2, 1.5, 1.5])

    with col_ctrl1:
        corridor_id = st.selectbox(
            "Corridor",
            options=list(CORRIDOR_DISPLAY_NAMES.keys()),
            format_func=lambda cid: CORRIDOR_DISPLAY_NAMES[cid],
        )
    with col_ctrl2:
        profile_label = st.selectbox("Risk profile", options=list(RISK_PROFILES.keys()))
        risk_col, risk_note = RISK_PROFILES[profile_label]
    with col_ctrl3:
        plan_mode = st.radio("Plan by", options=["Departure hour", "Arrive by time"], horizontal=True)

    now_local = datetime.now(CLUJ_TZ)
    arrive_by_dt: datetime | None = None
    horizon_h = 1
    if plan_mode == "Departure hour":
        c_sub = forecast_df[forecast_df["corridor_id"] == corridor_id].sort_values("horizon_h")
        options = [
            (int(r.horizon_h), f"{r.target_local_str} EET (h+{int(r.horizon_h)})")
            for r in c_sub.itertuples(index=False)
        ]
        chosen = st.select_slider(
            "Departure window",
            options=[o[0] for o in options],
            format_func=lambda h: dict(options)[h],
        )
        horizon_h = int(chosen)
    else:
        default_arr = (now_local + timedelta(minutes=45)).time().replace(second=0, microsecond=0)
        chosen_t = st.time_input("Desired arrival time (Cluj local)", value=default_arr)
        arrive_by_dt = datetime.combine(now_local.date(), chosen_t, tzinfo=CLUJ_TZ)

    advice = build_commuter_advice(
        forecast_df,
        corridor_id=corridor_id,
        risk_quantile=risk_col,
        horizon_h=horizon_h,
        arrive_by_local=arrive_by_dt,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Recommended ({risk_col.upper()})",
        f"{advice['recommended_min']:.1f} min",
        delta=f"{advice['delta_vs_gtfs_min']:+.1f} min vs GTFS",
        delta_color="inverse",
    )
    m2.metric(
        f"Catch bus by (arrive {advice['arrive_by_str']})",
        advice["leave_by_str"],
        delta=f"GTFS says {advice['gtfs_leave_by_str']}",
        delta_color="off",
    )
    m3.metric(
        "Safety buffer over P50",
        f"+{advice['safety_buffer_vs_p50_min']:.1f} min",
        delta=risk_note,
        delta_color="off",
    )
    temp_str = f"{advice['fc_temperature_2m']:.1f} °C" if advice["fc_temperature_2m"] is not None else "N/A"
    wx_desc = "Snow" if advice["fc_is_snowing"] else ("Rain" if advice["fc_is_raining"] else "Dry")
    if advice["fc_weather_missing"]:
        wx_desc = "Fallback (no live weather)"
    m4.metric("Forecast weather", temp_str, delta=wx_desc, delta_color="off")

    c_df = forecast_df[forecast_df["corridor_id"] == corridor_id].copy()
    st.plotly_chart(_fan_chart(c_df, advice["corridor_label"], risk_col), width="stretch")

    tbl = pd.DataFrame(
        {
            "Local Hour": c_df["target_local_str"],
            "GTFS (min)": (c_df["t_gtfs_sec"] / 60.0).round(1),
            "P10 (min)": (c_df["q10"] / 60.0).round(1),
            "P50 (min)": (c_df["q50"] / 60.0).round(1),
            "P75 (min)": (c_df["q75"] / 60.0).round(1),
            "P80 (min)": (c_df["q80"] / 60.0).round(1),
            "P90 (min)": (c_df["q90"] / 60.0).round(1),
            "Temp (°C)": c_df["fc_temperature_2m"].round(1),
        }
    )
    st.dataframe(tbl, width="stretch", hide_index=True)

    lag_note = (
        f"latest trip {live_res['lag_age_hours']:.1f}h ago"
        if live_res["lag_age_hours"] is not None
        else "cold-start NaN lags"
    )
    st.caption(
        f"Served via `mlflow.pyfunc.load_model` ({bundle.source_kind}: `{bundle.model_uri}`) · "
        f"Forecast origin: {live_res['origin_local']} · Weather: `{live_res['weather_source']}` · "
        f"Lags: `{live_res['lags_source']}` ({lag_note})."
    )


def _render_champion_summary(bundle: LoadedChampion) -> None:
    meta = bundle.metadata
    ver = meta.get("version", "?")
    run_id = str(meta.get("run_id", "unknown"))[:8]
    prom_reason = meta.get("version_tags", {}).get("promoted_because", "active @champion")
    dw = meta.get("data_window", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Champion Version", f"v{ver}", delta=f"run {run_id}", delta_color="off")
    c2.metric("Model Family", meta.get("params", {}).get("deployable_model", "lgbm_quantile"))
    p75_base = meta.get("metrics", {}).get("trip_pinball_p75")
    c3.metric("Champion Pinball P75", f"{p75_base:.1f} s" if p75_base is not None else "N/A")
    window_str = (
        f"{dw.get('start_date_local')} → {dw.get('end_date_local')}" if dw else "clean real window"
    )
    trips_delta = (
        f"{dw['n_clean_trips']} trips" if dw.get("n_clean_trips") is not None else "registry run"
    )
    c4.metric("Training Window", window_str, delta=trips_delta, delta_color="off")
    st.caption(f"Registry promotion tag: `{prom_reason}` | Load source: `{bundle.source_kind}` (`{bundle.model_uri}`)")


def _render_monitoring_report(mon: dict[str, Any]) -> None:
    dec = mon["alert_decision"]
    status = dec["status"]
    if status == "retrain_triggered":
        st.error(f"Monitoring status: RETRAIN TRIGGERED ({dec['n_alerts']} alerts)")
    elif status == "warning":
        st.warning(f"Monitoring status: WARNING ({dec['n_alerts']} alerts — no retrain required yet)")
    else:
        st.success("Monitoring status: HEALTHY (0 alerts)")

    if dec["alerts"]:
        st.dataframe(pd.DataFrame(dec["alerts"]), width="stretch", hide_index=True)

    left, right = st.columns(2)
    with left:
        if mon.get("input_drift_z"):
            st.plotly_chart(
                _drift_bar_chart(mon["input_drift_z"], "Input Covariate Drift (z-shift vs reference)"),
                width="stretch",
            )
    with right:
        if mon.get("prediction_drift_z"):
            st.plotly_chart(
                _drift_bar_chart(mon["prediction_drift_z"], "Prediction Distribution Drift (label-free)"),
                width="stretch",
            )

    st.subheader("Delayed-Label Performance by Day & Regime")
    full_perf = mon.get("full_window_performance") or mon.get("incoming_performance", {})
    if by_day := full_perf.get("by_day", []):
        day_df = pd.DataFrame(by_day)
        day_df["regime"] = day_df["is_weekend"].map({True: "Weekend", False: "Weekday"})
        day_df["late_rate_p75_pct"] = (100.0 * day_df["late_rate_p75"]).round(1)
        st.dataframe(
            day_df[
                ["date_local", "regime", "n_rows", "pinball_p75", "mae", "wpe", "late_rate_p75_pct"]
            ].round(2),
            width="stretch",
            hide_index=True,
        )

    if by_regime := full_perf.get("by_regime", {}):
        reg_rows = [
            {
                "Regime": k.title(),
                "Trips": int(v["n_rows"]),
                "Pinball P75 (s)": round(v["pinball_p75"], 1),
                "MAE (s)": round(v["mae"], 1),
                "WPE (bias)": round(v["wpe"], 3),
                "Late@P75 (%)": round(100.0 * v["late_rate_p75"], 1),
            }
            for k, v in by_regime.items()
        ]
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)


def _render_static_benchmark() -> None:
    st.subheader("Offline Model Benchmark (including Chronos-2 — zero PyTorch loaded)")
    bench = _load_static_benchmark()
    if not (bench and bench.get("models")):
        return
    rows = [
        {
            "Model": name,
            "Trip Pinball P75 (s)": round(info["trip_overall"]["pinball_p75"], 1),
            "Trip MAE (s)": round(info["trip_overall"]["mae"], 1),
            "Late@P75 (%)": round(100.0 * info["trip_overall"]["late_rate_p75"], 1),
            "Rush Late@P75 (%)": round(100.0 * info["trip_overall"]["late_rate_p75_rush"], 1)
            if info["trip_overall"].get("late_rate_p75_rush") is not None
            else None,
            "Hourly Pinball P75 (s)": round(info["hourly_overall"]["pinball_p75"], 1),
        }
        for name, info in bench["models"].items()
    ]
    st.dataframe(
        pd.DataFrame(rows).sort_values("Trip Pinball P75 (s)"),
        width="stretch",
        hide_index=True,
    )


def _render_monitoring_tab(bundle: LoadedChampion) -> None:
    _render_champion_summary(bundle)
    if bundle.monitoring_report:
        _render_monitoring_report(bundle.monitoring_report)
    else:
        st.info("No `monitoring_latest.json` report found yet. Run `python -m src.monitoring.run_monitor`.")
    _render_static_benchmark()


def _render_risks_tab() -> None:
    st.markdown(
        """
### MLOps Architecture (*Deploy Code* + MLflow Lifecycle)
1. **Collection (`collect.yml`):** Polls live Tranzy GPS + Open-Meteo + GTFS every 4h into the orphan `data-snapshots` branch.
2. **Labelling & Features:** Rule B polyline projection (`>= 2026-12-08`) with strict causal guards (`arrival_utc <= origin_utc` and origin-issued Open-Meteo `forecast_24h`).
3. **MLflow Packaging & Registry:** `LateCJForecaster(mlflow.pyfunc.PythonModel)` logged with `infer_signature`, `input_example`, and monotonicity/range guards. Candidates register as `@challenger` and promote to `@champion` only if `gain > 2 * std` across rolling cutoffs.
4. **Serving:** Loaded strictly via `mlflow.pyfunc.load_model(...)` from local `models:/late-cj-forecaster@champion` or the exported MLflow artifact on `model-artifacts` (keeping Streamlit Cloud well under 1 GB RAM).

### Operational Failure Modes & Fallbacks
- **Open-Meteo outage:** Falls back to cached snapshot weather or sets `fc_weather_missing = 1.0`; `LateCJForecaster` predicts monotonically without crashing.
- **Stale / missing Tranzy GPS lags:** Causal lag features fall back to `NaN` (handled natively by LightGBM + historical corridor-hour priors).
- **Malformed HTTP / JSON inputs:** Out-of-range `horizon_h`, `hour_local`, negative `t_gtfs_sec`, `inf`, or non-numeric strings are rejected inside `LateCJForecaster` (HTTP 400 over `/invocations`).
- **Regime shifts (weekends, UBB winter break, snowstorms):** Tracked by `drift_report` (`|z| > 1.5σ`) and delayed-label `late_rate_p75 > 35%` retrain triggers logged to MLflow.
- **Instant Rollback:** Move the `@champion` alias pointer back (`client.set_registered_model_alias("late-cj-forecaster", "champion", prev_version)`) and re-export—zero retraining or code changes needed.
"""
    )


def main() -> None:
    st.set_page_config(
        page_title="late.cj — Cluj-Napoca Real Bus Arrival Forecast",
        page_icon="🚌",
        layout="wide",
    )
    st.title("`late.cj` — When Does the Bus Really Arrive?")
    st.markdown(
        "Real quantile travel-time forecasts for Cluj-Napoca CTP corridors (`25`, `35`, `24B`, `Tram 102`) "
        "trained on live Tranzy GPS + Open-Meteo weather and served via **MLflow `pyfunc`**."
    )

    try:
        _cfg, bundle, _schedule = _get_runtime_resources()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    hour_bucket = datetime.now(UTC).strftime("%Y-%m-%d-%H")
    live_res = _cached_live_forecast(bundle.model_uri, hour_bucket)

    tab1, tab2, tab3 = st.tabs(
        ["Commuter Planner", "MLOps Health & Drift", "System & Production Risks"]
    )
    with tab1:
        _render_commuter_tab(live_res, bundle)
    with tab2:
        _render_monitoring_tab(bundle)
    with tab3:
        _render_risks_tab()


if __name__ == "__main__":
    main()
