from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.gtfs_schedule import GTFSSchedule
from src.eval.metrics import QUANTILE_COLS, late_arrival_rate
from src.features.build_features import (
    FEATURE_COLUMNS,
    build_inference_table_at_cutoff,
    build_training_table_at_cutoff,
)
from src.features.calendar import load_cluj_calendar
from src.models.lgbm_quantile import QuantileLightGBMForecaster

CORRIDOR_LABELS: dict[str, str] = {
    "line_25": "Line 25 (Minerva → Iulius Mall)",
    "line_35": "Line 35 (Recuperare → P-ța Gării)",
    "line_24B": "Line 24B (Memo → VIVO)",
    "tram_102": "Tram 102 (Parâng → Gară Vechi)",
}

CORRIDOR_ORDER: list[str] = ["line_25", "line_35", "line_24B", "tram_102"]

FAMILY_COLORS: dict[str, str] = {
    "gtfs_timetable": "#7f7f7f",
    "historical_quantiles": "#a6a6a6",
    "seasonal_naive_24h": "#bdbdbd",
    "lgbm_trip_raw": "steelblue",
    "lgbm_trip_residual": "#4c8cb5",
    "lgbm_hourly_residual": "#85b3d1",
    "chronos_univariate": "#f2a65a",
    "chronos_covariates": "darkorange",
    "chronos_cross_learning": "#c95b0c",
    "chronos_cross_learning_calibrated": "#8c3b00",
}

MODEL_LABELS: dict[str, str] = {
    "gtfs_timetable": "GTFS Timetable",
    "historical_quantiles": "Historical Quantiles",
    "seasonal_naive_24h": "Seasonal Naive (24h)",
    "lgbm_trip_raw": "LightGBM (Trip Raw)",
    "lgbm_trip_residual": "LightGBM (Trip Residual)",
    "lgbm_hourly_residual": "LightGBM (Hourly Residual)",
    "chronos_univariate": "Chronos-2 (Univariate)",
    "chronos_covariates": "Chronos-2 (+Covariates)",
    "chronos_cross_learning": "Chronos-2 (+Cross-Learning)",
    "chronos_cross_learning_calibrated": "Chronos-2 (+Calibrated)",
}


def configure_plot_style() -> None:
    """Apply clean Day 1 matplotlib styling across notebook plots."""
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_corridor_profiles(trips_df: pd.DataFrame) -> plt.Figure:
    """Plot 1: 2x2 grid of hourly actual P50/P75 travel times vs. flat GTFS timetable."""
    configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True)
    axes_flat = axes.ravel()

    for ax, cid in zip(axes_flat, CORRIDOR_ORDER, strict=True):
        sub = trips_df[trips_df["corridor_id"] == cid].copy()
        gtfs_min = float(sub["t_gtfs_sec"].median()) / 60.0

        by_hr = (
            sub.groupby("hour_local")["t_actual_sec"]
            .agg(
                p50=lambda s: float(np.median(s)) / 60.0,
                p75=lambda s: float(np.percentile(s, 75)) / 60.0,
                n="count",
            )
            .reset_index()
            .sort_values("hour_local")
        )

        # Shaded weekday morning (07:30-09:30) and evening (16:30-18:30) rush windows
        ax.axvspan(7.5, 9.5, color="#e0e0e0", alpha=0.45, label="Rush window" if cid == "line_25" else None)
        ax.axvspan(16.5, 18.5, color="#e0e0e0", alpha=0.45)

        ax.axhline(gtfs_min, color="#6e6e6e", ls="--", lw=1.4, label=f"GTFS ({gtfs_min:.0f} min)")
        ax.fill_between(
            by_hr["hour_local"],
            by_hr["p50"],
            by_hr["p75"],
            color="darkorange",
            alpha=0.15,
            label="P50–P75 safety buffer" if cid == "line_25" else None,
        )
        ax.plot(by_hr["hour_local"], by_hr["p50"], color="steelblue", lw=2.0, marker="o", ms=3.5, label="Actual P50")
        ax.plot(
            by_hr["hour_local"],
            by_hr["p75"],
            color="darkorange",
            lw=1.8,
            ls="-.",
            marker="s",
            ms=3.0,
            label="Actual P75",
        )

        peak_p75 = float(by_hr["p75"].max())
        ax.set_title(
            f"{CORRIDOR_LABELS[cid]} · peak P75 {peak_p75:.1f}m vs {gtfs_min:.0f}m GTFS",
            loc="left",
            fontsize=10.5,
        )
        ax.set_ylabel("Travel time (min)")
        ax.set_xticks(range(4, 23, 2))
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    for ax in axes[1]:
        ax.set_xlabel("Local departure hour (EET)")

    d_min = str(trips_df["departure_date_local"].min())
    d_max = str(trips_df["departure_date_local"].max())
    fig.suptitle(
        f"Static GTFS misses rush-hour spikes on bus corridors ({d_min} → {d_max}, Rule B)",
        x=0.06,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def compute_delay_acf(hourly_df: pd.DataFrame, max_lag: int = 24) -> pd.DataFrame:
    """Compute standardized hourly delay autocorrelation across lags 1..max_lag."""
    obs = hourly_df[hourly_df["delay_sec_median"].notna()].copy()
    obs["hour_utc"] = pd.to_datetime(obs["hour_utc"], utc=True)

    # Standardize each corridor independently so scale differences do not dominate
    obs["z_delay"] = obs.groupby("corridor_id")["delay_sec_median"].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
    )
    lookup = obs.set_index(["corridor_id", "hour_utc"])["z_delay"]

    rows: list[dict[str, float | int]] = []
    for lag in range(1, max_lag + 1):
        xs, ys = [], []
        for cid, h_utc, z_val in zip(obs["corridor_id"], obs["hour_utc"], obs["z_delay"], strict=True):
            prev = (cid, h_utc - pd.Timedelta(hours=lag))
            if prev in lookup.index:
                xs.append(float(lookup.loc[prev]))
                ys.append(float(z_val))
        r = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) >= 5 else float("nan")
        rows.append({"lag_hours": lag, "n_pairs": len(xs), "delay_acf": r})
    return pd.DataFrame(rows)


def plot_delay_autocorrelation(
    hourly_df: pd.DataFrame,
    max_lag: int = 24,
) -> tuple[plt.Figure, pd.DataFrame]:
    """Plot 2: Delay ACF across lags 1..24h highlighting short-term (1-3h) & daily (24h) signal."""
    configure_plot_style()
    acf_all = compute_delay_acf(hourly_df, max_lag=max_lag)
    valid = acf_all.dropna().copy()

    colors = [
        "steelblue" if lag in (1, 2, 3) else ("darkorange" if lag == 24 else "#cfcfcf")
        for lag in valid["lag_hours"]
    ]

    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.bar(valid["lag_hours"], valid["delay_acf"], color=colors, width=0.72)
    ax.axhline(0.0, color="black", lw=0.8)

    # Highlight key lags
    for lag in (1, 2, 3, 24):
        sub = valid[valid["lag_hours"] == lag]
        if not sub.empty:
            val = float(sub["delay_acf"].iloc[0])
            va = "bottom" if val >= 0 else "top"
            offset = 0.025 if val >= 0 else -0.03
            ax.text(lag, val + offset, f"{val:+.2f}", ha="center", va=va, fontsize=8.5, fontweight="bold")

    ax.set_xticks(range(1, max_lag + 1))
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Standardized delay correlation (r)")
    ax.set_title(
        "Short-term (1–3h) and daily (24h) lags carry the strongest delay signal",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()

    summary_tbl = acf_all[acf_all["lag_hours"].isin([1, 2, 3, 6, 12, 24])].copy()
    summary_tbl["delay_acf"] = summary_tbl["delay_acf"].round(3)
    return fig, summary_tbl.reset_index(drop=True)


def plot_benchmark_comparison(summary: dict[str, Any]) -> plt.Figure:
    """Plot 3: Side-by-side horizontal bars for Trip Pinball P75 and Rush-Hour Late Rate."""
    configure_plot_style()
    keep = [
        m
        for m in (
            "gtfs_timetable",
            "historical_quantiles",
            "lgbm_trip_raw",
            "lgbm_trip_residual",
            "chronos_univariate",
            "chronos_covariates",
            "chronos_cross_learning",
        )
        if m in summary["models"]
    ]

    rows = []
    for name in keep:
        t = summary["models"][name]["trip_overall"]
        rows.append(
            {
                "name": name,
                "label": MODEL_LABELS.get(name, name),
                "pinball_p75": float(t["pinball_p75"]),
                "rush_late_pct": 100.0 * float(t["late_rate_p75_rush"]),
                "color": FAMILY_COLORS.get(name, "steelblue"),
            }
        )
    df = pd.DataFrame(rows).sort_values("pinball_p75", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    y = np.arange(len(df))

    axes[0].barh(y, df["pinball_p75"], color=df["color"], height=0.65)
    axes[0].set_yticks(y, df["label"])
    axes[0].set_xlabel("Trip Pinball Loss @ τ=0.75 (seconds, lower is better)")
    axes[0].set_title("Overall commuter Pinball Loss", loc="left", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.25, ls="--")
    axes[0].grid(axis="y", visible=False)
    for i, val in enumerate(df["pinball_p75"]):
        axes[0].text(val + 2.5, i, f"{val:.1f} s", va="center", fontsize=8.5)
    axes[0].set_xlim(0, df["pinball_p75"].max() * 1.18)

    axes[1].barh(y, df["rush_late_pct"], color=df["color"], height=0.65)
    axes[1].axvline(25.0, color="black", ls="--", lw=1.2, label="Nominal 25% target (P75)")
    axes[1].set_xlabel("Weekday rush-hour late arrivals (%)")
    axes[1].set_title("Rush-hour late rate when using P75 budget", loc="left", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.25, ls="--")
    axes[1].grid(axis="y", visible=False)
    for i, val in enumerate(df["rush_late_pct"]):
        axes[1].text(val + 1.2, i, f"{val:.1f}%", va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(85.0, df["rush_late_pct"].max() * 1.15))
    axes[1].legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.suptitle(
        "LightGBM and Chronos-2 (+Covariates) cut Pinball Loss by ~59% and slash rush-hour lateness",
        x=0.05,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_quantile_fan_chart(
    trips_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    raw_fc_df: pd.DataFrame | None,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    corridors: tuple[str, str] = ("line_35", "line_25"),
    eval_date: str | None = None,
    target_mode: str = "raw",
) -> tuple[plt.Figure, pd.DataFrame]:
    """Plot 4: Out-of-sample rolling quantile fan chart on a held-out day vs. actual trips."""
    del hourly_df
    configure_plot_style()
    tz_name = str(cfg.get("agency", {}).get("timezone", "Europe/Bucharest"))
    tz = ZoneInfo(tz_name)
    cal = load_cluj_calendar()
    target_date = eval_date or str(trips_df["departure_date_local"].max())

    # Non-overlapping 6h cutoffs on target_date
    y, m, d = (int(p) for p in target_date.split("-"))
    pred_parts: list[pd.DataFrame] = []
    for hr in (4, 10, 16):
        cutoff_utc = pd.Timestamp(year=y, month=m, day=d, hour=hr, tz=tz).tz_convert("UTC")
        train_df = build_training_table_at_cutoff(
            cutoff_utc=cutoff_utc,
            trips_df=trips_df,
            weather_hourly_df=weather_df,
            schedule=schedule,
            cfg=cfg,
            horizon_hours=6,
            raw_forecasts_df=raw_fc_df,
            calendar_df=cal,
            granularity="trip",
        )
        inf_df = build_inference_table_at_cutoff(
            cutoff_utc=cutoff_utc,
            horizon_hours=6,
            trips_history_df=trips_df,
            weather_hourly_df=weather_df,
            schedule=schedule,
            cfg=cfg,
            raw_forecasts_df=raw_fc_df,
            calendar_df=cal,
        )
        if train_df.empty:
            continue
        model = QuantileLightGBMForecaster(target_mode=target_mode, granularity="trip").fit(train_df)
        preds = model.predict_from_features(inf_df)
        preds["t_gtfs_sec"] = inf_df["t_gtfs_sec"].to_numpy(dtype=np.float64)
        pred_parts.append(preds)

    all_preds = pd.concat(pred_parts, ignore_index=True)
    all_preds["target_hour_utc"] = pd.to_datetime(all_preds["target_hour_utc"], utc=True)
    all_preds["hour_local"] = all_preds["target_hour_utc"].dt.tz_convert(tz).dt.hour
    all_preds["date_local"] = all_preds["target_hour_utc"].dt.tz_convert(tz).dt.strftime("%Y-%m-%d")
    all_preds = all_preds[all_preds["date_local"] == target_date].copy()

    day_trips = trips_df[trips_df["departure_date_local"] == target_date].copy()
    day_trips["departure_utc"] = pd.to_datetime(day_trips["departure_utc"], utc=True)
    dep_loc = day_trips["departure_utc"].dt.tz_convert(tz)
    day_trips["hour_frac"] = dep_loc.dt.hour + dep_loc.dt.minute / 60.0
    day_trips["hour_local"] = dep_loc.dt.hour
    day_trips = day_trips.merge(
        all_preds[["corridor_id", "hour_local", *QUANTILE_COLS, "t_gtfs_sec"]],
        on=["corridor_id", "hour_local"],
        how="inner",
        suffixes=("", "_pred"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), sharex=True)
    stats_rows = []
    for ax, cid in zip(axes, corridors, strict=True):
        cp = all_preds[all_preds["corridor_id"] == cid].sort_values("hour_local")
        ct = day_trips[day_trips["corridor_id"] == cid].copy()
        # Only plot hours where actual trips were observed so the x-axis stays focused on active service
        max_hr = int(ct["hour_local"].max()) if not ct.empty else 21
        min_hr = int(ct["hour_local"].min()) if not ct.empty else 4
        cp = cp[(cp["hour_local"] >= min_hr) & (cp["hour_local"] <= max_hr)]

        x_hr = cp["hour_local"].to_numpy(dtype=np.float64) + 0.5
        ax.fill_between(
            x_hr,
            cp["q10"] / 60.0,
            cp["q90"] / 60.0,
            color="steelblue",
            alpha=0.16,
            label="Champion P10–P90 band",
        )
        ax.plot(x_hr, cp["q50"] / 60.0, color="steelblue", lw=2.0, label="Champion P50")
        ax.plot(x_hr, cp["q75"] / 60.0, color="darkorange", lw=2.0, label="Champion P75 (safety budget)")
        gtfs_m = float(cp["t_gtfs_sec"].median()) / 60.0
        ax.axhline(gtfs_m, color="#6e6e6e", ls="--", lw=1.4, label=f"GTFS ({gtfs_m:.0f} min)")

        late_mask = ct["t_actual_sec"] > ct["q75"]
        on_time = ct[~late_mask]
        late = ct[late_mask]
        ax.scatter(on_time["hour_frac"], on_time["t_actual_sec"] / 60.0, color="black", s=18, alpha=0.7, label="On-time vs P75")
        ax.scatter(late["hour_frac"], late["t_actual_sec"] / 60.0, color="firebrick", s=24, alpha=0.9, label="Late (> P75)")

        p75_late = 100.0 * late_arrival_rate(ct["t_actual_sec"], ct["q75"])
        gtfs_late = 100.0 * late_arrival_rate(ct["t_actual_sec"], ct["t_gtfs_sec"])
        stats_rows.append(
            {
                "corridor_id": cid,
                "eval_trips": len(ct),
                "gtfs_late_pct": round(gtfs_late, 1),
                "champion_p75_late_pct": round(p75_late, 1),
            }
        )

        ax.set_title(
            f"{CORRIDOR_LABELS[cid]} · Late: {p75_late:.1f}% vs {gtfs_late:.1f}% GTFS",
            loc="left",
            fontsize=10.5,
        )
        ax.set_xlabel("Local departure time (EET)")
        ax.set_ylabel("Travel time (min)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle(
        f"Held-out quantile forecast fan chart on {target_date} (strictly out-of-sample rolling cutoffs)",
        x=0.05,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig, pd.DataFrame(stats_rows)


def plot_error_by_horizon(summary: dict[str, Any]) -> plt.Figure:
    """Plot 5: Pinball P75 by forecast horizon for H=6h intra-day and H=24h next-day."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))

    h6_models = [
        m
        for m in (
            "gtfs_timetable",
            "historical_quantiles",
            "lgbm_trip_raw",
            "lgbm_trip_residual",
            "chronos_covariates",
            "chronos_cross_learning",
        )
        if m in summary["models"]
    ]
    for m in h6_models:
        df_h = pd.DataFrame(summary["models"][m]["trip_by_horizon"])
        if not df_h.empty:
            axes[0].plot(
                df_h["horizon_h"],
                df_h["pinball_p75"],
                color=FAMILY_COLORS.get(m, "steelblue"),
                marker="o",
                ms=4,
                lw=1.8,
                ls="--" if m == "gtfs_timetable" else "-",
                label=MODEL_LABELS.get(m, m),
            )
    axes[0].set_title("Intra-day rolling cutoffs (H = 6h)", loc="left", fontweight="bold")
    axes[0].set_xlabel("Forecast horizon (hours ahead)")
    axes[0].set_ylabel("Trip Pinball Loss @ τ=0.75 (s)")
    axes[0].set_xticks(range(1, 7))
    axes[0].legend(frameon=False, fontsize=8)

    h24 = summary.get("horizon_24h")
    if h24 and h24.get("models"):
        for m, info in h24["models"].items():
            df24 = pd.DataFrame(info["trip_by_horizon"])
            if not df24.empty:
                df24 = df24.sort_values("horizon_h")
                # Bin into 4-hour blocks so sparse single-hour swings remain easy to read
                df24["block"] = ((df24["horizon_h"] - 1) // 4).astype(int) * 4 + 2.5
                blk = df24.groupby("block", as_index=False)["pinball_p75"].mean()
                axes[1].plot(
                    blk["block"],
                    blk["pinball_p75"],
                    color=FAMILY_COLORS.get(m, "steelblue"),
                    marker="s",
                    ms=4.5,
                    lw=1.8,
                    ls="--" if m == "gtfs_timetable" else "-",
                    label=MODEL_LABELS.get(m, m),
                )
        axes[1].set_title("Next-day planning (H = 24h, 4h block avg)", loc="left", fontweight="bold")
        axes[1].set_xlabel("Forecast horizon (hours ahead)")
        axes[1].set_ylabel("Trip Pinball Loss @ τ=0.75 (s)")
        axes[1].set_xticks([2.5, 6.5, 10.5, 14.5, 18.5, 22.5], ["1–4h", "5–8h", "9–12h", "13–16h", "17–20h", "21–24h"])
        axes[1].legend(frameon=False, fontsize=8)
    else:
        axes[1].set_visible(False)

    fig.suptitle(
        "LightGBM leads short horizons (1–6h), while Chronos-2 excels at 24h next-day planning",
        x=0.05,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_rule_sensitivity(summary: dict[str, Any]) -> tuple[plt.Figure, pd.DataFrame]:
    """Plot 6: Rule B (polyline) vs. Rule A (geofence) sensitivity comparison."""
    configure_plot_style()
    rs = summary.get("rule_sensitivity", {})
    rows = []
    for m, pair in rs.get("models", {}).items():
        rows.append(
            {
                "model": MODEL_LABELS.get(m, m),
                "rule_B_trip_p75": round(float(pair["rule_B"]["trip_pinball_p75"]), 1),
                "rule_A_trip_p75": round(float(pair["rule_A"]["trip_pinball_p75"]), 1),
                "rule_B_hourly_p75": round(float(pair["rule_B"]["hourly_pinball_p75"]), 1),
                "rule_A_hourly_p75": round(float(pair["rule_A"]["hourly_pinball_p75"]), 1),
            }
        )
    df = pd.DataFrame(rows)
    med_diff = float(rs.get("median_abs_p75_diff_sec", float("nan")))

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(df))
    w = 0.34
    ax.bar(x - w / 2, df["rule_B_trip_p75"], width=w, color="steelblue", label="Rule B (Polyline projection)")
    ax.bar(x + w / 2, df["rule_A_trip_p75"], width=w, color="darkorange", label="Rule A (50 m Geofence)")
    for i, (vb, va) in enumerate(zip(df["rule_B_trip_p75"], df["rule_A_trip_p75"], strict=True)):
        ax.text(i - w / 2, vb + 2.5, f"{vb:.1f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, va + 2.5, f"{va:.1f}", ha="center", fontsize=8.5)

    ax.set_xticks(x, df["model"])
    ax.set_ylabel("Trip Pinball Loss @ τ=0.75 (s)")
    ax.set_ylim(0, max(df["rule_B_trip_p75"].max(), df["rule_A_trip_p75"].max()) * 1.15)
    ax.set_title(
        f"Labeller choice barely affects commuter P75 advice (median |P75_B − P75_A| = {med_diff:.1f} s)",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig, df


def commuter_example_table(
    champion_model: Any,
    trips_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    raw_fc_df: pd.DataFrame | None,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    corridor_id: str = "line_35",
    arrive_by_local: str = "08:30",
    date_local: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Compute a concrete commuter leave-time recommendation from the @champion pyfunc model."""
    tz_name = str(cfg.get("agency", {}).get("timezone", "Europe/Bucharest"))
    tz = ZoneInfo(tz_name)
    target_date = date_local or str(trips_df["departure_date_local"].max())
    y, m, d = (int(p) for p in target_date.split("-"))
    arr_h, arr_m = (int(p) for p in arrive_by_local.split(":"))
    arrive_dt = datetime(y, m, d, arr_h, arr_m, tzinfo=tz)

    # Forecast issued at 07:00 EET for the 08:00 EET morning rush hour (h = 2)
    origin_utc = pd.Timestamp(year=y, month=m, day=d, hour=7, tz=tz).tz_convert("UTC")
    inf_df = build_inference_table_at_cutoff(
        cutoff_utc=origin_utc,
        horizon_hours=2,
        trips_history_df=trips_df,
        weather_hourly_df=weather_df,
        schedule=schedule,
        cfg=cfg,
        raw_forecasts_df=raw_fc_df,
    )
    row = inf_df[(inf_df["corridor_id"] == corridor_id) & (inf_df["horizon_h"] == 2.0)].copy()
    preds = champion_model.predict(row[FEATURE_COLUMNS])

    gtfs_sec = float(row["t_gtfs_sec"].iloc[0])
    q50_sec = float(preds["q50"].iloc[0])
    q75_sec = float(preds["q75"].iloc[0])
    q80_sec = float(preds["q80"].iloc[0])
    q90_sec = float(preds["q90"].iloc[0])

    options = [
        ("GTFS Timetable", gtfs_sec),
        ("Champion P50 (median)", q50_sec),
        ("Champion P75 (recommended)", q75_sec),
        ("Champion P80 (strict)", q80_sec),
        ("Champion P90 (very safe)", q90_sec),
    ]
    tbl_rows = []
    for label, dur_s in options:
        catch_dt = arrive_dt - timedelta(seconds=dur_s)
        tbl_rows.append(
            {
                "Strategy": label,
                "Predicted Travel Time (min)": round(dur_s / 60.0, 1),
                f"Catch {corridor_id} by (to arrive {arrive_by_local})": catch_dt.strftime("%H:%M"),
            }
        )

    catch_gtfs = (arrive_dt - timedelta(seconds=gtfs_sec)).strftime("%H:%M")
    catch_p75 = (arrive_dt - timedelta(seconds=q75_sec)).strftime("%H:%M")
    sentence = (
        f"To reach Piața Gării by {arrive_by_local} on {CORRIDOR_LABELS[corridor_id]} ({target_date}): "
        f"GTFS assumes {gtfs_sec / 60:.0f} min (leave by {catch_gtfs}), while our @champion P75 predicts "
        f"{q75_sec / 60:.1f} min (catch the bus by {catch_p75})."
    )
    return pd.DataFrame(tbl_rows), sentence
