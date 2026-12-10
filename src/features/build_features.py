from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from src.data.gtfs_schedule import GTFSSchedule
from src.features.calendar import add_calendar_features, is_rush_hour_timestamp, load_cluj_calendar
from src.features.weather_align import (
    FORECAST_WEATHER_COLS,
    PAST_WEATHER_COLS,
    align_weather_for_pairs,
)
from src.io_utils import series_to_unix_seconds

CLEAN_REAL_START_DATE = "2026-12-08"
CORRIDOR_CATEGORIES = ["line_25", "line_35", "line_24B", "tram_102"]
SERVICE_ID_CATEGORIES = ["LV", "S", "D"]

CAUSAL_LAG_COLS = [
    "origin_delay_last_1h",
    "origin_delay_last_2h",
    "origin_delay_last_3h",
    "origin_delay_roll3h_median",
    "origin_delay_roll3h_p75",
    "origin_delay_trend_1h_vs_3h",
    "origin_trip_count_last_1h",
    "target_delay_lag_24h",
    "target_delay_p75_lag_24h",
    "target_delay_lag_48h",
    "target_delay_lag_168h",
    "hist_corridor_hour_median",
    "hist_corridor_hour_p75",
    "hist_corridor_hour_count",
]

FEATURE_COLUMNS = [
    "horizon_h",
    "corridor_cat",
    "route_type",
    "corridor_distance_km",
    "t_gtfs_sec",
    "hour_local",
    "hour_sin",
    "hour_cos",
    "dow_local",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "service_id_cat",
    "is_rush_hour",
    "is_am_rush",
    "is_pm_rush",
    "scheduled_trips_in_hour",
    "is_ubb_semester",
    "is_christmas_fair_peak",
    "is_public_holiday",
    *FORECAST_WEATHER_COLS,
    *PAST_WEATHER_COLS,
    *CAUSAL_LAG_COLS,
]


def filter_clean_real(
    trips_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    min_date_local: str = CLEAN_REAL_START_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter real datasets to clean post-burn-in dates (departure_date_local >= 2026-12-08)."""
    clean_trips = trips_df[trips_df["departure_date_local"] >= min_date_local].reset_index(drop=True)
    clean_hourly = hourly_df[hourly_df["date_local"] >= min_date_local].reset_index(drop=True)
    return clean_trips, clean_hourly


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw corridor_id / service_id strings to deterministic float64 category codes."""
    out = df.copy()
    corr_map = {cid: float(i) for i, cid in enumerate(CORRIDOR_CATEGORIES)}
    svc_map = {sid: float(i) for i, sid in enumerate(SERVICE_ID_CATEGORIES)}
    if "corridor_id" in out.columns:
        out["corridor_cat"] = out["corridor_id"].map(corr_map).fillna(-1.0).astype("float64")
    elif "corridor_cat" not in out.columns:
        out["corridor_cat"] = -1.0

    if "service_id" in out.columns:
        out["service_id_cat"] = out["service_id"].map(svc_map).fillna(-1.0).astype("float64")
    elif "service_id_cat" not in out.columns:
        out["service_id_cat"] = -1.0
    return out


def compute_causal_lag_features(
    pairs_df: pd.DataFrame,
    trips_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly origin-causal lag and expanding-prior features (arrival_utc <= origin_utc)."""
    out = pairs_df.copy()
    if out.empty:
        for col in CAUSAL_LAG_COLS:
            out[col] = np.empty(0, dtype="float64")
        return out

    out_origins = pd.to_datetime(out["origin_utc"], utc=True)
    out_targets = pd.to_datetime(out["target_hour_utc"], utc=True).dt.floor("h")
    origin_ns = (series_to_unix_seconds(out_origins) * 1e9).astype("int64")

    if trips_df.empty:
        for col in CAUSAL_LAG_COLS:
            if col == "origin_trip_count_last_1h" or col == "hist_corridor_hour_count":
                out[col] = 0.0
            else:
                out[col] = np.nan
        return out

    trips_sorted = trips_df.copy()
    trips_sorted["arrival_utc"] = pd.to_datetime(trips_sorted["arrival_utc"], utc=True)
    trips_sorted["departure_utc"] = pd.to_datetime(trips_sorted["departure_utc"], utc=True)
    trips_sorted = trips_sorted.sort_values("arrival_utc").reset_index(drop=True)
    trips_sorted["dep_hour_utc"] = trips_sorted["departure_utc"].dt.floor("h")
    trips_sorted["is_weekend"] = trips_sorted["dow_local"].astype(int) >= 5
    trip_arr_ns = (series_to_unix_seconds(trips_sorted["arrival_utc"]) * 1e9).astype("int64")

    # Pre-extract tuples for fast incremental scanning across sorted unique origins.
    trip_cids = trips_sorted["corridor_id"].astype(str).tolist()
    trip_dep_hrs = [pd.Timestamp(x) for x in trips_sorted["dep_hour_utc"]]
    trip_hr_locs = trips_sorted["hour_local"].astype(int).tolist()
    trip_wknds = trips_sorted["is_weekend"].astype(bool).tolist()
    trip_delays = trips_sorted["delay_sec"].to_numpy(dtype="float64")

    hourly_delays: dict[tuple[str, pd.Timestamp], list[float]] = defaultdict(list)
    priors_wknd: dict[tuple[str, int, bool], list[float]] = defaultdict(list)
    priors_hr: dict[tuple[str, int], list[float]] = defaultdict(list)
    priors_cid: dict[str, list[float]] = defaultdict(list)

    # Group row positions by unique origin timestamp sorted ascending.
    order = np.argsort(origin_ns, kind="mergesort")
    sorted_orig_ns = origin_ns[order]

    n_rows = len(out)
    res: dict[str, np.ndarray] = {col: np.full(n_rows, np.nan, dtype="float64") for col in CAUSAL_LAG_COLS}
    res["origin_trip_count_last_1h"] = np.zeros(n_rows, dtype="float64")
    res["hist_corridor_hour_count"] = np.zeros(n_rows, dtype="float64")

    row_cids = out["corridor_id"].astype(str).tolist()
    row_hr_locs = out["hour_local"].astype(int).tolist()
    row_wknds = (out["is_weekend"].astype(float) >= 0.5).tolist()
    row_targets = [pd.Timestamp(t) for t in out_targets]
    row_origins = [pd.Timestamp(o) for o in out_origins]

    prev_trip_idx = 0
    pos = 0
    while pos < n_rows:
        cur_ns = sorted_orig_ns[pos]
        end_pos = pos
        while end_pos < n_rows and sorted_orig_ns[end_pos] == cur_ns:
            end_pos += 1

        # Advance completed-trip cursor strictly to arrival_utc <= origin_utc.
        end_trip_idx = int(np.searchsorted(trip_arr_ns, cur_ns, side="right"))
        while prev_trip_idx < end_trip_idx:
            cid = trip_cids[prev_trip_idx]
            d_val = float(trip_delays[prev_trip_idx])
            hourly_delays[(cid, trip_dep_hrs[prev_trip_idx])].append(d_val)
            priors_wknd[(cid, trip_hr_locs[prev_trip_idx], trip_wknds[prev_trip_idx])].append(d_val)
            priors_hr[(cid, trip_hr_locs[prev_trip_idx])].append(d_val)
            priors_cid[cid].append(d_val)
            prev_trip_idx += 1

        o_floor = row_origins[order[pos]].floor("h")
        origin_cache: dict[str, tuple[float, float, float, float, float, float, float]] = {}

        for k in range(pos, end_pos):
            idx = int(order[k])
            cid = row_cids[idx]
            if cid not in origin_cache:
                d1 = hourly_delays.get((cid, o_floor - pd.Timedelta(hours=1)), [])
                d2 = hourly_delays.get((cid, o_floor - pd.Timedelta(hours=2)), [])
                d3 = hourly_delays.get((cid, o_floor - pd.Timedelta(hours=3)), [])
                l1 = float(np.median(d1)) if d1 else np.nan
                l2 = float(np.median(d2)) if d2 else np.nan
                l3 = float(np.median(d3)) if d3 else np.nan
                roll = d1 + d2 + d3
                r_med = float(np.median(roll)) if roll else np.nan
                r_p75 = float(np.percentile(roll, 75)) if roll else np.nan
                trend = float(l1 - r_med) if (np.isfinite(l1) and np.isfinite(r_med)) else np.nan
                cnt1 = float(len(d1))
                origin_cache[cid] = (l1, l2, l3, r_med, r_p75, trend, cnt1)

            l1, l2, l3, r_med, r_p75, trend, cnt1 = origin_cache[cid]
            res["origin_delay_last_1h"][idx] = l1
            res["origin_delay_last_2h"][idx] = l2
            res["origin_delay_last_3h"][idx] = l3
            res["origin_delay_roll3h_median"][idx] = r_med
            res["origin_delay_roll3h_p75"][idx] = r_p75
            res["origin_delay_trend_1h_vs_3h"][idx] = trend
            res["origin_trip_count_last_1h"][idx] = cnt1

            t_hr = row_targets[idx]
            lag24_t = t_hr - pd.Timedelta(hours=24)
            lag48_t = t_hr - pd.Timedelta(hours=48)
            lag168_t = t_hr - pd.Timedelta(hours=168)

            if lag24_t < o_floor:
                vals24 = hourly_delays.get((cid, lag24_t), [])
                if vals24:
                    res["target_delay_lag_24h"][idx] = float(np.median(vals24))
                    res["target_delay_p75_lag_24h"][idx] = float(np.percentile(vals24, 75))
            if lag48_t < o_floor:
                vals48 = hourly_delays.get((cid, lag48_t), [])
                if vals48:
                    res["target_delay_lag_48h"][idx] = float(np.median(vals48))
            if lag168_t < o_floor:
                vals168 = hourly_delays.get((cid, lag168_t), [])
                if vals168:
                    res["target_delay_lag_168h"][idx] = float(np.median(vals168))

            # Expanding prior with hierarchical fallback: (cid, hr, wknd) -> (cid, hr) -> (cid,).
            hr_loc = row_hr_locs[idx]
            wknd = row_wknds[idx]
            p_vals = priors_wknd.get((cid, hr_loc, wknd))
            if not p_vals:
                p_vals = priors_hr.get((cid, hr_loc))
            if not p_vals:
                p_vals = priors_cid.get(cid)
            if p_vals:
                res["hist_corridor_hour_median"][idx] = float(np.median(p_vals))
                res["hist_corridor_hour_p75"][idx] = float(np.percentile(p_vals, 75))
                res["hist_corridor_hour_count"][idx] = float(len(p_vals))

        pos = end_pos

    for col, arr in res.items():
        out[col] = arr
    return out


def build_feature_table_for_pairs(
    pairs_df: pd.DataFrame,
    trips_history_df: pd.DataFrame,
    weather_hourly_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    raw_forecasts_df: pd.DataFrame | None = None,
    calendar_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build complete leak-free feature rows for (corridor_id, origin_utc, target_hour_utc) pairs."""
    out = pairs_df.copy()
    if out.empty:
        for col in FEATURE_COLUMNS:
            out[col] = np.empty(0, dtype="float64")
        return out

    out["origin_utc"] = pd.to_datetime(out["origin_utc"], utc=True)
    out["target_hour_utc"] = pd.to_datetime(out["target_hour_utc"], utc=True).dt.floor("h")
    if "horizon_h" not in out.columns:
        out["horizon_h"] = (
            ((out["target_hour_utc"] - out["origin_utc"].dt.floor("h")).dt.total_seconds() / 3600.0)
            .round()
            .astype("float64")
            + 1.0
        )
    else:
        out["horizon_h"] = out["horizon_h"].astype("float64")

    corridors_cfg = cfg["corridors"]
    route_type_map = {cid: float(c.get("route_type", 3)) for cid, c in corridors_cfg.items()}
    dist_km_map = {
        cid: float(max(0.0, (geom.s_dest_m - geom.s_origin_m) / 1000.0))
        for cid, geom in schedule.corridors.items()
    }

    out["route_type"] = out["corridor_id"].map(route_type_map).fillna(3.0).astype("float64")
    out["corridor_distance_km"] = out["corridor_id"].map(dist_km_map).fillna(5.0).astype("float64")

    # Calendar & known-future GTFS fields.
    cal = calendar_df if calendar_df is not None else load_cluj_calendar()
    tz_name = str(cfg.get("agency", {}).get("timezone", "Europe/Bucharest"))
    out = add_calendar_features(out, ts_col="target_hour_utc", tz_name=tz_name, calendar_df=cal)

    unique_gtfs = out[["corridor_id", "target_hour_utc", "service_id", "hour_local"]].drop_duplicates()
    gtfs_dur_map: dict[tuple[str, pd.Timestamp], float] = {}
    sched_cnt_map: dict[tuple[str, pd.Timestamp], float] = {}
    for row in unique_gtfs.itertuples(index=False):
        cid = str(row.corridor_id)
        t_utc = pd.Timestamp(row.target_hour_utc)
        gtfs_dur_map[(cid, t_utc)] = float(schedule.lookup_gtfs_duration(cid, t_utc.to_pydatetime()))
        sched_cnt_map[(cid, t_utc)] = float(
            schedule.scheduled_trips_in_local_hour(cid, str(row.service_id), int(row.hour_local))
        )

    out["t_gtfs_sec"] = [
        gtfs_dur_map[(str(c), pd.Timestamp(t))]
        for c, t in zip(out["corridor_id"], out["target_hour_utc"], strict=True)
    ]
    out["scheduled_trips_in_hour"] = [
        sched_cnt_map[(str(c), pd.Timestamp(t))]
        for c, t in zip(out["corridor_id"], out["target_hour_utc"], strict=True)
    ]

    out = align_weather_for_pairs(out, weather_hourly_df, raw_forecasts_df=raw_forecasts_df)
    out = compute_causal_lag_features(out, trips_history_df)
    out = encode_categoricals(out)

    # Ensure every model feature is float64 so NaNs never collide with int64 MLflow signatures.
    for col in FEATURE_COLUMNS:
        out[col] = out[col].astype("float64")
    return out


def build_training_table_at_cutoff(
    cutoff_utc: pd.Timestamp,
    trips_df: pd.DataFrame,
    weather_hourly_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    horizon_hours: int = 6,
    raw_forecasts_df: pd.DataFrame | None = None,
    calendar_df: pd.DataFrame | None = None,
    granularity: str = "trip",
) -> pd.DataFrame:
    """Build horizon-expanded training table strictly from trips completed <= cutoff_utc."""
    cutoff_ts = pd.Timestamp(cutoff_utc, tz="UTC") if pd.Timestamp(cutoff_utc).tzinfo is None else pd.Timestamp(cutoff_utc).tz_convert("UTC")
    hist_trips = trips_df[pd.to_datetime(trips_df["arrival_utc"], utc=True) <= cutoff_ts].copy()
    if hist_trips.empty:
        return pd.DataFrame()

    hist_trips["departure_utc"] = pd.to_datetime(hist_trips["departure_utc"], utc=True)
    hist_trips["target_hour_utc"] = hist_trips["departure_utc"].dt.floor("h")

    if granularity == "hourly":
        base = (
            hist_trips.groupby(["corridor_id", "target_hour_utc"], as_index=False)
            .agg(
                y_actual_sec=("t_actual_sec", "median"),
                y_delay_sec=("delay_sec", "median"),
                t_gtfs_obs=("t_gtfs_sec", "median"),
            )
        )
        base["departure_utc"] = base["target_hour_utc"]
    elif granularity == "trip":
        base = hist_trips[
            ["corridor_id", "departure_utc", "target_hour_utc", "t_actual_sec", "delay_sec"]
        ].rename(columns={"t_actual_sec": "y_actual_sec", "delay_sec": "y_delay_sec"})
    else:
        raise ValueError(f"Unsupported granularity: {granularity!r}")

    expanded_parts: list[pd.DataFrame] = []
    weight = 1.0 / float(horizon_hours)
    for h in range(1, horizon_hours + 1):
        part = base.copy()
        part["horizon_h"] = float(h)
        part["origin_utc"] = part["target_hour_utc"] - pd.Timedelta(hours=h - 1)
        part["sample_weight"] = weight
        expanded_parts.append(part)

    pairs = pd.concat(expanded_parts, ignore_index=True)
    feat_df = build_feature_table_for_pairs(
        pairs,
        trips_history_df=hist_trips,
        weather_hourly_df=weather_hourly_df,
        schedule=schedule,
        cfg=cfg,
        raw_forecasts_df=raw_forecasts_df,
        calendar_df=calendar_df,
    )
    tz_name = str(cfg.get("agency", {}).get("timezone", "Europe/Bucharest"))
    dep_local = pd.to_datetime(feat_df["departure_utc"], utc=True).dt.tz_convert(tz_name)
    feat_df["is_rush_hour_exact"] = is_rush_hour_timestamp(dep_local)
    return feat_df


def build_inference_table_at_cutoff(
    cutoff_utc: pd.Timestamp,
    horizon_hours: int,
    trips_history_df: pd.DataFrame,
    weather_hourly_df: pd.DataFrame,
    schedule: GTFSSchedule,
    cfg: dict[str, Any],
    raw_forecasts_df: pd.DataFrame | None = None,
    calendar_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the (corridor x horizon) inference grid at cutoff_utc with zero future leakage."""
    cutoff_ts = pd.Timestamp(cutoff_utc, tz="UTC") if pd.Timestamp(cutoff_utc).tzinfo is None else pd.Timestamp(cutoff_utc).tz_convert("UTC")
    hist_trips = trips_history_df[
        pd.to_datetime(trips_history_df["arrival_utc"], utc=True) <= cutoff_ts
    ].copy()

    rows = []
    for cid in schedule.corridors:
        for h in range(1, horizon_hours + 1):
            rows.append(
                {
                    "corridor_id": cid,
                    "origin_utc": cutoff_ts,
                    "target_hour_utc": cutoff_ts + pd.Timedelta(hours=h - 1),
                    "horizon_h": float(h),
                }
            )
    pairs = pd.DataFrame(rows)
    return build_feature_table_for_pairs(
        pairs,
        trips_history_df=hist_trips,
        weather_hourly_df=weather_hourly_df,
        schedule=schedule,
        cfg=cfg,
        raw_forecasts_df=raw_forecasts_df,
        calendar_df=calendar_df,
    )
