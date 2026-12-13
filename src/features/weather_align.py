from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.build_dataset import _read_parquet_source

FORECAST_WEATHER_COLS = [
    "fc_temperature_2m",
    "fc_precipitation",
    "fc_precipitation_probability",
    "fc_snowfall",
    "fc_wind_speed_10m",
    "fc_visibility",
    "fc_weather_code",
    "fc_is_raining",
    "fc_is_snowing",
    "fc_is_freezing",
    "fc_weather_missing",
]

PAST_WEATHER_COLS = [
    "obs_temp_last_1h",
    "obs_precip_roll3h_sum",
    "obs_snow_roll3h_sum",
    "obs_is_wet_last_1h",
]


def load_raw_forecast_shards(
    input_dir: Path | None = None,
    git_ref: str = "origin/data-snapshots",
) -> pd.DataFrame:
    """Load raw Open-Meteo 24h forecast shards preserving forecast_issued_at_utc."""
    frames = _read_parquet_source("raw/weather/forecast_24h", input_dir=input_dir, git_ref=git_ref)
    if not frames:
        return pd.DataFrame(
            columns=[
                "forecast_issued_at_utc",
                "target_time_utc",
                "horizon_hours",
                "temperature_2m",
                "precipitation",
                "precipitation_probability",
                "snowfall",
                "wind_speed_10m",
                "visibility",
                "weather_code",
            ]
        )
    df = pd.concat(frames, ignore_index=True)
    df["forecast_issued_at_utc"] = pd.to_datetime(df["forecast_issued_at_utc"], utc=True)
    df["target_time_utc"] = pd.to_datetime(df["target_time_utc"], utc=True).dt.floor("h")
    return df.sort_values(["target_time_utc", "forecast_issued_at_utc"]).reset_index(drop=True)


def _lookup_origin_forecast_map(
    unique_pairs: pd.DataFrame,
    raw_forecasts_df: pd.DataFrame | None,
    weather_hourly_df: pd.DataFrame,
) -> dict[tuple[pd.Timestamp, pd.Timestamp], dict[str, float]]:
    """Resolve latest forecast row issued <= origin_utc for each (origin_utc, target_hour_utc)."""
    result: dict[tuple[pd.Timestamp, pd.Timestamp], dict[str, float]] = {}

    is_synthetic = (
        not weather_hourly_df.empty
        and "source" in weather_hourly_df.columns
        and (weather_hourly_df["source"] == "synthetic").all()
    )

    # Index raw forecast shards by target_time_utc for fast binary/filter lookup.
    fc_by_target: dict[pd.Timestamp, pd.DataFrame] = {}
    if raw_forecasts_df is not None and not raw_forecasts_df.empty:
        rf = raw_forecasts_df.copy()
        rf["forecast_issued_at_utc"] = pd.to_datetime(rf["forecast_issued_at_utc"], utc=True)
        rf["target_time_utc"] = pd.to_datetime(rf["target_time_utc"], utc=True).dt.floor("h")
        rf = rf.sort_values("forecast_issued_at_utc")
        for t_utc, grp in rf.groupby("target_time_utc", sort=False):
            fc_by_target[pd.Timestamp(t_utc)] = grp

    wh_by_hour: dict[pd.Timestamp, dict[str, float]] = {}
    if not weather_hourly_df.empty:
        wh = weather_hourly_df.copy()
        wh["hour_utc"] = pd.to_datetime(wh["hour_utc"], utc=True).dt.floor("h")
        wh = wh.drop_duplicates("hour_utc", keep="last")
        fc_1h_fields = [
            ("fc_temperature_2m", "fc_1h_temperature_2m"),
            ("fc_precipitation", "fc_1h_precipitation"),
            ("fc_precipitation_probability", "fc_1h_precipitation_probability"),
            ("fc_snowfall", "fc_1h_snowfall"),
            ("fc_wind_speed_10m", "fc_1h_wind_speed_10m"),
            ("fc_visibility", "fc_1h_visibility"),
            ("fc_weather_code", "fc_1h_weather_code"),
        ]
        col_arrays = {
            dst: (
                pd.to_numeric(wh[src], errors="coerce").to_numpy(dtype=np.float64)
                if src in wh.columns
                else np.full(len(wh), np.nan, dtype=np.float64)
            )
            for dst, src in fc_1h_fields
        }
        for i, h_utc in enumerate(wh["hour_utc"]):
            wh_by_hour[pd.Timestamp(h_utc)] = {dst: float(arr[i]) for dst, arr in col_arrays.items()}

    empty_fc = dict.fromkeys(
        (
            "fc_temperature_2m",
            "fc_precipitation",
            "fc_precipitation_probability",
            "fc_snowfall",
            "fc_wind_speed_10m",
            "fc_visibility",
            "fc_weather_code",
        ),
        float("nan"),
    )

    for row in unique_pairs.itertuples(index=False):
        origin_utc = pd.Timestamp(row.origin_utc)
        target_utc = pd.Timestamp(row.target_hour_utc)
        horizon_h = int(row.horizon_h)
        key = (origin_utc, target_utc)

        chosen = None
        if target_utc in fc_by_target:
            grp = fc_by_target[target_utc]
            eligible = grp[grp["forecast_issued_at_utc"] <= origin_utc]
            if not eligible.empty:
                chosen = eligible.iloc[-1]

        if chosen is not None:
            result[key] = {
                "fc_temperature_2m": _to_float(chosen.get("temperature_2m")),
                "fc_precipitation": _to_float(chosen.get("precipitation")),
                "fc_precipitation_probability": _to_float(chosen.get("precipitation_probability")),
                "fc_snowfall": _to_float(chosen.get("snowfall")),
                "fc_wind_speed_10m": _to_float(chosen.get("wind_speed_10m")),
                "fc_visibility": _to_float(chosen.get("visibility")),
                "fc_weather_code": _to_float(chosen.get("weather_code")),
            }
            continue

        # Fallback: synthetic data (no separate raw forecast_24h shards) or real h == 1
        # when fc_1h_* was issued at target_utc - 1h == origin_utc.
        if (is_synthetic or horizon_h <= 1) and target_utc in wh_by_hour:
            result[key] = wh_by_hour[target_utc]
        else:
            result[key] = empty_fc

    return result


def _to_float(val: object) -> float:
    if val is None or pd.isna(val):
        return float("nan")
    return float(val)


def align_weather_for_pairs(
    pairs_df: pd.DataFrame,
    weather_hourly_df: pd.DataFrame,
    raw_forecasts_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach strictly causal origin-issued forecasts (fc_*) and past-only observations (obs_*)."""
    out = pairs_df.copy()
    if out.empty:
        for col in FORECAST_WEATHER_COLS + PAST_WEATHER_COLS:
            out[col] = np.empty(0, dtype="float64")
        return out

    out["origin_utc"] = pd.to_datetime(out["origin_utc"], utc=True)
    out["target_hour_utc"] = pd.to_datetime(out["target_hour_utc"], utc=True).dt.floor("h")
    if "horizon_h" not in out.columns:
        out["horizon_h"] = (
            ((out["target_hour_utc"] - out["origin_utc"].dt.floor("h")).dt.total_seconds() / 3600.0)
            .round()
            .astype("int64")
            + 1
        )

    unique_pairs = out[["origin_utc", "target_hour_utc", "horizon_h"]].drop_duplicates()
    fc_map = _lookup_origin_forecast_map(unique_pairs, raw_forecasts_df, weather_hourly_df)

    fc_records = [fc_map[(o, t)] for o, t in zip(out["origin_utc"], out["target_hour_utc"], strict=True)]
    fc_frame = pd.DataFrame(fc_records, index=out.index)
    for col in fc_frame.columns:
        out[col] = fc_frame[col].astype("float64")

    # Binary flags derived strictly from forecast columns (never observed weather).
    fc_snow = out["fc_snowfall"].fillna(0.0)
    fc_precip = out["fc_precipitation"].fillna(0.0)
    out["fc_is_snowing"] = (fc_snow > 0.0).astype("float64")
    out["fc_is_raining"] = ((fc_precip > 0.0) & (out["fc_is_snowing"] < 0.5)).astype("float64")
    out["fc_is_freezing"] = (
        out["fc_temperature_2m"].notna() & (out["fc_temperature_2m"] <= 0.0)
    ).astype("float64")
    out["fc_weather_missing"] = out["fc_temperature_2m"].isna().astype("float64")

    # Past-only observed weather: strictly hour_utc <= origin_utc.floor("h") - 1h.
    obs_temp_map: dict[pd.Timestamp, float] = {}
    obs_precip_map: dict[pd.Timestamp, float] = {}
    obs_snow_map: dict[pd.Timestamp, float] = {}
    if not weather_hourly_df.empty:
        wh = weather_hourly_df.copy()
        wh["hour_utc"] = pd.to_datetime(wh["hour_utc"], utc=True).dt.floor("h")
        wh = wh.drop_duplicates("hour_utc", keep="last")
        hours = [pd.Timestamp(h) for h in wh["hour_utc"]]
        temps = pd.to_numeric(wh["temperature_2m"], errors="coerce").to_numpy(dtype=np.float64)
        precips = pd.to_numeric(wh["precipitation"], errors="coerce").to_numpy(dtype=np.float64)
        snows = pd.to_numeric(wh["snowfall"], errors="coerce").to_numpy(dtype=np.float64)
        obs_temp_map = dict(zip(hours, temps.tolist(), strict=True))
        obs_precip_map = dict(zip(hours, precips.tolist(), strict=True))
        obs_snow_map = dict(zip(hours, snows.tolist(), strict=True))

    origin_floor = out["origin_utc"].dt.floor("h")
    unique_origins = origin_floor.drop_duplicates()
    past_by_origin: dict[pd.Timestamp, tuple[float, float, float, float]] = {}
    for o in unique_origins:
        h1 = o - pd.Timedelta(hours=1)
        h2 = o - pd.Timedelta(hours=2)
        h3 = o - pd.Timedelta(hours=3)

        t_last = obs_temp_map.get(h1, float("nan"))
        p_vals = [obs_precip_map[h] for h in (h1, h2, h3) if h in obs_precip_map and pd.notna(obs_precip_map[h])]
        s_vals = [obs_snow_map[h] for h in (h1, h2, h3) if h in obs_snow_map and pd.notna(obs_snow_map[h])]
        p_sum = float(sum(p_vals)) if p_vals else float("nan")
        s_sum = float(sum(s_vals)) if s_vals else float("nan")
        wet = 1.0 if (pd.notna(p_sum) and p_sum > 0.0) or (pd.notna(s_sum) and s_sum > 0.0) else 0.0
        past_by_origin[o] = (t_last, p_sum, s_sum, wet)

    past_arr = np.array([past_by_origin[o] for o in origin_floor], dtype="float64")
    out["obs_temp_last_1h"] = past_arr[:, 0]
    out["obs_precip_roll3h_sum"] = past_arr[:, 1]
    out["obs_snow_roll3h_sum"] = past_arr[:, 2]
    out["obs_is_wet_last_1h"] = past_arr[:, 3]
    return out
