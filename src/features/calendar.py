from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.constants import DEFAULT_TIMEZONE

DEFAULT_CALENDAR_PATH = Path("data/external/cluj_calendar.csv")


def load_cluj_calendar(path: Path | str = DEFAULT_CALENDAR_PATH) -> pd.DataFrame:
    """Load the Cluj-Napoca local calendar CSV (holidays, UBB semester, Christmas Fair)."""
    cal_path = Path(path)
    if not cal_path.exists():
        alt = Path(__file__).resolve().parents[2] / DEFAULT_CALENDAR_PATH
        if alt.exists():
            cal_path = alt
    df = pd.read_csv(cal_path, dtype={"date_local": str})
    for col in (
        "is_public_holiday",
        "is_ubb_semester",
        "is_christmas_fair",
        "christmas_fair_evening_peak",
    ):
        df[col] = df[col].fillna(0).astype(int)
    return df


def is_rush_hour_timestamp(dt_local: pd.Series) -> pd.Series:
    """Return exact weekday rush-hour boolean mask: 07:30-09:30 and 16:30-18:30 EET."""
    s = pd.to_datetime(dt_local)
    dow = s.dt.day_of_week
    minutes = s.dt.hour * 60 + s.dt.minute
    is_weekday = dow < 5
    am_rush = (minutes >= 7 * 60 + 30) & (minutes < 9 * 60 + 30)
    pm_rush = (minutes >= 16 * 60 + 30) & (minutes < 18 * 60 + 30)
    return (is_weekday & (am_rush | pm_rush)).astype(bool)


def service_id_from_dow(dow_local: pd.Series) -> pd.Series:
    """Map local weekday (0=Mon..6=Sun) to Cluj GTFS service_id (LV/S/D)."""
    return pd.Series(
        np.where(dow_local < 5, "LV", np.where(dow_local == 5, "S", "D")),
        index=dow_local.index,
        dtype="object",
    )


def add_calendar_features(
    df: pd.DataFrame,
    ts_col: str = "target_hour_utc",
    tz_name: str = DEFAULT_TIMEZONE,
    calendar_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach strictly known-future cyclical time, rush-hour, and Cluj calendar features."""
    out = df.copy()
    tz = ZoneInfo(tz_name)
    ts_utc = pd.to_datetime(out[ts_col], utc=True)
    dt_local = ts_utc.dt.tz_convert(tz)

    hour_local = dt_local.dt.hour.astype("float64")
    dow_local = dt_local.dt.day_of_week.astype("float64")
    date_local = dt_local.dt.strftime("%Y-%m-%d")

    out["date_local"] = date_local
    out["hour_local"] = hour_local
    out["hour_sin"] = np.sin(2.0 * np.pi * hour_local / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_local / 24.0)
    out["dow_local"] = dow_local
    out["dow_sin"] = np.sin(2.0 * np.pi * dow_local / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow_local / 7.0)
    out["is_weekend"] = (dow_local >= 5.0).astype("float64")
    out["service_id"] = service_id_from_dow(dow_local)

    is_weekday = dow_local < 5.0
    out["is_am_rush"] = (is_weekday & hour_local.isin([7.0, 8.0, 9.0])).astype("float64")
    out["is_pm_rush"] = (is_weekday & hour_local.isin([16.0, 17.0, 18.0])).astype("float64")
    out["is_rush_hour"] = ((out["is_am_rush"] > 0.5) | (out["is_pm_rush"] > 0.5)).astype("float64")

    cal = calendar_df if calendar_df is not None else load_cluj_calendar()
    cal_small = cal[
        ["date_local", "is_public_holiday", "is_ubb_semester", "christmas_fair_evening_peak"]
    ].drop_duplicates(subset=["date_local"])

    merged = out[["date_local"]].merge(cal_small, on="date_local", how="left")
    out["is_public_holiday"] = merged["is_public_holiday"].fillna(0.0).to_numpy(dtype="float64")
    out["is_ubb_semester"] = merged["is_ubb_semester"].fillna(0.0).to_numpy(dtype="float64")
    fair_day = merged["christmas_fair_evening_peak"].fillna(0.0).to_numpy(dtype="float64")
    in_evening = ((hour_local >= 17.0) & (hour_local <= 21.0)).to_numpy(dtype=bool)
    out["is_christmas_fair_peak"] = ((fair_day > 0.5) & in_evening).astype("float64")
    return out
