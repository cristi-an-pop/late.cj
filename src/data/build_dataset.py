from __future__ import annotations

import argparse
import io
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from src.data.gtfs_schedule import load_gtfs_schedule
from src.data.schema import (
    HOURLY_SERIES_SCHEMA,
    TRIPS_SCHEMA,
    WEATHER_HOURLY_SCHEMA,
    aggregate_trips_to_hourly,
    empty_frame_for_schema,
    write_parquet_with_schema,
)
from src.data.synthetic import generate_synthetic_dataset
from src.ingest.config import DEFAULT_CONFIG_PATH, load_config
from src.io_utils import git_repo_root
from src.labelling.rule_geofence import label_all_corridors_geofence
from src.labelling.rule_polyline import label_all_corridors_polyline


def _read_parquet_source(
    subdir: str,
    input_dir: Path | None = None,
    git_ref: str = "origin/data-snapshots",
) -> list[pd.DataFrame]:
    if input_dir is not None:
        base = input_dir / subdir
        if not base.exists():
            return []
        return [pq.read_table(p).to_pandas() for p in sorted(base.rglob("*.parquet"))]

    repo_root = git_repo_root()
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar", git_ref, subdir],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--verify", git_ref],
            capture_output=True,
            check=True,
        )
        return []

    frames: list[pd.DataFrame] = []
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if member.isfile() and member.name.endswith(".parquet"):
                fh = tf.extractfile(member)
                if fh is not None:
                    frames.append(pq.read_table(io.BytesIO(fh.read())).to_pandas())
    return frames


def load_vehicle_pings(
    input_dir: Path | None = None,
    git_ref: str = "origin/data-snapshots",
) -> pd.DataFrame:
    """Load and globally deduplicate raw Tranzy vehicle GPS shards."""
    frames = _read_parquet_source("raw/vehicles", input_dir=input_dir, git_ref=git_ref)
    if not frames:
        return pd.DataFrame(
            columns=[
                "vehicle_id",
                "label",
                "latitude",
                "longitude",
                "timestamp_utc",
                "poll_utc",
                "speed",
                "route_id",
                "trip_id",
                "vehicle_type",
            ]
        )
    df = pd.concat(frames, ignore_index=True)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["poll_utc"] = pd.to_datetime(df["poll_utc"], utc=True)
    df = (
        df.sort_values(["timestamp_utc", "poll_utc", "vehicle_id"])
        .drop_duplicates(subset=["vehicle_id", "timestamp_utc"], keep="first")
        .reset_index(drop=True)
    )
    return df


def load_weather_hourly(
    input_dir: Path | None = None,
    git_ref: str = "origin/data-snapshots",
) -> pd.DataFrame:
    """Load Open-Meteo current + 1h-ahead forecast shards aligned by hour_utc."""
    cur_frames = _read_parquet_source("raw/weather/current", input_dir=input_dir, git_ref=git_ref)
    if not cur_frames:
        return empty_frame_for_schema(WEATHER_HOURLY_SCHEMA)

    cur_df = pd.concat(cur_frames, ignore_index=True)
    cur_df["observation_time_utc"] = pd.to_datetime(cur_df["observation_time_utc"], utc=True)
    cur_df["fetched_at_utc"] = pd.to_datetime(cur_df["fetched_at_utc"], utc=True)
    cur_df["hour_utc"] = cur_df["observation_time_utc"].dt.floor("h")
    cur_df = (
        cur_df.sort_values("fetched_at_utc")
        .drop_duplicates(subset=["hour_utc"], keep="last")
        .sort_values("hour_utc")
        .reset_index(drop=True)
    )

    fc_frames = _read_parquet_source("raw/weather/forecast_24h", input_dir=input_dir, git_ref=git_ref)
    fc_map: dict[pd.Timestamp, pd.Series] = {}
    if fc_frames:
        fc_df = pd.concat(fc_frames, ignore_index=True)
        fc_df["target_time_utc"] = pd.to_datetime(fc_df["target_time_utc"], utc=True).dt.floor("h")
        fc_df["forecast_issued_at_utc"] = pd.to_datetime(fc_df["forecast_issued_at_utc"], utc=True)
        # Prefer horizon_hours == 1 (true 1h-ahead forecast), fallback to smallest non-negative horizon.
        fc_df["horizon_pref"] = fc_df["horizon_hours"].apply(lambda h: 0 if h == 1 else int(abs(h)) + 1)
        fc_df = (
            fc_df.sort_values(["target_time_utc", "horizon_pref", "forecast_issued_at_utc"])
            .drop_duplicates(subset=["target_time_utc"], keep="first")
        )
        fc_map = {pd.Timestamp(r["target_time_utc"]): r for _, r in fc_df.iterrows()}

    rows: list[dict[str, Any]] = []
    for _, cur in cur_df.iterrows():
        h_utc = pd.Timestamp(cur["hour_utc"])
        fc = fc_map.get(h_utc)

        precip = cur.get("precipitation")
        rain = cur.get("rain")
        snow = cur.get("snowfall")
        temp = cur.get("temperature_2m")
        is_snowing = bool(pd.notna(snow) and snow > 0)

        rows.append(
            {
                "hour_utc": h_utc,
                "temperature_2m": temp,
                "relative_humidity_2m": cur.get("relative_humidity_2m"),
                "apparent_temperature": cur.get("apparent_temperature"),
                "precipitation": precip,
                "rain": rain,
                "snowfall": snow,
                "weather_code": cur.get("weather_code"),
                "cloud_cover": cur.get("cloud_cover"),
                "wind_speed_10m": cur.get("wind_speed_10m"),
                "fc_1h_temperature_2m": fc.get("temperature_2m") if fc is not None else None,
                "fc_1h_precipitation": fc.get("precipitation") if fc is not None else None,
                "fc_1h_precipitation_probability": (
                    fc.get("precipitation_probability") if fc is not None else None
                ),
                "fc_1h_snowfall": fc.get("snowfall") if fc is not None else None,
                "fc_1h_wind_speed_10m": fc.get("wind_speed_10m") if fc is not None else None,
                "fc_1h_visibility": fc.get("visibility") if fc is not None else None,
                "fc_1h_weather_code": fc.get("weather_code") if fc is not None else None,
                "is_raining": bool(
                    (pd.notna(rain) and rain > 0) or (pd.notna(precip) and precip > 0 and not is_snowing)
                ),
                "is_snowing": is_snowing,
                "is_freezing": bool(pd.notna(temp) and temp <= 0.0),
                "source": "real",
            }
        )

    return pd.DataFrame(rows).loc[:, WEATHER_HOURLY_SCHEMA.names]


def build_dataset(
    source: str,
    rule: str,
    output_dir: Path,
    cfg_path: Path = DEFAULT_CONFIG_PATH,
    git_ref: str = "origin/data-snapshots",
    input_dir: Path | None = None,
    gtfs_path: Path | None = None,
    radius_m: float = 50.0,
    max_lateral_m: float = 60.0,
    n_days: int = 21,
    seed: int = 42,
) -> dict[str, Any]:
    """Build processed trips, hourly time series, and weather Parquet datasets."""
    cfg = load_config(cfg_path)
    schedule = load_gtfs_schedule(cfg, gtfs_path=gtfs_path, git_ref=git_ref)
    output_dir.mkdir(parents=True, exist_ok=True)

    rules = ["A", "B"] if rule.lower() == "both" else [rule.upper()]
    summary: dict[str, Any] = {"source": source, "rules": rules, "files": {}}

    if source == "synthetic":
        syn = generate_synthetic_dataset(schedule=schedule, n_days=n_days, seed=seed)
        weather_df = syn["weather_hourly"]
        trips_by_rule = {"A": syn["trips_A"], "B": syn["trips_B"]}
        hourly_by_rule = {"A": syn["hourly_A"], "B": syn["hourly_B"]}
    elif source == "real":
        pings_df = load_vehicle_pings(input_dir=input_dir, git_ref=git_ref)
        weather_df = load_weather_hourly(input_dir=input_dir, git_ref=git_ref)
        summary["raw_pings"] = len(pings_df)

        if not pings_df.empty:
            start_utc = pings_df["timestamp_utc"].min().floor("h").to_pydatetime()
            end_utc = pings_df["timestamp_utc"].max().floor("h").to_pydatetime()
        else:
            start_utc = end_utc = None

        trips_by_rule = {}
        hourly_by_rule = {}
        if "A" in rules:
            ta, da = label_all_corridors_geofence(pings_df, schedule, radius_m=radius_m, source="real")
            trips_by_rule["A"] = ta
            hourly_by_rule["A"] = aggregate_trips_to_hourly(
                ta, schedule, rule="A", source="real", start_utc=start_utc, end_utc=end_utc
            )
            summary["diagnostics_A"] = da
        if "B" in rules:
            tb, db = label_all_corridors_polyline(
                pings_df, schedule, max_lateral_m=max_lateral_m, source="real"
            )
            trips_by_rule["B"] = tb
            hourly_by_rule["B"] = aggregate_trips_to_hourly(
                tb, schedule, rule="B", source="real", start_utc=start_utc, end_utc=end_utc
            )
            summary["diagnostics_B"] = db
    else:
        raise ValueError(f"Unsupported source: {source!r}")

    w_path = write_parquet_with_schema(weather_df, WEATHER_HOURLY_SCHEMA, output_dir / "weather_hourly.parquet")
    summary["files"]["weather_hourly"] = {"path": str(w_path), "rows": len(weather_df)}

    for r in rules:
        t_df = trips_by_rule[r]
        h_df = hourly_by_rule[r]
        t_path = write_parquet_with_schema(t_df, TRIPS_SCHEMA, output_dir / f"trips_rule_{r}.parquet")
        h_path = write_parquet_with_schema(
            h_df, HOURLY_SERIES_SCHEMA, output_dir / f"hourly_series_rule_{r}.parquet"
        )
        summary["files"][f"trips_rule_{r}"] = {"path": str(t_path), "rows": len(t_df)}
        summary["files"][f"hourly_series_rule_{r}"] = {"path": str(h_path), "rows": len(h_df)}

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build processed trips, hourly series, and weather Parquet files.")
    parser.add_argument("--source", choices=["real", "synthetic"], required=True)
    parser.add_argument("--rule", choices=["A", "B", "both"], default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--git-ref", type=str, default="origin/data-snapshots")
    parser.add_argument("--input-dir", type=Path, default=None, help="Optional local raw root instead of git-ref")
    parser.add_argument("--gtfs-path", type=Path, default=None, help="Optional local CLUJ.zip path")
    parser.add_argument("--radius-m", type=float, default=50.0)
    parser.add_argument("--max-lateral-m", type=float, default=60.0)
    parser.add_argument("--days", type=int, default=21, help="Days to generate for --source synthetic")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = build_dataset(
        source=args.source,
        rule=args.rule,
        output_dir=args.output_dir,
        cfg_path=args.config,
        git_ref=args.git_ref,
        input_dir=args.input_dir,
        gtfs_path=args.gtfs_path,
        radius_m=args.radius_m,
        max_lateral_m=args.max_lateral_m,
        n_days=args.days,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
