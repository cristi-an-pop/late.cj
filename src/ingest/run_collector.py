from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Any

import requests

from src.ingest.config import DEFAULT_CONFIG_PATH, load_config
from src.ingest.gtfs import snapshot_gtfs
from src.ingest.tranzy import collect_vehicle_batch, snapshot_tranzy_static
from src.ingest.weather import collect_weather


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run late.cj live data collector batch.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to routes.yaml")
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Root directory for raw/ outputs")
    parser.add_argument("--duration-sec", type=int, default=None, help="Override batch polling duration in seconds")
    parser.add_argument("--poll-interval-sec", type=int, default=None, help="Override polling interval in seconds")
    parser.add_argument("--skip-gtfs", action="store_true", help="Skip daily GTFS zip snapshot")
    parser.add_argument("--skip-static", action="store_true", help="Skip daily Tranzy static endpoint snapshot")
    parser.add_argument("--skip-weather", action="store_true", help="Skip hourly Open-Meteo weather snapshot")
    parser.add_argument("--force-gtfs", action="store_true", help="Force GTFS re-download even if today's exists")
    parser.add_argument("--force-weather", action="store_true", help="Force weather snapshot even if this hour exists")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    api_key = os.environ.get("TRANZY_API_KEY", "").strip()
    if not api_key:
        print("Error: TRANZY_API_KEY environment variable is not set.", file=sys.stderr)
        return 1

    duration_sec = (
        args.duration_sec
        if args.duration_sec is not None
        else int(cfg["collector"]["batch_duration_sec"])
    )

    summary: dict[str, Any] = {}

    if not args.skip_gtfs:
        try:
            summary["gtfs"] = snapshot_gtfs(args.output_dir, cfg, force=args.force_gtfs)
        except (requests.RequestException, zipfile.BadZipFile, ValueError, OSError) as exc:
            summary["gtfs"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    if not args.skip_static:
        try:
            summary["tranzy_static"] = snapshot_tranzy_static(args.output_dir, cfg, api_key=api_key)
        except (requests.RequestException, ValueError, OSError) as exc:
            summary["tranzy_static"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    if not args.skip_weather:
        try:
            summary["weather"] = collect_weather(args.output_dir, cfg, force=args.force_weather)
        except (requests.RequestException, KeyError, ValueError, OSError) as exc:
            summary["weather"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    summary["vehicles"] = collect_vehicle_batch(
        output_dir=args.output_dir,
        cfg=cfg,
        api_key=api_key,
        duration_sec=duration_sec,
        poll_interval_override=args.poll_interval_sec,
    )

    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
