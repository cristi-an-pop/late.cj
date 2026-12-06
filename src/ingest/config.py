from __future__ import annotations

import os
from datetime import UTC, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

DEFAULT_CONFIG_PATH = Path("configs/routes.yaml")


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in config {cfg_path}")
    return data


def _parse_hhmm(value: str) -> time:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time string: {value!r}")
    return time(hour=int(parts[0]), minute=int(parts[1]))


def to_agency_local_time(now_utc: datetime, cfg: dict[str, Any]) -> datetime:
    """Convert a datetime to the agency's local timezone (defaults to UTC if naive)."""
    tz_name = cfg.get("agency", {}).get("timezone", "Europe/Bucharest")
    aware_utc = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=UTC)
    return aware_utc.astimezone(ZoneInfo(tz_name))


def is_service_hours(now_utc: datetime, cfg: dict[str, Any]) -> bool:
    """Return True if the agency local time falls inside CTP active service hours."""
    collector_cfg = cfg["collector"]
    start_t = _parse_hhmm(collector_cfg["active_hours_start_eet"])
    end_t = _parse_hhmm(collector_cfg["active_hours_end_eet"])
    local_t = to_agency_local_time(now_utc, cfg).time()

    if start_t <= end_t:
        return start_t <= local_t <= end_t
    # Window wraps past midnight (e.g., 04:30 to 00:15 next day).
    return local_t >= start_t or local_t <= end_t


def resolve_poll_interval(
    now_utc: datetime,
    cfg: dict[str, Any],
    override_sec: int | None = None,
) -> int:
    """Resolve polling interval with priority: CLI override > env var > schedule."""
    if override_sec is not None:
        if override_sec <= 0:
            raise ValueError("poll interval override must be positive")
        return int(override_sec)

    env_val = os.environ.get("POLL_INTERVAL_SEC", "").strip()
    if env_val:
        parsed = int(env_val)
        if parsed <= 0:
            raise ValueError("POLL_INTERVAL_SEC must be positive")
        return parsed

    collector_cfg = cfg["collector"]
    if is_service_hours(now_utc, cfg):
        return int(collector_cfg["active_poll_interval_sec"])
    return int(collector_cfg["overnight_poll_interval_sec"])
