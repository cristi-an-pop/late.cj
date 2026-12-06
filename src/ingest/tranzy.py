from __future__ import annotations
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from src.ingest.config import resolve_poll_interval, to_agency_local_time

VEHICLES_SCHEMA = pa.schema(
    [
        pa.field("vehicle_id", pa.string(), nullable=False),
        pa.field("label", pa.string(), nullable=True),
        pa.field("latitude", pa.float64(), nullable=False),
        pa.field("longitude", pa.float64(), nullable=False),
        pa.field("timestamp_utc", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("poll_utc", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("speed", pa.float64(), nullable=True),
        pa.field("route_id", pa.int64(), nullable=True),
        pa.field("trip_id", pa.string(), nullable=True),
        pa.field("vehicle_type", pa.int64(), nullable=True),
    ]
)


@dataclass
class FetchResult:
    """Outcome of a single GET /vehicles request."""

    status: int
    etag: str | None = None
    data: list[dict[str, Any]] | None = None
    retry_after_sec: int | None = None
    error: str | None = None


def parse_utc_timestamp(ts_str: str | None) -> datetime | None:
    """Parse Tranzy vehicle timestamp strings into timezone-aware UTC datetimes."""
    if not ts_str or not isinstance(ts_str, str):
        return None
    raw = ts_str.strip()
    if not raw:
        return None
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _to_int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def filter_and_normalize_vehicles(
    records: list[dict[str, Any]],
    poll_utc: datetime,
    max_age_sec: int = 600,
) -> tuple[list[dict[str, Any]], int]:
    """Filter stale/malformed GPS pings and normalize fields to VEHICLES_SCHEMA."""
    aware_poll = poll_utc if poll_utc.tzinfo else poll_utc.replace(tzinfo=UTC)
    aware_poll = aware_poll.astimezone(UTC)

    normalized: list[dict[str, Any]] = []
    dropped = 0

    for rec in records:
        if not isinstance(rec, dict):
            dropped += 1
            continue

        vid = rec.get("id")
        lat = _to_float_or_none(rec.get("latitude"))
        lon = _to_float_or_none(rec.get("longitude"))
        ts_utc = parse_utc_timestamp(rec.get("timestamp"))

        if vid is None or str(vid).strip() == "" or lat is None or lon is None or ts_utc is None:
            dropped += 1
            continue

        age_sec = (aware_poll - ts_utc).total_seconds()
        if age_sec > max_age_sec or age_sec < -120:
            dropped += 1
            continue

        raw_label = rec.get("label")
        label = str(raw_label).strip() if raw_label is not None and str(raw_label).strip() else None

        raw_trip = rec.get("trip_id")
        trip_id = str(raw_trip).strip() if raw_trip is not None and str(raw_trip).strip() else None

        normalized.append(
            {
                "vehicle_id": str(vid).strip(),
                "label": label,
                "latitude": lat,
                "longitude": lon,
                "timestamp_utc": ts_utc,
                "poll_utc": aware_poll,
                "speed": _to_float_or_none(rec.get("speed")),
                "route_id": _to_int_or_none(rec.get("route_id")),
                "trip_id": trip_id,
                "vehicle_type": _to_int_or_none(rec.get("vehicle_type")),
            }
        )

    return normalized, dropped


def fetch_vehicles_once(
    session: requests.Session,
    base_url: str,
    api_key: str,
    agency_id: int,
    etag: str | None = None,
    timeout: int = 20,
) -> FetchResult:
    """Perform one conditional GET /vehicles call against the Tranzy OpenData API."""
    url = f"{base_url.rstrip('/')}/vehicles"
    headers = {
        "X-API-KEY": api_key,
        "X-Agency-Id": str(agency_id),
        "Accept": "application/json",
    }
    if etag:
        headers["If-None-Match"] = etag

    try:
        resp = session.get(url, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        return FetchResult(status=0, etag=etag, error=type(exc).__name__)

    if resp.status_code == 200:
        try:
            payload = resp.json()
        except ValueError:
            return FetchResult(status=200, etag=etag, error="InvalidJSON")
        if not isinstance(payload, list):
            return FetchResult(status=200, etag=etag, error="UnexpectedPayloadType")
        return FetchResult(status=200, etag=resp.headers.get("ETag") or resp.headers.get("Etag"), data=payload)

    if resp.status_code == 304:
        return FetchResult(status=304, etag=resp.headers.get("ETag") or resp.headers.get("Etag") or etag)

    if resp.status_code == 429:
        retry_raw = resp.headers.get("Retry-After", "").strip()
        retry_after = int(retry_raw) if retry_raw.isdigit() else None
        return FetchResult(status=429, etag=etag, retry_after_sec=retry_after, error="RateLimited")

    return FetchResult(status=resp.status_code, etag=etag, error=f"HTTP_{resp.status_code}")


def deduplicate_vehicle_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate vehicle pings on (vehicle_id, timestamp_utc), keeping earliest poll_utc."""
    seen: dict[tuple[str, datetime], dict[str, Any]] = {}
    for row in rows:
        key = (row["vehicle_id"], row["timestamp_utc"])
        existing = seen.get(key)
        if existing is None or row["poll_utc"] < existing["poll_utc"]:
            seen[key] = row
    deduped = list(seen.values())
    deduped.sort(key=lambda r: (r["timestamp_utc"], r["vehicle_id"]))
    return deduped


def write_vehicles_parquet(rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Write normalized vehicle rows atomically to a zstd-compressed Parquet file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = {field.name: [row[field.name] for row in rows] for field in VEHICLES_SCHEMA}
    table = pa.Table.from_pydict(columns, schema=VEHICLES_SCHEMA)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)
    return out_path


def collect_vehicle_batch(
    output_dir: Path,
    cfg: dict[str, Any],
    api_key: str,
    duration_sec: int,
    poll_interval_override: int | None = None,
) -> dict[str, Any]:
    """Poll Tranzy /vehicles over a batch window and write one deduplicated Parquet file."""
    collector_cfg = cfg["collector"]
    agency_id = int(cfg["agency"]["id"])
    base_url = collector_cfg["tranzy_base_url"]
    max_age_sec = int(collector_cfg.get("stale_ping_max_age_sec", 600))

    start_utc = datetime.now(UTC)
    start_mono = time.monotonic()
    deadline_mono = start_mono + max(0, int(duration_sec))

    etag: str | None = None
    backoff_sec = 0
    collected_rows: list[dict[str, Any]] = []

    stats: dict[str, Any] = {
        "polls": 0,
        "status_200": 0,
        "status_304": 0,
        "status_429": 0,
        "errors": 0,
        "raw_rows": 0,
        "stale_dropped": 0,
        "fresh_rows": 0,
        "dedup_rows": 0,
        "output_path": None,
    }

    with requests.Session() as session:
        while True:
            poll_mono = time.monotonic()
            poll_utc = datetime.now(UTC)
            res = fetch_vehicles_once(
                session=session,
                base_url=base_url,
                api_key=api_key,
                agency_id=agency_id,
                etag=etag,
            )
            stats["polls"] += 1

            if res.status == 200 and res.data is not None and res.error is None:
                stats["status_200"] += 1
                etag = res.etag
                backoff_sec = 0
                stats["raw_rows"] += len(res.data)
                fresh, dropped = filter_and_normalize_vehicles(
                    res.data, poll_utc=poll_utc, max_age_sec=max_age_sec
                )
                stats["stale_dropped"] += dropped
                stats["fresh_rows"] += len(fresh)
                collected_rows.extend(fresh)
            elif res.status == 304:
                stats["status_304"] += 1
                etag = res.etag
                backoff_sec = 0
            elif res.status == 429:
                stats["status_429"] += 1
                backoff_sec = max(res.retry_after_sec or 0, max(60, backoff_sec * 2 or 60))
                backoff_sec = min(backoff_sec, 300)
            else:
                stats["errors"] += 1

            interval_sec = resolve_poll_interval(poll_utc, cfg, override_sec=poll_interval_override)
            wait_sec = max(interval_sec, backoff_sec)
            next_poll_mono = poll_mono + wait_sec
            remaining_mono = deadline_mono - time.monotonic()
            sleep_for = min(max(0.0, next_poll_mono - time.monotonic()), remaining_mono)
            if remaining_mono <= 0 or next_poll_mono >= deadline_mono:
                break
            if sleep_for > 0:
                time.sleep(sleep_for)

    deduped = deduplicate_vehicle_rows(collected_rows)
    stats["dedup_rows"] = len(deduped)

    if deduped:
        local_dt = to_agency_local_time(start_utc, cfg)
        out_path = (
            output_dir
            / "raw"
            / "vehicles"
            / f"date={local_dt:%Y-%m-%d}"
            / f"hour={local_dt:%H}"
            / f"vehicles_{start_utc:%Y%m%dT%H%M%SZ}.parquet"
        )
        write_vehicles_parquet(deduped, out_path)
        stats["output_path"] = str(out_path)

    return stats


def snapshot_tranzy_static(
    output_dir: Path,
    cfg: dict[str, Any],
    api_key: str,
    force: bool = False,
) -> dict[str, Any]:
    """Snapshot Tranzy /routes, /stops, and /trips once per agency local day."""
    now_utc = datetime.now(UTC)
    local_dt = to_agency_local_time(now_utc, cfg)
    day_dir = output_dir / "raw" / "tranzy_static" / f"date={local_dt:%Y-%m-%d}"
    endpoints = ("routes", "stops", "trips")
    targets = {ep: day_dir / f"{ep}.parquet" for ep in endpoints}

    if not force and all(path.exists() for path in targets.values()):
        return {"status": "skipped_existing", "date": f"{local_dt:%Y-%m-%d}"}

    base_url = cfg["collector"]["tranzy_base_url"].rstrip("/")
    agency_id = str(cfg["agency"]["id"])
    headers = {
        "X-API-KEY": api_key,
        "X-Agency-Id": agency_id,
        "Accept": "application/json",
    }

    day_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with requests.Session() as session:
        for ep, out_path in targets.items():
            resp = session.get(f"{base_url}/{ep}", headers=headers, timeout=30)
            resp.raise_for_status()
            rows = resp.json()
            table = pa.Table.from_pylist(rows)
            tmp_path = out_path.with_suffix(".parquet.tmp")
            pq.write_table(table, tmp_path, compression="zstd")
            os.replace(tmp_path, out_path)
            counts[ep] = len(rows)

    return {"status": "written", "date": f"{local_dt:%Y-%m-%d}", "counts": counts}
