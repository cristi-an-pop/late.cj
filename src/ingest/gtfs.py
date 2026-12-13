from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from src.ingest.config import to_agency_local_time
from src.io_utils import write_bytes_atomic


def snapshot_gtfs(
    output_dir: Path,
    cfg: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Download and validate CLUJ.zip once per agency local day."""
    now_utc = datetime.now(UTC)
    local_dt = to_agency_local_time(now_utc, cfg)
    day_dir = output_dir / "raw" / "gtfs" / f"date={local_dt:%Y-%m-%d}"
    zip_path = day_dir / "CLUJ.zip"
    meta_path = day_dir / "metadata.json"

    if not force and zip_path.exists() and meta_path.exists():
        return {"status": "skipped_existing", "date": f"{local_dt:%Y-%m-%d}"}

    gtfs_url = cfg["collector"]["gtfs_url"]
    resp = requests.get(gtfs_url, timeout=45)
    resp.raise_for_status()
    raw_bytes = resp.content

    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        files = sorted(zf.namelist())
        if "stops.txt" not in files or "stop_times.txt" not in files:
            raise ValueError("Downloaded GTFS archive is missing required stops.txt or stop_times.txt")

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    write_bytes_atomic(raw_bytes, zip_path)

    metadata = {
        "downloaded_at_utc": now_utc.isoformat(),
        "source_url": gtfs_url,
        "sha256": sha256,
        "size_bytes": len(raw_bytes),
        "last_modified": resp.headers.get("Last-Modified"),
        "etag": resp.headers.get("ETag") or resp.headers.get("Etag"),
        "files": files,
    }
    write_bytes_atomic((json.dumps(metadata, indent=2) + "\n").encode("utf-8"), meta_path)

    return {
        "status": "written",
        "date": f"{local_dt:%Y-%m-%d}",
        "zip_path": str(zip_path),
        "size_bytes": len(raw_bytes),
        "sha256": sha256,
    }
