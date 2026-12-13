from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def ensure_utc_timestamp(ts: pd.Timestamp | datetime | str) -> pd.Timestamp:
    """Normalize a timestamp-like value to a timezone-aware UTC pandas Timestamp."""
    parsed = pd.Timestamp(ts)
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")


def write_bytes_atomic(data: bytes, out_path: Path) -> Path:
    """Write raw bytes to a temporary file and atomically replace out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, out_path)
    return out_path


def write_parquet_atomic(
    table: pa.Table,
    out_path: Path,
    compression: str = "zstd",
) -> Path:
    """Write an Arrow table to a temporary Parquet file and atomically replace out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    pq.write_table(table, tmp_path, compression=compression)
    os.replace(tmp_path, out_path)
    return out_path


def git_repo_root() -> Path:
    """Return the top-level directory of the current git repository."""
    out = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
    return Path(out)


def series_to_unix_seconds(series: pd.Series) -> np.ndarray:
    """Convert a datetime-like Series to UTC Unix seconds safely across pandas resolutions."""
    if len(series) == 0:
        return np.empty(0, dtype=np.float64)
    dt_ns = pd.to_datetime(series, utc=True).dt.as_unit("ns")
    return dt_ns.astype("int64").to_numpy(dtype=np.float64) / 1e9
