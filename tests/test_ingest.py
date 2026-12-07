from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pyarrow.parquet as pq
import pytest
import requests

from src.ingest.config import is_service_hours, load_config, resolve_poll_interval
from src.ingest.gtfs import snapshot_gtfs
from src.ingest.tranzy import (
    VEHICLES_SCHEMA,
    deduplicate_vehicle_rows,
    fetch_vehicles_once,
    filter_and_normalize_vehicles,
    parse_utc_timestamp,
    write_vehicles_parquet,
)
from src.ingest.weather import CURRENT_VARIABLES, HOURLY_VARIABLES, collect_weather


def _bucharest_to_utc(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    from zoneinfo import ZoneInfo
    local_dt = datetime(year, month, day, hour, minute, tzinfo=ZoneInfo("Europe/Bucharest"))
    return local_dt.astimezone(UTC)


def test_routes_yaml_has_four_verified_corridors():
    cfg = load_config("configs/routes.yaml")
    assert cfg["agency"]["id"] == 2
    assert cfg["evaluation"]["primary_quantile"] == 0.75
    assert 0.8 in cfg["evaluation"]["secondary_quantiles"]

    corridors = cfg["corridors"]
    assert set(corridors.keys()) == {"line_25", "line_35", "line_24B", "tram_102"}
    assert corridors["line_25"]["route_id"] == 14
    assert (corridors["line_25"]["origin_stop_id"], corridors["line_25"]["dest_stop_id"]) == (3, 173)
    assert corridors["line_35"]["route_id"] == 29
    assert (corridors["line_35"]["origin_stop_id"], corridors["line_35"]["dest_stop_id"]) == (256, 133)
    assert corridors["line_24B"]["route_id"] == 13
    assert (corridors["line_24B"]["origin_stop_id"], corridors["line_24B"]["dest_stop_id"]) == (18, 176)
    assert corridors["tram_102"]["route_id"] == 4
    assert (corridors["tram_102"]["origin_stop_id"], corridors["tram_102"]["dest_stop_id"]) == (48, 25)


@pytest.mark.parametrize(
    ("hour", "minute", "expected"),
    [
        (4, 29, False),
        (4, 30, True),
        (12, 0, True),
        (23, 59, True),
        (0, 15, True),
        (0, 16, False),
        (2, 30, False),
    ],
)
def test_service_hours_boundaries_eet(hour: int, minute: int, expected: bool):
    cfg = load_config("configs/routes.yaml")
    dt_utc = _bucharest_to_utc(2026, 12, 7, hour, minute)
    assert is_service_hours(dt_utc, cfg) is expected


def test_resolve_poll_interval_precedence(monkeypatch: pytest.MonkeyPatch):
    cfg = load_config("configs/routes.yaml")
    active_utc = _bucharest_to_utc(2026, 12, 7, 8, 30)
    overnight_utc = _bucharest_to_utc(2026, 12, 7, 2, 0)

    monkeypatch.delenv("POLL_INTERVAL_SEC", raising=False)
    assert resolve_poll_interval(active_utc, cfg) == 30
    assert resolve_poll_interval(overnight_utc, cfg) == 300

    monkeypatch.setenv("POLL_INTERVAL_SEC", "45")
    assert resolve_poll_interval(active_utc, cfg) == 45
    assert resolve_poll_interval(overnight_utc, cfg) == 45

    assert resolve_poll_interval(active_utc, cfg, override_sec=20) == 20


def test_parse_utc_timestamp_variants():
    dt1 = parse_utc_timestamp("2026-12-06T15:33:41.000Z")
    assert dt1 == datetime(2026, 12, 6, 15, 33, 41, tzinfo=UTC)

    dt2 = parse_utc_timestamp("2026-12-06 15:33:41")
    assert dt2 == datetime(2026, 12, 6, 15, 33, 41, tzinfo=UTC)

    assert parse_utc_timestamp(None) is None
    assert parse_utc_timestamp("not-a-timestamp") is None


def test_filter_normalize_and_deduplicate_vehicles(tmp_path: Path):
    poll1 = datetime(2026, 12, 6, 15, 34, 0, tzinfo=UTC)
    poll2 = datetime(2026, 12, 6, 15, 34, 30, tzinfo=UTC)

    raw_batch = [
        # Stale 2024 ping -> dropped
        {
            "id": 1,
            "label": "101",
            "latitude": 46.77,
            "longitude": 23.59,
            "timestamp": "2024-01-29T14:36:00.000Z",
            "speed": 0,
            "route_id": 14,
            "trip_id": None,
            "vehicle_type": 11,
        },
        # Fresh active ping with null trip_id -> kept
        {
            "id": 15,
            "label": "841",
            "latitude": 46.7841,
            "longitude": 23.5876,
            "timestamp": "2026-12-06T15:33:39.000Z",
            "speed": 17,
            "route_id": 29,
            "trip_id": None,
            "vehicle_type": 3,
        },
        # Fresh ping with null route_id -> still archived
        {
            "id": 22,
            "label": "900",
            "latitude": 46.75,
            "longitude": 23.55,
            "timestamp": "2026-12-06T15:33:50.000Z",
            "speed": 0,
            "route_id": None,
            "trip_id": None,
            "vehicle_type": 3,
        },
    ]

    fresh1, dropped1 = filter_and_normalize_vehicles(raw_batch, poll_utc=poll1, max_age_sec=600)
    assert dropped1 == 1
    assert len(fresh1) == 2

    # Repeat vehicle 15 with identical timestamp in poll2 -> deduplicated
    fresh2, dropped2 = filter_and_normalize_vehicles([raw_batch[1]], poll_utc=poll2, max_age_sec=600)
    assert dropped2 == 0
    deduped = deduplicate_vehicle_rows(fresh1 + fresh2)
    assert len(deduped) == 2

    row_15 = next(r for r in deduped if r["vehicle_id"] == "15")
    assert row_15["poll_utc"] == poll1
    assert row_15["trip_id"] is None
    assert row_15["route_id"] == 29

    out_file = tmp_path / "vehicles.parquet"
    write_vehicles_parquet(deduped, out_file)
    table = pq.read_table(out_file)
    assert table.schema.equals(VEHICLES_SCHEMA)
    assert table.num_rows == 2


def test_fetch_vehicles_once_http_contracts():
    session = MagicMock(spec=requests.Session)

    # 200 OK with list payload & ETag
    r200 = MagicMock()
    r200.status_code = 200
    r200.headers = {"ETag": 'W/"abc"'}
    r200.json.return_value = [{"id": 1}]
    session.get.return_value = r200
    res200 = fetch_vehicles_once(session, "https://api.tranzy.ai/v1/opendata", "secret", 2)
    assert res200.status == 200
    assert res200.etag == 'W/"abc"'
    assert res200.data == [{"id": 1}]
    assert res200.error is None

    # 304 Not Modified preserves ETag and sends If-None-Match
    r304 = MagicMock()
    r304.status_code = 304
    r304.headers = {}
    session.get.return_value = r304
    res304 = fetch_vehicles_once(
        session, "https://api.tranzy.ai/v1/opendata", "secret", 2, etag='W/"abc"'
    )
    assert res304.status == 304
    assert res304.etag == 'W/"abc"'
    assert session.get.call_args.kwargs["headers"]["If-None-Match"] == 'W/"abc"'

    # 429 with numeric Retry-After and without Retry-After
    r429 = MagicMock()
    r429.status_code = 429
    r429.headers = {"Retry-After": "90"}
    session.get.return_value = r429
    res429 = fetch_vehicles_once(session, "https://api.tranzy.ai/v1/opendata", "secret", 2)
    assert res429.status == 429
    assert res429.retry_after_sec == 90
    assert res429.error == "RateLimited"

    r429_none = MagicMock()
    r429_none.status_code = 429
    r429_none.headers = {}
    session.get.return_value = r429_none
    assert fetch_vehicles_once(session, "https://api.tranzy.ai/v1/opendata", "secret", 2).retry_after_sec is None

    # 500 server error, invalid JSON, and network failure
    r500 = MagicMock()
    r500.status_code = 500
    session.get.return_value = r500
    assert fetch_vehicles_once(session, "https://api.tranzy.ai/v1/opendata", "secret", 2).error == "HTTP_500"

    r_bad_json = MagicMock()
    r_bad_json.status_code = 200
    r_bad_json.headers = {}
    r_bad_json.json.side_effect = ValueError("bad json")
    session.get.return_value = r_bad_json
    assert fetch_vehicles_once(session, "https://api.tranzy.ai/v1/opendata", "secret", 2).error == "InvalidJSON"

    session.get.side_effect = requests.ConnectionError("boom")
    res_err = fetch_vehicles_once(session, "https://api.tranzy.ai/v1/opendata", "secret", 2)
    assert res_err.status == 0
    assert res_err.error == "ConnectionError"


def test_collect_weather_mocked_and_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = load_config("configs/routes.yaml")
    fixed_now = datetime(2026, 12, 7, 8, 15, tzinfo=UTC)

    class _FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now if tz is None else fixed_now.astimezone(tz)

    monkeypatch.setattr("src.ingest.weather.datetime", _FakeDatetime)

    # Build 30 hourly timestamps starting 2026-12-07T07:00 (so 24 fall in [08:00..07:00+1d])
    times = [
        f"2026-12-07T{h:02d}:00" if h < 24 else f"2026-12-08T{h - 24:02d}:00"
        for h in range(7, 37)
    ]
    payload = {
        "current": {"time": "2026-12-07T08:15", **{k: float(i) for i, k in enumerate(CURRENT_VARIABLES)}},
        "hourly": {
            "time": times,
            **{k: [float(i + idx) for idx in range(len(times))] for i, k in enumerate(HOURLY_VARIABLES)},
        },
    }
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    get_mock = MagicMock(return_value=resp)
    monkeypatch.setattr("src.ingest.weather.requests.get", get_mock)

    out1 = collect_weather(tmp_path, cfg, force=False)
    assert out1["status"] == "written"
    assert out1["forecast_rows"] == 24

    fc_tbl = pq.read_table(out1["forecast_path"]).to_pandas()
    assert list(fc_tbl["horizon_hours"]) == list(range(24))
    assert fc_tbl["target_time_utc"].iloc[0] == pd.Timestamp("2026-12-07T08:00:00Z")

    # Second call in same hour skips without calling HTTP
    out2 = collect_weather(tmp_path, cfg, force=False)
    assert out2["status"] == "skipped_existing"
    assert get_mock.call_count == 1

    # force=True overwrites cleanly
    out3 = collect_weather(tmp_path, cfg, force=True)
    assert out3["status"] == "written"
    assert get_mock.call_count == 2


def test_snapshot_gtfs_validation_and_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = load_config("configs/routes.yaml")

    def _make_zip_bytes(files: dict[str, str]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name, content in files.items():
                zf.writestr(name, content)
        return buf.getvalue()

    valid_bytes = _make_zip_bytes({"stops.txt": "stop_id\n1\n", "stop_times.txt": "trip_id\nt1\n"})
    resp_ok = MagicMock(content=valid_bytes, headers={"Last-Modified": "Mon", "ETag": '"z1"'})
    resp_ok.raise_for_status.return_value = None
    get_mock = MagicMock(return_value=resp_ok)
    monkeypatch.setattr("src.ingest.gtfs.requests.get", get_mock)

    res1 = snapshot_gtfs(tmp_path, cfg)
    assert res1["status"] == "written"
    assert res1["sha256"] == hashlib.sha256(valid_bytes).hexdigest()
    meta = json.loads((Path(res1["zip_path"]).parent / "metadata.json").read_text())
    assert meta["files"] == ["stop_times.txt", "stops.txt"]

    # Idempotent skip
    assert snapshot_gtfs(tmp_path, cfg)["status"] == "skipped_existing"
    assert get_mock.call_count == 1

    # Corrupt zip and missing required file reject without writing
    bad_dir = tmp_path / "bad"
    monkeypatch.setattr(
        "src.ingest.gtfs.requests.get",
        MagicMock(return_value=MagicMock(content=b"not-a-zip", headers={})),
    )
    with pytest.raises(zipfile.BadZipFile):
        snapshot_gtfs(bad_dir, cfg)
    assert not (bad_dir / "raw").exists()

    missing_txt_bytes = _make_zip_bytes({"routes.txt": "route_id\n1\n"})
    monkeypatch.setattr(
        "src.ingest.gtfs.requests.get",
        MagicMock(return_value=MagicMock(content=missing_txt_bytes, headers={})),
    )
    with pytest.raises(ValueError, match="missing required"):
        snapshot_gtfs(bad_dir, cfg)
    assert not (bad_dir / "raw").exists()
