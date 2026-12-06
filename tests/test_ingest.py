"""Unit tests for the Phase 1 ingestion pipeline and configuration."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.ingest.config import is_service_hours, load_config, resolve_poll_interval
from src.ingest.tranzy import (
    VEHICLES_SCHEMA,
    deduplicate_vehicle_rows,
    filter_and_normalize_vehicles,
    parse_utc_timestamp,
    write_vehicles_parquet,
)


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
