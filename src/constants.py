"""Centralized domain constants and configuration helpers for late.cj."""

from __future__ import annotations

from typing import Any

DEFAULT_TIMEZONE = "Europe/Bucharest"

CORRIDOR_IDS: list[str] = ["line_25", "line_35", "line_24B", "tram_102"]
SERVICE_IDS: list[str] = ["LV", "S", "D"]

DEFAULT_GTFS_BY_CORRIDOR: dict[str, float] = {
    "line_25": 2040.0,
    "line_35": 1200.0,
    "line_24B": 960.0,
    "tram_102": 1620.0,
}

CORRIDOR_LABELS: dict[str, str] = {
    "line_25": "Line 25 (Minerva → Iulius Mall)",
    "line_35": "Line 35 (Recuperare → P-ța Gării)",
    "line_24B": "Line 24B (Memo → VIVO)",
    "tram_102": "Tram 102 (Parâng → Gară Vechi)",
}

CORRIDOR_DISPLAY_NAMES: dict[str, str] = {
    "line_25": "Line 25 · Minerva → Iulius Mall Vest (Trolleybus)",
    "line_35": "Line 35 · Spitalul Recuperare → Piața Gării (Bus)",
    "line_24B": "Line 24B · Memorandumului Nord → VIVO (Bus)",
    "tram_102": "Tram 102 · Parâng → Piața Gării Vechi (Tram)",
}


def agency_timezone(cfg: dict[str, Any]) -> str:
    """Resolve the configured agency IANA timezone name."""
    return str(cfg.get("agency", {}).get("timezone", DEFAULT_TIMEZONE))
