"""Minimal SQLite persistence for requested scan history fields."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _connect(database_path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(database_path), timeout=5.0)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(database_path: str | Path) -> None:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(path) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                scanned_at TEXT NOT NULL,
                prediction TEXT NULL CHECK (prediction IS NULL OR prediction IN ('legitimate', 'potentially_phishing')),
                risk_score REAL NULL CHECK (risk_score IS NULL OR (risk_score >= 0 AND risk_score <= 100)),
                https_status TEXT NOT NULL
            )"""
        )
        connection.execute("CREATE INDEX IF NOT EXISTS idx_scans_scanned_at ON scans(scanned_at DESC)")


def record_scan(database_path: str | Path, url: str, prediction: str | None, risk_score: float | None, https_status: str) -> dict[str, Any]:
    """Persist only URL, timestamp, prediction, risk score, and HTTPS status."""
    if prediction not in {None, "legitimate", "potentially_phishing"}:
        raise ValueError("Unsupported prediction value")
    if risk_score is not None and not 0 <= float(risk_score) <= 100:
        raise ValueError("risk_score must be between 0 and 100")
    scanned_at = datetime.now(timezone.utc).isoformat()
    with _connect(database_path) as connection:
        cursor = connection.execute(
            "INSERT INTO scans (url, scanned_at, prediction, risk_score, https_status) VALUES (?, ?, ?, ?, ?)",
            (url, scanned_at, prediction, risk_score, https_status),
        )
        scan_id = cursor.lastrowid
    return {"id": scan_id, "url": url, "scanned_at": scanned_at, "prediction": prediction, "risk_score": risk_score, "https_status": https_status}


def get_statistics(database_path: str | Path, recent_limit: int = 10) -> dict[str, Any]:
    """Return aggregate scan totals and a small, newest-first history."""
    limit = max(0, min(int(recent_limit), 100))
    with _connect(database_path) as connection:
        totals = connection.execute(
            """SELECT COUNT(*) AS total_scans,
                      COALESCE(SUM(prediction = 'legitimate'), 0) AS legitimate_scans,
                      COALESCE(SUM(prediction = 'potentially_phishing'), 0) AS potentially_phishing_scans
               FROM scans"""
        ).fetchone()
        recent = connection.execute(
            "SELECT id, url, scanned_at, prediction, risk_score, https_status FROM scans ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {
        "total_scans": int(totals["total_scans"]),
        "legitimate_scans": int(totals["legitimate_scans"]),
        "potentially_phishing_scans": int(totals["potentially_phishing_scans"]),
        "recent_scans": [dict(row) for row in recent],
    }


__all__ = ["initialize_database", "record_scan", "get_statistics"]
