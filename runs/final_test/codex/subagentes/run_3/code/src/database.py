"""SQLite data access layer."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Optional

from .config import DB_PATH, PROMPT_VERSION, ensure_base_dirs


def get_connection() -> sqlite3.Connection:
    """Return a SQLite connection configured with Row access."""
    ensure_base_dirs()
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON;")
    return connection


def init_db() -> None:
    """Create database tables when they do not exist."""
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.executescript(
            """
            CREATE TABLE IF NOT EXISTS unified_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                rating REAL,
                date TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                hash TEXT NOT NULL UNIQUE
            );

            CREATE TABLE IF NOT EXISTS processed_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unified_id INTEGER NOT NULL,
                sentiment TEXT,
                topic TEXT,
                confidence REAL,
                inconsistency_flag INTEGER,
                status TEXT,
                FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                latency_ms REAL,
                status TEXT NOT NULL,
                prompt_version TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS survey_metrics (
                unified_id INTEGER NOT NULL UNIQUE,
                nps REAL,
                csat REAL,
                llegada REAL,
                FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
            );
            """
        )
        connection.commit()
    finally:
        connection.close()


def hard_reset_db() -> None:
    """Drop all relevant tables and recreate schema."""
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.executescript(
            """
            DROP TABLE IF EXISTS survey_metrics;
            DROP TABLE IF EXISTS processed_analysis;
            DROP TABLE IF EXISTS unified_feedback;
            DROP TABLE IF EXISTS logs;
            """
        )
        connection.commit()
    finally:
        connection.close()

    init_db()


def log_event(
    event: str,
    status: str,
    latency_ms: Optional[float] = None,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    """Persist a log event and print it to stdout."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event, timestamp, latency_ms, status, prompt_version),
        )
        connection.commit()
    finally:
        connection.close()

    print(
        f"[{timestamp}] event={event} status={status} "
        f"latency_ms={latency_ms} prompt_version={prompt_version}"
    )
