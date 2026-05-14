"""SQLite persistence helpers for the hotel analytics app."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from hotel_analytics.config import DB_PATH, PROMPT_VERSION


def _resolve_db_path(db_path: str | None = None) -> str:
    """Resolve the database path with project defaults."""
    return db_path or DB_PATH


def _build_feedback_hash(text: str, date: str) -> str:
    """Build deterministic feedback hash for idempotent inserts."""
    raw = f"{text}{date}".encode("utf-8")
    return hashlib.md5(raw).hexdigest()


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Return a SQLite connection configured with Row factory."""
    resolved = Path(_resolve_db_path(db_path))
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | None = None) -> None:
    """Create all required SQLite tables and indexes."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS unified_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                rating REAL,
                date TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_type TEXT NOT NULL CHECK (source_type IN ('WEB', 'SURVEY')),
                hash TEXT NOT NULL UNIQUE
            );

            CREATE TABLE IF NOT EXISTS processed_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unified_id INTEGER NOT NULL UNIQUE,
                sentiment TEXT,
                topic TEXT,
                confidence REAL,
                inconsistency_flag INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'FAILED')),
                FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS survey_metrics (
                unified_id INTEGER PRIMARY KEY,
                nps REAL,
                csat REAL,
                llegada REAL,
                ces REAL,
                FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                latency_ms INTEGER,
                status TEXT NOT NULL,
                prompt_version TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_unified_feedback_date
                ON unified_feedback(date);
            CREATE INDEX IF NOT EXISTS idx_processed_analysis_status
                ON processed_analysis(status);
            CREATE INDEX IF NOT EXISTS idx_logs_timestamp
                ON logs(timestamp);
            """
        )
        conn.commit()
    finally:
        conn.close()


def hard_reset(db_path: str | None = None) -> None:
    """Drop app tables and recreate the schema."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            DROP TABLE IF EXISTS survey_metrics;
            DROP TABLE IF EXISTS logs;
            DROP TABLE IF EXISTS processed_analysis;
            DROP TABLE IF EXISTS unified_feedback;
            """
        )
        conn.commit()
    finally:
        conn.close()

    init_db(db_path=db_path)


def log_event(
    event: str,
    status: str,
    latency_ms: int | None,
    db_path: str | None = None,
) -> None:
    """Insert a row into logs with current UTC timestamp."""
    timestamp = datetime.now(timezone.utc).isoformat()
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event, timestamp, latency_ms, status, PROMPT_VERSION),
        )
        conn.commit()
    finally:
        conn.close()


def insert_unified_feedback(
    records: Sequence[Mapping[str, Any]],
    db_path: str | None = None,
) -> int:
    """Insert feedback rows idempotently using the unique hash."""
    if not records:
        return 0

    rows: list[tuple[Any, ...]] = []
    for record in records:
        text = str(record.get("text", "")).strip()
        date = str(record.get("date", "")).strip()
        rating = record.get("rating")
        source_name = str(record.get("source_name", "")).strip()
        source_type = str(record.get("source_type", "")).strip().upper()
        row_hash = str(record.get("hash") or _build_feedback_hash(text=text, date=date))
        rows.append((text, rating, date, source_name, source_type, row_hash))

    conn = get_connection(db_path)
    try:
        before = conn.total_changes
        conn.executemany(
            """
            INSERT OR IGNORE INTO unified_feedback
                (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        return conn.total_changes - before
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def upsert_survey_metrics(
    metrics_rows: Sequence[Mapping[str, Any]],
    db_path: str | None = None,
) -> int:
    """Upsert survey KPI metric rows linked to unified feedback."""
    if not metrics_rows:
        return 0

    rows: list[tuple[Any, ...]] = []
    for row in metrics_rows:
        rows.append(
            (
                row.get("unified_id"),
                row.get("nps"),
                row.get("csat"),
                row.get("llegada"),
                row.get("ces"),
            )
        )

    conn = get_connection(db_path)
    try:
        before = conn.total_changes
        conn.executemany(
            """
            INSERT INTO survey_metrics (unified_id, nps, csat, llegada, ces)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(unified_id) DO UPDATE SET
                nps = excluded.nps,
                csat = excluded.csat,
                llegada = excluded.llegada,
                ces = excluded.ces
            """,
            rows,
        )
        conn.commit()
        return conn.total_changes - before
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_pending_feedback(
    limit: int | None = None,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Return feedback rows pending NLP processing in ascending date order."""
    query = """
        SELECT uf.*
        FROM unified_feedback AS uf
        LEFT JOIN processed_analysis AS pa
            ON pa.unified_id = uf.id
            AND pa.status IN ('SUCCESS', 'FAILED')
        WHERE pa.unified_id IS NULL
        ORDER BY uf.date ASC, uf.id ASC
    """
    params: tuple[Any, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (limit,)

    conn = get_connection(db_path)
    try:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def save_processed_batch(
    processed_rows: Sequence[Mapping[str, Any]],
    db_path: str | None = None,
) -> int:
    """Persist a processed NLP batch using transactional upserts."""
    if not processed_rows:
        return 0

    rows: list[tuple[Any, ...]] = []
    for row in processed_rows:
        rows.append(
            (
                row.get("unified_id"),
                row.get("sentiment"),
                row.get("topic"),
                row.get("confidence"),
                row.get("inconsistency_flag", 0),
                row.get("status"),
            )
        )

    conn = get_connection(db_path)
    try:
        before = conn.total_changes
        conn.executemany(
            """
            INSERT INTO processed_analysis
                (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(unified_id) DO UPDATE SET
                sentiment = excluded.sentiment,
                topic = excluded.topic,
                confidence = excluded.confidence,
                inconsistency_flag = excluded.inconsistency_flag,
                status = excluded.status
            """,
            rows,
        )
        conn.commit()
        return conn.total_changes - before
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def load_unified_dataframe(db_path: str | None = None) -> pd.DataFrame:
    """Load unified_feedback as a pandas DataFrame."""
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM unified_feedback ORDER BY date ASC, id ASC",
            conn,
        )
    finally:
        conn.close()


def load_processed_dataframe(db_path: str | None = None) -> pd.DataFrame:
    """Load processed_analysis as a pandas DataFrame."""
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM processed_analysis ORDER BY id ASC",
            conn,
        )
    finally:
        conn.close()


def load_survey_metrics_dataframe(db_path: str | None = None) -> pd.DataFrame:
    """Load survey_metrics as a pandas DataFrame."""
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM survey_metrics ORDER BY unified_id ASC",
            conn,
        )
    finally:
        conn.close()


def load_logs_dataframe(db_path: str | None = None) -> pd.DataFrame:
    """Load logs as a pandas DataFrame."""
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM logs ORDER BY timestamp ASC, id ASC",
            conn,
        )
    finally:
        conn.close()
