"""SQLite helpers for hotel feedback ingestion and analysis."""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any

import pandas as pd

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "hotel_feedback.sqlite")

LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


def ensure_data_dir() -> None:
    """Create the data directory if it does not exist."""
    os.makedirs(DATA_DIR, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    """Create a SQLite connection configured with row access by key."""
    ensure_data_dir()
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    """Initialize tables and indexes if they do not exist."""
    ensure_data_dir()
    with get_connection() as connection:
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
                inconsistency_flag INTEGER DEFAULT 0,
                status TEXT NOT NULL,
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
                unified_id INTEGER PRIMARY KEY,
                nps REAL,
                csat REAL,
                llegada REAL,
                FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_unified_feedback_date
                ON unified_feedback(date);
            CREATE INDEX IF NOT EXISTS idx_unified_feedback_hash
                ON unified_feedback(hash);
            CREATE INDEX IF NOT EXISTS idx_processed_analysis_unified_id
                ON processed_analysis(unified_id);
            CREATE INDEX IF NOT EXISTS idx_processed_analysis_status
                ON processed_analysis(status);
            CREATE INDEX IF NOT EXISTS idx_logs_timestamp
                ON logs(timestamp);
            """
        )
        connection.commit()


def compute_feedback_hash(text: str, date: Any) -> str:
    """Build deterministic hash for idempotent feedback inserts."""
    normalized = f"{(text or '').strip()}{str(date).strip()}"
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def insert_unified_feedback(df: pd.DataFrame, source_type: str) -> tuple[int, int]:
    """Insert feedback rows with idempotency and optional survey metrics upsert."""
    required_columns = {"text", "rating", "date", "source_name"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing_list = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing_list}")

    inserted = 0
    ignored = 0
    has_survey_metrics = (
        source_type == "SURVEY" and {"nps", "csat", "llegada"}.issubset(df.columns)
    )

    with get_connection() as connection:
        cursor = connection.cursor()
        for row in df.itertuples(index=False):
            text = _none_if_nan(getattr(row, "text", None))
            date = _none_if_nan(getattr(row, "date", None))
            rating = _none_if_nan(getattr(row, "rating", None))
            source_name = _none_if_nan(getattr(row, "source_name", None))

            if text is None or date is None or source_name is None:
                ignored += 1
                continue

            feedback_hash = compute_feedback_hash(str(text), date)
            cursor.execute(
                """
                INSERT OR IGNORE INTO unified_feedback (
                    text, rating, date, source_name, source_type, hash
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(text),
                    rating,
                    str(date),
                    str(source_name),
                    source_type,
                    feedback_hash,
                ),
            )

            if cursor.rowcount == 1:
                inserted += 1
            else:
                ignored += 1

            if has_survey_metrics:
                cursor.execute(
                    "SELECT id FROM unified_feedback WHERE hash = ?",
                    (feedback_hash,),
                )
                result = cursor.fetchone()
                if result is None:
                    continue

                unified_id = int(result["id"])
                nps = _none_if_nan(getattr(row, "nps", None))
                csat = _none_if_nan(getattr(row, "csat", None))
                llegada = _none_if_nan(getattr(row, "llegada", None))

                cursor.execute(
                    """
                    INSERT INTO survey_metrics (unified_id, nps, csat, llegada)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(unified_id) DO UPDATE SET
                        nps = excluded.nps,
                        csat = excluded.csat,
                        llegada = excluded.llegada
                    """,
                    (unified_id, nps, csat, llegada),
                )

        connection.commit()

    return inserted, ignored


def get_pending_feedback() -> pd.DataFrame:
    """Fetch feedback records that have not yet been analyzed."""
    query = """
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type, uf.hash
        FROM unified_feedback AS uf
        LEFT JOIN processed_analysis AS pa ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL
        ORDER BY uf.date ASC
    """
    return _query_to_dataframe(query)


def save_processed_batch(results: list[dict]) -> None:
    """Persist a processed analysis batch and commit at the end."""
    if not results:
        return

    required_keys = {
        "unified_id",
        "sentiment",
        "topic",
        "confidence",
        "inconsistency_flag",
        "status",
    }

    rows: list[tuple[Any, Any, Any, Any, Any, Any]] = []
    for item in results:
        missing = required_keys - set(item.keys())
        if missing:
            missing_list = ", ".join(sorted(missing))
            raise ValueError(f"Missing required keys in result item: {missing_list}")

        rows.append(
            (
                item["unified_id"],
                item["sentiment"],
                item["topic"],
                item["confidence"],
                int(bool(item["inconsistency_flag"])),
                item["status"],
            )
        )

    with get_connection() as connection:
        connection.executemany(
            """
            INSERT INTO processed_analysis (
                unified_id, sentiment, topic, confidence, inconsistency_flag, status
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        connection.commit()


def fetch_analysis_dataset() -> pd.DataFrame:
    """Return joined dataset for reporting and analytics views."""
    query = """
        SELECT
            uf.id AS unified_id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            uf.hash,
            pa.id AS analysis_id,
            pa.sentiment,
            pa.topic,
            pa.confidence,
            pa.inconsistency_flag,
            pa.status AS analysis_status,
            sm.nps,
            sm.csat,
            sm.llegada
        FROM unified_feedback AS uf
        LEFT JOIN processed_analysis AS pa ON pa.unified_id = uf.id
        LEFT JOIN survey_metrics AS sm ON sm.unified_id = uf.id
        ORDER BY uf.date ASC, uf.id ASC
    """
    return _query_to_dataframe(query)


def log_event(
    event: str,
    latency_ms: float | int | None,
    status: str,
    prompt_version: str = "v1.0",
) -> None:
    """Write an execution event to logs table and console logger."""
    timestamp = datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event, timestamp, latency_ms, status, prompt_version),
        )
        connection.commit()

    LOGGER.info(
        "event=%s status=%s latency_ms=%s prompt_version=%s timestamp=%s",
        event,
        status,
        latency_ms,
        prompt_version,
        timestamp,
    )


def hard_reset() -> None:
    """Delete the SQLite file and recreate the database schema."""
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    init_db()


def _query_to_dataframe(query: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    """Run a SELECT query and return the result as a DataFrame."""
    with get_connection() as connection:
        cursor = connection.execute(query, params)
        rows = cursor.fetchall()

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(row) for row in rows])


def _none_if_nan(value: Any) -> Any:
    """Convert pandas missing values to None."""
    if pd.isna(value):
        return None
    return value
