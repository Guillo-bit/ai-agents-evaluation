"""SQLite storage utilities for feedback ingestion and analysis."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Mapping

from .config import DATA_DIR, DB_PATH, PROMPT_VERSION

UNIFIED_FEEDBACK_COLUMNS = {
    "id",
    "text",
    "rating",
    "date",
    "source_name",
    "source_type",
    "hash",
    "nps",
    "csat",
    "llegada",
}

PROCESSED_ANALYSIS_COLUMNS = {
    "id",
    "unified_id",
    "sentiment",
    "topic",
    "confidence",
    "inconsistency_flag",
    "status",
}

LOG_COLUMNS = {
    "id",
    "event",
    "timestamp",
    "latency_ms",
    "status",
    "prompt_version",
}


def ensure_data_dir() -> Path:
    """Ensure the data directory exists and return it."""
    data_dir = Path(DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_connection() -> sqlite3.Connection:
    """Create a configured SQLite connection."""
    ensure_data_dir()
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON;")
    return connection


def init_db() -> None:
    """Create required tables and rebuild if legacy schemas are detected."""
    ensure_data_dir()
    connection = get_connection()
    try:
        cursor = connection.cursor()

        if _schema_rebuild_needed(cursor):
            cursor.executescript(
                """
                DROP TABLE IF EXISTS processed_analysis;
                DROP TABLE IF EXISTS unified_feedback;
                DROP TABLE IF EXISTS logs;
                """
            )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS unified_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                rating REAL,
                date TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                hash TEXT NOT NULL UNIQUE,
                nps REAL,
                csat REAL,
                llegada INTEGER CHECK (llegada BETWEEN 1 AND 5)
            );
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS processed_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unified_id INTEGER NOT NULL UNIQUE,
                sentiment TEXT,
                topic TEXT,
                confidence REAL,
                inconsistency_flag INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'FAILED')),
                FOREIGN KEY (unified_id) REFERENCES unified_feedback (id) ON DELETE CASCADE
            );
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL,
                timestamp TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                latency_ms INTEGER,
                status TEXT NOT NULL,
                prompt_version TEXT NOT NULL
            );
            """
        )
        connection.commit()
    except sqlite3.Error as exc:
        connection.rollback()
        raise RuntimeError("Failed to initialize database schema.") from exc
    finally:
        connection.close()


def log_event(
    event: str,
    status: str,
    latency_ms: int | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    """Store a pipeline/system event in the logs table."""
    init_db()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO logs (event, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?);
            """,
            (event, latency_ms, status, prompt_version),
        )
        connection.commit()
    except sqlite3.Error as exc:
        connection.rollback()
        raise RuntimeError("Failed to write event log.") from exc
    finally:
        connection.close()


def compute_feedback_hash(text: str, date: str) -> str:
    """Compute idempotent deduplication hash with md5(text + date)."""
    clean_text = str(text or "").strip()
    clean_date = str(date or "").strip()
    payload = f"{clean_text}{clean_date}".encode("utf-8")
    return hashlib.md5(payload).hexdigest()


def insert_unified_feedback(records: Iterable[Mapping[str, Any]]) -> int:
    """Insert feedback records idempotently using INSERT OR IGNORE by hash."""
    init_db()
    connection = get_connection()
    inserted_count = 0
    try:
        cursor = connection.cursor()
        for record in records:
            try:
                normalized = _normalize_feedback_record(record)
            except ValueError:
                continue

            cursor.execute(
                """
                INSERT OR IGNORE INTO unified_feedback (
                    text,
                    rating,
                    date,
                    source_name,
                    source_type,
                    hash,
                    nps,
                    csat,
                    llegada
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    normalized["text"],
                    normalized["rating"],
                    normalized["date"],
                    normalized["source_name"],
                    normalized["source_type"],
                    normalized["hash"],
                    normalized["nps"],
                    normalized["csat"],
                    normalized["llegada"],
                ),
            )
            if cursor.rowcount == 1:
                inserted_count += 1

        connection.commit()
        return inserted_count
    except sqlite3.Error as exc:
        connection.rollback()
        raise RuntimeError("Failed to insert unified feedback records.") from exc
    finally:
        connection.close()


def fetch_pending_feedback() -> list[dict[str, Any]]:
    """Fetch feedback entries that still have no processed analysis."""
    init_db()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT
                u.id,
                u.text,
                u.rating,
                u.date,
                u.source_name,
                u.source_type,
                u.hash,
                u.nps,
                u.csat,
                u.llegada,
                u.source_name AS source,
                u.hash AS feedback_hash,
                u.llegada AS arrival
            FROM unified_feedback AS u
            LEFT JOIN processed_analysis AS p
                ON p.unified_id = u.id
            WHERE p.unified_id IS NULL
            ORDER BY u.date ASC, u.id ASC;
            """
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error as exc:
        raise RuntimeError("Failed to fetch pending feedback.") from exc
    finally:
        connection.close()


def save_processed_batch(results: Iterable[Mapping[str, Any]]) -> int:
    """Persist one processed batch and commit immediately."""
    init_db()
    connection = get_connection()
    saved_count = 0
    try:
        cursor = connection.cursor()
        for result in results:
            unified_id = _first_present(result, ("unified_id", "feedback_id", "id"))
            if unified_id is None:
                continue

            try:
                unified_id = int(unified_id)
            except (TypeError, ValueError):
                continue

            sentiment = _first_present(result, ("sentiment", "sentiment_label"))
            topic = _first_present(result, ("topic", "category"))
            confidence = _as_float(_first_present(result, ("confidence", "score", "sentiment_score")))
            inconsistency_flag = _as_inconsistency(
                _first_present(
                    result,
                    (
                        "inconsistency_flag",
                        "is_inconsistent",
                        "inconsistent",
                    ),
                )
            )

            status_value = _normalize_status(_first_present(result, ("status",)))
            if status_value is None:
                failure_signal = _first_present(
                    result,
                    ("error", "exception", "failure_reason", "failed_reason"),
                )
                has_core_output = any(value is not None for value in (sentiment, topic, confidence))
                status_value = "FAILED" if failure_signal is not None or not has_core_output else "SUCCESS"

            cursor.execute(
                """
                INSERT INTO processed_analysis (
                    unified_id,
                    sentiment,
                    topic,
                    confidence,
                    inconsistency_flag,
                    status
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(unified_id) DO UPDATE SET
                    sentiment = excluded.sentiment,
                    topic = excluded.topic,
                    confidence = excluded.confidence,
                    inconsistency_flag = excluded.inconsistency_flag,
                    status = excluded.status;
                """,
                (
                    unified_id,
                    str(sentiment) if sentiment is not None else None,
                    str(topic) if topic is not None else None,
                    confidence,
                    inconsistency_flag,
                    status_value,
                ),
            )
            saved_count += 1

        connection.commit()
        return saved_count
    except sqlite3.Error as exc:
        connection.rollback()
        raise RuntimeError("Failed to save processed analysis batch.") from exc
    finally:
        connection.close()


def load_joined_feedback() -> list[dict[str, Any]]:
    """Load feedback and analysis data in one result set for dashboards."""
    init_db()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT
                u.id,
                u.text,
                u.rating,
                u.date,
                u.source_name,
                u.source_type,
                u.hash,
                u.nps,
                u.csat,
                u.llegada,
                u.source_name AS source,
                u.hash AS feedback_hash,
                u.llegada AS arrival,
                p.unified_id,
                p.sentiment,
                p.topic,
                p.confidence,
                p.inconsistency_flag,
                p.status,
                p.topic AS category,
                p.confidence AS sentiment_score,
                p.unified_id AS feedback_id
            FROM unified_feedback AS u
            LEFT JOIN processed_analysis AS p
                ON p.unified_id = u.id
            ORDER BY u.date ASC, u.id ASC;
            """
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error as exc:
        raise RuntimeError("Failed to load joined feedback data.") from exc
    finally:
        connection.close()


def hard_reset_database() -> None:
    """Delete the SQLite database file and recreate all tables."""
    ensure_data_dir()
    db_file = Path(DB_PATH)
    if db_file.exists():
        db_file.unlink()
    init_db()


def _schema_rebuild_needed(cursor: sqlite3.Cursor) -> bool:
    return any(
        (
            _table_missing_required_columns(cursor, "unified_feedback", UNIFIED_FEEDBACK_COLUMNS),
            _table_missing_required_columns(cursor, "processed_analysis", PROCESSED_ANALYSIS_COLUMNS),
            _table_missing_required_columns(cursor, "logs", LOG_COLUMNS),
        )
    )


def _table_missing_required_columns(
    cursor: sqlite3.Cursor,
    table_name: str,
    required_columns: set[str],
) -> bool:
    cursor.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name = ?;
        """,
        (table_name,),
    )
    if cursor.fetchone() is None:
        return False

    cursor.execute(f"PRAGMA table_info({table_name});")
    existing_columns = {str(row[1]) for row in cursor.fetchall()}
    return not required_columns.issubset(existing_columns)


def _normalize_feedback_record(record: Mapping[str, Any]) -> dict[str, Any]:
    source_name = _first_present(record, ("source_name", "source", "Fuente"))
    source_type = _first_present(record, ("source_type", "tipo_fuente"))
    date_value = _first_present(record, ("date", "Fecha"))
    text = _first_present(record, ("text", "comment", "Comentario"))

    nps = _as_float(_first_present(record, ("nps", "NPS")))
    csat = _as_float(_first_present(record, ("csat", "CSAT")))
    rating = _as_float(
        _first_present(record, ("rating", "Calificacion", "Calificaci\u00f3n"))
    )
    if rating is None and csat is not None:
        rating = csat

    llegada = _as_llegada(_first_present(record, ("llegada", "arrival", "Llegada")))

    clean_date = str(date_value or "").strip()
    clean_text = str(text or "").strip()
    if not clean_date or not clean_text:
        raise ValueError("Record requires both date and text/comment fields.")

    if source_name is None:
        source_name = "internal_surveys" if _looks_like_survey(record) else "web_reviews"
    if source_type is None:
        source_type = "SURVEY" if _looks_like_survey(record) else "WEB"

    normalized_source_type = _normalize_source_type(source_type)

    return {
        "text": clean_text,
        "rating": rating,
        "date": clean_date,
        "source_name": str(source_name).strip() or "unknown",
        "source_type": normalized_source_type,
        "hash": compute_feedback_hash(clean_text, clean_date),
        "nps": nps,
        "csat": csat,
        "llegada": llegada,
    }


def _looks_like_survey(record: Mapping[str, Any]) -> bool:
    survey_keys = {"ID", "NPS", "CSAT", "Llegada", "nps", "csat", "llegada"}
    return any(key in record for key in survey_keys)


def _first_present(record: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_llegada(value: Any) -> int | None:
    if value is None:
        return None

    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None

    return parsed if 1 <= parsed <= 5 else None


def _as_inconsistency(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return 1 if value else 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        return 1 if normalized in {"1", "true", "yes", "y", "si"} else 0
    return 0


def _normalize_status(value: Any) -> str | None:
    if value is None:
        return None

    normalized = str(value).strip().upper()
    if normalized in {"SUCCESS", "FAILED"}:
        return normalized
    return None


def _normalize_source_type(value: Any) -> str:
    normalized = str(value or "").strip().upper()
    mapping = {
        "WEB": "WEB",
        "REVIEW": "WEB",
        "REVIEWS": "WEB",
        "SURVEY": "SURVEY",
        "ENCUESTA": "SURVEY",
        "INTERNAL_SURVEY": "SURVEY",
    }
    return mapping.get(normalized, "SURVEY" if "SURVEY" in normalized else "WEB")
