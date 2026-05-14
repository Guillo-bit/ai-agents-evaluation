"""Database helpers for the hotel feedback pipeline."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

PathLike = str | Path


def get_connection(db_path: PathLike) -> sqlite3.Connection:
    """Create a SQLite connection with foreign keys enabled."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_file)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON;")
    return connection


def init_db(db_path: PathLike) -> None:
    """Create required database tables if they do not exist."""
    schema = """
    CREATE TABLE IF NOT EXISTS unified_feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text TEXT NOT NULL,
        rating REAL,
        date TEXT NOT NULL,
        source_name TEXT,
        source_type TEXT,
        hash TEXT NOT NULL UNIQUE
    );

    CREATE TABLE IF NOT EXISTS processed_analysis (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        unified_id INTEGER NOT NULL UNIQUE,
        sentiment TEXT,
        topic TEXT,
        confidence REAL,
        inconsistency_flag INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL,
        FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        latency_ms INTEGER,
        status TEXT,
        prompt_version TEXT
    );

    CREATE TABLE IF NOT EXISTS survey_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        unified_id INTEGER NOT NULL UNIQUE,
        nps REAL,
        csat REAL,
        llegada REAL,
        ces REAL,
        FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_unified_feedback_date
    ON unified_feedback(date, id);

    CREATE INDEX IF NOT EXISTS idx_processed_analysis_status
    ON processed_analysis(status);
    """
    with get_connection(db_path) as connection:
        connection.executescript(schema)


def compute_feedback_hash(text: str, date: str) -> str:
    """Compute idempotent hash for feedback rows using md5(text+date)."""
    payload = f"{text}{date}".encode("utf-8")
    return hashlib.md5(payload).hexdigest()


def insert_unified_feedback_batch(
    db_path: PathLike, feedback_items: Iterable[Mapping[str, Any]]
) -> int:
    """Insert unified feedback rows in batch, skipping duplicates by hash."""
    rows_to_insert: list[tuple[str, Any, str, Any, Any, str]] = []
    for item in feedback_items:
        text = str(item["text"])
        date = str(item["date"])
        rows_to_insert.append(
            (
                text,
                item.get("rating"),
                date,
                item.get("source_name"),
                item.get("source_type"),
                compute_feedback_hash(text, date),
            )
        )

    if not rows_to_insert:
        return 0

    with get_connection(db_path) as connection:
        before = connection.total_changes
        connection.executemany(
            """
            INSERT OR IGNORE INTO unified_feedback
            (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        connection.commit()
        return connection.total_changes - before


def fetch_unified_ids_by_source_and_date(
    db_path: PathLike,
    source_type: str,
    keys: Iterable[tuple[str, str]],
) -> dict[tuple[str, str], int]:
    """Fetch unified IDs for a source type keyed by (source_name, date)."""
    unique_keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for source_name, date in keys:
        key = (str(source_name).strip(), str(date).strip())
        if not key[0] or not key[1] or key in seen:
            continue
        seen.add(key)
        unique_keys.append(key)

    if not unique_keys:
        return {}

    matches: dict[tuple[str, str], int] = {}
    # Keep variables under SQLite's default placeholder limit.
    chunk_size = 400

    with get_connection(db_path) as connection:
        for start in range(0, len(unique_keys), chunk_size):
            chunk = unique_keys[start : start + chunk_size]
            values_sql = ", ".join(["(?, ?)"] * len(chunk))
            params: list[Any] = []
            for source_name, date in chunk:
                params.extend([source_name, date])
            params.append(source_type)

            rows = connection.execute(
                f"""
                WITH lookup(source_name, date) AS (
                    VALUES {values_sql}
                )
                SELECT
                    uf.source_name,
                    uf.date,
                    MIN(uf.id) AS unified_id
                FROM unified_feedback AS uf
                INNER JOIN lookup AS lk
                    ON lk.source_name = uf.source_name
                   AND lk.date = uf.date
                WHERE uf.source_type = ?
                GROUP BY uf.source_name, uf.date
                """,
                params,
            ).fetchall()

            for row in rows:
                if row["unified_id"] is None:
                    continue
                key = (str(row["source_name"]), str(row["date"]))
                matches[key] = int(row["unified_id"])

    return matches


def upsert_survey_metrics_batch(
    db_path: PathLike, rows: Iterable[Mapping[str, Any]]
) -> int:
    """Insert or update survey metric rows identified by unified_id."""
    payload: list[tuple[int, Any, Any, Any, Any]] = []
    for row in rows:
        payload.append(
            (
                int(row["unified_id"]),
                row.get("nps"),
                row.get("csat"),
                row.get("llegada"),
                row.get("ces"),
            )
        )

    if not payload:
        return 0

    with get_connection(db_path) as connection:
        before = connection.total_changes
        connection.executemany(
            """
            INSERT INTO survey_metrics (unified_id, nps, csat, llegada, ces)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(unified_id) DO UPDATE SET
                nps = excluded.nps,
                csat = excluded.csat,
                llegada = excluded.llegada,
                ces = excluded.ces
            """,
            payload,
        )
        connection.commit()
        return connection.total_changes - before


def save_nlp_results_batch(
    db_path: PathLike, results: Iterable[Mapping[str, Any]]
) -> int:
    """Save NLP analysis rows in batch and commit immediately."""
    rows: list[tuple[int, Any, Any, Any, int, str]] = []
    for result in results:
        rows.append(
            (
                int(result["unified_id"]),
                result.get("sentiment"),
                result.get("topic"),
                result.get("confidence"),
                int(bool(result.get("inconsistency_flag", False))),
                str(result.get("status", "SUCCESS")),
            )
        )

    if not rows:
        return 0

    with get_connection(db_path) as connection:
        before = connection.total_changes
        connection.executemany(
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
        connection.commit()
        return connection.total_changes - before


def get_pending_nlp(
    db_path: PathLike, limit: int | None = None
) -> list[sqlite3.Row]:
    """Return feedback pending NLP processing ordered by date and id."""
    query = """
        SELECT
            uf.id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            uf.hash
        FROM unified_feedback AS uf
        LEFT JOIN processed_analysis AS pa
            ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL
        ORDER BY uf.date ASC, uf.id ASC
    """

    parameters: tuple[Any, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        parameters = (limit,)

    with get_connection(db_path) as connection:
        return connection.execute(query, parameters).fetchall()


def hard_reset(db_path: PathLike) -> None:
    """Drop known tables and recreate the database schema."""
    with get_connection(db_path) as connection:
        connection.executescript(
            """
            DROP TABLE IF EXISTS survey_metrics;
            DROP TABLE IF EXISTS logs;
            DROP TABLE IF EXISTS processed_analysis;
            DROP TABLE IF EXISTS unified_feedback;
            """
        )
    init_db(db_path)


def log_event(
    db_path: PathLike,
    event: str,
    latency_ms: int | None = None,
    status: str | None = None,
    prompt_version: str | None = None,
) -> int:
    """Insert an operational event with ISO timestamp into logs."""
    timestamp = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event, timestamp, latency_ms, status, prompt_version),
        )
        connection.commit()
        return int(cursor.lastrowid)
