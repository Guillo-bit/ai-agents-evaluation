from __future__ import annotations

import hashlib
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

PROMPT_VERSION = "v1.0"
DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "hotel_feedback.sqlite"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS unified_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    rating REAL,
    date TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK(source_type IN ('WEB', 'SURVEY')),
    hash TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS processed_analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unified_id INTEGER NOT NULL UNIQUE,
    sentiment TEXT,
    topic TEXT,
    confidence REAL,
    inconsistency_flag INTEGER DEFAULT 0,
    status TEXT NOT NULL CHECK(status IN ('SUCCESS', 'FAILED')),
    FOREIGN KEY(unified_id) REFERENCES unified_feedback(id)
);

CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    latency_ms INTEGER,
    status TEXT NOT NULL,
    prompt_version TEXT NOT NULL
);
"""


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    ensure_data_dir()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_database() -> None:
    with get_connection() as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()


def hard_reset_database() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()
    init_database()


def feedback_hash(text: str, date_value: str) -> str:
    payload = f"{(text or '').strip()}|{(date_value or '').strip()}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def log_event(event: str, status: str = "SUCCESS", latency_ms: int | None = None) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event, timestamp, latency_ms, status, PROMPT_VERSION),
        )
        conn.commit()
    logging.info("%s | status=%s | latency_ms=%s", event, status, latency_ms)


def insert_unified_feedback(records: Iterable[dict]) -> int:
    rows = []
    for record in records:
        text = str(record.get("text", "")).strip()
        date_value = str(record.get("date", "")).strip()
        source_name = str(record.get("source_name", "")).strip() or "Desconocido"
        source_type = str(record.get("source_type", "")).strip().upper()
        rating = record.get("rating")
        if not text or not date_value or source_type not in {"WEB", "SURVEY"}:
            continue
        rows.append((text, rating, date_value, source_name, source_type, feedback_hash(text, date_value)))

    if not rows:
        return 0

    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO unified_feedback (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        return conn.total_changes


def get_pending_feedback(limit: int | None = None) -> pd.DataFrame:
    query = """
    SELECT u.id, u.text, u.rating, u.date, u.source_name, u.source_type
    FROM unified_feedback u
    LEFT JOIN processed_analysis p ON p.unified_id = u.id
    WHERE p.unified_id IS NULL OR p.status = 'FAILED'
    ORDER BY u.date ASC, u.id ASC
    """
    params: tuple = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (limit,)

    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)


def save_processed_batch(results: Iterable[dict]) -> None:
    rows = []
    for item in results:
        rows.append(
            (
                int(item["unified_id"]),
                item.get("sentiment"),
                item.get("topic"),
                float(item.get("confidence", 0.0)),
                int(item.get("inconsistency_flag", 0)),
                item.get("status", "FAILED"),
            )
        )

    if not rows:
        return

    with get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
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


def get_feedback_counts() -> dict:
    with get_connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM unified_feedback").fetchone()[0]
        processed = conn.execute("SELECT COUNT(*) FROM processed_analysis WHERE status = 'SUCCESS'").fetchone()[0]
        failed = conn.execute("SELECT COUNT(*) FROM processed_analysis WHERE status = 'FAILED'").fetchone()[0]
    return {"total": total, "processed": processed, "failed": failed, "pending": max(total - processed, 0)}


def load_analysis_dataframe() -> pd.DataFrame:
    query = """
    SELECT
        u.id,
        u.text,
        u.rating,
        u.date,
        u.source_name,
        u.source_type,
        p.sentiment,
        p.topic,
        p.confidence,
        p.inconsistency_flag,
        p.status
    FROM unified_feedback u
    LEFT JOIN processed_analysis p ON p.unified_id = u.id
    ORDER BY u.date ASC, u.id ASC
    """
    with get_connection() as conn:
        return pd.read_sql_query(query, conn)


def load_logs_dataframe() -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql_query("SELECT * FROM logs ORDER BY id DESC", conn)
