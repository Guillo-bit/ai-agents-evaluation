from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "hotel_feedback.sqlite"


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    ensure_data_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK (source_type IN ('WEB', 'SURVEY')),
            hash TEXT NOT NULL UNIQUE,
            arrival_score REAL,
            nps_score REAL,
            csat_score REAL,
            ces_score REAL
        );

        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL UNIQUE,
            sentiment TEXT,
            topic TEXT,
            confidence REAL,
            inconsistency_flag INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'FAILED')),
            FOREIGN KEY(unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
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
    )
    conn.commit()


def hard_reset(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS logs;
        DROP TABLE IF EXISTS unified_feedback;
        """
    )
    conn.commit()
    init_db(conn)


def log_event(
    conn: sqlite3.Connection,
    event: str,
    status: str,
    prompt_version: str,
    latency_ms: int | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
        VALUES (?, ?, ?, ?, ?)
        """,
        (event, datetime.utcnow().isoformat(timespec="seconds"), latency_ms, status, prompt_version),
    )
    conn.commit()


def insert_unified_feedback(conn: sqlite3.Connection, records: Iterable[dict[str, Any]]) -> int:
    cursor = conn.cursor()
    inserted = 0
    for record in records:
        cursor.execute(
            """
            INSERT OR IGNORE INTO unified_feedback
            (text, rating, date, source_name, source_type, hash, arrival_score, nps_score, csat_score, ces_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["text"],
                record.get("rating"),
                record["date"],
                record["source_name"],
                record["source_type"],
                record["hash"],
                record.get("arrival_score"),
                record.get("nps_score"),
                record.get("csat_score"),
                record.get("ces_score"),
            ),
        )
        inserted += cursor.rowcount
    conn.commit()
    return inserted


def upsert_processed_analysis(conn: sqlite3.Connection, analysis_rows: Iterable[dict[str, Any]]) -> None:
    cursor = conn.cursor()
    for row in analysis_rows:
        cursor.execute(
            """
            INSERT INTO processed_analysis
            (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(unified_id) DO UPDATE SET
                sentiment=excluded.sentiment,
                topic=excluded.topic,
                confidence=excluded.confidence,
                inconsistency_flag=excluded.inconsistency_flag,
                status=excluded.status
            """,
            (
                row["unified_id"],
                row.get("sentiment"),
                row.get("topic"),
                row.get("confidence"),
                row.get("inconsistency_flag", 0),
                row["status"],
            ),
        )
    conn.commit()


def get_pending_feedback(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    cursor = conn.execute(
        """
        SELECT uf.*
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        WHERE pa.status IS NULL OR pa.status != 'SUCCESS'
        ORDER BY uf.date ASC, uf.id ASC
        """
    )
    return cursor.fetchall()


def get_full_dataset(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    cursor = conn.execute(
        """
        SELECT
            uf.id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            uf.hash,
            uf.arrival_score,
            uf.nps_score,
            uf.csat_score,
            uf.ces_score,
            pa.sentiment,
            pa.topic,
            pa.confidence,
            pa.inconsistency_flag,
            pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        ORDER BY uf.date ASC, uf.id ASC
        """
    )
    return cursor.fetchall()
