"""Módulo de base de datos SQLite — estructura unificada según SPEC §4."""

import sqlite3
import os
import hashlib
from datetime import datetime

DB_PATH = "data/hotel_feedback.db"


def _get_connection() -> sqlite3.Connection:
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    conn = _get_connection()
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT,
            source_name TEXT,
            source_type TEXT CHECK(source_type IN ('WEB','SURVEY')),
            hash TEXT UNIQUE NOT NULL
        );

        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL,
            sentiment TEXT CHECK(sentiment IN ('Positivo','Neutral','Negativo')),
            topic TEXT CHECK(topic IN ('Staff','Limpieza','Comida','Precio','Instalaciones','Check-in/out')),
            confidence REAL,
            inconsistency_flag INTEGER DEFAULT 0,
            status TEXT CHECK(status IN ('SUCCESS','FAILED')),
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
        );

        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT,
            timestamp TEXT,
            latency_ms REAL,
            status TEXT,
            prompt_version TEXT
        );
    """)
    conn.commit()
    conn.close()


def compute_hash(text: str, date: str) -> str:
    return hashlib.md5(f"{text}{date}".encode("utf-8")).hexdigest()


def insert_feedback(text: str, rating: float, date: str,
                    source_name: str, source_type: str) -> bool:
    h = compute_hash(text, date)
    conn = _get_connection()
    try:
        conn.execute(
            "INSERT INTO unified_feedback (text, rating, date, source_name, source_type, hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (text, rating, date, source_name, source_type, h),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def insert_analysis_batch(records: list[dict]) -> None:
    conn = _get_connection()
    conn.executemany(
        "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) "
        "VALUES (:unified_id, :sentiment, :topic, :confidence, :inconsistency_flag, :status)",
        records,
    )
    conn.commit()
    conn.close()


def get_pending_feedback() -> list[dict]:
    conn = _get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT uf.* FROM unified_feedback uf "
        "LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id "
        "WHERE pa.id IS NULL "
        "ORDER BY uf.date ASC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_feedback_with_analysis() -> list[dict]:
    conn = _get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type, "
        "pa.sentiment, pa.topic, pa.confidence, pa.inconsistency_flag, pa.status "
        "FROM unified_feedback uf "
        "LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id "
        "ORDER BY uf.date ASC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_processed_count() -> int:
    conn = _get_connection()
    count = conn.execute("SELECT COUNT(*) FROM processed_analysis").fetchone()[0]
    conn.close()
    return count


def get_feedback_count() -> int:
    conn = _get_connection()
    count = conn.execute("SELECT COUNT(*) FROM unified_feedback").fetchone()[0]
    conn.close()
    return count


def log_event(event: str, latency_ms: float, status: str, prompt_version: str) -> None:
    conn = _get_connection()
    conn.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) "
        "VALUES (?, ?, ?, ?, ?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()
    conn.close()


def hard_reset() -> None:
    conn = _get_connection()
    conn.executescript("""
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS unified_feedback;
        DROP TABLE IF EXISTS logs;
    """)
    conn.commit()
    conn.close()
    init_db()
