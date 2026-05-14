"""Módulo de base de datos SQLite — esquema y operaciones CRUD."""

import sqlite3
import hashlib
import os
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
            source_type TEXT CHECK(source_type IN ('WEB', 'SURVEY')),
            hash TEXT UNIQUE NOT NULL
        );

        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL,
            sentiment TEXT CHECK(sentiment IN ('Positivo', 'Neutral', 'Negativo')),
            topic TEXT CHECK(topic IN ('Staff', 'Limpieza', 'Comida', 'Precio', 'Instalaciones', 'Check-in/out')),
            confidence REAL,
            inconsistency_flag INTEGER DEFAULT 0,
            status TEXT CHECK(status IN ('SUCCESS', 'FAILED')),
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
        );

        CREATE TABLE IF NOT EXISTS survey_extras (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL,
            csat REAL,
            llegada REAL,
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
    raw = f"{text}{date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_feedback(records: list[dict]) -> int:
    """Inserta registros en unified_feedback. Retorna cantidad insertada (ignora duplicados)."""
    conn = _get_connection()
    cur = conn.cursor()
    inserted = 0
    for r in records:
        h = compute_hash(r["text"], r["date"])
        try:
            cur.execute(
                "INSERT INTO unified_feedback (text, rating, date, source_name, source_type, hash) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (r["text"], r["rating"], r["date"], r["source_name"], r["source_type"], h),
            )
            inserted += 1
        except sqlite3.IntegrityError:
            pass
    conn.commit()
    conn.close()
    return inserted


def get_pending_feedback() -> list[dict]:
    """Retorna registros de unified_feedback sin análisis en processed_analysis."""
    conn = _get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT u.id, u.text, u.rating, u.date, u.source_name, u.source_type
        FROM unified_feedback u
        LEFT JOIN processed_analysis p ON u.id = p.unified_id
        WHERE p.id IS NULL
        ORDER BY u.date ASC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def insert_analysis(records: list[dict]) -> None:
    conn = _get_connection()
    cur = conn.cursor()
    for r in records:
        cur.execute(
            "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (r["unified_id"], r["sentiment"], r["topic"], r["confidence"], r["inconsistency_flag"], r["status"]),
        )
    conn.commit()
    conn.close()


def get_all_feedback_with_analysis() -> list[dict]:
    conn = _get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT u.id, u.text, u.rating, u.date, u.source_name, u.source_type,
               p.sentiment, p.topic, p.confidence, p.inconsistency_flag, p.status
        FROM unified_feedback u
        LEFT JOIN processed_analysis p ON u.id = p.unified_id
        ORDER BY u.date ASC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_feedback_count() -> dict:
    conn = _get_connection()
    cur = conn.cursor()
    total = cur.execute("SELECT COUNT(*) FROM unified_feedback").fetchone()[0]
    processed = cur.execute(
        "SELECT COUNT(*) FROM processed_analysis WHERE status = 'SUCCESS'"
    ).fetchone()[0]
    failed = cur.execute(
        "SELECT COUNT(*) FROM processed_analysis WHERE status = 'FAILED'"
    ).fetchone()[0]
    conn.close()
    return {"total": total, "processed": processed, "failed": failed, "pending": total - processed - failed}


def log_event(event: str, latency_ms: float, status: str, prompt_version: str) -> None:
    conn = _get_connection()
    conn.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?, ?, ?, ?, ?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()
    conn.close()


def insert_survey_extras(unified_id: int, csat: float | None, llegada: float | None) -> None:
    conn = _get_connection()
    conn.execute(
        "INSERT OR IGNORE INTO survey_extras (unified_id, csat, llegada) VALUES (?, ?, ?)",
        (unified_id, csat, llegada),
    )
    conn.commit()
    conn.close()


def get_arrival_data() -> list[float]:
    conn = _get_connection()
    rows = conn.execute("SELECT llegada FROM survey_extras WHERE llegada IS NOT NULL").fetchall()
    conn.close()
    return [r[0] for r in rows]


def get_csat_data() -> list[float]:
    conn = _get_connection()
    rows = conn.execute("SELECT csat FROM survey_extras WHERE csat IS NOT NULL").fetchall()
    conn.close()
    return [r[0] for r in rows]


def hard_reset() -> None:
    conn = _get_connection()
    conn.executescript("""
        DROP TABLE IF EXISTS survey_extras;
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS unified_feedback;
        DROP TABLE IF EXISTS logs;
    """)
    conn.commit()
    conn.close()
    init_db()
