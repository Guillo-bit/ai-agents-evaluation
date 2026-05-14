"""Módulo de persistencia SQLite — tablas unified_feedback, processed_analysis, logs."""

import sqlite3
import hashlib
import datetime
import os
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "hotel_feedback.db")


def _ensure_data_dir():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


@contextmanager
def get_connection():
    _ensure_data_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.executescript("""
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
                topic TEXT CHECK(topic IN (
                    'Staff', 'Limpieza', 'Comida', 'Precio',
                    'Instalaciones', 'Check-in/out'
                )),
                confidence REAL,
                inconsistency_flag INTEGER DEFAULT 0,
                status TEXT CHECK(status IN ('SUCCESS', 'FAILED')),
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


def compute_hash(text: str, date: str) -> str:
    raw = f"{text}{date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_feedback(records: list[dict]) -> int:
    """Inserta registros en unified_feedback. Devuelve la cantidad insertada (ignora duplicados)."""
    inserted = 0
    with get_connection() as conn:
        for r in records:
            h = compute_hash(r["text"], r["date"])
            try:
                conn.execute(
                    """INSERT INTO unified_feedback (text, rating, date, source_name, source_type, hash)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (r["text"], r["rating"], r["date"], r["source_name"], r["source_type"], h),
                )
                inserted += 1
            except sqlite3.IntegrityError:
                pass
    return inserted


def get_pending_feedback() -> list[dict]:
    """Registros sin análisis."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_type
            FROM unified_feedback uf
            LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
            WHERE pa.id IS NULL
            ORDER BY uf.date ASC
        """).fetchall()
    return [dict(r) for r in rows]


def insert_analysis(results: list[dict]):
    with get_connection() as conn:
        for r in results:
            conn.execute(
                """INSERT INTO processed_analysis
                   (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (r["unified_id"], r["sentiment"], r["topic"],
                 r["confidence"], r["inconsistency_flag"], r["status"]),
            )


def log_event(event: str, latency_ms: float, status: str, prompt_version: str):
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?, ?, ?, ?, ?)",
            (event, datetime.datetime.now().isoformat(), latency_ms, status, prompt_version),
        )


def get_all_feedback_with_analysis():
    """Devuelve join completo para KPIs y dashboard."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name,
                   uf.source_type, pa.sentiment, pa.topic, pa.confidence,
                   pa.inconsistency_flag, pa.status
            FROM unified_feedback uf
            LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
            ORDER BY uf.date ASC
        """).fetchall()
    return [dict(r) for r in rows]


def get_feedback_count() -> int:
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) as c FROM unified_feedback").fetchone()
    return row["c"]


def get_analysis_count() -> int:
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) as c FROM processed_analysis").fetchone()
    return row["c"]


def get_logs():
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM logs ORDER BY timestamp DESC").fetchall()
    return [dict(r) for r in rows]


def hard_reset():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    init_db()
