"""Módulo de base de datos SQLite — esquema y operaciones CRUD."""

import sqlite3
import hashlib
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "hotel_feedback.db")


def _ensure_data_dir():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def get_connection() -> sqlite3.Connection:
    _ensure_data_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT,
            source_name TEXT,
            source_type TEXT CHECK(source_type IN ('WEB','SURVEY')),
            nps_score REAL,
            arrival_rating REAL,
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
    raw = f"{text}{date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_feedback(rows: list[dict]) -> int:
    """Inserta registros en unified_feedback. Retorna la cantidad insertada (ignora duplicados)."""
    conn = get_connection()
    cur = conn.cursor()
    inserted = 0
    for r in rows:
        h = compute_hash(r["text"], r["date"])
        try:
            cur.execute(
                "INSERT INTO unified_feedback (text, rating, date, source_name, source_type, nps_score, arrival_rating, hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (r["text"], r["rating"], r["date"], r["source_name"], r["source_type"],
                 r.get("nps_score"), r.get("arrival_rating"), h),
            )
            inserted += 1
        except sqlite3.IntegrityError:
            pass
    conn.commit()
    conn.close()
    return inserted


def get_pending_feedback() -> list[dict]:
    """Retorna registros de unified_feedback que aún no tienen análisis."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("""
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type,
               uf.nps_score, uf.arrival_rating
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        WHERE pa.id IS NULL
        ORDER BY uf.date ASC
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def insert_analysis(records: list[dict]):
    conn = get_connection()
    cur = conn.cursor()
    for r in records:
        cur.execute(
            "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (r["unified_id"], r["sentiment"], r["topic"], r["confidence"], r["inconsistency_flag"], r["status"]),
        )
    conn.commit()
    conn.close()


def log_event(event: str, latency_ms: float, status: str, prompt_version: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?, ?, ?, ?, ?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()
    conn.close()


def fetch_all_feedback_with_analysis() -> list[dict]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("""
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type,
               uf.nps_score, uf.arrival_rating,
               pa.sentiment, pa.topic, pa.confidence, pa.inconsistency_flag, pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        ORDER BY uf.date ASC
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def fetch_feedback_only() -> list[dict]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM unified_feedback ORDER BY date ASC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def hard_reset():
    conn = get_connection()
    cur = conn.cursor()
    cur.executescript("""
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS unified_feedback;
        DROP TABLE IF EXISTS logs;
    """)
    conn.commit()
    conn.close()
    init_db()
