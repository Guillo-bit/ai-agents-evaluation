"""Módulo de persistencia SQLite — tablas unified_feedback, processed_analysis, logs."""

import sqlite3
import os
import hashlib
from datetime import datetime

DB_PATH = os.path.join("data", "hotel_feedback.db")


def _get_conn() -> sqlite3.Connection:
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    conn = _get_conn()
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            text        TEXT    NOT NULL,
            rating      REAL,
            date        TEXT,
            source_name TEXT,
            source_type TEXT    CHECK(source_type IN ('WEB','SURVEY')),
            hash        TEXT    UNIQUE NOT NULL
        );

        CREATE TABLE IF NOT EXISTS processed_analysis (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id          INTEGER NOT NULL,
            sentiment           TEXT CHECK(sentiment IN ('Positivo','Neutral','Negativo')),
            topic               TEXT CHECK(topic IN ('Staff','Limpieza','Comida','Precio','Instalaciones','Check-in/out')),
            confidence          REAL,
            inconsistency_flag  INTEGER DEFAULT 0,
            status              TEXT CHECK(status IN ('SUCCESS','FAILED')),
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
        );

        CREATE TABLE IF NOT EXISTS logs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            event           TEXT,
            timestamp       TEXT,
            latency_ms      REAL,
            status          TEXT,
            prompt_version  TEXT
        );
    """)
    conn.commit()
    conn.close()


def compute_hash(text: str, date: str) -> str:
    raw = f"{text}{date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_feedback(rows: list[dict]) -> int:
    """Inserta registros ignorando duplicados por hash. Devuelve cantidad insertada."""
    conn = _get_conn()
    cur = conn.cursor()
    inserted = 0
    for r in rows:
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
    """Devuelve registros de unified_feedback sin análisis, ordenados por fecha ASC."""
    conn = _get_conn()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("""
        SELECT uf.*
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        WHERE pa.id IS NULL
        ORDER BY uf.date ASC
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def insert_analysis(records: list[dict]) -> None:
    conn = _get_conn()
    cur = conn.cursor()
    for r in records:
        cur.execute(
            "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (r["unified_id"], r["sentiment"], r["topic"], r["confidence"], r["inconsistency_flag"], r["status"]),
        )
    conn.commit()
    conn.close()


def insert_log(event: str, latency_ms: float, status: str, prompt_version: str) -> None:
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?, ?, ?, ?, ?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()
    conn.close()


def get_all_feedback_with_analysis() -> list[dict]:
    conn = _get_conn()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("""
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type,
               pa.sentiment, pa.topic, pa.confidence, pa.inconsistency_flag, pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        ORDER BY uf.date ASC
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_feedback_count() -> int:
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM unified_feedback")
    n = cur.fetchone()[0]
    conn.close()
    return n


def get_analysis_count() -> int:
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM processed_analysis")
    n = cur.fetchone()[0]
    conn.close()
    return n


def hard_reset() -> None:
    conn = _get_conn()
    cur = conn.cursor()
    cur.executescript("""
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS unified_feedback;
        DROP TABLE IF EXISTS logs;
    """)
    conn.commit()
    conn.close()
    init_db()
