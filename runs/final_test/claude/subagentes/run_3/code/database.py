import sqlite3
import os
from datetime import datetime

import pandas as pd

DB_PATH = "data/hotel_feedback.db"


def init_db():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT,
            source_name TEXT,
            source_type TEXT CHECK(source_type IN ('WEB','SURVEY')),
            hash TEXT UNIQUE
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL REFERENCES unified_feedback(id),
            sentiment TEXT CHECK(sentiment IN ('Positivo','Neutral','Negativo')),
            topic TEXT CHECK(topic IN ('Staff','Limpieza','Comida','Precio','Instalaciones','Check-in/out')),
            confidence REAL,
            inconsistency_flag INTEGER DEFAULT 0,
            status TEXT CHECK(status IN ('SUCCESS','FAILED'))
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT,
            timestamp TEXT,
            latency_ms REAL,
            status TEXT,
            prompt_version TEXT
        )
    """)
    conn.commit()
    conn.close()


def get_connection():
    return sqlite3.connect(DB_PATH)


def insert_feedback(records: list[dict]) -> int:
    conn = get_connection()
    c = conn.cursor()
    inserted = 0
    for r in records:
        c.execute(
            "INSERT OR IGNORE INTO unified_feedback (text, rating, date, source_name, source_type, hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (r["text"], r["rating"], r["date"], r["source_name"], r["source_type"], r["hash"]),
        )
        inserted += c.rowcount
    conn.commit()
    conn.close()
    return inserted


def get_pending_feedback() -> list[dict]:
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT u.id, u.text, u.rating, u.date, u.source_name, u.source_type "
        "FROM unified_feedback u "
        "LEFT JOIN processed_analysis p ON u.id = p.unified_id "
        "WHERE p.id IS NULL "
        "ORDER BY u.date ASC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def insert_analysis(results: list[dict]):
    conn = get_connection()
    c = conn.cursor()
    for r in results:
        c.execute(
            "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (r["unified_id"], r["sentiment"], r["topic"], r["confidence"], r["inconsistency_flag"], r["status"]),
        )
    conn.commit()
    conn.close()


def log_event(event: str, latency_ms: float, status: str, prompt_version: str):
    conn = get_connection()
    conn.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) "
        "VALUES (?, ?, ?, ?, ?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()
    conn.close()


def hard_reset():
    conn = get_connection()
    conn.execute("DROP TABLE IF EXISTS processed_analysis")
    conn.execute("DROP TABLE IF EXISTS unified_feedback")
    conn.execute("DROP TABLE IF EXISTS logs")
    conn.commit()
    conn.close()
    init_db()


def get_all_feedback_with_analysis() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT u.*, p.sentiment, p.topic, p.confidence, p.inconsistency_flag, p.status "
        "FROM unified_feedback u "
        "LEFT JOIN processed_analysis p ON u.id = p.unified_id",
        conn,
    )
    conn.close()
    return df


def count_pending() -> int:
    conn = get_connection()
    count = conn.execute(
        "SELECT COUNT(*) FROM unified_feedback u "
        "LEFT JOIN processed_analysis p ON u.id = p.unified_id "
        "WHERE p.id IS NULL"
    ).fetchone()[0]
    conn.close()
    return count
