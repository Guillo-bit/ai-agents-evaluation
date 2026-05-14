"""SQLite database module for hotel feedback analysis."""

import hashlib
import sqlite3
import os
from datetime import datetime

import pandas as pd


def get_connection(db_path="data/hotel_feedback.db"):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn):
    cur = conn.cursor()
    cur.execute("""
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
    cur.execute("""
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
    cur.execute("""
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


def insert_feedback(conn, records: list[dict]) -> int:
    cur = conn.cursor()
    inserted = 0
    for r in records:
        h = hashlib.md5((r["text"] + r["date"]).encode()).hexdigest()
        cur.execute(
            "INSERT OR IGNORE INTO unified_feedback (text, rating, date, source_name, source_type, hash) VALUES (?, ?, ?, ?, ?, ?)",
            (r["text"], r["rating"], r["date"], r["source_name"], r["source_type"], h),
        )
        inserted += cur.rowcount
    conn.commit()
    return inserted


def get_pending_records(conn) -> list[dict]:
    cur = conn.cursor()
    cur.execute("""
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        WHERE pa.id IS NULL
    """)
    return [dict(row) for row in cur.fetchall()]


def insert_analysis(conn, analyses: list[dict]):
    cur = conn.cursor()
    for a in analyses:
        cur.execute(
            "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) VALUES (?, ?, ?, ?, ?, ?)",
            (a["unified_id"], a["sentiment"], a["topic"], a["confidence"], a["inconsistency_flag"], a["status"]),
        )
    conn.commit()


def log_event(conn, event, latency_ms, status, prompt_version="v1.0"):
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?, ?, ?, ?, ?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()


def hard_reset(db_path="data/hotel_feedback.db"):
    if os.path.exists(db_path):
        os.remove(db_path)


def get_all_feedback_with_analysis(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT uf.*, pa.sentiment, pa.topic, pa.confidence, pa.inconsistency_flag, pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        """,
        conn,
    )
