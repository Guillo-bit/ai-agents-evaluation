"""Módulo de base de datos SQLite — esquema unificado para feedback hotelero."""

import sqlite3
import os
import hashlib
from datetime import datetime

DB_PATH = "hotel_feedback.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT,
            source_name TEXT,
            source_type TEXT CHECK(source_type IN ('WEB', 'SURVEY')),
            hash TEXT UNIQUE NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL,
            sentiment TEXT CHECK(sentiment IN ('Positivo', 'Neutral', 'Negativo')),
            topic TEXT CHECK(topic IN ('Staff', 'Limpieza', 'Comida', 'Precio', 'Instalaciones', 'Check-in/out')),
            confidence REAL CHECK(confidence >= 0.0 AND confidence <= 1.0),
            inconsistency_flag INTEGER DEFAULT 0 CHECK(inconsistency_flag IN (0, 1)),
            status TEXT CHECK(status IN ('SUCCESS', 'FAILED')),
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            latency_ms REAL,
            status TEXT,
            prompt_version TEXT
        )
    """)

    conn.commit()
    conn.close()


def compute_hash(text: str, date: str) -> str:
    raw = f"{text}{date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_feedback(text: str, rating: float, date: str, source_name: str, source_type: str) -> bool:
    h = compute_hash(text, date)
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO unified_feedback (text, rating, date, source_name, source_type, hash) VALUES (?, ?, ?, ?, ?, ?)",
            (text, rating, date, source_name, source_type, h),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_pending_records():
    conn = get_connection()
    rows = conn.execute("""
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_type
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        WHERE pa.id IS NULL
        ORDER BY uf.date ASC
    """).fetchall()
    conn.close()
    return rows


def insert_analysis(unified_id: int, sentiment: str, topic: str, confidence: float,
                    inconsistency_flag: int, status: str):
    conn = get_connection()
    conn.execute(
        "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) VALUES (?, ?, ?, ?, ?, ?)",
        (unified_id, sentiment, topic, confidence, inconsistency_flag, status),
    )
    conn.commit()
    conn.close()


def insert_log(event: str, latency_ms: float, status: str, prompt_version: str):
    conn = get_connection()
    conn.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?, ?, ?, ?, ?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()
    conn.close()


def get_all_feedback():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM unified_feedback ORDER BY date ASC").fetchall()
    conn.close()
    return rows


def get_all_analysis():
    conn = get_connection()
    rows = conn.execute("""
        SELECT pa.*, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type
        FROM processed_analysis pa
        JOIN unified_feedback uf ON pa.unified_id = uf.id
        ORDER BY uf.date ASC
    """).fetchall()
    conn.close()
    return rows


def get_analysis_dataframe():
    import pandas as pd
    conn = get_connection()
    df = pd.read_sql_query("""
        SELECT pa.id as analysis_id, pa.unified_id, pa.sentiment, pa.topic,
               pa.confidence, pa.inconsistency_flag, pa.status,
               uf.text, uf.rating, uf.date, uf.source_name, uf.source_type
        FROM processed_analysis pa
        JOIN unified_feedback uf ON pa.unified_id = uf.id
        ORDER BY uf.date ASC
    """, conn)
    conn.close()
    return df


def get_feedback_dataframe():
    import pandas as pd
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM unified_feedback ORDER BY date ASC", conn)
    conn.close()
    return df


def get_logs_dataframe():
    import pandas as pd
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM logs ORDER BY timestamp DESC", conn)
    conn.close()
    return df


def hard_reset():
    conn = get_connection()
    conn.execute("DROP TABLE IF EXISTS processed_analysis")
    conn.execute("DROP TABLE IF EXISTS unified_feedback")
    conn.execute("DROP TABLE IF EXISTS logs")
    conn.commit()
    conn.close()
    init_db()


def count_feedback():
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) FROM unified_feedback").fetchone()[0]
    conn.close()
    return total


def count_processed():
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) FROM processed_analysis").fetchone()[0]
    conn.close()
    return total
