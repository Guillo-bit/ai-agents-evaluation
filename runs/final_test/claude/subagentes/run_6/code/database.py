import sqlite3
import hashlib
import os
from datetime import datetime

DB_PATH = "hotel_feedback.db"

def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT,
            source_name TEXT,
            source_type TEXT CHECK(source_type IN ('WEB', 'SURVEY')),
            hash TEXT UNIQUE
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL,
            sentiment TEXT CHECK(sentiment IN ('Positivo', 'Neutral', 'Negativo')),
            topic TEXT CHECK(topic IN ('Staff', 'Limpieza', 'Comida', 'Precio', 'Instalaciones', 'Check-in/out')),
            confidence REAL,
            inconsistency_flag INTEGER DEFAULT 0,
            status TEXT CHECK(status IN ('SUCCESS', 'FAILED')),
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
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

def compute_hash(text, date):
    raw = f"{text}{date}"
    return hashlib.md5(raw.encode('utf-8')).hexdigest()

def insert_feedback(text, rating, date, source_name, source_type):
    h = compute_hash(text, date)
    conn = get_connection()
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO unified_feedback (text, rating, date, source_name, source_type, hash) VALUES (?, ?, ?, ?, ?, ?)",
            (text, rating, date, source_name, source_type, h)
        )
        conn.commit()
        inserted_id = c.lastrowid
    except sqlite3.IntegrityError:
        inserted_id = None
    finally:
        conn.close()
    return inserted_id

def insert_analysis(unified_id, sentiment, topic, confidence, inconsistency_flag, status):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) VALUES (?, ?, ?, ?, ?, ?)",
        (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
    )
    conn.commit()
    conn.close()

def get_pending_feedback():
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT uf.* FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        WHERE pa.id IS NULL
        ORDER BY uf.date ASC
    """)
    rows = c.fetchall()
    conn.close()
    return rows

def get_all_feedback_with_analysis():
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type,
               pa.sentiment, pa.topic, pa.confidence, pa.inconsistency_flag, pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        ORDER BY uf.date ASC
    """)
    rows = c.fetchall()
    conn.close()
    return rows

def get_processed_feedback():
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type,
               pa.sentiment, pa.topic, pa.confidence, pa.inconsistency_flag, pa.status
        FROM unified_feedback uf
        INNER JOIN processed_analysis pa ON uf.id = pa.unified_id
        ORDER BY uf.date ASC
    """)
    rows = c.fetchall()
    conn.close()
    return rows

def log_event(event, latency_ms, status, prompt_version="v1.0"):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?, ?, ?, ?, ?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version)
    )
    conn.commit()
    conn.close()

def hard_reset():
    conn = get_connection()
    c = conn.cursor()
    c.execute("DROP TABLE IF EXISTS processed_analysis")
    c.execute("DROP TABLE IF EXISTS unified_feedback")
    c.execute("DROP TABLE IF EXISTS logs")
    conn.commit()
    conn.close()
    init_db()

def get_feedback_count():
    conn = get_connection()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM unified_feedback")
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM processed_analysis")
    processed = c.fetchone()[0]
    conn.close()
    return total, processed
