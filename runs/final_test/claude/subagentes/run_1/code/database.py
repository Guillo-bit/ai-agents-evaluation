import sqlite3
import hashlib
import os
from datetime import datetime

DB_PATH = "data/hotel_feedback.db"

def get_connection():
    """Retorna una conexion SQLite, creando el directorio y las tablas si es necesario."""
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    create_tables(conn)
    return conn

def create_tables(conn):
    """Crea las tres tablas si no existen."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT,
            source_name TEXT,
            source_type TEXT CHECK(source_type IN ('WEB','SURVEY')),
            hash TEXT UNIQUE
        );
        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL REFERENCES unified_feedback(id),
            sentiment TEXT CHECK(sentiment IN ('Positivo','Neutral','Negativo')),
            topic TEXT CHECK(topic IN ('Staff','Limpieza','Comida','Precio','Instalaciones','Check-in/out')),
            confidence REAL,
            inconsistency_flag INTEGER DEFAULT 0,
            status TEXT CHECK(status IN ('SUCCESS','FAILED'))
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

def compute_hash(text: str, date: str) -> str:
    """Calcula md5(text + date) para idempotencia."""
    return hashlib.md5(f"{text}{date}".encode()).hexdigest()

def insert_feedback(conn, text: str, rating: float, date: str, source_name: str, source_type: str) -> bool:
    """Inserta un registro en unified_feedback. Retorna True si se inserto, False si es duplicado."""
    h = compute_hash(text, date)
    try:
        conn.execute(
            "INSERT INTO unified_feedback (text, rating, date, source_name, source_type, hash) VALUES (?,?,?,?,?,?)",
            (text, rating, date, source_name, source_type, h)
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def insert_analysis(conn, unified_id: int, sentiment: str, topic: str, confidence: float, inconsistency_flag: int, status: str):
    """Inserta un registro de analisis procesado."""
    conn.execute(
        "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) VALUES (?,?,?,?,?,?)",
        (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
    )
    conn.commit()

def get_pending_feedback(conn):
    """Obtiene todos los registros de unified_feedback que aun no han sido procesados."""
    cursor = conn.execute("""
        SELECT uf.* FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        WHERE pa.id IS NULL
        ORDER BY uf.date ASC
    """)
    return cursor.fetchall()

def get_all_feedback_with_analysis(conn):
    """Une unified_feedback con processed_analysis."""
    cursor = conn.execute("""
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type,
               pa.sentiment, pa.topic, pa.confidence, pa.inconsistency_flag, pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        ORDER BY uf.date ASC
    """)
    return cursor.fetchall()

def log_event(conn, event: str, latency_ms: float, status: str, prompt_version: str):
    """Inserta una entrada en el registro de eventos."""
    conn.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?,?,?,?,?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version)
    )
    conn.commit()

def hard_reset(conn):
    """Elimina todas las tablas y las recrea desde cero."""
    conn.executescript("""
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS unified_feedback;
        DROP TABLE IF EXISTS logs;
    """)
    create_tables(conn)

def get_feedback_count(conn):
    """Retorna el conteo total de registros en unified_feedback."""
    cursor = conn.execute("SELECT COUNT(*) FROM unified_feedback")
    return cursor.fetchone()[0]

def get_processed_count(conn):
    """Retorna el conteo total de registros en processed_analysis."""
    cursor = conn.execute("SELECT COUNT(*) FROM processed_analysis")
    return cursor.fetchone()[0]
