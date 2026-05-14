import sqlite3
import hashlib
import os
import datetime
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "hotel_feedback.db")


def _ensure_data_dir():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def get_connection() -> sqlite3.Connection:
    _ensure_data_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_tables(conn: sqlite3.Connection):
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
            topic TEXT CHECK(topic IN ('Staff', 'Limpieza', 'Comida', 'Precio', 'Instalaciones', 'Check-in/out')),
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
    conn.commit()


def compute_hash(text: str, date: str) -> str:
    raw = f"{text}{date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_feedback(conn: sqlite3.Connection, text: str, rating: float,
                    date: str, source_name: str, source_type: str) -> bool:
    h = compute_hash(text, date)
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


def get_pending_records(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        WHERE pa.id IS NULL
        ORDER BY uf.date ASC
    """
    return pd.read_sql_query(query, conn)


def insert_analysis(conn: sqlite3.Connection, unified_id: int, sentiment: str,
                    topic: str, confidence: float, inconsistency_flag: int,
                    status: str):
    conn.execute(
        "INSERT INTO processed_analysis (unified_id, sentiment, topic, confidence, inconsistency_flag, status) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (unified_id, sentiment, topic, confidence, inconsistency_flag, status),
    )
    conn.commit()


def insert_log(conn: sqlite3.Connection, event: str, latency_ms: float,
               status: str, prompt_version: str):
    conn.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?, ?, ?, ?, ?)",
        (event, datetime.datetime.now().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()


def get_all_feedback(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM unified_feedback ORDER BY date ASC", conn)


def get_all_analysis(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT pa.*, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type
        FROM processed_analysis pa
        JOIN unified_feedback uf ON pa.unified_id = uf.id
        ORDER BY uf.date ASC
    """
    return pd.read_sql_query(query, conn)


def get_feedback_count(conn: sqlite3.Connection) -> int:
    cur = conn.execute("SELECT COUNT(*) FROM unified_feedback")
    return cur.fetchone()[0]


def get_processed_count(conn: sqlite3.Connection) -> int:
    cur = conn.execute("SELECT COUNT(*) FROM processed_analysis")
    return cur.fetchone()[0]


def hard_reset(conn: sqlite3.Connection):
    conn.executescript("""
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS unified_feedback;
        DROP TABLE IF EXISTS logs;
    """)
    conn.commit()
    init_tables(conn)
