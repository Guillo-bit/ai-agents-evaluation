import sqlite3
import os
import hashlib
from datetime import datetime

DB_PATH = "data/hotel_feedback.db"


def get_connection():
    """Return a sqlite3 connection, creating data/ dir if needed."""
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    """Create all tables if they don't exist."""
    conn = get_connection()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS unified_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                rating REAL,
                date TEXT,
                source_name TEXT,
                source_type TEXT CHECK(source_type IN ('WEB','SURVEY')),
                hash TEXT UNIQUE NOT NULL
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
    except sqlite3.Error as e:
        conn.rollback()
        raise e
    finally:
        conn.close()


def compute_hash(text: str, date: str) -> str:
    """md5(text + date) for idempotency."""
    return hashlib.md5((str(text) + str(date)).encode()).hexdigest()


def insert_feedback(records: list[dict]) -> int:
    """Insert records into unified_feedback. Skip duplicates via hash. Return count inserted.
    Each dict has keys: text, rating, date, source_name, source_type.
    Compute hash from text+date. Use INSERT OR IGNORE."""
    conn = get_connection()
    inserted = 0
    try:
        cursor = conn.cursor()
        for record in records:
            h = compute_hash(record["text"], record.get("date", ""))
            cursor.execute(
                """INSERT OR IGNORE INTO unified_feedback
                   (text, rating, date, source_name, source_type, hash)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    record["text"],
                    record.get("rating"),
                    record.get("date"),
                    record.get("source_name"),
                    record.get("source_type"),
                    h,
                ),
            )
            inserted += cursor.rowcount
        conn.commit()
    except sqlite3.Error as e:
        conn.rollback()
        raise e
    finally:
        conn.close()
    return inserted


def get_pending_feedback() -> list[dict]:
    """Return all unified_feedback rows that do NOT have a corresponding row in processed_analysis.
    Order by date ASC. Return list of dicts with keys: id, text, rating, date, source_name, source_type."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type
               FROM unified_feedback uf
               LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
               WHERE pa.id IS NULL
               ORDER BY uf.date ASC"""
        )
        columns = ["id", "text", "rating", "date", "source_name", "source_type"]
        rows = cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows]
    except sqlite3.Error as e:
        raise e
    finally:
        conn.close()


def insert_analysis(results: list[dict]):
    """Insert into processed_analysis. Each dict has: unified_id, sentiment, topic, confidence, inconsistency_flag, status.
    Commit after all inserts."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        for result in results:
            cursor.execute(
                """INSERT INTO processed_analysis
                   (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    result["unified_id"],
                    result.get("sentiment"),
                    result.get("topic"),
                    result.get("confidence"),
                    result.get("inconsistency_flag", 0),
                    result.get("status"),
                ),
            )
        conn.commit()
    except sqlite3.Error as e:
        conn.rollback()
        raise e
    finally:
        conn.close()


def get_all_feedback_with_analysis() -> list[dict]:
    """LEFT JOIN unified_feedback with processed_analysis. Return all columns as list of dicts."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type, uf.hash,
                      pa.id AS analysis_id, pa.sentiment, pa.topic, pa.confidence,
                      pa.inconsistency_flag, pa.status
               FROM unified_feedback uf
               LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id"""
        )
        columns = [
            "id", "text", "rating", "date", "source_name", "source_type", "hash",
            "analysis_id", "sentiment", "topic", "confidence",
            "inconsistency_flag", "status",
        ]
        rows = cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows]
    except sqlite3.Error as e:
        raise e
    finally:
        conn.close()


def log_event(event: str, latency_ms: float = 0, status: str = "OK", prompt_version: str = "v1.0"):
    """Insert a log row with current timestamp."""
    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
               VALUES (?, ?, ?, ?, ?)""",
            (event, datetime.now().isoformat(), latency_ms, status, prompt_version),
        )
        conn.commit()
    except sqlite3.Error as e:
        conn.rollback()
        raise e
    finally:
        conn.close()


def hard_reset():
    """Drop all three tables and recreate them."""
    conn = get_connection()
    try:
        conn.executescript("""
            DROP TABLE IF EXISTS processed_analysis;
            DROP TABLE IF EXISTS logs;
            DROP TABLE IF EXISTS unified_feedback;
        """)
        conn.commit()
    except sqlite3.Error as e:
        conn.rollback()
        raise e
    finally:
        conn.close()
    init_db()


def get_logs() -> list[dict]:
    """Return all log rows ordered by timestamp DESC."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """SELECT id, event, timestamp, latency_ms, status, prompt_version
               FROM logs
               ORDER BY timestamp DESC"""
        )
        columns = ["id", "event", "timestamp", "latency_ms", "status", "prompt_version"]
        rows = cursor.fetchall()
        return [dict(zip(columns, row)) for row in rows]
    except sqlite3.Error as e:
        raise e
    finally:
        conn.close()
