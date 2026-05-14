import sqlite3
import hashlib
import datetime
import os

DB_PATH = "data/hotel_feedback.db"


def get_connection():
    """Create data/ directory if needed and return a connection with Row factory."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create all tables if they do not already exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS unified_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                rating REAL,
                date TEXT,
                source_name TEXT,
                source_type TEXT CHECK(source_type IN ('WEB','SURVEY')),
                hash TEXT UNIQUE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS processed_analysis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                unified_id INTEGER NOT NULL,
                sentiment TEXT CHECK(sentiment IN ('Positivo','Neutral','Negativo')),
                topic TEXT CHECK(topic IN ('Staff','Limpieza','Comida','Precio','Instalaciones','Check-in/out')),
                confidence REAL,
                inconsistency_flag INTEGER DEFAULT 0,
                status TEXT DEFAULT 'SUCCESS',
                FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT,
                timestamp TEXT,
                latency_ms REAL,
                status TEXT,
                prompt_version TEXT
            )
            """
        )
        conn.commit()


def compute_hash(text, date):
    """Return the MD5 hex digest of the concatenation of text and date."""
    return hashlib.md5((str(text) + str(date)).encode("utf-8")).hexdigest()


def insert_feedback(records: list[dict]) -> int:
    """Insert feedback records with idempotency via INSERT OR IGNORE on hash.

    Each record must contain keys: text, rating, date, source_name, source_type.
    Returns the count of newly inserted records.
    """
    inserted = 0
    with get_connection() as conn:
        for rec in records:
            h = compute_hash(rec["text"], rec["date"])
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO unified_feedback
                    (text, rating, date, source_name, source_type, hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["text"],
                    rec.get("rating"),
                    rec.get("date"),
                    rec.get("source_name"),
                    rec.get("source_type"),
                    h,
                ),
            )
            if cur.rowcount > 0:
                inserted += 1
        conn.commit()
    return inserted


def insert_analysis(analyses: list[dict]):
    """Insert analysis results into processed_analysis.

    Each dict must contain: unified_id, sentiment, topic, confidence,
    inconsistency_flag, status.
    """
    with get_connection() as conn:
        for a in analyses:
            conn.execute(
                """
                INSERT INTO processed_analysis
                    (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    a["unified_id"],
                    a["sentiment"],
                    a["topic"],
                    a["confidence"],
                    a["inconsistency_flag"],
                    a["status"],
                ),
            )
        conn.commit()


def get_pending_feedback():
    """Return unified_feedback rows with no matching processed_analysis row, ordered by date ASC."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT uf.*
            FROM unified_feedback uf
            LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
            WHERE pa.id IS NULL
            ORDER BY uf.date ASC
            """
        ).fetchall()
    return rows


def get_all_feedback_with_analysis():
    """LEFT JOIN unified_feedback with processed_analysis and return all columns."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                uf.id,
                uf.text,
                uf.rating,
                uf.date,
                uf.source_name,
                uf.source_type,
                uf.hash,
                pa.sentiment,
                pa.topic,
                pa.confidence,
                pa.inconsistency_flag,
                pa.status
            FROM unified_feedback uf
            LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
            """
        ).fetchall()
    return rows


def log_event(event, latency_ms, status, prompt_version):
    """Insert a row into the logs table with the current UTC timestamp."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                event,
                datetime.datetime.utcnow().isoformat(),
                latency_ms,
                status,
                prompt_version,
            ),
        )
        conn.commit()


def hard_reset():
    """Drop all tables and recreate them."""
    with get_connection() as conn:
        conn.execute("DROP TABLE IF EXISTS processed_analysis")
        conn.execute("DROP TABLE IF EXISTS unified_feedback")
        conn.execute("DROP TABLE IF EXISTS logs")
        conn.commit()
    init_db()


def get_feedback_count() -> int:
    """Return total count of rows in unified_feedback."""
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM unified_feedback").fetchone()
    return row["cnt"]


def get_processed_count() -> int:
    """Return count of rows in processed_analysis."""
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM processed_analysis").fetchone()
    return row["cnt"]
