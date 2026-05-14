import sqlite3
import hashlib
from datetime import datetime


class DatabaseManager:
    def __init__(self, db_path="hotel_feedback.db"):
        self.db_path = db_path
        self._init_tables()

    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self):
        with self._get_conn() as conn:
            conn.execute("""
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
            conn.execute("""
                CREATE TABLE IF NOT EXISTS processed_analysis (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    unified_id INTEGER NOT NULL REFERENCES unified_feedback(id),
                    sentiment TEXT,
                    topic TEXT,
                    confidence REAL,
                    inconsistency_flag INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'PENDING'
                )
            """)
            conn.execute("""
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

    def compute_hash(self, text, date):
        return hashlib.md5((str(text) + str(date)).encode()).hexdigest()

    def insert_feedback(self, text, rating, date, source_name, source_type):
        h = self.compute_hash(text, date)
        with self._get_conn() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO unified_feedback
                    (text, rating, date, source_name, source_type, hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (text, rating, date, source_name, source_type, h),
            )
            conn.commit()
            row_id = cursor.lastrowid
            if row_id == 0:
                row = conn.execute(
                    "SELECT id FROM unified_feedback WHERE hash = ?", (h,)
                ).fetchone()
                row_id = row["id"]
            return row_id

    def get_pending_records(self):
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT uf.*
                FROM unified_feedback uf
                LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
                WHERE pa.id IS NULL
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_analysis(self, unified_id, sentiment, topic, confidence,
                        inconsistency_flag, status):
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO processed_analysis
                    (unified_id, sentiment, topic, confidence,
                     inconsistency_flag, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (unified_id, sentiment, topic, confidence,
                 inconsistency_flag, status),
            )
            conn.commit()

    def log_event(self, event, latency_ms, status, prompt_version):
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO logs (event, timestamp, latency_ms, status,
                                  prompt_version)
                VALUES (?, ?, ?, ?, ?)
                """,
                (event, datetime.now().isoformat(), latency_ms, status,
                 prompt_version),
            )
            conn.commit()

    def get_all_feedback_with_analysis(self):
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT uf.id, uf.text, uf.rating, uf.date,
                       uf.source_name, uf.source_type, uf.hash,
                       pa.sentiment, pa.topic, pa.confidence,
                       pa.inconsistency_flag, pa.status
                FROM unified_feedback uf
                LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_all_logs(self):
        with self._get_conn() as conn:
            rows = conn.execute("SELECT * FROM logs").fetchall()
            return [dict(r) for r in rows]

    def hard_reset(self):
        with self._get_conn() as conn:
            conn.execute("DROP TABLE IF EXISTS processed_analysis")
            conn.execute("DROP TABLE IF EXISTS logs")
            conn.execute("DROP TABLE IF EXISTS unified_feedback")
            conn.commit()
        self._init_tables()

    def count_feedback(self):
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM unified_feedback"
            ).fetchone()
            return row["cnt"]

    def count_processed(self):
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM processed_analysis "
                "WHERE status = 'SUCCESS'"
            ).fetchone()
            return row["cnt"]
