import hashlib
import os
import sqlite3
from datetime import datetime
from typing import Iterable

PROMPT_VERSION = "v1.0"
DB_PATH = os.path.join("data", "hotel_feedback.sqlite")


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_database(db_path: str = DB_PATH) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT NOT NULL,
            source_name TEXT,
            source_type TEXT NOT NULL CHECK (source_type IN ('WEB', 'SURVEY')),
            hash TEXT NOT NULL UNIQUE
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL UNIQUE,
            sentiment TEXT,
            topic TEXT,
            confidence REAL,
            inconsistency_flag INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'FAILED')),
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            latency_ms INTEGER,
            status TEXT NOT NULL,
            prompt_version TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS survey_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hash TEXT NOT NULL UNIQUE,
            nps REAL,
            csat REAL,
            llegada REAL,
            FOREIGN KEY (hash) REFERENCES unified_feedback(hash) ON DELETE CASCADE
        )
        """
    )

    cur.execute("CREATE INDEX IF NOT EXISTS idx_unified_date ON unified_feedback(date)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_unified_type ON unified_feedback(source_type)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_processed_status ON processed_analysis(status)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_survey_hash ON survey_metrics(hash)")

    conn.commit()
    conn.close()


def hard_reset_database(db_path: str = DB_PATH) -> None:
    if not os.path.exists(db_path):
        initialize_database(db_path)
        return

    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS logs")
    cur.execute("DROP TABLE IF EXISTS survey_metrics")
    cur.execute("DROP TABLE IF EXISTS processed_analysis")
    cur.execute("DROP TABLE IF EXISTS unified_feedback")
    conn.commit()
    conn.close()
    initialize_database(db_path)


def make_feedback_hash(text: str, date_str: str) -> str:
    base = f"{(text or '').strip()}|{(date_str or '').strip()}"
    return hashlib.md5(base.encode("utf-8")).hexdigest()


def insert_unified_feedback_records(conn: sqlite3.Connection, records: Iterable[dict]) -> int:
    rows = [
        (
            (r.get("text") or "").strip(),
            r.get("rating"),
            r.get("date"),
            r.get("source_name"),
            r.get("source_type"),
            r.get("hash") or make_feedback_hash(r.get("text", ""), r.get("date", "")),
        )
        for r in records
    ]
    if not rows:
        return 0

    cur = conn.cursor()
    cur.executemany(
        """
        INSERT OR IGNORE INTO unified_feedback (text, rating, date, source_name, source_type, hash)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return cur.rowcount if cur.rowcount is not None else 0


def insert_processed_results(conn: sqlite3.Connection, results: Iterable[dict]) -> None:
    rows = [
        (
            r["unified_id"],
            r.get("sentiment"),
            r.get("topic"),
            r.get("confidence"),
            int(r.get("inconsistency_flag", 0)),
            r.get("status", "FAILED"),
        )
        for r in results
    ]
    if not rows:
        return

    conn.executemany(
        """
        INSERT INTO processed_analysis (
            unified_id, sentiment, topic, confidence, inconsistency_flag, status
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(unified_id) DO UPDATE SET
            sentiment = excluded.sentiment,
            topic = excluded.topic,
            confidence = excluded.confidence,
            inconsistency_flag = excluded.inconsistency_flag,
            status = excluded.status
        """,
        rows,
    )
    conn.commit()


def upsert_survey_metrics(conn: sqlite3.Connection, metrics: Iterable[dict]) -> None:
    rows = [
        (
            m["hash"],
            m.get("nps"),
            m.get("csat"),
            m.get("llegada"),
        )
        for m in metrics
        if m.get("hash")
    ]
    if not rows:
        return

    conn.executemany(
        """
        INSERT INTO survey_metrics (hash, nps, csat, llegada)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(hash) DO UPDATE SET
            nps = excluded.nps,
            csat = excluded.csat,
            llegada = excluded.llegada
        """,
        rows,
    )
    conn.commit()


def fetch_pending_feedback(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT uf.*
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL
        ORDER BY uf.date ASC, uf.id ASC
        """
    )
    return cur.fetchall()


def log_event(
    conn: sqlite3.Connection,
    event: str,
    status: str,
    latency_ms: int | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    conn.execute(
        """
        INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
        VALUES (?, ?, ?, ?, ?)
        """,
        (event, datetime.utcnow().isoformat(timespec="seconds"), latency_ms, status, prompt_version),
    )
    conn.commit()


def count_rows(conn: sqlite3.Connection, table_name: str) -> int:
    cur = conn.cursor()
    cur.execute(f"SELECT COUNT(*) AS total FROM {table_name}")
    return int(cur.fetchone()["total"])
