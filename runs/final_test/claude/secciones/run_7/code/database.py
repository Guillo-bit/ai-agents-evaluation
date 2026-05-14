"""Módulo de base de datos SQLite — esquema y operaciones CRUD."""

import sqlite3
import hashlib
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "hotel_feedback.db")


def _ensure_data_dir():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def get_connection() -> sqlite3.Connection:
    _ensure_data_dir()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            text        TEXT    NOT NULL,
            rating      REAL,
            date        TEXT,
            source_name TEXT,
            source_type TEXT    CHECK(source_type IN ('WEB','SURVEY')),
            hash        TEXT    UNIQUE NOT NULL
        );

        CREATE TABLE IF NOT EXISTS processed_analysis (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id          INTEGER NOT NULL UNIQUE,
            sentiment           TEXT CHECK(sentiment IN ('Positivo','Neutral','Negativo')),
            topic               TEXT CHECK(topic IN ('Staff','Limpieza','Comida','Precio','Instalaciones','Check-in/out')),
            confidence          REAL,
            inconsistency_flag  INTEGER DEFAULT 0,
            status              TEXT CHECK(status IN ('SUCCESS','FAILED')),
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id)
        );

        CREATE TABLE IF NOT EXISTS logs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            event           TEXT,
            timestamp       TEXT,
            latency_ms      REAL,
            status          TEXT,
            prompt_version  TEXT
        );
    """)
    conn.commit()
    conn.close()


def compute_hash(text: str, date: str) -> str:
    raw = f"{text}{date}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_feedback(rows: list[dict]) -> int:
    """Inserta registros en unified_feedback. Devuelve cantidad insertada."""
    conn = get_connection()
    cur = conn.cursor()
    inserted = 0
    for r in rows:
        h = compute_hash(r["text"], r["date"])
        try:
            cur.execute(
                """INSERT INTO unified_feedback (text, rating, date, source_name, source_type, hash)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (r["text"][:500], r["rating"], r["date"], r["source_name"], r["source_type"], h),
            )
            inserted += 1
        except sqlite3.IntegrityError:
            pass
    conn.commit()
    conn.close()
    return inserted


def get_pending_ids() -> list[int]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT uf.id FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON uf.id = pa.unified_id
        WHERE pa.id IS NULL
        ORDER BY uf.date ASC
    """)
    ids = [row[0] for row in cur.fetchall()]
    conn.close()
    return ids


def get_feedback_by_ids(ids: list[int]) -> list[dict]:
    if not ids:
        return []
    conn = get_connection()
    cur = conn.cursor()
    placeholders = ",".join("?" for _ in ids)
    cur.execute(
        f"SELECT id, text, rating, date, source_name, source_type FROM unified_feedback WHERE id IN ({placeholders}) ORDER BY date ASC",
        ids,
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def insert_analysis(results: list[dict]):
    conn = get_connection()
    cur = conn.cursor()
    for r in results:
        cur.execute(
            """INSERT OR REPLACE INTO processed_analysis
               (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (r["unified_id"], r["sentiment"], r["topic"], r["confidence"],
             r["inconsistency_flag"], r["status"]),
        )
    conn.commit()
    conn.close()


def insert_log(event: str, latency_ms: float, status: str, prompt_version: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version) VALUES (?, ?, ?, ?, ?)",
        (event, datetime.now().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()
    conn.close()


def get_all_feedback_df():
    import pandas as pd
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM unified_feedback ORDER BY date ASC", conn)
    conn.close()
    return df


def get_analysis_df():
    import pandas as pd
    conn = get_connection()
    df = pd.read_sql_query("""
        SELECT pa.*, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type
        FROM processed_analysis pa
        JOIN unified_feedback uf ON pa.unified_id = uf.id
        ORDER BY uf.date ASC
    """, conn)
    conn.close()
    return df


def hard_reset():
    conn = get_connection()
    cur = conn.cursor()
    cur.executescript("""
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS unified_feedback;
        DROP TABLE IF EXISTS logs;
    """)
    conn.commit()
    conn.close()
    init_db()


def count_feedback() -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM unified_feedback")
    n = cur.fetchone()[0]
    conn.close()
    return n


def count_processed() -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM processed_analysis")
    n = cur.fetchone()[0]
    conn.close()
    return n
