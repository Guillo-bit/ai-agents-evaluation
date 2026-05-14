"""Utilidades de persistencia SQLite para la app de feedback hotelero."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROMPT_VERSION = "v1.0"
DEFAULT_DB_PATH = Path("data") / "hotel_feedback.sqlite"


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Retorna una conexión SQLite con row factory por nombre de columna."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Crea tablas requeridas si no existen."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK(source_type IN ('WEB','SURVEY')),
            hash TEXT NOT NULL UNIQUE
        );

        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL UNIQUE,
            sentiment TEXT,
            topic TEXT,
            confidence REAL,
            inconsistency_flag INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK(status IN ('SUCCESS','FAILED')),
            FOREIGN KEY(unified_id) REFERENCES unified_feedback(id)
        );

        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            latency_ms INTEGER,
            status TEXT NOT NULL,
            prompt_version TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS survey_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL UNIQUE,
            nps REAL,
            csat REAL,
            llegada REAL,
            ces REAL,
            survey_id TEXT,
            FOREIGN KEY(unified_id) REFERENCES unified_feedback(id)
        );
        """
    )
    conn.commit()


def hard_reset(conn: sqlite3.Connection) -> None:
    """Borra tablas de negocio y recrea esquema limpio."""
    conn.executescript(
        """
        DROP TABLE IF EXISTS survey_metrics;
        DROP TABLE IF EXISTS processed_analysis;
        DROP TABLE IF EXISTS unified_feedback;
        DROP TABLE IF EXISTS logs;
        """
    )
    conn.commit()
    init_db(conn)


def build_hash(text: str, date_value: str) -> str:
    """Hash idempotente por texto + fecha."""
    payload = f"{(text or '').strip()}|{(date_value or '').strip()}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def log_event(
    conn: sqlite3.Connection,
    event: str,
    status: str,
    latency_ms: int | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    """Inserta evento de trazabilidad en SQLite y en consola."""
    conn.execute(
        """
        INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
        VALUES (?, ?, ?, ?, ?)
        """,
        (event, datetime.utcnow().isoformat(), latency_ms, status, prompt_version),
    )
    conn.commit()
    print(
        f"[LOG] event={event} status={status} latency_ms={latency_ms} "
        f"prompt_version={prompt_version}"
    )


def insert_unified_feedback(
    conn: sqlite3.Connection,
    records: list[dict[str, Any]],
) -> tuple[int, int]:
    """Inserta feedback en tabla unificada con idempotencia por hash.

    Retorna (insertados, duplicados).
    """
    inserted = 0
    duplicated = 0
    for rec in records:
        text = str(rec.get("text", "")).strip()
        date_value = str(rec.get("date", "")).strip()
        row_hash = build_hash(text, date_value)

        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO unified_feedback
            (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                text,
                rec.get("rating"),
                date_value,
                str(rec.get("source_name", "")),
                str(rec.get("source_type", "")),
                row_hash,
            ),
        )
        if cursor.rowcount == 1:
            inserted += 1
            unified_id = cursor.lastrowid
            if rec.get("source_type") == "SURVEY":
                conn.execute(
                    """
                    INSERT OR REPLACE INTO survey_metrics
                    (unified_id, nps, csat, llegada, ces, survey_id)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        unified_id,
                        rec.get("nps"),
                        rec.get("csat"),
                        rec.get("llegada"),
                        rec.get("ces"),
                        rec.get("survey_id"),
                    ),
                )
        else:
            duplicated += 1
    conn.commit()
    return inserted, duplicated


def fetch_pending_feedback(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Obtiene feedback pendiente de análisis, ordenado por fecha ascendente."""
    cursor = conn.execute(
        """
        SELECT u.*
        FROM unified_feedback u
        LEFT JOIN processed_analysis p ON p.unified_id = u.id
        WHERE p.unified_id IS NULL
        ORDER BY u.date ASC, u.id ASC
        """
    )
    return cursor.fetchall()


def save_processed_batch(conn: sqlite3.Connection, rows: list[dict[str, Any]]) -> None:
    """Persiste el resultado NLP por lote de forma inmediata."""
    conn.executemany(
        """
        INSERT OR REPLACE INTO processed_analysis
        (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                row["unified_id"],
                row.get("sentiment"),
                row.get("topic"),
                row.get("confidence"),
                row.get("inconsistency_flag", 0),
                row.get("status", "SUCCESS"),
            )
            for row in rows
        ],
    )
    conn.commit()


def timed_event(fn):
    """Decorador simple para medir latencia de una función."""

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        value = fn(*args, **kwargs)
        latency_ms = int((time.perf_counter() - start) * 1000)
        return value, latency_ms

    return wrapper
