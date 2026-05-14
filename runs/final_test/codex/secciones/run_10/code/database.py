"""Operaciones de persistencia con SQLite."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import DB_PATH, PROMPT_VERSION

LOGGER = logging.getLogger("hotel_app")


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS unified_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    rating REAL,
    date TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK(source_type IN ('WEB', 'SURVEY')),
    hash TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS processed_analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unified_id INTEGER NOT NULL UNIQUE,
    sentiment TEXT,
    topic TEXT,
    confidence REAL,
    inconsistency_flag INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK(status IN ('SUCCESS', 'FAILED')),
    FOREIGN KEY(unified_id) REFERENCES unified_feedback(id)
);

CREATE TABLE IF NOT EXISTS survey_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unified_id INTEGER NOT NULL UNIQUE,
    nps REAL,
    csat REAL,
    llegada REAL,
    ces REAL,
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
"""


def configure_logging() -> None:
    """Inicializa logging en consola una única vez."""
    if logging.getLogger().handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def get_connection() -> sqlite3.Connection:
    """Abre conexión a la base SQLite."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    """Crea tablas si no existen."""
    configure_logging()
    with get_connection() as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()


def hard_reset_db() -> None:
    """Elimina archivo SQLite y reconstruye el esquema."""
    db_file = Path(DB_PATH)
    if db_file.exists():
        db_file.unlink()
    init_db()


def log_event(event: str, status: str, latency_ms: int | None = None) -> None:
    """Registra eventos en consola y tabla SQL."""
    configure_logging()
    timestamp = datetime.now(timezone.utc).isoformat()
    LOGGER.info("%s | status=%s | latency_ms=%s", event, status, latency_ms)

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event, timestamp, latency_ms, status, PROMPT_VERSION),
        )
        conn.commit()


def insert_unified_record(record: dict[str, Any]) -> tuple[bool, int | None]:
    """Inserta un feedback en forma idempotente por hash."""
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO unified_feedback (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record["text"],
                record.get("rating"),
                record["date"],
                record["source_name"],
                record["source_type"],
                record["hash"],
            ),
        )

        if cursor.rowcount == 0:
            row = conn.execute(
                "SELECT id FROM unified_feedback WHERE hash = ?",
                (record["hash"],),
            ).fetchone()
            conn.commit()
            return False, int(row["id"]) if row else None

        unified_id = cursor.lastrowid

        if record["source_type"] == "SURVEY":
            conn.execute(
                """
                INSERT OR REPLACE INTO survey_metrics (unified_id, nps, csat, llegada, ces)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    unified_id,
                    record.get("nps"),
                    record.get("csat"),
                    record.get("llegada"),
                    record.get("ces"),
                ),
            )

        conn.commit()
        return True, int(unified_id)


def insert_unified_records(records: list[dict[str, Any]]) -> dict[str, int]:
    """Inserta múltiples registros y devuelve conteo de insertados/duplicados."""
    inserted = 0
    duplicated = 0

    for record in records:
        is_inserted, _ = insert_unified_record(record)
        if is_inserted:
            inserted += 1
        else:
            duplicated += 1

    return {"inserted": inserted, "duplicated": duplicated}


def fetch_pending_feedback() -> pd.DataFrame:
    """Obtiene registros pendientes de NLP ordenados por fecha ascendente."""
    query = """
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_name, uf.source_type
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa
            ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL
        ORDER BY date(uf.date) ASC, uf.id ASC
    """
    with get_connection() as conn:
        return pd.read_sql_query(query, conn)


def save_processed_batch(results: list[dict[str, Any]]) -> None:
    """Persiste resultados NLP de un lote completo."""
    if not results:
        return

    with get_connection() as conn:
        for item in results:
            conn.execute(
                """
                INSERT OR REPLACE INTO processed_analysis
                (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    item["unified_id"],
                    item.get("sentiment"),
                    item.get("topic"),
                    item.get("confidence"),
                    item.get("inconsistency_flag", 0),
                    item["status"],
                ),
            )
        conn.commit()


def mark_failed_batch(unified_ids: list[int]) -> None:
    """Marca un lote como FAILED cuando ocurre un error irrecuperable."""
    failed_rows = [
        {
            "unified_id": unified_id,
            "sentiment": None,
            "topic": None,
            "confidence": 0.0,
            "inconsistency_flag": 0,
            "status": "FAILED",
        }
        for unified_id in unified_ids
    ]
    save_processed_batch(failed_rows)


def load_feedback_with_analysis() -> pd.DataFrame:
    """Carga feedback unificado junto al análisis NLP."""
    query = """
        SELECT
            uf.id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            pa.sentiment,
            pa.topic,
            pa.confidence,
            pa.inconsistency_flag,
            pa.status
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa
            ON pa.unified_id = uf.id
        ORDER BY date(uf.date) ASC, uf.id ASC
    """
    with get_connection() as conn:
        return pd.read_sql_query(query, conn)


def load_survey_metrics() -> pd.DataFrame:
    """Carga métricas cuantitativas de encuestas."""
    query = """
        SELECT
            uf.id AS unified_id,
            uf.date,
            uf.source_name,
            uf.source_type,
            sm.nps,
            sm.csat,
            sm.llegada,
            sm.ces
        FROM survey_metrics sm
        INNER JOIN unified_feedback uf
            ON uf.id = sm.unified_id
        ORDER BY date(uf.date) ASC, uf.id ASC
    """
    with get_connection() as conn:
        return pd.read_sql_query(query, conn)


def count_rows(table_name: str) -> int:
    """Cuenta registros de una tabla."""
    with get_connection() as conn:
        row = conn.execute(f"SELECT COUNT(*) AS total FROM {table_name}").fetchone()
        return int(row["total"]) if row else 0
