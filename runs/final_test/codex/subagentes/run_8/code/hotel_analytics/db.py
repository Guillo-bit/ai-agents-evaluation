"""Utilidades de persistencia SQLite para hotel_analytics."""

from __future__ import annotations

import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from .config import DATA_DIR, DB_PATH

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)



def ensure_data_dir() -> Path:
    """Asegura que exista el directorio de datos y retorna su ruta."""
    data_dir = Path(DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir



def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Retorna una conexion SQLite configurada y lista para usar."""
    target_path = Path(db_path or DB_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if not db_path:
        ensure_data_dir()

    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn



def init_db(conn: sqlite3.Connection) -> None:
    """Inicializa el esquema de base de datos requerido por el proyecto."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            hash TEXT NOT NULL UNIQUE,
            nps INTEGER,
            csat INTEGER,
            llegada REAL,
            ces REAL
        );

        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL,
            sentiment TEXT,
            topic TEXT,
            confidence REAL,
            inconsistency_flag INTEGER DEFAULT 0,
            status TEXT NOT NULL,
            FOREIGN KEY (unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            latency_ms INTEGER,
            status TEXT NOT NULL,
            prompt_version TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_unified_feedback_hash
            ON unified_feedback(hash);

        CREATE INDEX IF NOT EXISTS idx_unified_feedback_date
            ON unified_feedback(date);

        CREATE INDEX IF NOT EXISTS idx_processed_analysis_unified_id
            ON processed_analysis(unified_id);
        """
    )
    conn.commit()



def hard_reset(db_path: str | None = None) -> Path:
    """Elimina la base de datos SQLite y recrea un esquema limpio."""
    target_path = Path(db_path or DB_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists():
        target_path.unlink()
        logger.info("SQLite eliminado: %s", target_path)

    conn = get_connection(str(target_path))
    try:
        init_db(conn)
    finally:
        conn.close()

    logger.info("SQLite recreado con esquema vacio: %s", target_path)
    return target_path



def log_event(
    conn: sqlite3.Connection,
    event: str,
    status: str,
    latency_ms: int | None = None,
    prompt_version: str = "v1.0",
) -> None:
    """Registra eventos del pipeline en tabla logs y en consola."""
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")

    conn.execute(
        """
        INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
        VALUES (?, ?, ?, ?, ?)
        """,
        (event, timestamp, latency_ms, status, prompt_version),
    )
    conn.commit()

    logger.info(
        "event=%s status=%s latency_ms=%s prompt_version=%s",
        event,
        status,
        latency_ms,
        prompt_version,
    )
