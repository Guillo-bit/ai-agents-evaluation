"""Gestión de SQLite para la app de feedback hotelero."""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "hotel_feedback.sqlite"
PROMPT_VERSION = "v1.0"


def ensure_data_dir() -> None:
    """Crea la carpeta data si no existe."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Retorna una conexión SQLite con row_factory tipo dict."""
    ensure_data_dir()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database(conn: sqlite3.Connection) -> None:
    """Crea todas las tablas requeridas si no existen."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS unified_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            rating REAL,
            date TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK(source_type IN ('WEB', 'SURVEY')),
            hash TEXT NOT NULL UNIQUE
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS processed_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            unified_id INTEGER NOT NULL UNIQUE,
            sentiment TEXT,
            topic TEXT,
            confidence REAL,
            inconsistency_flag INTEGER DEFAULT 0,
            status TEXT NOT NULL CHECK(status IN ('SUCCESS', 'FAILED')),
            FOREIGN KEY(unified_id) REFERENCES unified_feedback(id)
        )
        """
    )

    conn.execute(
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

    # Tabla complementaria para KPIs específicos de encuestas.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS survey_details (
            unified_id INTEGER PRIMARY KEY,
            survey_id TEXT,
            nps REAL,
            csat REAL,
            arrival REAL,
            ces REAL,
            FOREIGN KEY(unified_id) REFERENCES unified_feedback(id)
        )
        """
    )

    conn.commit()


def log_event(
    conn: sqlite3.Connection,
    event: str,
    status: str,
    latency_ms: Optional[int] = None,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    """Registra evento en consola y en la tabla logs."""
    timestamp = datetime.utcnow().isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
        VALUES (?, ?, ?, ?, ?)
        """,
        (event, timestamp, latency_ms, status, prompt_version),
    )
    conn.commit()
    logging.info(
        "[LOG] event=%s status=%s latency_ms=%s prompt_version=%s",
        event,
        status,
        latency_ms,
        prompt_version,
    )


def hard_reset_database(db_path: Path | str = DB_PATH) -> None:
    """Elimina la BD SQLite y la vuelve a crear vacía."""
    db_path = Path(db_path)
    if db_path.exists():
        os.remove(db_path)

    conn = get_connection(db_path)
    initialize_database(conn)
    conn.close()


def setup_logging() -> None:
    """Configura logging de consola con formato estable."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
