"""Capa base de persistencia SQLite para la aplicación hotelera."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from .config import DB_PATH, PROMPT_VERSION, ensure_data_dir


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Retorna una conexión SQLite con llaves foráneas habilitadas."""
    ensure_data_dir()
    resolved_path = Path(db_path) if db_path else DB_PATH
    connection = sqlite3.connect(resolved_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON;")
    return connection


def create_tables(connection: sqlite3.Connection) -> None:
    """Crea la estructura de tablas requerida si aún no existe."""
    connection.executescript(
        """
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
            unified_id INTEGER NOT NULL,
            sentiment TEXT CHECK(sentiment IN ('Positivo', 'Neutral', 'Negativo')),
            topic TEXT CHECK(topic IN ('Staff', 'Limpieza', 'Comida', 'Precio', 'Instalaciones', 'Check-in/out')),
            confidence REAL CHECK(confidence >= 0.0 AND confidence <= 1.0),
            inconsistency_flag INTEGER CHECK(inconsistency_flag IN (0, 1)),
            status TEXT NOT NULL CHECK(status IN ('SUCCESS', 'FAILED')),
            FOREIGN KEY(unified_id) REFERENCES unified_feedback(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            latency_ms INTEGER,
            status TEXT NOT NULL,
            prompt_version TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_unified_feedback_date
            ON unified_feedback(date);
        CREATE INDEX IF NOT EXISTS idx_unified_feedback_source_type
            ON unified_feedback(source_type);
        CREATE INDEX IF NOT EXISTS idx_processed_analysis_unified_id
            ON processed_analysis(unified_id);
        CREATE INDEX IF NOT EXISTS idx_processed_analysis_status
            ON processed_analysis(status);
        CREATE INDEX IF NOT EXISTS idx_processed_analysis_sentiment
            ON processed_analysis(sentiment);
        CREATE INDEX IF NOT EXISTS idx_processed_analysis_topic
            ON processed_analysis(topic);
        CREATE INDEX IF NOT EXISTS idx_logs_timestamp
            ON logs(timestamp);
        """
    )


def initialize_database(db_path: Path | str | None = None) -> Path:
    """Inicializa la base de datos SQLite y retorna su ruta."""
    resolved_path = Path(db_path) if db_path else DB_PATH
    with get_connection(resolved_path) as connection:
        create_tables(connection)
        connection.commit()
    return resolved_path


def hard_reset_database(db_path: Path | str | None = None) -> Path:
    """Elimina tablas actuales y reconstruye la base desde cero."""
    resolved_path = Path(db_path) if db_path else DB_PATH
    with get_connection(resolved_path) as connection:
        connection.executescript(
            """
            DROP TABLE IF EXISTS processed_analysis;
            DROP TABLE IF EXISTS unified_feedback;
            DROP TABLE IF EXISTS logs;
            """
        )
        create_tables(connection)
        connection.commit()
    return resolved_path


def log_event(
    event: str,
    status: str,
    latency_ms: int | None = None,
    prompt_version: str = PROMPT_VERSION,
    db_path: Path | str | None = None,
) -> None:
    """Registra un evento en la tabla logs."""
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO logs (event, timestamp, latency_ms, status, prompt_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event, timestamp, latency_ms, status, prompt_version),
        )
        connection.commit()
