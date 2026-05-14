"""Carga y normalización de datos de reseñas y encuestas."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_WEB_KEYS = ["source", "date", "rating", "text"]
REQUIRED_SURVEY_KEYS = ["id", "date", "nps", "csat", "arrival", "text"]


def read_table(file_obj: Any, file_name: str) -> pd.DataFrame:
    """Lee CSV o Excel y retorna DataFrame."""
    file_name = file_name.lower()
    if file_name.endswith(".csv"):
        return pd.read_csv(file_obj)
    if file_name.endswith(".xlsx") or file_name.endswith(".xls"):
        return pd.read_excel(file_obj)
    raise ValueError("Formato no soportado. Use CSV o Excel.")


def read_table_from_path(path: Path | str) -> pd.DataFrame:
    """Lee un archivo local CSV/Excel."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError("Formato no soportado. Use CSV o Excel.")


def _safe_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _normalize_date(value: Any) -> str | None:
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return None
    return dt.strftime("%Y-%m-%d")


def _safe_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_hash(text: str, date: str) -> str:
    raw = f"{text}{date}".encode("utf-8")
    return hashlib.md5(raw).hexdigest()


def _assert_mapping(mapping: dict[str, str], required: list[str]) -> None:
    missing = [key for key in required if key not in mapping or not mapping[key]]
    if missing:
        raise ValueError(f"Faltan columnas mapeadas: {', '.join(missing)}")


def ingest_web_reviews(
    conn: sqlite3.Connection,
    df: pd.DataFrame,
    mapping: dict[str, str],
) -> dict[str, int]:
    """Inserta reseñas WEB en unified_feedback sin duplicados."""
    _assert_mapping(mapping, REQUIRED_WEB_KEYS)

    work_df = df.copy()
    work_df["_date_norm"] = work_df[mapping["date"]].apply(_normalize_date)
    work_df = work_df.dropna(subset=["_date_norm"]).sort_values("_date_norm", ascending=True)

    inserted = 0
    skipped = 0

    for _, row in work_df.iterrows():
        text = _safe_text(row[mapping["text"]])
        if not text:
            skipped += 1
            continue

        date_norm = row["_date_norm"]
        source_name = _safe_text(row[mapping["source"]]) or "WEB"
        rating = _safe_float(row[mapping["rating"]])
        row_hash = _build_hash(text, date_norm)

        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO unified_feedback
            (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, 'WEB', ?)
            """,
            (text, rating, date_norm, source_name, row_hash),
        )

        if cursor.rowcount == 1:
            inserted += 1
        else:
            skipped += 1

    conn.commit()
    return {"inserted": inserted, "skipped": skipped}


def ingest_surveys(
    conn: sqlite3.Connection,
    df: pd.DataFrame,
    mapping: dict[str, str],
    default_source_name: str = "Encuesta Interna",
) -> dict[str, int]:
    """Inserta encuestas SURVEY en unified_feedback y survey_details."""
    _assert_mapping(mapping, REQUIRED_SURVEY_KEYS)

    work_df = df.copy()
    work_df["_date_norm"] = work_df[mapping["date"]].apply(_normalize_date)
    work_df = work_df.dropna(subset=["_date_norm"]).sort_values("_date_norm", ascending=True)

    inserted = 0
    skipped = 0

    for _, row in work_df.iterrows():
        text = _safe_text(row[mapping["text"]])
        if not text:
            skipped += 1
            continue

        date_norm = row["_date_norm"]
        survey_id = _safe_text(row[mapping["id"]]) or default_source_name
        nps = _safe_float(row[mapping["nps"]])
        csat = _safe_float(row[mapping["csat"]])
        arrival = _safe_float(row[mapping["arrival"]])

        ces = None
        ces_col = mapping.get("ces")
        if ces_col:
            ces = _safe_float(row[ces_col])
        if ces is None:
            vals = [v for v in [csat, arrival] if v is not None]
            ces = float(sum(vals) / len(vals)) if vals else None

        # Para reglas de inconsistencia en encuestas usamos rating=CSAT (si existe).
        rating = csat if csat is not None else nps
        row_hash = _build_hash(text, date_norm)

        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO unified_feedback
            (text, rating, date, source_name, source_type, hash)
            VALUES (?, ?, ?, ?, 'SURVEY', ?)
            """,
            (text, rating, date_norm, survey_id, row_hash),
        )

        if cursor.rowcount == 1:
            inserted += 1
            unified_id = cursor.lastrowid
        else:
            skipped += 1
            existing = conn.execute(
                "SELECT id FROM unified_feedback WHERE hash = ?",
                (row_hash,),
            ).fetchone()
            unified_id = existing["id"] if existing else None

        if unified_id is not None:
            conn.execute(
                """
                INSERT OR REPLACE INTO survey_details
                (unified_id, survey_id, nps, csat, arrival, ces)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (unified_id, survey_id, nps, csat, arrival, ces),
            )

    conn.commit()
    return {"inserted": inserted, "skipped": skipped}


def get_feedback_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Retorna conteos para resumen operativo."""
    total = conn.execute("SELECT COUNT(*) AS c FROM unified_feedback").fetchone()["c"]
    web = conn.execute(
        "SELECT COUNT(*) AS c FROM unified_feedback WHERE source_type='WEB'"
    ).fetchone()["c"]
    survey = conn.execute(
        "SELECT COUNT(*) AS c FROM unified_feedback WHERE source_type='SURVEY'"
    ).fetchone()["c"]
    pending = conn.execute(
        """
        SELECT COUNT(*) AS c
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL
        """
    ).fetchone()["c"]

    return {
        "total": int(total),
        "web": int(web),
        "survey": int(survey),
        "pending": int(pending),
    }
