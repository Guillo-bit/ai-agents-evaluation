"""Ingesta y normalización de archivos de reseñas y encuestas."""

from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd

from database import insert_unified_records


SUPPORTED_EXTENSIONS = ("csv", "xlsx", "xls")


def load_table_from_upload(uploaded_file: Any) -> pd.DataFrame:
    """Carga archivo CSV/Excel enviado desde Streamlit."""
    name = str(uploaded_file.name).lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Formato no soportado. Use CSV o Excel.")


def _to_iso_date(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", dayfirst=False)
    return parsed.dt.strftime("%Y-%m-%d")


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _build_hash(text: str, date_str: str) -> str:
    payload = f"{text.strip()}|{date_str.strip()}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def normalize_web_reviews(df: pd.DataFrame, mapping: dict[str, str]) -> list[dict[str, Any]]:
    """Convierte reseñas web al esquema unificado."""
    work = pd.DataFrame(
        {
            "source_name": df[mapping["source_name"]].astype(str).str.strip(),
            "date": _to_iso_date(df[mapping["date"]]),
            "rating": _safe_numeric(df[mapping["rating"]]),
            "text": df[mapping["text"]].astype(str).str.strip(),
        }
    )

    work = work.dropna(subset=["date", "text"]).copy()
    work = work[work["text"] != ""]
    work = work.sort_values("date", ascending=True)

    records: list[dict[str, Any]] = []
    for _, row in work.iterrows():
        record = {
            "text": str(row["text"]),
            "rating": float(row["rating"]) if pd.notna(row["rating"]) else None,
            "date": str(row["date"]),
            "source_name": str(row["source_name"]) or "WEB",
            "source_type": "WEB",
        }
        record["hash"] = _build_hash(record["text"], record["date"])
        records.append(record)

    return records


def normalize_surveys(df: pd.DataFrame, mapping: dict[str, str]) -> list[dict[str, Any]]:
    """Convierte encuestas internas al esquema unificado + métricas."""
    work = pd.DataFrame(
        {
            "source_name": df[mapping["source_name"]].astype(str).str.strip(),
            "date": _to_iso_date(df[mapping["date"]]),
            "nps": _safe_numeric(df[mapping["nps"]]),
            "csat": _safe_numeric(df[mapping["csat"]]),
            "llegada": _safe_numeric(df[mapping["llegada"]]),
            "text": df[mapping["text"]].astype(str).str.strip(),
        }
    )

    work = work.dropna(subset=["date", "text"]).copy()
    work = work[work["text"] != ""]

    # El SPEC exige CES escala 1-5; si no hay columna explícita se usa "Llegada" como proxy.
    work["ces"] = work["llegada"]

    # Rating unificado para reglas de inconsistencia en el análisis.
    work["rating"] = work["csat"].fillna(work["llegada"]).fillna(work["nps"])

    work = work.sort_values("date", ascending=True)

    records: list[dict[str, Any]] = []
    for _, row in work.iterrows():
        record = {
            "text": str(row["text"]),
            "rating": float(row["rating"]) if pd.notna(row["rating"]) else None,
            "date": str(row["date"]),
            "source_name": str(row["source_name"]) or "SURVEY",
            "source_type": "SURVEY",
            "nps": float(row["nps"]) if pd.notna(row["nps"]) else None,
            "csat": float(row["csat"]) if pd.notna(row["csat"]) else None,
            "llegada": float(row["llegada"]) if pd.notna(row["llegada"]) else None,
            "ces": float(row["ces"]) if pd.notna(row["ces"]) else None,
        }
        record["hash"] = _build_hash(record["text"], record["date"])
        records.append(record)

    return records


def ingest_records(records: list[dict[str, Any]]) -> dict[str, int]:
    """Inserta registros normalizados en SQLite."""
    return insert_unified_records(records)
