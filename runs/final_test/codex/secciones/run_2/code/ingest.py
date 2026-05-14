"""Transformaciones de entrada para reseñas web y encuestas."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import pandas as pd


MAX_TEXT_LENGTH = 500


def read_uploaded_dataframe(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Carga un DataFrame desde CSV o Excel a partir de bytes."""
    lower_name = file_name.lower()
    content = BytesIO(file_bytes)
    if lower_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(content)
    return pd.read_csv(content)


def _to_date_str(value: Any) -> str:
    date_value = pd.to_datetime(value, errors="coerce")
    if pd.isna(date_value):
        return ""
    return date_value.date().isoformat()


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def prepare_web_records(df: pd.DataFrame, mapping: dict[str, str]) -> list[dict[str, Any]]:
    """Mapea un DataFrame de reseñas web al formato unificado."""
    records: list[dict[str, Any]] = []
    date_col = mapping["date"]
    text_col = mapping["text"]
    rating_col = mapping["rating"]
    source_col = mapping["source"]

    for _, row in df.iterrows():
        text = str(row.get(text_col, "")).strip()
        date_value = _to_date_str(row.get(date_col))
        if not text or not date_value:
            continue

        records.append(
            {
                "text": text[:MAX_TEXT_LENGTH],
                "rating": _safe_float(row.get(rating_col)),
                "date": date_value,
                "source_name": str(row.get(source_col, "WEB")).strip() or "WEB",
                "source_type": "WEB",
            }
        )

    records.sort(key=lambda x: x["date"])
    return records


def prepare_survey_records(df: pd.DataFrame, mapping: dict[str, str]) -> list[dict[str, Any]]:
    """Mapea encuestas al formato unificado y conserva métricas adicionales."""
    records: list[dict[str, Any]] = []

    id_col = mapping["id"]
    date_col = mapping["date"]
    nps_col = mapping["nps"]
    csat_col = mapping["csat"]
    llegada_col = mapping["llegada"]
    text_col = mapping["text"]
    ces_col = mapping.get("ces")

    for _, row in df.iterrows():
        text = str(row.get(text_col, "")).strip()
        date_value = _to_date_str(row.get(date_col))
        if not text or not date_value:
            continue

        nps = _safe_float(row.get(nps_col))
        csat = _safe_float(row.get(csat_col))
        llegada = _safe_float(row.get(llegada_col))
        ces = _safe_float(row.get(ces_col)) if ces_col else None
        if ces is None:
            ces = llegada

        rating = csat if csat is not None else nps
        survey_id = str(row.get(id_col, "")).strip() or "ENCUESTA-SIN-ID"

        records.append(
            {
                "text": text[:MAX_TEXT_LENGTH],
                "rating": rating,
                "date": date_value,
                "source_name": survey_id,
                "source_type": "SURVEY",
                "survey_id": survey_id,
                "nps": nps,
                "csat": csat,
                "llegada": llegada,
                "ces": ces,
            }
        )

    records.sort(key=lambda x: x["date"])
    return records
