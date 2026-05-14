from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd


def load_table(file_obj: Any) -> pd.DataFrame:
    name = getattr(file_obj, "name", "").lower()
    if name.endswith(".csv"):
        return pd.read_csv(file_obj)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(file_obj)
    raise ValueError("Formato no soportado. Usa CSV o Excel.")


def _normalize_date(value: Any) -> str | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return text


def build_hash(text: str, date: str) -> str:
    raw = f"{text}{date}".encode("utf-8")
    return hashlib.md5(raw).hexdigest()


def _to_float_or_none(value: Any) -> float | None:
    numeric = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric):
        return None
    return float(numeric)


def map_web_reviews(df: pd.DataFrame, mapping: dict[str, str], hotel_name: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        text = _normalize_text(row.get(mapping["text"]))
        date = _normalize_date(row.get(mapping["date"]))
        rating = _to_float_or_none(row.get(mapping["rating"]))
        source_name = _normalize_text(row.get(mapping["source_name"])) or hotel_name or "Reseña Web"

        if not text or date is None:
            continue

        records.append(
            {
                "text": text,
                "rating": rating,
                "date": date,
                "source_name": source_name,
                "source_type": "WEB",
                "hash": build_hash(text, date),
            }
        )

    records.sort(key=lambda x: x["date"])
    return records


def map_surveys(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    hotel_name: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        text = _normalize_text(row.get(mapping["text"])) if mapping.get("text") else ""
        date = _normalize_date(row.get(mapping["date"])) if mapping.get("date") else None
        nps = _to_float_or_none(row.get(mapping["nps"])) if mapping.get("nps") else None
        csat = _to_float_or_none(row.get(mapping["csat"])) if mapping.get("csat") else None
        llegada = _to_float_or_none(row.get(mapping["llegada"])) if mapping.get("llegada") else None
        ces = _to_float_or_none(row.get(mapping["ces"])) if mapping.get("ces") else llegada

        source_name = (
            _normalize_text(row.get(mapping["source_name"]))
            if mapping.get("source_name")
            else ""
        )
        source_name = source_name or hotel_name or "Encuesta Interna"

        # Campo "rating" unificado para reglas de inconsistencia.
        rating = csat
        if rating is None and nps is not None:
            rating = (nps / 10.0) * 5.0

        if not text or date is None:
            continue

        records.append(
            {
                "text": text,
                "rating": rating,
                "date": date,
                "source_name": source_name,
                "source_type": "SURVEY",
                "hash": build_hash(text, date),
                "nps": nps,
                "csat": csat,
                "llegada": llegada,
                "ces": ces,
            }
        )

    records.sort(key=lambda x: x["date"])
    return records
