from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd


def read_table(file_obj: Any) -> pd.DataFrame:
    file_name = getattr(file_obj, "name", "").lower()
    if file_name.endswith(".csv"):
        return pd.read_csv(file_obj)
    return pd.read_excel(file_obj)


def compute_hash(text: str, date_str: str) -> str:
    payload = f"{text.strip()}|{date_str.strip()}".encode("utf-8")
    return hashlib.md5(payload).hexdigest()


def prepare_web_records(df: pd.DataFrame, mapping: dict[str, str], hotel_name: str) -> list[dict[str, Any]]:
    normalized = pd.DataFrame(
        {
            "source_name": _safe_series(df, mapping.get("source_name"), hotel_name or "WEB"),
            "date": pd.to_datetime(_safe_series(df, mapping["date"], None), errors="coerce"),
            "rating": pd.to_numeric(_safe_series(df, mapping["rating"], None), errors="coerce"),
            "text": _safe_series(df, mapping["text"], "").astype(str),
        }
    )
    normalized = normalized.dropna(subset=["date"])
    normalized["date"] = normalized["date"].dt.date.astype(str)
    normalized["text"] = normalized["text"].fillna("").str.strip()
    normalized = normalized[normalized["text"] != ""]
    normalized = normalized.sort_values("date", ascending=True)

    records: list[dict[str, Any]] = []
    for row in normalized.itertuples(index=False):
        records.append(
            {
                "text": row.text,
                "rating": _to_float(row.rating),
                "date": row.date,
                "source_name": str(row.source_name),
                "source_type": "WEB",
                "hash": compute_hash(row.text, row.date),
                "arrival_score": None,
                "nps_score": None,
                "csat_score": None,
                "ces_score": None,
            }
        )
    return records


def prepare_survey_records(df: pd.DataFrame, mapping: dict[str, str], hotel_name: str) -> list[dict[str, Any]]:
    nps_col = mapping.get("nps")
    csat_col = mapping.get("csat")
    arrival_col = mapping.get("arrival")
    ces_col = mapping.get("ces")

    normalized = pd.DataFrame(
        {
            "source_name": _safe_series(df, mapping.get("source_name"), hotel_name or "SURVEY"),
            "date": pd.to_datetime(_safe_series(df, mapping["date"], None), errors="coerce"),
            "text": _safe_series(df, mapping["text"], "").astype(str),
            "nps_score": pd.to_numeric(_safe_series(df, nps_col, None), errors="coerce"),
            "csat_score": pd.to_numeric(_safe_series(df, csat_col, None), errors="coerce"),
            "arrival_score": pd.to_numeric(_safe_series(df, arrival_col, None), errors="coerce"),
            "ces_score": pd.to_numeric(_safe_series(df, ces_col, None), errors="coerce"),
        }
    )
    normalized = normalized.dropna(subset=["date"])
    normalized["date"] = normalized["date"].dt.date.astype(str)
    normalized["text"] = normalized["text"].fillna("").str.strip()
    normalized = normalized[normalized["text"] != ""]
    normalized = normalized.sort_values("date", ascending=True)
    normalized["rating"] = normalized["csat_score"].where(normalized["csat_score"].notna(), normalized["nps_score"])

    records: list[dict[str, Any]] = []
    for row in normalized.itertuples(index=False):
        records.append(
            {
                "text": row.text,
                "rating": _to_float(row.rating),
                "date": row.date,
                "source_name": str(row.source_name),
                "source_type": "SURVEY",
                "hash": compute_hash(row.text, row.date),
                "arrival_score": _to_float(row.arrival_score),
                "nps_score": _to_float(row.nps_score),
                "csat_score": _to_float(row.csat_score),
                "ces_score": _to_float(row.ces_score),
            }
        )
    return records


def _safe_series(df: pd.DataFrame, column: str | None, default: Any) -> pd.Series:
    if column and column in df.columns:
        return df[column]
    return pd.Series([default] * len(df), index=df.index)


def _to_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
