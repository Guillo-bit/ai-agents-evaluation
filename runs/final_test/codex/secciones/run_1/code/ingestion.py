from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from data_setup import SURVEY_MASTER_PATH, WEB_MASTER_PATH


def read_table_file(path_or_buffer: Any, filename: str | None = None) -> pd.DataFrame:
    if filename is None and isinstance(path_or_buffer, (str, Path)):
        filename = str(path_or_buffer)

    file_name = (filename or "").lower()
    if file_name.endswith(".xlsx") or file_name.endswith(".xls"):
        return pd.read_excel(path_or_buffer)
    return pd.read_csv(path_or_buffer)


def normalize_date(value: Any) -> str | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def _safe_text(value: Any) -> str:
    return str(value or "").strip()


def _safe_float(value: Any) -> float | None:
    parsed = pd.to_numeric(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return float(parsed)


def build_web_records(df: pd.DataFrame, mapping: dict[str, str]) -> tuple[list[dict], pd.DataFrame]:
    mapped = pd.DataFrame(
        {
            "Fuente": df[mapping["source"]],
            "Autor": df[mapping["author"]],
            "Fecha": df[mapping["date"]],
            "Calificación": df[mapping["rating"]],
            "Comentario": df[mapping["comment"]],
        }
    )

    mapped["Fecha"] = mapped["Fecha"].map(normalize_date)
    mapped["Calificación"] = pd.to_numeric(mapped["Calificación"], errors="coerce")
    mapped["Comentario"] = mapped["Comentario"].astype(str).str.strip()
    mapped = mapped.dropna(subset=["Fecha", "Comentario"])
    mapped = mapped[mapped["Comentario"] != ""]
    mapped = mapped.sort_values("Fecha", ascending=True).reset_index(drop=True)

    records = [
        {
            "text": _safe_text(row["Comentario"]),
            "rating": _safe_float(row["Calificación"]),
            "date": _safe_text(row["Fecha"]),
            "source_name": _safe_text(row["Fuente"]) or "WEB",
            "source_type": "WEB",
        }
        for _, row in mapped.iterrows()
    ]

    return records, mapped


def build_survey_records(df: pd.DataFrame, mapping: dict[str, str]) -> tuple[list[dict], pd.DataFrame]:
    mapped = pd.DataFrame(
        {
            "ID": df[mapping["id"]],
            "Fecha": df[mapping["date"]],
            "NPS": df[mapping["nps"]],
            "CSAT": df[mapping["csat"]],
            "Llegada": df[mapping["arrival"]],
            "Comentario": df[mapping["comment"]],
        }
    )

    mapped["Fecha"] = mapped["Fecha"].map(normalize_date)
    for col in ["NPS", "CSAT", "Llegada"]:
        mapped[col] = pd.to_numeric(mapped[col], errors="coerce")
    mapped["Comentario"] = mapped["Comentario"].astype(str).str.strip()
    mapped = mapped.dropna(subset=["Fecha", "Comentario"])
    mapped = mapped[mapped["Comentario"] != ""]
    mapped = mapped.sort_values("Fecha", ascending=True).reset_index(drop=True)

    records = [
        {
            "text": _safe_text(row["Comentario"]),
            "rating": _safe_float(row["CSAT"]),
            "date": _safe_text(row["Fecha"]),
            "source_name": _safe_text(row["ID"]) or "SURVEY",
            "source_type": "SURVEY",
        }
        for _, row in mapped.iterrows()
    ]

    return records, mapped


def append_master_file(master_path: Path, incoming_df: pd.DataFrame, unique_cols: list[str]) -> int:
    incoming = incoming_df.copy()
    if incoming.empty:
        return 0

    if master_path.exists():
        base = pd.read_csv(master_path)
    else:
        base = pd.DataFrame(columns=incoming.columns)

    combined = pd.concat([base, incoming], ignore_index=True)
    combined = combined.drop_duplicates(subset=unique_cols, keep="first")
    inserted = len(combined) - len(base)
    combined.to_csv(master_path, index=False)
    return max(inserted, 0)


def append_web_master(web_df: pd.DataFrame) -> int:
    return append_master_file(WEB_MASTER_PATH, web_df, unique_cols=["Fuente", "Fecha", "Comentario"])


def append_survey_master(survey_df: pd.DataFrame) -> int:
    return append_master_file(SURVEY_MASTER_PATH, survey_df, unique_cols=["ID", "Fecha", "Comentario"])


def load_web_master() -> pd.DataFrame:
    if WEB_MASTER_PATH.exists():
        return pd.read_csv(WEB_MASTER_PATH)
    return pd.DataFrame(columns=["Fuente", "Autor", "Fecha", "Calificación", "Comentario"])


def load_survey_master() -> pd.DataFrame:
    if SURVEY_MASTER_PATH.exists():
        return pd.read_csv(SURVEY_MASTER_PATH)
    return pd.DataFrame(columns=["ID", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"])
