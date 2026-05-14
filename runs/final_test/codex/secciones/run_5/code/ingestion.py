from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd


def read_dataframe_from_upload(uploaded_file: BinaryIO, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(uploaded_file)
    raise ValueError("Formato no soportado. Usa CSV o Excel.")


def read_dataframe_from_path(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Formato no soportado en {path.name}")


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_date(value: Any) -> str:
    if value is None:
        return ""
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return ""
    return parsed.strftime("%Y-%m-%d")


def map_web_reviews(df: pd.DataFrame, mapping: dict[str, str]) -> list[dict[str, Any]]:
    records = []
    for _, row in df.iterrows():
        text = _safe_text(row.get(mapping["text"]))
        date_value = _safe_date(row.get(mapping["date"]))
        if not text or not date_value:
            continue

        records.append(
            {
                "text": text,
                "rating": _safe_float(row.get(mapping["rating"])),
                "date": date_value,
                "source_name": _safe_text(row.get(mapping["source_name"])) or "WEB",
                "source_type": "WEB",
            }
        )
    records.sort(key=lambda x: x["date"])
    return records


def map_surveys(df: pd.DataFrame, mapping: dict[str, str | None]) -> list[dict[str, Any]]:
    records = []
    for _, row in df.iterrows():
        text_col = mapping.get("text")
        date_col = mapping.get("date")
        if not text_col or not date_col:
            continue

        text = _safe_text(row.get(text_col))
        date_value = _safe_date(row.get(date_col))
        if not text or not date_value:
            continue

        nps_col = mapping.get("nps")
        csat_col = mapping.get("csat")
        llegada_col = mapping.get("llegada")
        ces_col = mapping.get("ces")
        id_col = mapping.get("source_name")

        nps = _safe_float(row.get(nps_col)) if nps_col else None
        csat = _safe_float(row.get(csat_col)) if csat_col else None
        llegada = _safe_float(row.get(llegada_col)) if llegada_col else None
        ces = _safe_float(row.get(ces_col)) if ces_col else llegada

        rating = csat if csat is not None else nps
        if rating is None:
            rating = llegada

        records.append(
            {
                "text": text,
                "rating": rating,
                "date": date_value,
                "source_name": _safe_text(row.get(id_col)) if id_col else "SURVEY",
                "source_type": "SURVEY",
                "nps": nps,
                "csat": csat,
                "llegada": llegada,
                "ces": ces,
            }
        )

    records.sort(key=lambda x: x["date"])
    return records
