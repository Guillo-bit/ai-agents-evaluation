"""Utilidades de ingestión y mapeo tabular."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def read_tabular_file(uploaded_file: Any) -> pd.DataFrame:
    """Lee un archivo CSV o Excel y lo devuelve como DataFrame."""
    if uploaded_file is None:
        raise ValueError("No se recibió archivo para lectura.")

    file_name = getattr(uploaded_file, "name", None)
    if file_name is None and isinstance(uploaded_file, (str, Path)):
        file_name = str(uploaded_file)

    if not file_name:
        raise ValueError("No se pudo detectar el nombre del archivo.")

    extension = Path(file_name).suffix.lower()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if extension == ".csv":
        return pd.read_csv(uploaded_file)
    if extension in {".xlsx", ".xls"}:
        return pd.read_excel(uploaded_file)

    raise ValueError(f"Formato no soportado: {extension}. Use CSV, XLSX o XLS.")


def normalize_date_column(series: pd.Series) -> pd.Series:
    """Normaliza fechas a formato YYYY-MM-DD cuando sea posible."""
    if series is None:
        return pd.Series(dtype="object")

    serie_original = series.copy()
    serie_parseada = pd.to_datetime(serie_original, errors="coerce")

    resultado = pd.Series(pd.NA, index=serie_original.index, dtype="object")
    mascara_ok = serie_parseada.notna()
    if mascara_ok.any():
        resultado.loc[mascara_ok] = serie_parseada.loc[mascara_ok].dt.strftime("%Y-%m-%d")

    mascara_texto = ~mascara_ok & serie_original.notna()
    if mascara_texto.any():
        texto = serie_original.loc[mascara_texto].astype(str).str.strip()
        resultado.loc[mascara_texto] = texto.replace({"": pd.NA})

    return resultado


def _get_series(df: pd.DataFrame, mapping: dict[str, str], key: str) -> pd.Series:
    column = mapping.get(key)
    if column and column in df.columns:
        return df[column]

    for source_col, target_col in mapping.items():
        if target_col == key and source_col in df.columns:
            return df[source_col]

    return pd.Series(pd.NA, index=df.index, dtype="object")


def _clean_text(series: pd.Series) -> pd.Series:
    texto = series.astype("string").str.strip()
    return texto.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})


def _clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _clean_llegada_numeric(series: pd.Series) -> pd.Series:
    parsed = pd.to_numeric(series, errors="coerce")
    return parsed.where(parsed.between(1, 5, inclusive="both"), pd.NA)


def to_unified_from_web(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Mapea reseñas web al esquema unificado."""
    text = _clean_text(_get_series(df, mapping, "text"))
    rating = _clean_numeric(_get_series(df, mapping, "rating"))
    date = normalize_date_column(_get_series(df, mapping, "date"))
    source_name = _clean_text(_get_series(df, mapping, "source_name")).fillna("Web")

    unified = pd.DataFrame(
        {
            "text": text,
            "rating": rating,
            "date": date,
            "source_name": source_name,
            "source_type": "WEB",
        }
    )

    return unified.dropna(subset=["text"]).reset_index(drop=True)


def to_unified_from_survey(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Mapea encuestas internas al esquema unificado."""
    text = _clean_text(_get_series(df, mapping, "text"))
    nps = _clean_numeric(_get_series(df, mapping, "nps"))
    csat = _clean_numeric(_get_series(df, mapping, "csat"))
    llegada = _clean_llegada_numeric(_get_series(df, mapping, "llegada"))
    date = normalize_date_column(_get_series(df, mapping, "date"))
    source_name = _clean_text(_get_series(df, mapping, "source_name")).fillna("Encuesta interna")

    # Escalado aproximado de NPS (0-10) a rango 1-5 para homogeneizar rating.
    nps_escalado = 1 + (nps.clip(lower=0, upper=10) / 10) * 4
    rating = csat.where(csat.notna(), nps_escalado).round(2)

    unified = pd.DataFrame(
        {
            "text": text,
            "rating": rating,
            "date": date,
            "source_name": source_name,
            "source_type": "SURVEY",
            "nps": nps,
            "csat": csat,
            "llegada": llegada,
        }
    )

    return unified.dropna(subset=["text"]).reset_index(drop=True)
