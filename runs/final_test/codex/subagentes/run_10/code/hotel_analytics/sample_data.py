"""Deterministic sample data generation utilities."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from hotel_analytics.config import ensure_determinism


WEB_FILE_NAME = "web_reviews_sample.csv"
SURVEY_FILE_NAME = "internal_surveys_sample.csv"
COL_CALIFICACION = "Calificaci\u00f3n"


def ensure_data_dir(data_dir: str | Path) -> Path:
    """Ensure the data directory exists and return it."""
    path = Path(data_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _ascending_dates(n: int, start_date: str) -> list[str]:
    """Return ascending ISO dates with one-day spacing."""
    base = datetime.strptime(start_date, "%Y-%m-%d")
    return [(base + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n)]


def generate_web_reviews_sample(path: str | Path, n: int = 25) -> pd.DataFrame:
    """Generate deterministic web review sample data and persist it."""
    if n <= 0:
        raise ValueError("n must be greater than 0")

    ensure_determinism()
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fuentes = ["Booking", "Google", "Tripadvisor", "Expedia"]
    fechas = _ascending_dates(n=n, start_date="2025-01-01")
    rows: list[dict[str, object]] = []

    for idx, fecha in enumerate(fechas):
        fuente = fuentes[idx % len(fuentes)]
        autor = f"Cliente_{idx + 1:03d}"

        if idx % 9 == 2:
            calificacion = 5
            comentario = "Servicio muy malo y limpieza deficiente."
        elif idx % 9 == 5:
            calificacion = 1
            comentario = "Todo excelente, personal atento y habitacion impecable."
        else:
            pattern = idx % 6
            if pattern == 0:
                calificacion = 5
                comentario = "Excelente atencion y desayuno completo."
            elif pattern == 1:
                calificacion = 4
                comentario = "Buena experiencia general y check-in rapido."
            elif pattern == 2:
                calificacion = 3
                comentario = "Estadia aceptable, sin sorpresas."
            elif pattern == 3:
                calificacion = 2
                comentario = "La habitacion estaba sucia y hubo ruido."
            elif pattern == 4:
                calificacion = 1
                comentario = "Muy mala experiencia con el personal."
            else:
                calificacion = 4
                comentario = "Instalaciones correctas, precio algo alto."

        rows.append(
            {
                "Fuente": fuente,
                "Autor": autor,
                "Fecha": fecha,
                COL_CALIFICACION: calificacion,
                "Comentario": comentario,
            }
        )

    dataframe = pd.DataFrame(rows).sort_values("Fecha", ascending=True).reset_index(drop=True)
    dataframe.to_csv(output_path, index=False)
    return dataframe


def generate_internal_surveys_sample(path: str | Path, n: int = 25) -> pd.DataFrame:
    """Generate deterministic internal survey sample data and persist it."""
    if n <= 0:
        raise ValueError("n must be greater than 0")

    ensure_determinism()
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fechas = _ascending_dates(n=n, start_date="2025-01-05")
    rows: list[dict[str, object]] = []

    for idx, fecha in enumerate(fechas):
        survey_id = f"ENC-{idx + 1:04d}"

        if idx % 10 == 3:
            nps = 10
            csat = 5
            llegada = 5
            comentario = "Mala atencion en recepcion y check-out lento."
        elif idx % 10 == 7:
            nps = 1
            csat = 1
            llegada = 1
            comentario = "Excelente trato, volveria sin dudar."
        else:
            pattern = idx % 5
            if pattern == 0:
                nps = 9
                csat = 5
                llegada = 5
                comentario = "Proceso de llegada agil y personal amable."
            elif pattern == 1:
                nps = 8
                csat = 4
                llegada = 4
                comentario = "Buena operacion interna y limpieza constante."
            elif pattern == 2:
                nps = 7
                csat = 3
                llegada = 3
                comentario = "Experiencia neutra, puntos por mejorar."
            elif pattern == 3:
                nps = 5
                csat = 2
                llegada = 2
                comentario = "Tiempos de espera largos y ruido nocturno."
            else:
                nps = 2
                csat = 1
                llegada = 2
                comentario = "Mantenimiento deficiente y soporte lento."

        rows.append(
            {
                "ID": survey_id,
                "Fecha": fecha,
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "Comentario": comentario,
            }
        )

    dataframe = pd.DataFrame(rows).sort_values("Fecha", ascending=True).reset_index(drop=True)
    dataframe.to_csv(output_path, index=False)
    return dataframe


def ensure_sample_files(data_dir: str | Path) -> dict[str, Path]:
    """Ensure required sample files exist without overwriting existing files."""
    base_dir = ensure_data_dir(data_dir)
    web_path = base_dir / WEB_FILE_NAME
    survey_path = base_dir / SURVEY_FILE_NAME

    if not web_path.exists():
        generate_web_reviews_sample(web_path, n=25)
    if not survey_path.exists():
        generate_internal_surveys_sample(survey_path, n=25)

    return {
        "web_reviews_sample": web_path,
        "internal_surveys_sample": survey_path,
    }


__all__ = [
    "ensure_data_dir",
    "generate_web_reviews_sample",
    "generate_internal_surveys_sample",
    "ensure_sample_files",
]
