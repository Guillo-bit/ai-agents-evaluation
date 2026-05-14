"""Deterministic sample CSV management for local data directory."""

from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

WEB_SAMPLE_PATH = "data/web_reviews_sample.csv"
SURVEY_SAMPLE_PATH = "data/internal_surveys_sample.csv"


def ensure_sample_files() -> dict[str, bool]:
    """Ensure sample CSV files exist without overwriting existing files."""
    os.makedirs("data", exist_ok=True)

    created_flags = {"web_created": False, "survey_created": False}

    if not os.path.exists(WEB_SAMPLE_PATH):
        web_df = _build_web_sample_dataframe()
        web_df.to_csv(WEB_SAMPLE_PATH, index=False, encoding="utf-8")
        created_flags["web_created"] = True

    if not os.path.exists(SURVEY_SAMPLE_PATH):
        survey_df = _build_survey_sample_dataframe()
        survey_df.to_csv(SURVEY_SAMPLE_PATH, index=False, encoding="utf-8")
        created_flags["survey_created"] = True

    return created_flags


def load_sample_dataframes() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load web and survey sample CSV files as DataFrames."""
    ensure_sample_files()
    web_df = pd.read_csv(WEB_SAMPLE_PATH, encoding="utf-8")
    survey_df = pd.read_csv(SURVEY_SAMPLE_PATH, encoding="utf-8")
    return web_df, survey_df


def _build_web_sample_dataframe() -> pd.DataFrame:
    """Build deterministic web-review sample rows."""
    dates = pd.date_range("2025-01-01", periods=25, freq="D").strftime("%Y-%m-%d")
    fuentes = [
        "Google",
        "Tripadvisor",
        "Booking",
        "Google",
        "Expedia",
        "Tripadvisor",
        "Booking",
        "Google",
        "Expedia",
        "Tripadvisor",
        "Booking",
        "Google",
        "Expedia",
        "Tripadvisor",
        "Booking",
        "Google",
        "Expedia",
        "Tripadvisor",
        "Booking",
        "Google",
        "Expedia",
        "Tripadvisor",
        "Booking",
        "Google",
        "Expedia",
    ]
    autores = [f"Cliente {i:02d}" for i in range(1, 26)]
    calificaciones = [5, 1, 4, 2, 3, 5, 2, 4, 1, 5, 3, 2, 4, 1, 5, 2, 4, 3, 1, 5, 2, 4, 3, 1, 5]
    comentarios = [
        "Puse 5, pero la habitación llegó sucia y nadie resolvió.",
        "Califiqué bajo por error, en realidad todo fue excelente y el desayuno fantástico.",
        "Buena ubicación y check-in rápido.",
        "La cama incómoda y ruido toda la noche.",
        "Experiencia correcta, sin sorpresas.",
        "Servicio impecable y personal amable.",
        "Mala presión de agua y olor a humedad.",
        "Habitación amplia, volvería.",
        "Aunque dejé 1 estrella, me encantó el trato del equipo.",
        "Hotel moderno, pero el wifi falló todo el tiempo y fue frustrante.",
        "Estancia aceptable; podría mejorar limpieza.",
        "Esperaba más por el precio.",
        "Muy buena relación calidad-precio.",
        "Puntuación baja, pero el cuarto estuvo limpio y tranquilo.",
        "Dejé 5 estrellas, aunque el ascensor estuvo dañado dos días.",
        "Check-out lento y poco personal.",
        "Todo bien organizado y desayuno variado.",
        "Sin problemas graves, experiencia promedio.",
        "Una estrella, pero me sorprendió para bien el restaurante.",
        "Cinco estrellas, sin embargo hubo cucarachas en el baño.",
        "Mucha espera en recepción.",
        "Buen descanso y buen trato general.",
        "Normal, ni bueno ni malo.",
        "Calificación mínima por app, pero el servicio fue muy cordial.",
        "Excelente vista, cama cómoda y repetiría.",
    ]

    if len(comentarios) != 25:
        raise ValueError("Web sample must include exactly 25 rows.")

    return pd.DataFrame(
        {
            "Fuente": fuentes,
            "Autor": autores,
            "Fecha": list(dates),
            "Calificación": calificaciones,
            "Comentario": comentarios,
        }
    )


def _build_survey_sample_dataframe() -> pd.DataFrame:
    """Build deterministic internal-survey sample rows."""
    dates = pd.date_range("2025-02-01", periods=25, freq="D").strftime("%Y-%m-%d")
    ids = [f"SVY-{i:04d}" for i in range(1, 26)]
    nps_scores = [9, 1, 10, 2, 7, 9, 3, 8, 10, 0, 6, 2, 9, 1, 8, 7, 3, 9, 2, 1, 8, 10, 0, 6, 9]
    csat_scores = [5, 1, 4, 2, 3, 5, 2, 4, 5, 1, 3, 2, 4, 1, 5, 4, 2, 5, 2, 1, 4, 5, 1, 3, 5]
    llegadas = [5, 2, 4, 3, 4, 5, 2, 4, 5, 1, 3, 2, 4, 1, 5, 4, 2, 5, 2, 1, 4, 5, 1, 3, 5]
    comentarios = [
        "Marqué CSAT 5, pero el cuarto estaba sucio y no quiero regresar.",
        "CSAT 1 por error del formulario; la atención fue excelente.",
        "Equipo atento y proceso de llegada ágil.",
        "Habitación ruidosa, casi no dormí.",
        "Experiencia estándar, nada destacable.",
        "Muy satisfecho con limpieza y desayuno.",
        "La ducha no calentó y nadie respondió.",
        "Buena atención en recepción.",
        "CSAT 5 pero el aire acondicionado nunca funcionó.",
        "CSAT 1, aun así el personal me ayudó muchísimo.",
        "Todo correcto, aunque el wifi fue inestable.",
        "No cumplieron con la habitación solicitada.",
        "Llegada rápida y habitación cómoda.",
        "Puntaje bajo, pero el servicio fue amable.",
        "Dejé CSAT alto, pero encontré moho en el baño.",
        "Buena relación precio-calidad.",
        "Espera larga para check-in.",
        "Instalaciones limpias y tranquilas.",
        "CSAT 2, pero repetiría por la ubicación.",
        "Muy mala experiencia en restaurante.",
        "Personal resolvió mi problema rápidamente.",
        "CSAT 5 con comentario negativo: hubo ruido toda la noche.",
        "CSAT 1 con comentario positivo: todo estuvo impecable.",
        "En general bien, con pequeños retrasos.",
        "Excelente cierre de estancia.",
    ]

    if len(comentarios) != 25:
        raise ValueError("Survey sample must include exactly 25 rows.")

    return pd.DataFrame(
        {
            "ID": ids,
            "Fecha": list(dates),
            "NPS": nps_scores,
            "CSAT": csat_scores,
            "Llegada": llegadas,
            "Comentario": comentarios,
        }
    )
