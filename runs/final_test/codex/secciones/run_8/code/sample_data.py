"""Generación de datos de ejemplo deterministas para la app."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from database import DATA_DIR

random.seed(42)
np.random.seed(42)

WEB_FILE = DATA_DIR / "web_reviews_sample.csv"
SURVEY_FILE = DATA_DIR / "internal_surveys_sample.csv"


def _build_web_reviews() -> pd.DataFrame:
    base_date = pd.Timestamp("2025-01-01")
    fuentes = ["Booking", "Google", "TripAdvisor", "Expedia"]
    autores = [
        "Ana",
        "Luis",
        "María",
        "Carlos",
        "Elena",
        "John",
        "Sophie",
        "Pedro",
        "Lucía",
        "Miguel",
    ]
    comentarios = [
        (5, "La atención del staff fue excelente y el check-in rapidísimo."),
        (4, "Habitación limpia y cómoda, volvería sin dudar."),
        (2, "El baño estaba sucio y el olor era muy desagradable."),
        (1, "Experiencia terrible, personal grosero y comida fría."),
        (3, "Servicio correcto, pero las instalaciones necesitan renovación."),
        (5, "Terrible experiencia, todo salió mal aunque la ubicación era buena."),
        (1, "Me encantó todo, fue una estadía fantástica."),
        (4, "Good breakfast and friendly staff, but the room was noisy."),
        (2, "Check-out lentísimo y mala gestión de facturación."),
        (5, "Le personnel est gentil et la chambre impeccable."),
    ]

    rows = []
    for idx in range(25):
        rating, comentario = comentarios[idx % len(comentarios)]
        rows.append(
            {
                "Fuente": fuentes[idx % len(fuentes)],
                "Autor": autores[idx % len(autores)],
                "Fecha": (base_date + pd.Timedelta(days=idx)).strftime("%Y-%m-%d"),
                "Calificación": rating,
                "Comentario": comentario,
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values("Fecha", ascending=True).reset_index(drop=True)


def _build_surveys() -> pd.DataFrame:
    base_date = pd.Timestamp("2025-01-05")
    comentarios = [
        (10, 5, 5, 5, "Llegada ágil y trato impecable, excelente experiencia."),
        (9, 4, 4, 4, "Buen servicio general, recomendaría el hotel."),
        (4, 2, 2, 2, "Demasiadas demoras en recepción y poca limpieza."),
        (2, 1, 1, 1, "Muy mala atención, no volvería."),
        (7, 3, 3, 3, "Cumple lo básico, sin destacar."),
        (10, 5, 5, 5, "Pésimo servicio del staff, muy decepcionado."),
        (1, 1, 1, 1, "Todo perfecto, gran equipo y comida deliciosa."),
        (8, 4, 5, 4, "Check-in ordenado, habitaciones cómodas."),
        (6, 3, 2, 2.5, "Precio alto para lo que ofrece el hotel."),
        (9, 5, 4, 4.5, "Très bon accueil, personnel attentionné."),
    ]

    rows = []
    for idx in range(25):
        nps, csat, llegada, ces, comentario = comentarios[idx % len(comentarios)]
        rows.append(
            {
                "ID": f"ENC-{1000 + idx}",
                "Fecha": (base_date + pd.Timedelta(days=idx)).strftime("%Y-%m-%d"),
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "CES": ces,
                "Comentario": comentario,
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values("Fecha", ascending=True).reset_index(drop=True)


def ensure_sample_files() -> dict[str, Path]:
    """
    Crea archivos de ejemplo únicamente si no existen.

    Retorna las rutas de ambos archivos.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not WEB_FILE.exists():
        _build_web_reviews().to_csv(WEB_FILE, index=False)

    if not SURVEY_FILE.exists():
        _build_surveys().to_csv(SURVEY_FILE, index=False)

    return {
        "web_reviews": WEB_FILE,
        "internal_surveys": SURVEY_FILE,
    }
