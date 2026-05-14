"""Datos de ejemplo para la aplicacion hotelera."""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from hotel_app.config import (
    DATA_DIR,
    RANDOM_SEED,
    SURVEY_SAMPLE_PATH,
    WEB_SAMPLE_PATH,
)


def _build_web_reviews_sample(total: int = 25) -> pd.DataFrame:
    """Genera reseñas web sintéticas con mezcla de sentimientos e inconsistencias."""
    rng = random.Random(RANDOM_SEED)
    np_rng = np.random.default_rng(RANDOM_SEED)

    fuentes = ["Booking", "Google", "Tripadvisor", "Expedia"]
    autores = [
        "Ana R.",
        "Carlos M.",
        "Lucia P.",
        "Jorge V.",
        "Marta C.",
        "Diego H.",
        "Sofia T.",
        "Pedro L.",
    ]
    positivos = [
        "Excelente ubicacion y personal muy amable.",
        "Habitacion amplia y desayuno variado.",
        "Muy buena relacion precio-calidad, volveria.",
        "Todo limpio y con check-in rapido.",
        "El spa y la piscina superaron mis expectativas.",
    ]
    negativos = [
        "Ruido constante en la noche, imposible descansar.",
        "La limpieza fue deficiente y habia polvo.",
        "El aire acondicionado no funcionaba bien.",
        "Recepcion lenta y poca disposicion para ayudar.",
        "La habitacion olia a humedad.",
    ]
    mixtos = [
        "Buena ubicacion, pero el servicio en restaurante fue lento.",
        "La cama comoda, aunque el bano necesita mantenimiento.",
        "Atencion cordial, pero se escuchaba mucho ruido del pasillo.",
        "Desayuno correcto; sin embargo, la senal de wifi era inestable.",
        "Hotel bonito, aunque hubo demora al entregar la habitacion.",
    ]
    inconsistentes_alto = [
        "Puse 5 estrellas por error, en realidad el cuarto estaba sucio.",
        "Calificacion alta, pero la experiencia fue bastante mala.",
        "No recomendaria este hotel, aunque la nota quedo muy alta.",
    ]
    inconsistentes_bajo = [
        "Todo fue excelente, pero deje nota baja por una confusion.",
        "El personal fue impecable, aun asi la calificacion salio baja.",
        "Me encanto la estadia, la puntuacion baja no refleja mi opinion.",
    ]

    fecha_base = datetime(2025, 1, 3)
    registros: list[dict[str, object]] = []

    for idx in range(total):
        tipo = rng.choices(
            population=["positivo", "negativo", "mixto", "inconsistente_alto", "inconsistente_bajo"],
            weights=[30, 25, 25, 10, 10],
            k=1,
        )[0]

        if tipo == "positivo":
            rating = float(rng.choice([4, 5]))
            comentario = rng.choice(positivos)
        elif tipo == "negativo":
            rating = float(rng.choice([1, 2]))
            comentario = rng.choice(negativos)
        elif tipo == "mixto":
            rating = float(rng.choice([2, 3, 4]))
            comentario = rng.choice(mixtos)
        elif tipo == "inconsistente_alto":
            rating = float(rng.choice([4, 5]))
            comentario = rng.choice(inconsistentes_alto)
        else:
            rating = float(rng.choice([1, 2]))
            comentario = rng.choice(inconsistentes_bajo)

        fecha = fecha_base + timedelta(days=int(np_rng.integers(0, 140)))
        registros.append(
            {
                "Fuente": rng.choice(fuentes),
                "Autor": f"{rng.choice(autores)} {idx + 1}",
                "Fecha": fecha.strftime("%Y-%m-%d"),
                "Calificación": rating,
                "Comentario": comentario,
            }
        )

    return pd.DataFrame(registros).sort_values("Fecha").reset_index(drop=True)


def _build_internal_surveys_sample(total: int = 25) -> pd.DataFrame:
    """Genera encuestas internas sintéticas con señales mixtas y casos inconsistentes."""
    rng = random.Random(RANDOM_SEED + 7)
    np_rng = np.random.default_rng(RANDOM_SEED + 7)

    positivos = [
        "El proceso de check-in fue rapido y claro.",
        "La habitacion estaba impecable y silenciosa.",
        "Excelente atencion del equipo de recepcion.",
        "Muy satisfecho con la calidad del desayuno.",
        "Experiencia general muy buena.",
    ]
    negativos = [
        "El ascensor estuvo fuera de servicio varias horas.",
        "Demora excesiva para resolver un problema en la habitacion.",
        "No hubo agua caliente durante la manana.",
        "La limpieza del bano fue insuficiente.",
        "El aire acondicionado hacia mucho ruido.",
    ]
    inconsistentes = [
        "Marque puntuacion alta, pero honestamente no regresaria.",
        "Califique bajo por error, realmente la experiencia fue excelente.",
        "CSAT alto con comentario negativo por frustracion puntual.",
        "NPS bajo aunque el servicio fue sobresaliente.",
    ]
    llegadas = [1, 2, 3, 4, 5]

    fecha_base = datetime(2025, 1, 12)
    registros: list[dict[str, object]] = []

    for idx in range(total):
        tipo = rng.choices(
            population=["positivo", "negativo", "inconsistente", "mixto"],
            weights=[35, 30, 15, 20],
            k=1,
        )[0]

        if tipo == "positivo":
            nps = int(rng.choice([8, 9, 10]))
            csat = int(rng.choice([4, 5]))
            comentario = rng.choice(positivos)
        elif tipo == "negativo":
            nps = int(rng.choice([0, 1, 2, 3, 4, 5]))
            csat = int(rng.choice([1, 2]))
            comentario = rng.choice(negativos)
        elif tipo == "inconsistente":
            nps = int(rng.choice([2, 3, 8, 9]))
            csat = int(rng.choice([2, 5]))
            comentario = rng.choice(inconsistentes)
        else:
            nps = int(rng.choice([5, 6, 7, 8]))
            csat = int(rng.choice([3, 4]))
            comentario = (
                "Buena estancia en general, pero hubo detalles por mejorar."
            )

        # Introduce nulos controlados para probar ingestión.
        if idx in {6, 17}:
            csat = np.nan
        if idx in {11}:
            nps = np.nan

        fecha = fecha_base + timedelta(days=int(np_rng.integers(0, 130)))
        registros.append(
            {
                "ID": f"ENC-{idx + 1:03d}",
                "Fecha": fecha.strftime("%Y-%m-%d"),
                "NPS": nps,
                "CSAT": csat,
                "Llegada": rng.choice(llegadas),
                "Comentario": comentario,
            }
        )

    return pd.DataFrame(registros).sort_values("Fecha").reset_index(drop=True)


def ensure_data_assets() -> None:
    """Asegura que existan los CSV de datos de ejemplo sin sobrescribir archivos existentes."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

    web_path = Path(WEB_SAMPLE_PATH)
    survey_path = Path(SURVEY_SAMPLE_PATH)

    if not web_path.exists():
        web_df = _build_web_reviews_sample(total=25)
        web_df.to_csv(web_path, index=False)

    if not survey_path.exists():
        survey_df = _build_internal_surveys_sample(total=25)
        survey_df.to_csv(survey_path, index=False)
