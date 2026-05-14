"""Sample CSV generators for web reviews and internal surveys."""

from __future__ import annotations

import random
from typing import List

import numpy as np
import pandas as pd

from .config import RANDOM_SEED, SAMPLE_SURVEY_PATH, SAMPLE_WEB_PATH, ensure_base_dirs


def _build_web_reviews_df() -> pd.DataFrame:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    sources = ["Google", "TripAdvisor", "Booking", "Yelp", "Facebook"]
    authors = [
        "Ana",
        "Luis",
        "Marta",
        "Jorge",
        "Sofia",
        "Carlos",
        "Elena",
        "Pedro",
        "Camila",
        "Diego",
        "Valeria",
        "Martin",
    ]

    explicit_inconsistencies = [
        {
            "Calificacion": 5,
            "Comentario": "Todo fue pesimo, sucio y muy ruidoso. No vuelvo.",
        },
        {
            "Calificacion": 1,
            "Comentario": "Servicio excelente, cama comoda y gran experiencia.",
        },
        {
            "Calificacion": 4,
            "Comentario": "Recepcion indiferente y cuarto en mal estado.",
        },
        {
            "Calificacion": 2,
            "Comentario": "Experiencia impecable, todo funciono perfecto.",
        },
        {
            "Calificacion": 5,
            "Comentario": "Lindo lobby, pero habia moho y mal olor en la habitacion.",
        },
    ]

    positive_comments = [
        "Personal atento y limpieza excelente durante toda la estadia.",
        "Buena ubicacion, desayuno completo y check-in rapido.",
        "La habitacion estaba ordenada y silenciosa, buen descanso.",
        "Buena relacion precio calidad, volveria sin problema.",
    ]
    neutral_comments = [
        "Estadia aceptable, nada destacado pero tampoco grave.",
        "Cumple lo basico, aunque hay margen de mejora.",
        "Servicio correcto, tiempos algo lentos en recepcion.",
        "Instalaciones funcionales, desayuno normal.",
    ]
    negative_comments = [
        "La habitacion estaba sucia y el aire no funcionaba.",
        "Mucho ruido en la noche y mala atencion al reclamar.",
        "Internet inestable y bano descuidado.",
        "Demasiada espera para resolver un problema simple.",
    ]

    base_date = pd.Timestamp("2025-01-01")
    offsets = np.random.randint(0, 150, size=25)

    rows: List[dict] = []
    for idx in range(25):
        review_date = (base_date + pd.Timedelta(days=int(offsets[idx]))).strftime(
            "%Y-%m-%d"
        )
        source = random.choice(sources)
        author = f"{random.choice(authors)}_{idx + 1:02d}"

        if idx < len(explicit_inconsistencies):
            rating = explicit_inconsistencies[idx]["Calificacion"]
            comment = explicit_inconsistencies[idx]["Comentario"]
        else:
            sentiment_bucket = random.choice(["positive", "neutral", "negative"])
            if sentiment_bucket == "positive":
                rating = random.choice([4, 5])
                comment = random.choice(positive_comments)
            elif sentiment_bucket == "negative":
                rating = random.choice([1, 2])
                comment = random.choice(negative_comments)
            else:
                rating = random.choice([3, 4])
                comment = random.choice(neutral_comments)

            if random.random() < 0.2:
                if rating >= 4:
                    rating = random.choice([1, 2])
                elif rating <= 2:
                    rating = random.choice([4, 5])

        rows.append(
            {
                "Fuente": source,
                "Autor": author,
                "Fecha": review_date,
                "Calificacion": rating,
                "Comentario": comment,
            }
        )

    return pd.DataFrame(rows, columns=["Fuente", "Autor", "Fecha", "Calificacion", "Comentario"])


def _build_internal_surveys_df() -> pd.DataFrame:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    explicit_inconsistencies = [
        {
            "NPS": 10,
            "CSAT": 5,
            "Llegada": 1,
            "Comentario": "El proceso fue frustrante y nadie ayudo.",
        },
        {
            "NPS": 1,
            "CSAT": 1,
            "Llegada": 5,
            "Comentario": "Todo excelente, personal muy amable y eficiente.",
        },
        {
            "NPS": 9,
            "CSAT": 4,
            "Llegada": 2,
            "Comentario": "No limpiaron la habitacion y el ruido fue constante.",
        },
        {
            "NPS": 2,
            "CSAT": 2,
            "Llegada": 5,
            "Comentario": "Servicio perfecto, supero expectativas en todo.",
        },
        {
            "NPS": 8,
            "CSAT": 5,
            "Llegada": 2,
            "Comentario": "Buena decoracion, pero la gestion fue muy deficiente.",
        },
    ]

    positive_comments = [
        "Atencion clara, sin demoras y con buen seguimiento.",
        "Equipo amable y resolutivo durante toda la estancia.",
        "Experiencia muy buena, recomendaria el servicio.",
    ]
    neutral_comments = [
        "Respuesta correcta, aunque con tiempos variables.",
        "Proceso normal, sin problemas importantes.",
        "Servicio aceptable, con detalles menores por mejorar.",
    ]
    negative_comments = [
        "Hubo demoras largas y poca comunicacion del equipo.",
        "El cuarto no estuvo listo a tiempo y nadie aviso.",
        "Se reporto un problema y no hubo solucion oportuna.",
    ]
    arrivals = [1, 2, 3, 4, 5]

    base_date = pd.Timestamp("2025-02-01")
    offsets = np.random.randint(0, 140, size=25)

    rows: List[dict] = []
    for idx in range(25):
        survey_date = (base_date + pd.Timedelta(days=int(offsets[idx]))).strftime(
            "%Y-%m-%d"
        )
        survey_id = f"S{idx + 1:04d}"

        if idx < len(explicit_inconsistencies):
            nps = explicit_inconsistencies[idx]["NPS"]
            csat = explicit_inconsistencies[idx]["CSAT"]
            llegada = explicit_inconsistencies[idx]["Llegada"]
            comment = explicit_inconsistencies[idx]["Comentario"]
        else:
            sentiment_bucket = random.choice(["positive", "neutral", "negative"])
            if sentiment_bucket == "positive":
                nps = random.randint(8, 10)
                csat = random.randint(4, 5)
                comment = random.choice(positive_comments)
            elif sentiment_bucket == "negative":
                nps = random.randint(0, 4)
                csat = random.randint(1, 2)
                comment = random.choice(negative_comments)
            else:
                nps = random.randint(5, 7)
                csat = random.randint(3, 4)
                comment = random.choice(neutral_comments)

            if random.random() < 0.2:
                if nps >= 8:
                    nps = random.randint(0, 3)
                    csat = random.randint(1, 2)
                elif nps <= 4:
                    nps = random.randint(8, 10)
                    csat = random.randint(4, 5)

            llegada = random.choice(arrivals)

        rows.append(
            {
                "ID": survey_id,
                "Fecha": survey_date,
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "Comentario": comment,
            }
        )

    return pd.DataFrame(rows, columns=["ID", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"])


def ensure_sample_files() -> None:
    """Create sample CSVs only when they are missing."""
    ensure_base_dirs()

    if not SAMPLE_WEB_PATH.exists():
        web_df = _build_web_reviews_df()
        web_df.to_csv(SAMPLE_WEB_PATH, index=False)

    if not SAMPLE_SURVEY_PATH.exists():
        survey_df = _build_internal_surveys_df()
        survey_df.to_csv(SAMPLE_SURVEY_PATH, index=False)
