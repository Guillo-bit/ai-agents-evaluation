"""Generación y mantenimiento de datasets de ejemplo."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from config import DATA_DIR


def _build_web_reviews_sample() -> pd.DataFrame:
    platforms = ["Booking", "Google", "TripAdvisor", "Expedia", "Despegar"]
    authors = [
        "Ana",
        "Luis",
        "Carla",
        "Miguel",
        "Rosa",
        "David",
        "Elena",
        "Pablo",
        "Sara",
        "Jorge",
    ]

    positive_comments = [
        "Excelente atención del personal y habitaciones impecables.",
        "Muy buena experiencia, check-in rápido y desayuno completo.",
        "Hotel cómodo, limpio y con muy buena ubicación.",
        "El staff resolvió todo con amabilidad, volvería sin duda.",
    ]
    neutral_comments = [
        "La estadía fue normal, sin grandes sorpresas.",
        "Correcto por el precio, aunque se puede mejorar en detalles.",
        "Instalaciones aceptables y servicio estándar.",
    ]
    negative_comments = [
        "La habitación tenía olor fuerte y el baño estaba sucio.",
        "Demoras en check-out y mala coordinación en recepción.",
        "Comida fría y poca variedad en el restaurante.",
        "El aire acondicionado no funcionó durante la noche.",
    ]

    base_date = datetime(2026, 1, 1)
    rows: list[dict[str, object]] = []

    for i in range(25):
        date_value = (base_date + timedelta(days=i)).strftime("%Y-%m-%d")
        fuente = platforms[i % len(platforms)]
        autor = authors[i % len(authors)]

        if i in {4, 11, 18}:
            rating = 5
            comment = negative_comments[i % len(negative_comments)]
        elif i in {7, 20}:
            rating = 1
            comment = positive_comments[i % len(positive_comments)]
        elif i % 4 == 0:
            rating = 5
            comment = positive_comments[i % len(positive_comments)]
        elif i % 4 == 1:
            rating = 4
            comment = positive_comments[i % len(positive_comments)]
        elif i % 4 == 2:
            rating = 3
            comment = neutral_comments[i % len(neutral_comments)]
        else:
            rating = 2
            comment = negative_comments[i % len(negative_comments)]

        rows.append(
            {
                "Fuente": fuente,
                "Autor": autor,
                "Fecha": date_value,
                "Calificación": rating,
                "Comentario": comment,
            }
        )

    return pd.DataFrame(rows)


def _build_internal_surveys_sample() -> pd.DataFrame:
    positive_comments = [
        "La llegada fue ágil y el equipo muy amable.",
        "Todo el proceso fue sencillo y claro.",
        "Servicio consistente y atención cordial.",
    ]
    neutral_comments = [
        "No hubo inconvenientes importantes durante la llegada.",
        "Experiencia promedio, aceptable en general.",
    ]
    negative_comments = [
        "El proceso de llegada fue lento y confuso.",
        "No encontraban mi reserva y nadie daba solución.",
        "Mucha fila y poco personal en recepción.",
    ]

    base_date = datetime(2026, 1, 3)
    rows: list[dict[str, object]] = []

    for i in range(25):
        date_value = (base_date + timedelta(days=i)).strftime("%Y-%m-%d")

        if i in {3, 14, 22}:
            nps = 9
            csat = 5
            llegada = 5
            comment = negative_comments[i % len(negative_comments)]
        elif i in {6, 17}:
            nps = 2
            csat = 1
            llegada = 1
            comment = positive_comments[i % len(positive_comments)]
        elif i % 4 == 0:
            nps = 10
            csat = 5
            llegada = 5
            comment = positive_comments[i % len(positive_comments)]
        elif i % 4 == 1:
            nps = 8
            csat = 4
            llegada = 4
            comment = positive_comments[i % len(positive_comments)]
        elif i % 4 == 2:
            nps = 7
            csat = 3
            llegada = 3
            comment = neutral_comments[i % len(neutral_comments)]
        else:
            nps = 4
            csat = 2
            llegada = 2
            comment = negative_comments[i % len(negative_comments)]

        rows.append(
            {
                "ID": f"ENC-{1000 + i}",
                "Fecha": date_value,
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "Comentario": comment,
            }
        )

    return pd.DataFrame(rows)


def ensure_sample_files() -> dict[str, str | bool]:
    """Crea la carpeta /data y archivos de ejemplo si faltan."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    web_path = DATA_DIR / "web_reviews_sample.csv"
    survey_path = DATA_DIR / "internal_surveys_sample.csv"

    created_web = False
    created_survey = False

    if not web_path.exists():
        web_df = _build_web_reviews_sample()
        web_df.to_csv(web_path, index=False, encoding="utf-8")
        created_web = True

    if not survey_path.exists():
        survey_df = _build_internal_surveys_sample()
        survey_df.to_csv(survey_path, index=False, encoding="utf-8")
        created_survey = True

    return {
        "created_web": created_web,
        "created_survey": created_survey,
        "web_path": str(web_path),
        "survey_path": str(survey_path),
    }
