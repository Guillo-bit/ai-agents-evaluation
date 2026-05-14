from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from config import DATA_DIR, SURVEY_SAMPLE_PATH, WEB_SAMPLE_PATH


def ensure_sample_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not WEB_SAMPLE_PATH.exists():
        _create_web_reviews_sample()
    if not SURVEY_SAMPLE_PATH.exists():
        _create_surveys_sample()


def _create_web_reviews_sample() -> None:
    sources = ["Google", "Booking", "TripAdvisor"]
    positive_comments = [
        "Excelente atención del personal, muy recomendado.",
        "Great stay, clean room and friendly team.",
        "La comida fue deliciosa y variada.",
        "Muy buena ubicación y check-in rápido.",
    ]
    neutral_comments = [
        "Habitación correcta, sin nada destacable.",
        "Servicio estándar, podría mejorar en tiempos.",
        "La experiencia fue aceptable en general.",
    ]
    negative_comments = [
        "El baño estaba sucio y el personal no ayudó.",
        "Terrible check-out, demasiada espera.",
        "Very noisy room and poor cleanliness.",
        "Precio alto para instalaciones antiguas.",
    ]

    rows: list[dict[str, object]] = []
    start = date(2025, 1, 1)
    for i in range(25):
        review_date = start + timedelta(days=i)
        sentiment_slot = i % 3
        if sentiment_slot == 0:
            comment = positive_comments[i % len(positive_comments)]
            rating = 5
        elif sentiment_slot == 1:
            comment = neutral_comments[i % len(neutral_comments)]
            rating = 3
        else:
            comment = negative_comments[i % len(negative_comments)]
            rating = 1

        # Inconsistencias intencionales
        if i in {4, 12, 19}:
            comment = negative_comments[(i + 1) % len(negative_comments)]
            rating = 5
        if i in {7, 20}:
            comment = positive_comments[(i + 2) % len(positive_comments)]
            rating = 1

        rows.append(
            {
                "Fuente": sources[i % len(sources)],
                "Autor": f"Usuario_{i+1:02d}",
                "Fecha": review_date.isoformat(),
                "Calificación (1-5)": rating,
                "Comentario": comment,
            }
        )

    pd.DataFrame(rows).to_csv(WEB_SAMPLE_PATH, index=False)


def _create_surveys_sample() -> None:
    survey_comments_pos = [
        "Llegada ágil y staff muy cordial.",
        "Todo claro desde recepción, experiencia fluida.",
        "Muy satisfecho con la atención general.",
    ]
    survey_comments_neu = [
        "Proceso normal, sin inconvenientes importantes.",
        "La llegada fue aceptable, esperaba más agilidad.",
    ]
    survey_comments_neg = [
        "Recepción lenta y poca claridad en instrucciones.",
        "El cuarto no estaba listo al llegar.",
        "Mala coordinación, experiencia frustrante.",
    ]

    rows: list[dict[str, object]] = []
    start = date(2025, 1, 1)
    for i in range(25):
        survey_date = start + timedelta(days=i)
        sentiment_slot = i % 3
        if sentiment_slot == 0:
            comment = survey_comments_pos[i % len(survey_comments_pos)]
            nps, csat, llegada, ces = 9, 5, 5, 5
        elif sentiment_slot == 1:
            comment = survey_comments_neu[i % len(survey_comments_neu)]
            nps, csat, llegada, ces = 7, 3, 3, 3
        else:
            comment = survey_comments_neg[i % len(survey_comments_neg)]
            nps, csat, llegada, ces = 2, 1, 1, 2

        # Inconsistencias intencionales
        if i in {5, 15}:
            comment = survey_comments_neg[(i + 1) % len(survey_comments_neg)]
            csat = 5
            nps = 10
            llegada = 5
            ces = 5
        if i in {9, 21}:
            comment = survey_comments_pos[(i + 1) % len(survey_comments_pos)]
            csat = 1
            nps = 1
            llegada = 1
            ces = 1

        rows.append(
            {
                "ID": f"ENC-{i+1:03d}",
                "Fecha": survey_date.isoformat(),
                "NPS (0-10)": nps,
                "CSAT (1-5)": csat,
                "Llegada (1-5)": llegada,
                "CES (1-5)": ces,
                "Comentario": comment,
            }
        )

    pd.DataFrame(rows).to_csv(SURVEY_SAMPLE_PATH, index=False)
