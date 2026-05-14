from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data")
WEB_SAMPLE_PATH = DATA_DIR / "web_reviews_sample.csv"
SURVEY_SAMPLE_PATH = DATA_DIR / "internal_surveys_sample.csv"


def _build_web_reviews() -> pd.DataFrame:
    random.seed(42)
    np.random.seed(42)

    positive_comments = [
        "Excelente atención del personal y check-in rápido.",
        "Habitación limpia, cómoda y silenciosa.",
        "Buena relación calidad-precio para viaje de trabajo.",
        "El desayuno fue variado y de buena calidad.",
        "Las instalaciones del spa y piscina están muy bien cuidadas.",
    ]
    neutral_comments = [
        "La experiencia fue normal, sin nada destacable.",
        "El hotel cumple, pero podría mejorar algunos detalles.",
        "Servicio correcto, tiempo de espera aceptable.",
    ]
    negative_comments = [
        "Demasiado ruido en la noche y mala insonorización.",
        "La habitación no estaba limpia al llegar.",
        "El personal fue poco amable durante la salida.",
        "El precio es alto para lo que ofrecen.",
        "Tuvimos problemas con el aire acondicionado todo el fin de semana.",
    ]

    sources = ["Google", "Booking", "TripAdvisor", "Expedia"]
    authors = [f"Huésped_{i:02d}" for i in range(1, 26)]
    dates = pd.date_range(start="2025-01-01", periods=25, freq="7D")

    rows: list[dict[str, object]] = []
    for i in range(25):
        if i in {3, 14, 22}:
            # Inconsistencia explícita: rating alto con comentario negativo.
            rating = 5
            comment = random.choice(negative_comments)
        elif i in {8, 19}:
            # Inconsistencia explícita: rating bajo con comentario positivo.
            rating = 1
            comment = random.choice(positive_comments)
        else:
            bucket = random.choice(["pos", "neu", "neg"])
            if bucket == "pos":
                rating = random.choice([4, 5])
                comment = random.choice(positive_comments)
            elif bucket == "neu":
                rating = 3
                comment = random.choice(neutral_comments)
            else:
                rating = random.choice([1, 2])
                comment = random.choice(negative_comments)

        rows.append(
            {
                "Fuente": random.choice(sources),
                "Autor": authors[i],
                "Fecha": dates[i].strftime("%Y-%m-%d"),
                "Calificación": rating,
                "Comentario": comment,
            }
        )

    return pd.DataFrame(rows)


def _build_surveys() -> pd.DataFrame:
    random.seed(42)
    np.random.seed(42)

    positive_comments = [
        "La llegada fue ágil y el equipo muy cordial.",
        "Todo funcionó bien en recepción y habitación.",
        "Me sentí bien atendido durante toda la estadía.",
    ]
    neutral_comments = [
        "La experiencia general fue aceptable.",
        "No hubo problemas graves, pero falta agilidad.",
    ]
    negative_comments = [
        "El proceso de llegada fue lento y confuso.",
        "No resolvieron mi solicitud en recepción.",
        "El servicio estuvo por debajo de lo esperado.",
    ]

    dates = pd.date_range(start="2025-01-03", periods=25, freq="7D")
    rows: list[dict[str, object]] = []
    for i in range(25):
        if i in {2, 11, 18}:
            # Inconsistencia explícita: score alto con texto negativo.
            nps = random.choice([9, 10])
            csat = 5
            llegada = 5
            comment = random.choice(negative_comments)
        elif i in {7, 20}:
            # Inconsistencia explícita: score bajo con texto positivo.
            nps = random.choice([0, 2, 4])
            csat = 1
            llegada = 1
            comment = random.choice(positive_comments)
        else:
            bucket = random.choice(["pos", "neu", "neg"])
            if bucket == "pos":
                nps = random.choice([8, 9, 10])
                csat = random.choice([4, 5])
                llegada = random.choice([4, 5])
                comment = random.choice(positive_comments)
            elif bucket == "neu":
                nps = random.choice([7, 8])
                csat = 3
                llegada = 3
                comment = random.choice(neutral_comments)
            else:
                nps = random.choice([0, 3, 5, 6])
                csat = random.choice([1, 2])
                llegada = random.choice([1, 2])
                comment = random.choice(negative_comments)

        rows.append(
            {
                "ID": f"ENC-{i + 1:03d}",
                "Fecha": dates[i].strftime("%Y-%m-%d"),
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "Comentario": comment,
            }
        )

    return pd.DataFrame(rows)


def ensure_sample_files() -> list[str]:
    """
    Crea la carpeta data/ y los CSV de ejemplo faltantes, sin sobrescribir.
    Retorna lista de archivos creados.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    if not WEB_SAMPLE_PATH.exists():
        _build_web_reviews().to_csv(WEB_SAMPLE_PATH, index=False, encoding="utf-8")
        created.append(str(WEB_SAMPLE_PATH))

    if not SURVEY_SAMPLE_PATH.exists():
        _build_surveys().to_csv(SURVEY_SAMPLE_PATH, index=False, encoding="utf-8")
        created.append(str(SURVEY_SAMPLE_PATH))

    return created
