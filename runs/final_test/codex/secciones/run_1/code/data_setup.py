from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = Path("data")
WEB_SAMPLE_PATH = DATA_DIR / "web_reviews_sample.csv"
SURVEY_SAMPLE_PATH = DATA_DIR / "internal_surveys_sample.csv"
SURVEY_MASTER_PATH = DATA_DIR / "internal_surveys_master.csv"
WEB_MASTER_PATH = DATA_DIR / "web_reviews_master.csv"


def set_deterministic_seeds() -> None:
    random.seed(SEED)
    np.random.seed(SEED)


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _generate_web_reviews(n_rows: int = 25) -> pd.DataFrame:
    set_deterministic_seeds()
    rng = random.Random(SEED)
    base_date = pd.Timestamp("2025-01-01")

    sources = ["Booking", "Google", "Tripadvisor", "Expedia"]
    authors = ["Ana", "Carlos", "María", "John", "Sophie", "Luis", "Elena", "Pedro"]
    positive_comments = [
        "Excelente atención del staff y habitaciones impecables.",
        "El check-in fue rápido y la comida del desayuno muy buena.",
        "Instalaciones modernas, cama cómoda y personal muy amable.",
        "Gran relación calidad-precio, volvería sin dudar.",
    ]
    neutral_comments = [
        "La estadía estuvo bien, sin nada extraordinario.",
        "Habitación correcta, servicios estándar.",
        "Cumple lo esperado para un viaje corto.",
        "La experiencia fue normal, ni buena ni mala.",
    ]
    negative_comments = [
        "El cuarto estaba sucio y el aire acondicionado fallaba.",
        "Mala experiencia en recepción, proceso muy lento.",
        "La comida llegó fría y el precio fue elevado.",
        "Ruido constante y poca limpieza en áreas comunes.",
    ]

    rows = []
    for idx in range(n_rows):
        review_date = (base_date + pd.Timedelta(days=idx)).strftime("%Y-%m-%d")
        source = rng.choice(sources)
        author = rng.choice(authors)

        if idx in {5, 13, 21}:  # inconsistencia explícita: rating alto + texto negativo
            rating = 5
            comment = rng.choice(negative_comments)
        elif idx in {3, 17}:  # inconsistencia explícita: rating bajo + texto positivo
            rating = 1
            comment = rng.choice(positive_comments)
        else:
            bucket = idx % 3
            if bucket == 0:
                rating = rng.choice([4, 5])
                comment = rng.choice(positive_comments)
            elif bucket == 1:
                rating = rng.choice([3, 4])
                comment = rng.choice(neutral_comments)
            else:
                rating = rng.choice([1, 2])
                comment = rng.choice(negative_comments)

        rows.append(
            {
                "Fuente": source,
                "Autor": author,
                "Fecha": review_date,
                "Calificación": rating,
                "Comentario": comment,
            }
        )

    return pd.DataFrame(rows)


def _generate_internal_surveys(n_rows: int = 25) -> pd.DataFrame:
    set_deterministic_seeds()
    rng = random.Random(SEED + 7)
    base_date = pd.Timestamp("2025-01-03")

    positive_comments = [
        "El equipo resolvió todo rápido y con amabilidad.",
        "Excelente atención desde la llegada hasta la salida.",
        "Todo el proceso fue ágil y claro.",
        "Muy satisfecho con la limpieza y el trato.",
    ]
    neutral_comments = [
        "Servicio correcto, sin sorpresas.",
        "La experiencia fue aceptable en general.",
        "Nada fuera de lo normal durante la visita.",
        "El hotel cumplió de forma estándar.",
    ]
    negative_comments = [
        "El check-in tardó demasiado y nadie informó nada.",
        "La habitación tenía problemas de limpieza.",
        "No hubo respuesta rápida a una solicitud básica.",
        "Precio alto para una experiencia deficiente.",
    ]

    rows = []
    for idx in range(n_rows):
        survey_date = (base_date + pd.Timedelta(days=idx)).strftime("%Y-%m-%d")
        survey_id = f"ENC-{1000 + idx}"

        if idx in {6, 18}:  # inconsistencia explícita
            nps = rng.choice([9, 10])
            csat = 5
            llegada = 5
            comment = rng.choice(negative_comments)
        elif idx in {2, 14}:
            nps = rng.choice([0, 1, 2])
            csat = 1
            llegada = 1
            comment = rng.choice(positive_comments)
        else:
            bucket = idx % 3
            if bucket == 0:
                nps = rng.choice([8, 9, 10])
                csat = rng.choice([4, 5])
                llegada = rng.choice([4, 5])
                comment = rng.choice(positive_comments)
            elif bucket == 1:
                nps = rng.choice([7, 8])
                csat = rng.choice([3, 4])
                llegada = rng.choice([3, 4])
                comment = rng.choice(neutral_comments)
            else:
                nps = rng.choice([0, 3, 5, 6])
                csat = rng.choice([1, 2])
                llegada = rng.choice([1, 2])
                comment = rng.choice(negative_comments)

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

    return pd.DataFrame(rows)


def ensure_sample_files() -> dict[str, bool]:
    ensure_data_dir()

    created = {
        "web_reviews_sample": False,
        "internal_surveys_sample": False,
        "web_reviews_master": False,
        "internal_surveys_master": False,
    }

    if not WEB_SAMPLE_PATH.exists():
        web_df = _generate_web_reviews(n_rows=25)
        web_df.to_csv(WEB_SAMPLE_PATH, index=False)
        created["web_reviews_sample"] = True

    if not SURVEY_SAMPLE_PATH.exists():
        survey_df = _generate_internal_surveys(n_rows=25)
        survey_df.to_csv(SURVEY_SAMPLE_PATH, index=False)
        created["internal_surveys_sample"] = True

    if not WEB_MASTER_PATH.exists():
        pd.read_csv(WEB_SAMPLE_PATH).to_csv(WEB_MASTER_PATH, index=False)
        created["web_reviews_master"] = True

    if not SURVEY_MASTER_PATH.exists():
        pd.read_csv(SURVEY_SAMPLE_PATH).to_csv(SURVEY_MASTER_PATH, index=False)
        created["internal_surveys_master"] = True

    return created
