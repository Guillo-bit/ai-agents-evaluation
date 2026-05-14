import random
from pathlib import Path

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

DATA_DIR = Path("data")
WEB_SAMPLE_PATH = DATA_DIR / "web_reviews_sample.csv"
SURVEY_SAMPLE_PATH = DATA_DIR / "internal_surveys_sample.csv"


def _generate_web_reviews_df(total_rows: int = 25) -> pd.DataFrame:
    base_date = pd.Timestamp("2025-01-01")
    fuentes = ["Google", "Booking", "Tripadvisor", "Expedia"]
    autores = [
        "María",
        "Carlos",
        "Sofía",
        "Luis",
        "Ana",
        "Pedro",
        "Elena",
        "Jorge",
        "Camila",
        "Daniel",
    ]
    templates = [
        (5, "El personal fue excelente y la habitación impecable."),
        (4, "Buen servicio, check-in rápido y desayuno correcto."),
        (2, "Habitación sucia y ruido en la noche, mala experiencia."),
        (1, "Muy mala atención en recepción, no volvería."),
        (3, "La ubicación es buena pero las instalaciones requieren mejora."),
        (5, "Todo perfecto, personal amable y comida deliciosa."),
        (4, "Instalaciones cómodas, buena relación calidad-precio."),
        (2, "El baño estaba sucio y el proceso de salida fue lento."),
        (5, "Pésima limpieza en general, realmente decepcionante."),  # inconsistente
        (1, "Me encantó el hotel, experiencia fantástica."),  # inconsistente
    ]

    rows = []
    for i in range(total_rows):
        rating, comment = templates[i % len(templates)]
        rows.append(
            {
                "Fuente": random.choice(fuentes),
                "Autor": autores[i % len(autores)],
                "Fecha": (base_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d"),
                "Calificación": rating,
                "Comentario": comment,
            }
        )
    return pd.DataFrame(rows).sort_values("Fecha", ascending=True).reset_index(drop=True)


def _generate_surveys_df(total_rows: int = 25) -> pd.DataFrame:
    base_date = pd.Timestamp("2025-01-01")
    comments = [
        (10, 5, 5, 5, "Llegada fluida y personal muy atento."),
        (9, 4, 4, 4, "Servicio correcto, recomendaría el hotel."),
        (3, 2, 2, 2, "Demasiada espera en check-in y habitación con polvo."),
        (1, 1, 1, 1, "Atención deficiente y mala limpieza."),
        (7, 3, 3, 3, "Experiencia aceptable, pero puede mejorar."),
        (10, 5, 5, 5, "Terrible servicio del staff y comida fría."),  # inconsistente
        (0, 1, 1, 1, "Todo excelente, volvería siempre."),  # inconsistente
        (8, 4, 5, 4, "Buena recepción, salida algo lenta."),
    ]

    rows = []
    for i in range(total_rows):
        nps, csat, llegada, ces, comment = comments[i % len(comments)]
        rows.append(
            {
                "ID": f"SURV-{1000 + i}",
                "Fecha": (base_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d"),
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "CES": ces,
                "Comentario": comment,
            }
        )
    return pd.DataFrame(rows).sort_values("Fecha", ascending=True).reset_index(drop=True)


def ensure_sample_files() -> tuple[Path, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not WEB_SAMPLE_PATH.exists():
        _generate_web_reviews_df().to_csv(WEB_SAMPLE_PATH, index=False, encoding="utf-8")

    if not SURVEY_SAMPLE_PATH.exists():
        _generate_surveys_df().to_csv(SURVEY_SAMPLE_PATH, index=False, encoding="utf-8")

    return WEB_SAMPLE_PATH, SURVEY_SAMPLE_PATH
