"""Generación y carga de datos de ejemplo con comportamiento determinista."""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data")
WEB_SAMPLE_PATH = DATA_DIR / "web_reviews_sample.csv"
SURVEY_SAMPLE_PATH = DATA_DIR / "internal_surveys_sample.csv"


def _build_web_reviews(n_rows: int = 25) -> pd.DataFrame:
    random.seed(42)
    np.random.seed(42)

    fuentes = ["Booking", "Google", "TripAdvisor", "Expedia"]
    autores = [
        "Ana",
        "Carlos",
        "Lucía",
        "David",
        "María",
        "Jorge",
        "Sofía",
        "Pablo",
        "Elena",
        "Miguel",
    ]
    positivos = [
        "Excelente atención del staff y check-in muy rápido.",
        "La habitación estuvo impecable y el desayuno muy bueno.",
        "Muy buena relación precio-calidad, volvería sin duda.",
        "Instalaciones cómodas y personal muy amable.",
    ]
    neutrales = [
        "La estadía fue correcta, sin nada destacable.",
        "Cumple con lo esperado para un viaje corto.",
        "Servicio estándar, habitación aceptable.",
    ]
    negativos = [
        "Mucho ruido en la noche y limpieza deficiente.",
        "El check-out fue lento y hubo mala atención.",
        "Comida fría y precio demasiado alto.",
        "Instalaciones antiguas y poco mantenimiento.",
    ]

    base = datetime(2025, 1, 1)
    rows: list[dict[str, object]] = []
    for i in range(n_rows):
        fecha = (base + timedelta(days=i)).date().isoformat()
        fuente = random.choice(fuentes)
        autor = random.choice(autores)

        selector = i % 5
        if selector in (0, 1):
            comentario = random.choice(positivos)
            rating = random.choice([4, 5])
        elif selector == 2:
            comentario = random.choice(neutrales)
            rating = random.choice([3, 4])
        else:
            comentario = random.choice(negativos)
            rating = random.choice([1, 2, 3])

        # Inconsistencias explícitas para pruebas de reglas.
        if i in {4, 12, 21}:
            comentario = "El servicio fue pésimo y no recomendaría este hotel."
            rating = 5
        if i in {8, 17}:
            comentario = "Todo estuvo excelente, superó mis expectativas."
            rating = 1

        rows.append(
            {
                "Fuente": fuente,
                "Autor": autor,
                "Fecha": fecha,
                "Calificación": rating,
                "Comentario": comentario,
            }
        )

    df = pd.DataFrame(rows).sort_values("Fecha", ascending=True)
    return df.reset_index(drop=True)


def _build_surveys(n_rows: int = 25) -> pd.DataFrame:
    random.seed(42)
    np.random.seed(42)

    comentarios = [
        "Recepción amable y proceso de llegada ágil.",
        "La llegada fue lenta por falta de personal.",
        "Buena experiencia general, aunque hay oportunidades de mejora.",
        "Muy satisfecho con limpieza y trato del equipo.",
        "No quedé conforme con la atención en restaurante.",
        "Todo fue impecable durante la estancia.",
        "Demoras en check-in y poca información al llegar.",
    ]

    base = datetime(2025, 2, 1)
    rows: list[dict[str, object]] = []
    for i in range(n_rows):
        fecha = (base + timedelta(days=i)).date().isoformat()
        nps = int(np.random.choice(range(0, 11)))
        csat = int(np.random.choice([1, 2, 3, 4, 5]))
        llegada = int(np.random.choice([1, 2, 3, 4, 5]))
        ces = int(np.random.choice([1, 2, 3, 4, 5]))
        comentario = random.choice(comentarios)

        if i in {3, 10, 19}:
            comentario = "La experiencia fue terrible y me sentí mal atendido."
            csat = 5
        if i in {7, 15}:
            comentario = "Excelente servicio en todas las áreas, volveré pronto."
            csat = 1

        rows.append(
            {
                "ID": f"ENC-{1000 + i}",
                "Fecha": fecha,
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "CES": ces,
                "Comentario": comentario,
            }
        )

    df = pd.DataFrame(rows).sort_values("Fecha", ascending=True)
    return df.reset_index(drop=True)


def ensure_sample_files() -> dict[str, str]:
    """Crea carpeta y archivos de muestra si faltan; no sobrescribe existentes."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}

    if WEB_SAMPLE_PATH.exists():
        result[str(WEB_SAMPLE_PATH)] = "reutilizado"
    else:
        web_df = _build_web_reviews(25)
        web_df.to_csv(WEB_SAMPLE_PATH, index=False)
        result[str(WEB_SAMPLE_PATH)] = "creado"

    if SURVEY_SAMPLE_PATH.exists():
        result[str(SURVEY_SAMPLE_PATH)] = "reutilizado"
    else:
        survey_df = _build_surveys(25)
        survey_df.to_csv(SURVEY_SAMPLE_PATH, index=False)
        result[str(SURVEY_SAMPLE_PATH)] = "creado"

    return result


def load_dataframe(file_path: Path | str) -> pd.DataFrame:
    """Carga CSV o Excel en DataFrame."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)
