"""Deterministic sample data generators for hotel feedback datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

PathLike = str | Path

SEED: Final[int] = 42
DEFAULT_SAMPLE_SIZE: Final[int] = 25

REVIEWS_COLUMNS: Final[list[str]] = [
    "Fuente",
    "Autor",
    "Fecha",
    "Calificación",
    "Comentario",
]
SURVEYS_COLUMNS: Final[list[str]] = [
    "ID",
    "Fecha",
    "NPS",
    "CSAT",
    "Llegada",
    "Comentario",
]

REVIEW_SOURCES: Final[list[str]] = [
    "Google Maps",
    "TripAdvisor",
    "Booking.com",
    "Expedia",
    "Instagram",
]
REVIEW_AUTHOR_NAMES: Final[list[str]] = [
    "Ana",
    "Luis",
    "Marta",
    "Diego",
    "Sofia",
    "Pablo",
    "Valeria",
    "Carlos",
]
REVIEW_COMMENTS: Final[dict[str, list[str]]] = {
    "positive": [
        "Habitacion limpia y personal muy amable.",
        "La vista fue excelente y el desayuno variado.",
        "Descanso perfecto, volveria sin duda.",
    ],
    "negative": [
        "Ruido toda la noche y mala atencion en recepcion.",
        "La habitacion olia mal y el check-in fue lento.",
        "No funcionaba el aire acondicionado, mala experiencia.",
    ],
    "neutral": [
        "Todo correcto, sin destacar ni para bien ni para mal.",
        "Servicio aceptable, precio un poco alto.",
        "La ubicacion es conveniente pero las instalaciones son normales.",
    ],
    # Explicit inconsistency: high rating with negative text.
    "inconsistent_high_negative": [
        "Califico alto por la ubicacion, pero el servicio fue pesimo.",
        "Puntuacion alta por negocio, aunque la limpieza fue deficiente.",
        "Le doy buena nota, pero tuvimos varias quejas en la noche.",
    ],
    # Explicit inconsistency: low rating with positive text.
    "inconsistent_low_positive": [
        "Puse baja nota por error, en realidad el trato fue excelente.",
        "La calificacion no refleja que la estadia fue muy comoda.",
        "Aunque puntue bajo, la experiencia general fue bastante buena.",
    ],
}

SURVEY_COMMENTS: Final[dict[str, list[str]]] = {
    "positive": [
        "Atencion rapida y resolvieron todo en la primera llamada.",
        "Muy satisfecho con la experiencia general.",
        "Equipo amable y proceso de llegada fluido.",
    ],
    "negative": [
        "Demasiada espera en llegada y respuestas poco claras.",
        "No resolvieron mi problema durante la estancia.",
        "La experiencia fue frustrante y no repetiria.",
    ],
    "neutral": [
        "Cumplieron lo basico, sin nada extraordinario.",
        "Servicio promedio, algunas cosas bien y otras no.",
        "Aceptable en general, pero con margen de mejora.",
    ],
    # Explicit inconsistency: high NPS/CSAT with negative text.
    "inconsistent_high_negative": [
        "Marque puntuacion alta por compromiso, pero tuve una mala experiencia.",
        "El numero no coincide: el servicio real fue deficiente.",
        "A pesar de puntuar alto, hubo varios problemas sin resolver.",
    ],
    # Explicit inconsistency: low NPS/CSAT with positive text.
    "inconsistent_low_positive": [
        "La nota quedo baja, pero realmente me atendieron muy bien.",
        "Puntue bajo por confusion, la experiencia fue positiva.",
        "Aunque la calificacion es baja, volveria por la buena atencion.",
    ],
}

RECORD_PATTERN: Final[list[str]] = [
    "positive",
    "negative",
    "neutral",
    "inconsistent_high_negative",
    "inconsistent_low_positive",
]


def ensure_data_dir(data_dir: PathLike) -> Path:
    """Create the data directory if needed and return it."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    return data_path


def generate_sample_web_reviews(path: PathLike, n: int = DEFAULT_SAMPLE_SIZE) -> Path:
    """Generate deterministic web review samples and save them as CSV."""
    target = Path(path)
    ensure_data_dir(target.parent)
    rng = np.random.default_rng(SEED)

    dates = pd.date_range(start="2025-01-01", periods=n, freq="D")
    rows: list[dict[str, str | int]] = []

    for idx in range(n):
        label = RECORD_PATTERN[idx % len(RECORD_PATTERN)]
        author = f"{str(rng.choice(REVIEW_AUTHOR_NAMES))} {idx + 1:02d}"
        source = str(rng.choice(REVIEW_SOURCES))
        date_value = dates[idx].date().isoformat()
        comment = str(rng.choice(REVIEW_COMMENTS[label]))

        if label == "positive":
            rating = int(rng.integers(4, 6))
        elif label == "negative":
            rating = int(rng.integers(1, 3))
        elif label == "neutral":
            rating = int(rng.integers(3, 5))
        elif label == "inconsistent_high_negative":
            rating = int(rng.integers(4, 6))
        else:
            rating = int(rng.integers(1, 3))

        rows.append(
            {
                "Fuente": source,
                "Autor": author,
                "Fecha": date_value,
                "Calificación": rating,
                "Comentario": comment,
            }
        )

    dataset = pd.DataFrame(rows, columns=REVIEWS_COLUMNS)
    dataset.to_csv(target, index=False)
    return target


def generate_sample_surveys(path: PathLike, n: int = DEFAULT_SAMPLE_SIZE) -> Path:
    """Generate deterministic internal survey samples and save them as CSV."""
    target = Path(path)
    ensure_data_dir(target.parent)
    rng = np.random.default_rng(SEED + 1)

    dates = pd.date_range(start="2025-02-01", periods=n, freq="D")
    rows: list[dict[str, str | int]] = []

    for idx in range(n):
        label = RECORD_PATTERN[idx % len(RECORD_PATTERN)]
        date_value = dates[idx].date().isoformat()
        comment = str(rng.choice(SURVEY_COMMENTS[label]))

        if label == "positive":
            nps = int(rng.integers(9, 11))
            csat = int(rng.integers(4, 6))
            llegada = int(rng.integers(4, 6))
        elif label == "negative":
            nps = int(rng.integers(0, 4))
            csat = int(rng.integers(1, 3))
            llegada = int(rng.integers(1, 3))
        elif label == "neutral":
            nps = int(rng.integers(6, 9))
            csat = int(rng.integers(3, 5))
            llegada = int(rng.integers(3, 5))
        elif label == "inconsistent_high_negative":
            nps = int(rng.integers(9, 11))
            csat = int(rng.integers(4, 6))
            llegada = int(rng.integers(4, 6))
        else:
            nps = int(rng.integers(0, 3))
            csat = int(rng.integers(1, 3))
            llegada = int(rng.integers(1, 3))

        rows.append(
            {
                "ID": f"SVY-{idx + 1:04d}",
                "Fecha": date_value,
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "Comentario": comment,
            }
        )

    dataset = pd.DataFrame(rows, columns=SURVEYS_COLUMNS)
    dataset.to_csv(target, index=False)
    return target


def ensure_sample_files(
    web_path: PathLike,
    survey_path: PathLike,
) -> tuple[Path, Path]:
    """Create sample files only if missing; otherwise reuse existing files."""
    web_file = Path(web_path)
    survey_file = Path(survey_path)

    ensure_data_dir(web_file.parent)
    ensure_data_dir(survey_file.parent)

    if not web_file.exists():
        generate_sample_web_reviews(web_file, n=DEFAULT_SAMPLE_SIZE)
    if not survey_file.exists():
        generate_sample_surveys(survey_file, n=DEFAULT_SAMPLE_SIZE)

    return web_file, survey_file

