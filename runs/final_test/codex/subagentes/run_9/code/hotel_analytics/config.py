"""Configuración global y utilidades de inicialización del proyecto."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np

PROMPT_VERSION = "v1.0"
DEFAULT_SEED = 42

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "hotel_feedback.sqlite"
WEB_REVIEWS_SAMPLE_PATH = DATA_DIR / "web_reviews_sample.csv"
INTERNAL_SURVEYS_SAMPLE_PATH = DATA_DIR / "internal_surveys_sample.csv"

SENTIMENT_OPTIONS = ("Positivo", "Neutral", "Negativo")
TOPIC_OPTIONS = (
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
)


def initialize_seeds(seed: int = DEFAULT_SEED) -> None:
    """Inicializa semillas para garantizar resultados deterministas."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_data_dir() -> Path:
    """Crea la carpeta de datos si no existe y retorna su ruta."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


initialize_seeds()
ensure_data_dir()
