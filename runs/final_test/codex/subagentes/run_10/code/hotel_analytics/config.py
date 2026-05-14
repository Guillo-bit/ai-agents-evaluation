"""Project configuration constants."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np


PROMPT_VERSION = "v1.0"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = str(PROJECT_ROOT / "hotel_feedback.sqlite")
DATA_DIR = "data"
BATCH_SIZE = 10
MAX_TEXT_LENGTH = 500
RANDOM_SEED = 42
MODELO_LLM = "gpt-4o-mini"
ALLOWED_SENTIMENTS = ("Positivo", "Neutral", "Negativo")
ALLOWED_TOPICS = (
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
)


def ensure_determinism() -> None:
    """Set deterministic seeds used by the app."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
