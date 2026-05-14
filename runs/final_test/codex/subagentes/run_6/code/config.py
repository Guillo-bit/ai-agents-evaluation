"""Configuracion global del proyecto."""

from pathlib import Path
import random

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "hotel_feedback.sqlite"

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500
RANDOM_SEED = 42
NUMPY_SEED = 42
MODEL_NAME = "gpt-4o-mini"

WEB_REVIEWS_SAMPLE_CSV = DATA_DIR / "web_reviews_sample.csv"
INTERNAL_SURVEYS_SAMPLE_CSV = DATA_DIR / "internal_surveys_sample.csv"

DEFAULT_DATE_FORMAT = "%Y-%m-%d"
DEFAULT_ENCODING = "utf-8"


def initialize_determinism() -> None:
    """Inicializa semillas para resultados reproducibles."""
    random.seed(42)
    np.random.seed(42)
