from pathlib import Path
import random

import numpy as np


PROMPT_VERSION = "v1.0"
RANDOM_SEED = 42

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "hotel_feedback.sqlite"
WEB_SAMPLE_PATH = DATA_DIR / "web_reviews_sample.csv"
SURVEY_SAMPLE_PATH = DATA_DIR / "internal_surveys_sample.csv"

LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0
LLM_TOP_P = 1
BATCH_SIZE = 10
MAX_TEXT_LENGTH = 500

VALID_SENTIMENTS = ["Positivo", "Neutral", "Negativo"]
VALID_TOPICS = [
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
]
VALID_SOURCE_TYPES = ["WEB", "SURVEY"]


def initialize_environment() -> None:
    """Inicializa semillas y rutas para ejecución determinista."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
