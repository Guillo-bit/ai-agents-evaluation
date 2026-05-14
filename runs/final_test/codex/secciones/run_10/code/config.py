"""Configuración global de la aplicación."""

from pathlib import Path
import random
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "hotel_feedback.sqlite"

PROMPT_VERSION = "v1.0"

LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0
LLM_TOP_P = 1
BATCH_SIZE = 10
MAX_TEXT_CHARS = 500

SOURCE_TYPES = ("WEB", "SURVEY")
ALLOWED_SENTIMENTS = ("Positivo", "Neutral", "Negativo")
ALLOWED_TOPICS = (
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
)


def initialize_determinism() -> None:
    """Inicializa semillas para ejecuciones reproducibles."""
    random.seed(42)
    np.random.seed(42)
