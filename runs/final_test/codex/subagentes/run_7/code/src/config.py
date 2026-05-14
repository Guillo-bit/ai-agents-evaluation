"""Configuracion base del proyecto."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

SEED = 42
PROMPT_VERSION = "v1.0"

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_DATA = RUTA_BASE / "data"
RUTA_SQLITE = RUTA_BASE / "hotel_feedback.sqlite"


def aplicar_determinismo() -> None:
    """Fija semillas para ejecucion determinista."""
    random.seed(SEED)
    np.random.seed(SEED)


def asegurar_directorio_data() -> Path:
    """Crea data/ si no existe y retorna su ruta."""
    RUTA_DATA.mkdir(parents=True, exist_ok=True)
    return RUTA_DATA


def inicializar_entorno() -> None:
    """Inicializacion minima de entorno del proyecto."""
    aplicar_determinismo()
    asegurar_directorio_data()


inicializar_entorno()
