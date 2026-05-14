"""Central configuration for paths, model settings, and reproducibility."""

from __future__ import annotations

import random

import numpy as np

PROMPT_VERSION = "v1.0"
RANDOM_SEED = 42

DATA_DIR = "data"
DB_PATH = "data/app.sqlite"

MODEL_NAME = "gpt-4o-mini"
TEMPERATURE = 0
TOP_P = 1
BATCH_SIZE = 10
MAX_TEXT_CHARS = 500


def set_deterministic_seeds() -> None:
    """Set deterministic seeds for pseudo-random generators."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)


def set_global_determinism() -> None:
    """Alias for deterministic setup used across modules."""
    set_deterministic_seeds()
