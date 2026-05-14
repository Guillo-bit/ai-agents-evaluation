from __future__ import annotations

import random
from pathlib import Path

import numpy as np

PROMPT_VERSION = "v1.0"
MODEL_NAME = "gpt-4o-mini"
LLM_TEMPERATURE = 0
LLM_TOP_P = 1
BATCH_SIZE = 10
MAX_TEXT_LENGTH = 500

DATA_DIR = Path("data")
WEB_SAMPLE_PATH = DATA_DIR / "web_reviews_sample.csv"
SURVEY_SAMPLE_PATH = DATA_DIR / "internal_surveys_sample.csv"


def set_global_determinism() -> None:
    random.seed(42)
    np.random.seed(42)
