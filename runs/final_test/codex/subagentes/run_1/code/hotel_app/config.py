from pathlib import Path
import random

import numpy as np

PROMPT_VERSION = "v1.0"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "hotel_feedback.sqlite"
WEB_SAMPLE_PATH = DATA_DIR / "web_reviews_sample.csv"
SURVEY_SAMPLE_PATH = DATA_DIR / "internal_surveys_sample.csv"

random.seed(42)
np.random.seed(42)

MODEL_NAME = "gpt-4o-mini"
TEMPERATURE = 0
TOP_P = 1
BATCH_SIZE = 10
MAX_TEXT_CHARS = 500
