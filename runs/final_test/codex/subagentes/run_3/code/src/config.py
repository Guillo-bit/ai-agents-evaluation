"""Project configuration constants and filesystem paths."""

from pathlib import Path

PROMPT_VERSION = "v1.0"
RANDOM_SEED = 42
MAX_TEXT_LENGTH = 500
BATCH_SIZE = 10
MAX_PENDING_TO_PROCESS = 5000
OPENAI_MODEL = "gpt-4o-mini"
OPENAI_TEMPERATURE = 0
OPENAI_TOP_P = 1

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "app.sqlite"
SAMPLE_WEB_PATH = DATA_DIR / "web_reviews_sample.csv"
SAMPLE_SURVEY_PATH = DATA_DIR / "internal_surveys_sample.csv"
REPORTS_DIR = BASE_DIR / "reports"


def ensure_base_dirs() -> None:
    """Create base data and reports directories when missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
