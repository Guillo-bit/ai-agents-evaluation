"""Sequential NLP processor for pending unified feedback records."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from typing import Any

import pandas as pd
from openai import OpenAI

from core.database import get_pending_feedback, log_event, save_processed_batch

PROMPT_VERSION = "v1.0"
MODEL_NAME = "gpt-4o-mini"
BATCH_SIZE_DEFAULT = 10
MAX_CHARS = 500

ALLOWED_SENTIMENTS = ("Positivo", "Neutral", "Negativo")
ALLOWED_TOPICS = (
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
)
FALLBACK_CONFIDENCE = 0.35

_REQUIRED_JSON_KEYS = {"sentiment", "topic", "confidence", "language"}
_JSON_BLOCK_PATTERN = re.compile(r"\{.*\}", re.DOTALL)

_POSITIVE_WORDS = (
    "excelente",
    "impecable",
    "amable",
    "amables",
    "cordial",
    "cordiales",
    "bueno",
    "buena",
    "buen",
    "repetiria",
    "volveria",
    "comod",
    "satisfecho",
    "satisfecha",
    "limpio",
    "limpia",
    "great",
    "excellent",
    "clean",
    "comfortable",
    "friendly",
)
_NEGATIVE_WORDS = (
    "malo",
    "mala",
    "sucio",
    "sucia",
    "ruido",
    "fallo",
    "frustr",
    "espera",
    "lento",
    "lenta",
    "no funcion",
    "cucarach",
    "moho",
    "horrible",
    "terrible",
    "bad",
    "dirty",
    "slow",
    "noise",
    "broken",
    "smell",
)
_TOPIC_KEYWORDS = {
    "Staff": (
        "staff",
        "personal",
        "equipo",
        "atencion",
        "servicio",
        "trato",
        "recepcionista",
    ),
    "Limpieza": (
        "limpieza",
        "sucio",
        "sucia",
        "suciedad",
        "moho",
        "higiene",
        "cucarach",
        "olor",
    ),
    "Comida": (
        "desayuno",
        "comida",
        "restaurante",
        "buffet",
        "cena",
        "almuerzo",
    ),
    "Precio": (
        "precio",
        "caro",
        "barato",
        "costo",
        "coste",
        "calidad-precio",
        "value",
        "price",
    ),
    "Instalaciones": (
        "habitacion",
        "cuarto",
        "cama",
        "wifi",
        "ducha",
        "ascensor",
        "bano",
        "aire acondicionado",
        "instalacion",
    ),
    "Check-in/out": (
        "check-in",
        "check in",
        "check-out",
        "check out",
        "recepcion",
        "llegada",
        "salida",
    ),
}
_SPANISH_MARKERS = (
    " el ",
    " la ",
    " de ",
    " y ",
    " pero ",
    " que ",
    " muy ",
    " fue ",
    " estuvo ",
)
_ENGLISH_MARKERS = (
    " the ",
    " and ",
    " but ",
    " was ",
    " were ",
    " very ",
    " room ",
    " staff ",
)

LOGGER = logging.getLogger(__name__)


def analyze_pending_feedback(api_key: str, batch_size: int = BATCH_SIZE_DEFAULT) -> dict[str, int]:
    """Analyze pending feedback rows and persist per batch."""
    summary = {
        "total_pending": 0,
        "processed_success": 0,
        "processed_failed": 0,
        "used_fallback": 0,
    }

    pending_df = get_pending_feedback()
    if pending_df.empty:
        return summary

    pending_df = _sort_pending_feedback(pending_df)
    summary["total_pending"] = int(len(pending_df.index))

    client = OpenAI(api_key=api_key)
    effective_batch_size = batch_size if batch_size > 0 else BATCH_SIZE_DEFAULT

    for start in range(0, summary["total_pending"], effective_batch_size):
        batch_df = pending_df.iloc[start : start + effective_batch_size]
        batch_started_at = time.perf_counter()
        batch_status = "SUCCESS"

        try:
            batch_results, fallback_count = _process_batch(client, batch_df)
            save_processed_batch(batch_results)

            summary["processed_success"] += len(batch_results)
            summary["used_fallback"] += fallback_count
        except Exception:
            batch_status = "FAILED"
            LOGGER.exception("Unrecoverable batch failure on rows %s..%s", start, start + len(batch_df) - 1)

            failed_rows = _build_failed_batch_results(batch_df)
            save_processed_batch(failed_rows)
            summary["processed_failed"] += len(failed_rows)
        finally:
            latency_ms = (time.perf_counter() - batch_started_at) * 1000
            try:
                log_event(
                    event="batch_nlp_analysis",
                    latency_ms=latency_ms,
                    status=batch_status,
                    prompt_version=PROMPT_VERSION,
                )
            except Exception:
                LOGGER.exception("Failed to log batch event.")

    return summary


def _sort_pending_feedback(df: pd.DataFrame) -> pd.DataFrame:
    """Sort records by date ascending for deterministic processing."""
    sortable = df.copy()
    parsed_dates = pd.to_datetime(sortable["date"], errors="coerce")
    sortable = sortable.assign(_date_sort_key=parsed_dates)
    return sortable.sort_values(
        by=["_date_sort_key", "date", "id"], ascending=[True, True, True], kind="mergesort"
    ).drop(columns=["_date_sort_key"]).reset_index(drop=True)


def _process_batch(client: OpenAI, batch_df: pd.DataFrame) -> tuple[list[dict[str, Any]], int]:
    """Process one batch sequentially and return storage rows."""
    results: list[dict[str, Any]] = []
    fallback_count = 0

    for row in batch_df.itertuples(index=False):
        row_result, used_fallback = _process_single_record(client, row)
        results.append(row_result)
        if used_fallback:
            fallback_count += 1

    return results, fallback_count


def _process_single_record(client: OpenAI, row: Any) -> tuple[dict[str, Any], bool]:
    """Process one feedback row with retry and local fallback."""
    text = str(getattr(row, "text", "") or "")[:MAX_CHARS]
    source_type = str(getattr(row, "source_type", "") or "")
    rating = getattr(row, "rating", None)
    unified_id = int(getattr(row, "id"))

    model_result = _analyze_with_retry(client=client, text=text, source_type=source_type)
    used_fallback = model_result is None
    if model_result is None:
        model_result = _fallback_analysis(text)

    inconsistency_flag = _compute_inconsistency_flag(rating, model_result["sentiment"])
    status = "SUCCESS"

    return (
        {
            "unified_id": unified_id,
            "sentiment": model_result["sentiment"],
            "topic": model_result["topic"],
            "confidence": model_result["confidence"],
            "inconsistency_flag": inconsistency_flag,
            "status": status,
        },
        used_fallback,
    )


def _analyze_with_retry(client: OpenAI, text: str, source_type: str) -> dict[str, Any] | None:
    """Call model and validate JSON output with one retry."""
    for _ in range(2):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0,
                top_p=1,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Eres un clasificador de feedback hotelero. "
                            "Responde unicamente JSON valido, sin markdown ni texto adicional. "
                            "Debes incluir exactamente las llaves: sentiment, topic, confidence, language. "
                            "sentiment debe ser Positivo, Neutral o Negativo. "
                            "topic debe ser Staff, Limpieza, Comida, Precio, Instalaciones o Check-in/out. "
                            "confidence debe ser numero entre 0 y 1."
                        ),
                    },
                    {
                        "role": "user",
                        "content": _build_user_prompt(text=text, source_type=source_type),
                    },
                ],
            )
            content = _extract_content(response)
            validated = _parse_and_validate_response(content)
            if validated is not None:
                return validated
        except Exception:
            LOGGER.exception("Model call failed, attempting retry/fallback.")

    return None


def _build_user_prompt(text: str, source_type: str) -> str:
    """Build deterministic prompt including source type."""
    return (
        "Analiza el siguiente comentario de hotel.\n"
        f"source_type: {source_type}\n"
        f"text: {text}\n"
        "Retorna solo JSON con sentiment, topic, confidence, language."
    )


def _extract_content(response: Any) -> str:
    """Extract string content from a chat completion response."""
    if not getattr(response, "choices", None):
        return ""

    first_choice = response.choices[0]
    message = getattr(first_choice, "message", None)
    if message is None:
        return ""

    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
            else:
                text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts).strip()

    return ""


def _parse_and_validate_response(raw_content: str) -> dict[str, Any] | None:
    """Validate strict JSON schema and domains."""
    if not raw_content:
        return None

    parsed = _try_parse_json(raw_content)
    if parsed is None:
        return None

    if set(parsed.keys()) != _REQUIRED_JSON_KEYS:
        return None

    sentiment = _canonical_sentiment(parsed.get("sentiment"))
    if sentiment not in ALLOWED_SENTIMENTS:
        return None

    topic = _canonical_topic(parsed.get("topic"))
    if topic not in ALLOWED_TOPICS:
        return None

    confidence = _canonical_confidence(parsed.get("confidence"))
    if confidence is None:
        return None

    language = parsed.get("language")
    if not isinstance(language, str) or not language.strip():
        return None

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language.strip(),
    }


def _try_parse_json(raw_content: str) -> dict[str, Any] | None:
    """Parse raw model text as JSON object."""
    try:
        parsed = json.loads(raw_content)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _JSON_BLOCK_PATTERN.search(raw_content)
    if not match:
        return None

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None
    return parsed


def _canonical_sentiment(value: Any) -> str | None:
    """Normalize sentiment value to allowed label."""
    if not isinstance(value, str):
        return None

    normalized = value.strip().lower()
    mapping = {
        "positivo": "Positivo",
        "positive": "Positivo",
        "neutral": "Neutral",
        "negativo": "Negativo",
        "negative": "Negativo",
    }
    return mapping.get(normalized)


def _canonical_topic(value: Any) -> str | None:
    """Normalize topic to allowed taxonomy."""
    if not isinstance(value, str):
        return None

    normalized = value.strip().lower()
    mapping = {
        "staff": "Staff",
        "limpieza": "Limpieza",
        "comida": "Comida",
        "precio": "Precio",
        "instalaciones": "Instalaciones",
        "check-in/out": "Check-in/out",
        "check in/out": "Check-in/out",
        "check-in": "Check-in/out",
        "check-out": "Check-in/out",
        "check in": "Check-in/out",
        "check out": "Check-in/out",
    }
    return mapping.get(normalized)


def _canonical_confidence(value: Any) -> float | None:
    """Validate confidence value between 0 and 1."""
    if isinstance(value, bool) or value is None:
        return None

    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None

    if math.isnan(confidence) or confidence < 0 or confidence > 1:
        return None
    return confidence


def _fallback_analysis(text: str) -> dict[str, Any]:
    """Build deterministic local analysis result."""
    normalized = _normalize_text(text)
    return {
        "sentiment": _heuristic_sentiment(normalized),
        "topic": _heuristic_topic(normalized),
        "confidence": FALLBACK_CONFIDENCE,
        "language": _heuristic_language(normalized),
    }


def _normalize_text(text: str) -> str:
    """Normalize text for local heuristic checks."""
    lowered = text.lower()
    replacements = str.maketrans(
        {
            "á": "a",
            "é": "e",
            "í": "i",
            "ó": "o",
            "ú": "u",
            "ñ": "n",
        }
    )
    return f" {lowered.translate(replacements)} "


def _heuristic_sentiment(normalized_text: str) -> str:
    """Infer sentiment with keyword counts."""
    positive_hits = sum(normalized_text.count(word) for word in _POSITIVE_WORDS)
    negative_hits = sum(normalized_text.count(word) for word in _NEGATIVE_WORDS)

    if positive_hits > negative_hits:
        return "Positivo"
    if negative_hits > positive_hits:
        return "Negativo"
    return "Neutral"


def _heuristic_topic(normalized_text: str) -> str:
    """Infer topic from keyword density."""
    scores = {topic: 0 for topic in ALLOWED_TOPICS}
    for topic, keywords in _TOPIC_KEYWORDS.items():
        scores[topic] = sum(normalized_text.count(keyword) for keyword in keywords)

    best_topic = "Instalaciones"
    best_score = 0
    for topic in ALLOWED_TOPICS:
        score = scores.get(topic, 0)
        if score > best_score:
            best_score = score
            best_topic = topic
    return best_topic


def _heuristic_language(normalized_text: str) -> str:
    """Infer language as a short code."""
    spanish_score = sum(normalized_text.count(marker) for marker in _SPANISH_MARKERS)
    english_score = sum(normalized_text.count(marker) for marker in _ENGLISH_MARKERS)

    if english_score > spanish_score:
        return "en"
    return "es"


def _compute_inconsistency_flag(rating: Any, sentiment: str) -> int:
    """Compute rating/sentiment inconsistency rule."""
    try:
        rating_value = float(rating)
    except (TypeError, ValueError):
        return 0

    if math.isnan(rating_value):
        return 0

    if rating_value >= 4 and sentiment == "Negativo":
        return 1
    if rating_value <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _build_failed_batch_results(batch_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Create FAILED rows for all records in a batch."""
    failed_results: list[dict[str, Any]] = []
    for row in batch_df.itertuples(index=False):
        failed_results.append(
            {
                "unified_id": int(getattr(row, "id")),
                "sentiment": None,
                "topic": None,
                "confidence": None,
                "inconsistency_flag": 0,
                "status": "FAILED",
            }
        )
    return failed_results
