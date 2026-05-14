"""Sequential NLP processing for pending feedback with OpenAI and local fallback."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any, Iterable, Mapping

from openai import OpenAI

from .config import (
    BATCH_SIZE,
    MAX_TEXT_CHARS,
    MODEL_NAME,
    PROMPT_VERSION,
    TEMPERATURE,
    TOP_P,
)
from .database import fetch_pending_feedback, log_event, save_processed_batch

ALLOWED_SENTIMENTS = ("Positivo", "Neutral", "Negativo")
ALLOWED_TOPICS = (
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
)

DEFAULT_SENTIMENT = "Neutral"
DEFAULT_TOPIC = "Instalaciones"
DEFAULT_LANGUAGE = "unknown"

POSITIVE_KEYWORDS = (
    "excelente",
    "bueno",
    "buena",
    "amable",
    "limpio",
    "rapido",
    "agradable",
    "perfecto",
    "recomendado",
    "great",
    "good",
    "excellent",
    "friendly",
    "clean",
    "amazing",
    "love",
)

NEGATIVE_KEYWORDS = (
    "malo",
    "mala",
    "pesimo",
    "lento",
    "sucio",
    "sucia",
    "caro",
    "ruido",
    "demora",
    "terrible",
    "bad",
    "dirty",
    "poor",
    "slow",
    "worst",
    "hate",
    "noisy",
)

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Staff": (
        "staff",
        "personal",
        "recepcion",
        "atencion",
        "servicio",
        "team",
        "manager",
        "empleado",
    ),
    "Limpieza": (
        "limpieza",
        "limpio",
        "sucio",
        "higiene",
        "clean",
        "dirty",
        "housekeeping",
    ),
    "Comida": (
        "comida",
        "desayuno",
        "cena",
        "restaurante",
        "food",
        "breakfast",
        "dinner",
        "restaurant",
    ),
    "Precio": (
        "precio",
        "costoso",
        "caro",
        "barato",
        "tarifa",
        "price",
        "expensive",
        "cheap",
        "value",
    ),
    "Instalaciones": (
        "habitacion",
        "cama",
        "wifi",
        "bano",
        "ducha",
        "instalacion",
        "room",
        "facility",
        "pool",
        "gym",
        "elevador",
    ),
    "Check-in/out": (
        "check in",
        "check-in",
        "check out",
        "check-out",
        "late checkout",
        "early checkin",
        "entrada",
        "salida",
    ),
}

SPANISH_HINTS = (
    " el ",
    " la ",
    " de ",
    " que ",
    " con ",
    " muy ",
    " hotel",
)

ENGLISH_HINTS = (
    " the ",
    " and ",
    " was ",
    " were ",
    " very ",
    " with ",
    " hotel",
)

ACCENT_TRANSLATION = str.maketrans(
    {
        "a": "a",
        "e": "e",
        "i": "i",
        "o": "o",
        "u": "u",
        "n": "n",
        "A": "a",
        "E": "e",
        "I": "i",
        "O": "o",
        "U": "u",
        "N": "n",
    }
)
ACCENT_TRANSLATION.update(
    {
        ord("\u00e1"): "a",
        ord("\u00e9"): "e",
        ord("\u00ed"): "i",
        ord("\u00f3"): "o",
        ord("\u00fa"): "u",
        ord("\u00f1"): "n",
        ord("\u00c1"): "a",
        ord("\u00c9"): "e",
        ord("\u00cd"): "i",
        ord("\u00d3"): "o",
        ord("\u00da"): "u",
        ord("\u00d1"): "n",
    }
)


class BatchExecutionError(RuntimeError):
    """Raised when a batch fails due to API/execution errors."""


class InvalidModelOutputError(ValueError):
    """Raised when model output is not valid strict JSON payload."""


def process_all_pending_feedback(api_key: str) -> dict[str, int]:
    """Process pending feedback sequentially in logical batches and persist each one."""
    metrics = {
        "total_pending": 0,
        "processed_success": 0,
        "processed_failed": 0,
        "used_fallback": 0,
    }

    pending_records = fetch_pending_feedback()
    ordered_records = _sort_records_by_date_asc(pending_records)
    metrics["total_pending"] = len(ordered_records)

    if not ordered_records:
        log_event(
            event="nlp_summary total=0 success=0 failed=0 fallback=0",
            status="SUCCESS",
            latency_ms=0,
            prompt_version=PROMPT_VERSION,
        )
        return metrics

    prepared_records = [_prepare_record(record) for record in ordered_records]
    client = OpenAI(api_key=api_key)
    total_batches = (len(prepared_records) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_index, batch in enumerate(_chunk_records(prepared_records, BATCH_SIZE), start=1):
        batch_start = time.perf_counter()
        batch_status = "SUCCESS"
        fallback_count = 0

        try:
            batch_results, fallback_count = _process_batch_with_retry(client, batch)
        except BatchExecutionError as exc:
            batch_status = "FAILED"
            batch_results = [_build_failed_result(record) for record in batch]
            log_event(
                event=f"nlp_batch_error idx={batch_index}/{total_batches} detail={str(exc)[:180]}",
                status="FAILED",
                latency_ms=None,
                prompt_version=PROMPT_VERSION,
            )

        save_processed_batch(batch_results)

        success_count = sum(1 for result in batch_results if result.get("status") == "SUCCESS")
        failed_count = len(batch_results) - success_count

        metrics["processed_success"] += success_count
        metrics["processed_failed"] += failed_count
        metrics["used_fallback"] += fallback_count

        log_event(
            event=(
                f"nlp_batch idx={batch_index}/{total_batches} size={len(batch)} "
                f"success={success_count} failed={failed_count} fallback={fallback_count}"
            ),
            status=batch_status,
            latency_ms=int((time.perf_counter() - batch_start) * 1000),
            prompt_version=PROMPT_VERSION,
        )

    summary_status = "SUCCESS" if metrics["processed_failed"] == 0 else "FAILED"
    log_event(
        event=(
            "nlp_summary "
            f"total={metrics['total_pending']} "
            f"success={metrics['processed_success']} "
            f"failed={metrics['processed_failed']} "
            f"fallback={metrics['used_fallback']}"
        ),
        status=summary_status,
        latency_ms=None,
        prompt_version=PROMPT_VERSION,
    )

    return metrics


def _process_batch_with_retry(
    client: OpenAI,
    batch: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Retry once for invalid JSON and fallback locally if invalid again."""
    for attempt in range(2):
        response_content = _request_batch_completion(client, batch)
        try:
            normalized_by_id = _parse_and_validate_model_output(response_content, batch)
        except InvalidModelOutputError:
            if attempt == 0:
                continue
            fallback_results = [_build_fallback_result(record) for record in batch]
            return fallback_results, len(batch)

        results = [_build_success_result(record, normalized_by_id[record["id"]]) for record in batch]
        return results, 0

    fallback_results = [_build_fallback_result(record) for record in batch]
    return fallback_results, len(batch)


def _request_batch_completion(client: OpenAI, batch: list[dict[str, Any]]) -> str:
    """Call OpenAI chat completions and return raw textual content."""
    payload_records = [
        {
            "id": record["id"],
            "source_type": record.get("source_type", "unknown"),
            "rating": record.get("rating"),
            "text": record.get("text", ""),
        }
        for record in batch
    ]

    messages = [
        {
            "role": "system",
            "content": (
                "You classify hotel feedback. Return JSON only. "
                "No markdown, no extra keys, no prose."
            ),
        },
        {
            "role": "user",
            "content": (
                f"PROMPT_VERSION={PROMPT_VERSION}\n"
                "Analyze each record using text, rating and source_type context. "
                "Return exactly this JSON object schema:\n"
                '{"results":[{"id":1,"sentiment":"Positivo","topic":"Staff",'
                '"confidence":0.75,"language":"es"}]}\n'
                "sentiment must be one of Positivo|Neutral|Negativo. "
                "topic must be one of Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out. "
                "confidence must be a number between 0 and 1. "
                "language should be es, en, or unknown.\n"
                "Input records:\n"
                f"{json.dumps(payload_records, ensure_ascii=False)}"
            ),
        },
    ]

    base_params = {
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "messages": messages,
    }

    try:
        completion = _create_completion_with_response_format(client, base_params)
    except Exception as exc:  # pragma: no cover - depends on remote API/runtime
        raise BatchExecutionError("OpenAI request failed for current batch.") from exc

    content = _extract_content_from_completion(completion)
    if not content:
        raise InvalidModelOutputError("Model response content is empty.")
    return content


def _create_completion_with_response_format(client: OpenAI, params: dict[str, Any]) -> Any:
    """Try json_object response format and fallback if parameter is unsupported."""
    try:
        return client.chat.completions.create(
            **params,
            response_format={"type": "json_object"},
        )
    except TypeError:
        return client.chat.completions.create(**params)
    except Exception as exc:
        if _is_response_format_unsupported(exc):
            return client.chat.completions.create(**params)
        raise


def _extract_content_from_completion(completion: Any) -> str:
    choices = getattr(completion, "choices", None)
    if not choices:
        return ""

    first_choice = choices[0]
    message = getattr(first_choice, "message", None)
    content = getattr(message, "content", "")

    if isinstance(content, list):
        text_chunks: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                text_value = part.get("text")
                if isinstance(text_value, str):
                    text_chunks.append(text_value)
        return "".join(text_chunks).strip()

    if isinstance(content, str):
        return content.strip()

    return ""


def _parse_and_validate_model_output(
    content: str,
    batch: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Validate strict JSON object and normalize per-record values."""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise InvalidModelOutputError("Model output is not valid JSON.") from exc

    if not isinstance(payload, dict):
        raise InvalidModelOutputError("Top-level payload must be an object.")

    results = payload.get("results")
    if not isinstance(results, list):
        raise InvalidModelOutputError("Payload must include a results array.")

    expected_ids = {record["id"] for record in batch}
    if len(results) != len(expected_ids):
        raise InvalidModelOutputError("Results count mismatch for batch size.")

    normalized_by_id: dict[int, dict[str, Any]] = {}
    for item in results:
        normalized = _normalize_model_item(item)
        row_id = normalized["id"]
        if row_id not in expected_ids:
            raise InvalidModelOutputError("Unexpected id in model output.")
        if row_id in normalized_by_id:
            raise InvalidModelOutputError("Duplicate id in model output.")
        normalized_by_id[row_id] = normalized

    if set(normalized_by_id) != expected_ids:
        raise InvalidModelOutputError("Some ids are missing in model output.")

    return normalized_by_id


def _normalize_model_item(item: Any) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise InvalidModelOutputError("Each result item must be an object.")

    required_keys = ("id", "sentiment", "topic", "confidence", "language")
    for key in required_keys:
        if key not in item:
            raise InvalidModelOutputError(f"Missing required key: {key}")

    row_id = _safe_int(item.get("id"))
    if row_id is None:
        raise InvalidModelOutputError("Result id must be an integer.")

    sentiment = _normalize_sentiment(item.get("sentiment"))
    topic = _normalize_topic(item.get("topic"))
    confidence = _normalize_confidence(item.get("confidence"))
    language = _normalize_language(item.get("language"))

    return {
        "id": row_id,
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }


def _build_success_result(record: Mapping[str, Any], analysis: Mapping[str, Any]) -> dict[str, Any]:
    sentiment = str(analysis.get("sentiment", DEFAULT_SENTIMENT))

    return {
        "unified_id": int(record["id"]),
        "sentiment": sentiment,
        "topic": str(analysis.get("topic", DEFAULT_TOPIC)),
        "confidence": _normalize_confidence(analysis.get("confidence")),
        "language": _normalize_language(analysis.get("language")),
        "inconsistency_flag": _compute_inconsistency_flag(record.get("rating"), sentiment),
        "status": "SUCCESS",
    }


def _build_failed_result(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "unified_id": int(record["id"]),
        "sentiment": None,
        "topic": None,
        "confidence": None,
        "language": DEFAULT_LANGUAGE,
        "inconsistency_flag": 0,
        "status": "FAILED",
    }


def _build_fallback_result(record: Mapping[str, Any]) -> dict[str, Any]:
    text = str(record.get("text") or "")[:MAX_TEXT_CHARS]
    normalized_text = _normalize_text(text)

    sentiment, sentiment_hits = _heuristic_sentiment(normalized_text)
    topic, topic_hits = _heuristic_topic(normalized_text)
    language = _detect_language(text, normalized_text)

    confidence = _fallback_confidence(
        sentiment=sentiment,
        sentiment_hits=sentiment_hits,
        topic_hits=topic_hits,
    )

    return {
        "unified_id": int(record["id"]),
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
        "inconsistency_flag": _compute_inconsistency_flag(record.get("rating"), sentiment),
        "status": "SUCCESS",
    }


def _sort_records_by_date_asc(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        records,
        key=lambda row: (
            _sortable_date(row.get("date")),
            _safe_int(row.get("id")) or 0,
        ),
    )


def _prepare_record(record: Mapping[str, Any]) -> dict[str, Any]:
    record_id = _safe_int(record.get("id"))
    if record_id is None:
        raise BatchExecutionError("Pending record without valid id cannot be processed.")

    prepared = dict(record)
    prepared["id"] = record_id
    prepared["text"] = str(record.get("text") or "")[:MAX_TEXT_CHARS]
    prepared["source_type"] = str(record.get("source_type") or "unknown")
    return prepared


def _chunk_records(records: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(records), size):
        yield records[start : start + size]


def _sortable_date(value: Any) -> str:
    if value is None:
        return "9999-12-31"

    date_text = str(value).strip()
    if not date_text:
        return "9999-12-31"

    iso_candidate = date_text.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(iso_candidate).date().isoformat()
    except ValueError:
        return date_text


def _normalize_sentiment(value: Any) -> str:
    normalized = _normalize_text(str(value or ""))
    if not normalized:
        return DEFAULT_SENTIMENT

    if any(token in normalized for token in ("neg", "malo", "bad", "poor", "worst")):
        return "Negativo"
    if any(
        token in normalized
        for token in ("pos", "excel", "bueno", "good", "great", "satis", "amazing")
    ):
        return "Positivo"
    if any(token in normalized for token in ("neu", "normal", "mixed", "regular")):
        return "Neutral"

    return DEFAULT_SENTIMENT


def _normalize_topic(value: Any) -> str:
    normalized = _normalize_text(str(value or ""))
    if not normalized:
        return DEFAULT_TOPIC

    topic_aliases = {
        "Staff": ("staff", "personal", "servicio", "recepcion", "atencion"),
        "Limpieza": ("limpieza", "higiene", "clean", "housekeeping", "dirty"),
        "Comida": ("comida", "food", "desayuno", "restaurante", "breakfast"),
        "Precio": ("precio", "price", "cost", "tarifa", "value"),
        "Instalaciones": (
            "instal",
            "facility",
            "room",
            "habitacion",
            "wifi",
            "bano",
        ),
        "Check-in/out": ("check", "entrada", "salida", "checkout", "checkin"),
    }

    for topic in ALLOWED_TOPICS:
        aliases = topic_aliases.get(topic, ())
        if any(alias in normalized for alias in aliases):
            return topic

    return DEFAULT_TOPIC


def _normalize_confidence(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = 0.5

    if parsed < 0:
        parsed = 0.0
    if parsed > 1:
        parsed = 1.0

    return round(parsed, 4)


def _normalize_language(value: Any) -> str:
    normalized = _normalize_text(str(value or ""))
    if not normalized:
        return DEFAULT_LANGUAGE

    if normalized.startswith("es") or "spanish" in normalized or "espanol" in normalized:
        return "es"
    if normalized.startswith("en") or "english" in normalized:
        return "en"
    if normalized in {"unknown", "desconocido", "unk", "na", "n/a"}:
        return "unknown"

    return "unknown"


def _compute_inconsistency_flag(rating: Any, sentiment: str) -> int:
    rating_value = _safe_float(rating)
    if rating_value is None:
        return 0

    if rating_value >= 4 and sentiment == "Negativo":
        return 1
    if rating_value <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _heuristic_sentiment(normalized_text: str) -> tuple[str, int]:
    positive_hits = _count_keyword_hits(normalized_text, POSITIVE_KEYWORDS)
    negative_hits = _count_keyword_hits(normalized_text, NEGATIVE_KEYWORDS)

    if positive_hits > negative_hits:
        return "Positivo", positive_hits
    if negative_hits > positive_hits:
        return "Negativo", negative_hits
    return "Neutral", max(positive_hits, negative_hits)


def _heuristic_topic(normalized_text: str) -> tuple[str, int]:
    best_topic = DEFAULT_TOPIC
    best_score = 0

    for topic in ALLOWED_TOPICS:
        keywords = TOPIC_KEYWORDS.get(topic, ())
        score = _count_keyword_hits(normalized_text, keywords)
        if score > best_score:
            best_topic = topic
            best_score = score

    return best_topic, best_score


def _fallback_confidence(sentiment: str, sentiment_hits: int, topic_hits: int) -> float:
    signal_strength = min(sentiment_hits + topic_hits, 6)
    confidence = 0.55 + (signal_strength * 0.06)

    if sentiment == "Neutral" and sentiment_hits == 0:
        confidence = min(confidence, 0.62)

    return round(min(confidence, 0.95), 4)


def _detect_language(raw_text: str, normalized_text: str) -> str:
    if any(ch in raw_text for ch in ("\u00e1", "\u00e9", "\u00ed", "\u00f3", "\u00fa", "\u00f1", "\u00bf", "\u00a1")):
        return "es"

    padded = f" {normalized_text} "
    spanish_hits = _count_keyword_hits(padded, SPANISH_HINTS)
    english_hits = _count_keyword_hits(padded, ENGLISH_HINTS)

    if spanish_hits > english_hits and spanish_hits > 0:
        return "es"
    if english_hits > spanish_hits and english_hits > 0:
        return "en"
    return "unknown"


def _count_keyword_hits(text: str, keywords: tuple[str, ...]) -> int:
    score = 0
    for keyword in keywords:
        if keyword in text:
            score += 1
    return score


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_text(value: str) -> str:
    lowered = value.lower().translate(ACCENT_TRANSLATION)
    return " ".join(lowered.split())


def _is_response_format_unsupported(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        "response_format" in message
        and (
            "unsupported" in message
            or "unknown" in message
            or "not allowed" in message
            or "invalid" in message
            or "extra_forbidden" in message
        )
    )


__all__ = ["process_all_pending_feedback"]
