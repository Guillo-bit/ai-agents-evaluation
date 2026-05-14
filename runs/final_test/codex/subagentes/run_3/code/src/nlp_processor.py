"""Sequential NLP processing with OpenAI and local fallback."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from openai import OpenAI

from .config import (
    BATCH_SIZE,
    MAX_TEXT_LENGTH,
    OPENAI_MODEL,
    OPENAI_TEMPERATURE,
    OPENAI_TOP_P,
    PROMPT_VERSION,
)
from .database import get_connection, log_event

_ALLOWED_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
_ALLOWED_TOPICS = {
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
}
_REQUIRED_KEYS = {"sentiment", "topic", "confidence", "language"}

_POSITIVE_KEYWORDS = {
    "excelente",
    "amable",
    "limpio",
    "comod",
    "perfect",
    "great",
    "good",
    "friendly",
    "recomend",
    "bueno",
    "genial",
}
_NEGATIVE_KEYWORDS = {
    "pesimo",
    "sucio",
    "ruido",
    "lento",
    "malo",
    "mal",
    "dirty",
    "bad",
    "terrible",
    "frustr",
    "deficiente",
    "problema",
}

_TOPIC_KEYWORDS = {
    "Staff": [
        "staff",
        "personal",
        "servicio",
        "atencion",
        "recepcion",
        "team",
        "trato",
    ],
    "Limpieza": ["limpieza", "sucio", "dirty", "clean", "bano", "olor", "moho"],
    "Comida": ["comida", "desayuno", "cena", "restaurante", "food", "breakfast"],
    "Precio": ["precio", "caro", "barato", "cheap", "value", "cost"],
    "Instalaciones": [
        "habitacion",
        "cuarto",
        "instalaciones",
        "wifi",
        "internet",
        "cama",
        "aire",
        "room",
    ],
    "Check-in/out": [
        "check-in",
        "check in",
        "check-out",
        "check out",
        "llegada",
        "salida",
        "registro",
    ],
}


def get_pending_feedback(limit: int | None = None) -> list[dict]:
    """Return non-processed feedback ordered by date ascending."""
    query = """
        SELECT
            uf.id AS unified_id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL
        ORDER BY uf.date ASC, uf.id ASC
    """
    params: list[Any] = []

    if limit is not None:
        if limit <= 0:
            return []
        query += " LIMIT ?"
        params.append(limit)

    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
    finally:
        connection.close()

    pending: list[dict] = []
    for row in rows:
        pending.append(
            {
                "unified_id": row["unified_id"],
                "text": _truncate_text(row["text"]),
                "rating": row["rating"],
                "date": row["date"],
                "source_name": row["source_name"],
                "source_type": row["source_type"],
            }
        )
    return pending


def process_pending_feedback(api_key: str) -> dict:
    """Process all pending feedback sequentially in BATCH_SIZE chunks."""
    counters = {"processed": 0, "success": 0, "failed": 0, "fallback_used": 0}
    pending = get_pending_feedback()
    started_at = time.perf_counter()

    log_event(event="nlp_processing_start", status="STARTED", prompt_version=PROMPT_VERSION)

    if not pending:
        total_latency_ms = (time.perf_counter() - started_at) * 1000.0
        log_event(
            event="nlp_processing_end",
            status="SUCCESS",
            latency_ms=total_latency_ms,
            prompt_version=PROMPT_VERSION,
        )
        return counters

    client = OpenAI(api_key=api_key)
    for batch_index, start in enumerate(range(0, len(pending), BATCH_SIZE), start=1):
        batch = pending[start : start + BATCH_SIZE]
        batch_started = time.perf_counter()
        batch_results: list[dict] = []
        batch_failed = False

        try:
            for record in batch:
                analysis, used_fallback = _analyze_record(client, record)
                inconsistency_flag = _compute_inconsistency_flag(
                    record.get("rating"), analysis["sentiment"]
                )
                batch_results.append(
                    {
                        "unified_id": record["unified_id"],
                        "sentiment": analysis["sentiment"],
                        "topic": analysis["topic"],
                        "confidence": analysis["confidence"],
                        "inconsistency_flag": inconsistency_flag,
                        "status": "SUCCESS",
                    }
                )
                if used_fallback:
                    counters["fallback_used"] += 1
        except Exception:
            batch_failed = True
            batch_results = [
                {
                    "unified_id": record["unified_id"],
                    "sentiment": None,
                    "topic": None,
                    "confidence": None,
                    "inconsistency_flag": None,
                    "status": "FAILED",
                }
                for record in batch
            ]

        persisted = _persist_batch_results(batch_results)
        counters["processed"] += persisted["processed"]
        counters["success"] += persisted["success"]
        counters["failed"] += persisted["failed"]

        batch_latency_ms = (time.perf_counter() - batch_started) * 1000.0
        log_event(
            event=f"nlp_batch_{batch_index}",
            status="FAILED" if batch_failed else "SUCCESS",
            latency_ms=batch_latency_ms,
            prompt_version=PROMPT_VERSION,
        )

    total_latency_ms = (time.perf_counter() - started_at) * 1000.0
    final_status = "FAILED" if counters["failed"] > 0 else "SUCCESS"
    log_event(
        event="nlp_processing_end",
        status=final_status,
        latency_ms=total_latency_ms,
        prompt_version=PROMPT_VERSION,
    )
    return counters


def _analyze_record(client: OpenAI, record: dict) -> tuple[dict, bool]:
    """Analyze a record via OpenAI; retry once on JSON validation failure."""
    text = _truncate_text(record.get("text"))
    source_type = str(record.get("source_type") or "UNKNOWN")

    for attempt in range(2):
        try:
            response_text = _call_openai_for_record(client, text=text, source_type=source_type)
            parsed = json.loads(response_text)
            return _validate_analysis_json(parsed), False
        except (json.JSONDecodeError, ValueError):
            if attempt == 1:
                return _local_keyword_fallback(text), True

    return _local_keyword_fallback(text), True


def _call_openai_for_record(client: OpenAI, text: str, source_type: str) -> str:
    """Call OpenAI chat completions for a single feedback record."""
    system_prompt = (
        "You classify hospitality feedback. "
        "Return only a JSON object with exactly these keys: "
        "sentiment, topic, confidence, language. "
        "Allowed sentiment: Positivo, Neutral, Negativo. "
        "Allowed topic: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out. "
        "confidence must be a number between 0.0 and 1.0. "
        "language must be lowercase like es, en, fr."
    )

    user_prompt = (
        f"prompt_version={PROMPT_VERSION}\n"
        f"source_type={source_type}\n"
        f"text={_truncate_text(text)}"
    )

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=OPENAI_TEMPERATURE,
        top_p=OPENAI_TOP_P,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty model response content.")
    return content.strip()


def _validate_analysis_json(payload: Any) -> dict:
    """Validate strict JSON structure and value constraints."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object.")

    keys = set(payload.keys())
    if keys != _REQUIRED_KEYS:
        raise ValueError("Payload keys do not match strict schema.")

    sentiment = payload.get("sentiment")
    topic = payload.get("topic")
    confidence = payload.get("confidence")
    language = payload.get("language")

    if not isinstance(sentiment, str) or sentiment not in _ALLOWED_SENTIMENTS:
        raise ValueError("Invalid sentiment value.")

    if not isinstance(topic, str) or topic not in _ALLOWED_TOPICS:
        raise ValueError("Invalid topic value.")

    try:
        confidence_value = float(confidence)
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid confidence value.") from error

    if not 0.0 <= confidence_value <= 1.0:
        raise ValueError("Confidence out of range.")

    if not isinstance(language, str):
        raise ValueError("Invalid language value.")
    language_value = language.strip().lower()
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z]{2,3})?", language_value):
        raise ValueError("Language must be lowercase code such as es/en/fr.")

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence_value,
        "language": language_value,
    }


def _local_keyword_fallback(text: str) -> dict:
    """Local keyword fallback used after two JSON validation failures."""
    normalized_text = (text or "").lower()
    pos_hits = sum(1 for keyword in _POSITIVE_KEYWORDS if keyword in normalized_text)
    neg_hits = sum(1 for keyword in _NEGATIVE_KEYWORDS if keyword in normalized_text)

    if pos_hits > neg_hits:
        sentiment = "Positivo"
    elif neg_hits > pos_hits:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic = _detect_topic(normalized_text)
    language = _detect_language(normalized_text)

    score_gap = abs(pos_hits - neg_hits)
    if score_gap >= 2:
        confidence = 0.85
    elif score_gap == 1:
        confidence = 0.7
    else:
        confidence = 0.55

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }


def _detect_topic(text: str) -> str:
    """Infer topic from keyword overlap."""
    best_topic = "Instalaciones"
    best_score = -1

    for topic, keywords in _TOPIC_KEYWORDS.items():
        score = sum(1 for keyword in keywords if keyword in text)
        if score > best_score:
            best_score = score
            best_topic = topic

    return best_topic


def _detect_language(text: str) -> str:
    """Naive language detection for fallback path."""
    if re.search(r"\b(the|and|room|staff|service)\b", text):
        return "en"
    if re.search(r"\b(le|les|et|chambre|service)\b", text):
        return "fr"
    if re.search(r"\b(el|la|los|muy|pero|habitacion|servicio)\b", text):
        return "es"
    return "es"


def _compute_inconsistency_flag(rating: Any, sentiment: str) -> int:
    """Return 1 when rating and sentiment are inconsistent."""
    try:
        rating_value = float(rating)
    except (TypeError, ValueError):
        return 0

    if rating_value >= 4 and sentiment == "Negativo":
        return 1
    if rating_value <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _persist_batch_results(batch_results: list[dict]) -> dict:
    """Persist one batch atomically and avoid duplicate unified_id inserts."""
    if not batch_results:
        return {"processed": 0, "success": 0, "failed": 0}

    connection = get_connection()
    success = 0
    failed = 0

    try:
        cursor = connection.cursor()
        for row in batch_results:
            cursor.execute(
                """
                INSERT INTO processed_analysis
                    (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
                SELECT ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM processed_analysis WHERE unified_id = ?
                )
                """,
                (
                    row["unified_id"],
                    row["sentiment"],
                    row["topic"],
                    row["confidence"],
                    row["inconsistency_flag"],
                    row["status"],
                    row["unified_id"],
                ),
            )
            if cursor.rowcount > 0:
                if row["status"] == "SUCCESS":
                    success += 1
                else:
                    failed += 1
        connection.commit()
    finally:
        connection.close()

    return {"processed": success + failed, "success": success, "failed": failed}


def _truncate_text(value: Any) -> str:
    """Truncate text payloads to MAX_TEXT_LENGTH."""
    if value is None:
        return ""
    return str(value).strip()[:MAX_TEXT_LENGTH]
