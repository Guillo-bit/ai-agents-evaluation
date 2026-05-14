"""NLP processing pipeline with OpenAI and local fallback."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any

from openai import OpenAI

from hotel_analytics.config import (
    ALLOWED_SENTIMENTS,
    ALLOWED_TOPICS,
    BATCH_SIZE,
    MAX_TEXT_LENGTH,
    MODELO_LLM,
)
from hotel_analytics.database import get_pending_feedback, log_event, save_processed_batch


def analyze_pending_feedback(api_key: str, db_path: str | None = None) -> dict[str, int | float]:
    """Process all pending feedback rows and persist analysis in batches."""
    started_at = time.perf_counter()
    log_event(
        event="nlp_processing_start",
        status="STARTED",
        latency_ms=None,
        db_path=db_path,
    )

    summary: dict[str, int | float] = {
        "total_pendientes": 0,
        "lotes": 0,
        "procesados": 0,
        "exitos": 0,
        "fallidos": 0,
        "con_fallback": 0,
        "duracion_ms": 0.0,
        "tasa_exito": 0.0,
    }

    try:
        pending_rows = get_pending_feedback(db_path=db_path)
        summary["total_pendientes"] = len(pending_rows)

        if not pending_rows:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            summary["duracion_ms"] = float(elapsed_ms)
            log_event(
                event="nlp_processing_end",
                status="SUCCESS",
                latency_ms=elapsed_ms,
                db_path=db_path,
            )
            return summary

        client = OpenAI(api_key=api_key.strip()) if api_key and api_key.strip() else None

        for batch_start in range(0, len(pending_rows), BATCH_SIZE):
            batch = pending_rows[batch_start : batch_start + BATCH_SIZE]
            summary["lotes"] += 1
            batch_started_at = time.perf_counter()
            processed_batch: list[dict[str, Any]] = []

            try:
                for row in batch:
                    processed_row, used_fallback = _process_single_record(
                        row=row,
                        client=client,
                    )
                    processed_batch.append(processed_row)
                    if used_fallback:
                        summary["con_fallback"] += 1

                save_processed_batch(processed_batch, db_path=db_path)
                batch_latency_ms = int((time.perf_counter() - batch_started_at) * 1000)
                log_event(
                    event="nlp_batch_end",
                    status="SUCCESS",
                    latency_ms=batch_latency_ms,
                    db_path=db_path,
                )
            except Exception:
                failed_rows = _build_failed_rows(batch)
                save_processed_batch(failed_rows, db_path=db_path)
                processed_batch = failed_rows
                batch_latency_ms = int((time.perf_counter() - batch_started_at) * 1000)
                log_event(
                    event="nlp_batch_error",
                    status="ERROR",
                    latency_ms=batch_latency_ms,
                    db_path=db_path,
                )

            for processed in processed_batch:
                summary["procesados"] += 1
                if processed.get("status") == "SUCCESS":
                    summary["exitos"] += 1
                else:
                    summary["fallidos"] += 1

        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        summary["duracion_ms"] = float(elapsed_ms)
        processed = int(summary["procesados"])
        if processed > 0:
            summary["tasa_exito"] = round((int(summary["exitos"]) / processed) * 100, 2)
        final_status = "SUCCESS" if int(summary["fallidos"]) == 0 else "ERROR"
        log_event(
            event="nlp_processing_end",
            status=final_status,
            latency_ms=elapsed_ms,
            db_path=db_path,
        )
        return summary
    except Exception:
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        summary["duracion_ms"] = float(elapsed_ms)
        log_event(
            event="nlp_processing_error",
            status="ERROR",
            latency_ms=elapsed_ms,
            db_path=db_path,
        )
        return summary


def _process_single_record(
    row: Mapping[str, Any],
    client: OpenAI | None,
) -> tuple[dict[str, Any], bool]:
    """Process one record with LLM and fallback on invalid JSON."""
    unified_id = int(row["id"])
    text = str(row.get("text", "") or "").strip()
    source_type = str(row.get("source_type", "") or "").strip().upper() or "WEB"
    truncated_text = text[:MAX_TEXT_LENGTH]
    rating = _to_optional_float(row.get("rating"))

    if not truncated_text:
        return (
            {
                "unified_id": unified_id,
                "sentiment": None,
                "topic": None,
                "confidence": None,
                "inconsistency_flag": 0,
                "status": "FAILED",
            },
            True,
        )

    if client is None:
        fallback_payload = _fallback_local_analysis(truncated_text, source_type)
        return _build_success_row(unified_id, fallback_payload, rating), True

    for _ in range(2):
        try:
            raw_payload = _call_llm_json(
                client=client,
                source_type=source_type,
                text=truncated_text,
            )
            payload = _validate_payload(raw_payload)
            return _build_success_row(unified_id, payload, rating), False
        except Exception:
            continue

    try:
        fallback_payload = _fallback_local_analysis(truncated_text, source_type)
        return _build_success_row(unified_id, fallback_payload, rating), True
    except Exception:
        return (
            {
                "unified_id": unified_id,
                "sentiment": None,
                "topic": None,
                "confidence": None,
                "inconsistency_flag": 0,
                "status": "FAILED",
            },
            True,
        )


def _call_llm_json(
    client: OpenAI,
    source_type: str,
    text: str,
) -> dict[str, Any]:
    """Call OpenAI chat completion enforcing JSON output."""
    allowed_sentiments = " | ".join(ALLOWED_SENTIMENTS)
    allowed_topics = " | ".join(ALLOWED_TOPICS)
    system_prompt = (
        "Eres un analista de experiencia hotelera. "
        "Responde SOLO con JSON valido y sin markdown."
    )
    user_prompt = (
        f"source_type: {source_type}\n"
        f"texto: {text}\n\n"
        "Devuelve exactamente estas llaves: sentiment, topic, confidence, language.\n"
        f"sentiment debe ser uno de: {allowed_sentiments}\n"
        f"topic debe ser uno de: {allowed_topics}\n"
        "confidence debe ser numero entre 0 y 1.\n"
        "language debe ser codigo corto como es, en, fr."
    )

    response = client.chat.completions.create(
        model=MODELO_LLM,
        temperature=0,
        top_p=1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    if not response.choices:
        raise ValueError("empty LLM response")

    content = response.choices[0].message.content
    if content is None:
        raise ValueError("empty LLM content")

    if isinstance(content, list):
        raw_text = "".join(str(item) for item in content).strip()
    else:
        raw_text = str(content).strip()

    if not raw_text:
        raise ValueError("empty JSON payload")

    payload = json.loads(raw_text)
    if not isinstance(payload, dict):
        raise ValueError("payload is not a JSON object")
    return payload


def _validate_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize LLM payload."""
    required = {"sentiment", "topic", "confidence", "language"}
    payload_keys = set(payload.keys())
    if not required.issubset(payload_keys):
        raise ValueError("missing required keys")

    sentiment_lookup = {item.lower(): item for item in ALLOWED_SENTIMENTS}
    topic_lookup = {item.lower(): item for item in ALLOWED_TOPICS}

    sentiment_raw = str(payload.get("sentiment", "") or "").strip().lower()
    topic_raw = str(payload.get("topic", "") or "").strip().lower()
    language_raw = str(payload.get("language", "") or "").strip().lower()

    if sentiment_raw not in sentiment_lookup:
        raise ValueError("invalid sentiment")
    if topic_raw not in topic_lookup:
        raise ValueError("invalid topic")

    try:
        confidence = float(payload.get("confidence"))
    except (TypeError, ValueError) as error:
        raise ValueError("invalid confidence") from error

    if confidence < 0.0 or confidence > 1.0:
        raise ValueError("confidence out of bounds")
    if not language_raw or len(language_raw) > 10 or " " in language_raw:
        raise ValueError("invalid language")

    return {
        "sentiment": sentiment_lookup[sentiment_raw],
        "topic": topic_lookup[topic_raw],
        "confidence": round(confidence, 4),
        "language": language_raw,
    }


def _fallback_local_analysis(text: str, source_type: str) -> dict[str, Any]:
    """Return deterministic local analysis when LLM is unavailable."""
    text_lower = text.lower()

    positive_keywords = (
        "excelente",
        "amable",
        "amables",
        "limpio",
        "limpia",
        "recomendado",
        "comod",
        "perfecto",
        "great",
        "good",
        "clean",
        "friendly",
    )
    negative_keywords = (
        "malo",
        "pesimo",
        "sucio",
        "sucia",
        "lento",
        "caro",
        "ruido",
        "queja",
        "bad",
        "dirty",
        "slow",
        "expensive",
    )

    positive_score = sum(text_lower.count(token) for token in positive_keywords)
    negative_score = sum(text_lower.count(token) for token in negative_keywords)

    if positive_score > negative_score:
        sentiment = "Positivo"
    elif negative_score > positive_score:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_keywords: dict[str, tuple[str, ...]] = {
        "Staff": ("staff", "personal", "recepcion", "servicio", "atencion", "amable"),
        "Limpieza": ("limpieza", "limpio", "sucio", "higiene"),
        "Comida": ("comida", "desayuno", "restaurante", "buffet", "cena"),
        "Precio": ("precio", "caro", "barato", "costo", "valor"),
        "Instalaciones": (
            "instalacion",
            "habitacion",
            "wifi",
            "cama",
            "piscina",
            "gimnasio",
        ),
        "Check-in/out": ("check-in", "check in", "check-out", "check out", "llegada", "salida"),
    }

    best_topic = "Instalaciones"
    best_hits = -1
    for topic in ALLOWED_TOPICS:
        hits = sum(text_lower.count(keyword) for keyword in topic_keywords.get(topic, ()))
        if hits > best_hits:
            best_hits = hits
            best_topic = topic

    if sentiment == "Neutral":
        confidence = 0.55
    else:
        confidence = min(0.95, 0.68 + (0.06 * abs(positive_score - negative_score)))
    if best_hits > 0:
        confidence = min(0.97, confidence + 0.05)

    language = _detect_language(text_lower, source_type=source_type)

    return {
        "sentiment": sentiment,
        "topic": best_topic,
        "confidence": round(confidence, 4),
        "language": language,
    }


def _build_failed_rows(batch: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build FAILED payload rows for all records in a batch."""
    rows: list[dict[str, Any]] = []
    for row in batch:
        rows.append(
            {
                "unified_id": int(row["id"]),
                "sentiment": None,
                "topic": None,
                "confidence": None,
                "inconsistency_flag": 0,
                "status": "FAILED",
            }
        )
    return rows


def _build_success_row(
    unified_id: int,
    payload: Mapping[str, Any],
    rating: float | None,
) -> dict[str, Any]:
    """Build one SUCCESS row for processed_analysis persistence."""
    sentiment = str(payload["sentiment"])
    inconsistency_flag = _calculate_inconsistency_flag(rating=rating, sentiment=sentiment)
    return {
        "unified_id": unified_id,
        "sentiment": sentiment,
        "topic": str(payload["topic"]),
        "confidence": float(payload["confidence"]),
        "inconsistency_flag": inconsistency_flag,
        "status": "SUCCESS",
    }


def _calculate_inconsistency_flag(rating: float | None, sentiment: str) -> int:
    """Apply inconsistency rules from the business specification."""
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _to_optional_float(value: Any) -> float | None:
    """Convert a value to float or return None."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed:
        return None
    return parsed


def _detect_language(text_lower: str, source_type: str) -> str:
    """Infer a short language code using keyword heuristics."""
    spanish_markers = {"el", "la", "de", "que", "muy", "hotel", "servicio", "habitacion"}
    english_markers = {"the", "and", "very", "room", "staff", "clean", "dirty", "price"}
    french_markers = {"le", "la", "et", "chambre", "propre", "sale", "prix", "personnel"}

    tokens = set(re.findall(r"[a-z]+", text_lower))
    if tokens & spanish_markers:
        return "es"
    if tokens & english_markers:
        return "en"
    if tokens & french_markers:
        return "fr"
    if source_type == "SURVEY":
        return "es"
    return "en"
