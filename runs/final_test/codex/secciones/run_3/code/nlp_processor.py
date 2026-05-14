from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from config import BATCH_SIZE, LLM_TEMPERATURE, LLM_TOP_P, MAX_TEXT_LENGTH, MODEL_NAME
from db import get_pending_feedback, log_event, upsert_processed_analysis

LOGGER = logging.getLogger(__name__)

ALLOWED_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
ALLOWED_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}


class InvalidBatchOutputError(Exception):
    pass


@dataclass
class NLPStats:
    total: int = 0
    success: int = 0
    failed: int = 0
    fallback: int = 0


def process_pending_records(conn: Any, api_key: str, prompt_version: str) -> NLPStats:
    pending = get_pending_feedback(conn)
    stats = NLPStats(total=len(pending))
    if not pending:
        return stats

    client = OpenAI(api_key=api_key) if api_key else None
    for i in range(0, len(pending), BATCH_SIZE):
        batch = pending[i : i + BATCH_SIZE]
        batch_start = time.perf_counter()
        try:
            if client is None:
                analysis = [_fallback_record(record) for record in batch]
                stats.fallback += len(batch)
            else:
                analysis, fallback_count = _process_batch_with_retry(client, batch)
                stats.fallback += fallback_count
            enriched_rows = [_build_success_row(record, parsed) for record, parsed in zip(batch, analysis)]
            upsert_processed_analysis(conn, enriched_rows)
            stats.success += len(enriched_rows)
            latency_ms = int((time.perf_counter() - batch_start) * 1000)
            log_event(
                conn,
                event=f"nlp_batch_{i // BATCH_SIZE + 1}",
                status="SUCCESS",
                prompt_version=prompt_version,
                latency_ms=latency_ms,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Fallo en lote NLP: %s", exc)
            failed_rows = [
                {
                    "unified_id": int(record["id"]),
                    "sentiment": None,
                    "topic": None,
                    "confidence": None,
                    "inconsistency_flag": 0,
                    "status": "FAILED",
                }
                for record in batch
            ]
            upsert_processed_analysis(conn, failed_rows)
            stats.failed += len(batch)
            latency_ms = int((time.perf_counter() - batch_start) * 1000)
            log_event(
                conn,
                event=f"nlp_batch_{i // BATCH_SIZE + 1}",
                status="FAILED",
                prompt_version=prompt_version,
                latency_ms=latency_ms,
            )
    return stats


def _process_batch_with_retry(client: OpenAI, batch: list[Any]) -> tuple[list[dict[str, Any]], int]:
    for attempt in range(2):
        try:
            parsed = _call_llm_for_batch(client, batch)
            return parsed, 0
        except InvalidBatchOutputError as exc:
            LOGGER.warning("JSON inválido en lote (intento %s/2): %s", attempt + 1, exc)
            if attempt == 1:
                fallbacks = [_fallback_record(record) for record in batch]
                return fallbacks, len(batch)
    return [], 0


def _call_llm_for_batch(client: OpenAI, batch: list[Any]) -> list[dict[str, Any]]:
    payload = [
        {
            "id": int(row["id"]),
            "source_type": str(row["source_type"]),
            "rating": row["rating"],
            "date": str(row["date"]),
            "text": str(row["text"])[:MAX_TEXT_LENGTH],
        }
        for row in batch
    ]
    system_prompt = (
        "Eres un analista de experiencia hotelera. "
        "Responde SOLO JSON válido, sin texto adicional, sin markdown."
    )
    user_prompt = (
        "Analiza cada registro y devuelve EXACTAMENTE este formato:\n"
        '{"results":[{"id":1,"sentiment":"Positivo|Neutral|Negativo","topic":"Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out","confidence":0.0,"language":"es"}]}\n'
        "Reglas:\n"
        "- Sentiment en español exacto.\n"
        "- Topic debe ser uno de los permitidos.\n"
        "- Confidence entre 0 y 1.\n"
        "- Usa source_type para contextualizar.\n"
        f"Registros:\n{json.dumps(payload, ensure_ascii=False)}"
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=LLM_TEMPERATURE,
        top_p=LLM_TOP_P,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content or ""
    return _parse_and_validate(content, payload)


def _parse_and_validate(raw_content: str, payload: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        raw_json = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise InvalidBatchOutputError(f"No es JSON válido: {exc}") from exc

    if "results" not in raw_json or not isinstance(raw_json["results"], list):
        raise InvalidBatchOutputError("Falta llave 'results' o no es lista.")

    by_id = {int(item["id"]): item for item in raw_json["results"] if "id" in item}
    validated: list[dict[str, Any]] = []
    for row in payload:
        item = by_id.get(int(row["id"]))
        if item is None:
            raise InvalidBatchOutputError(f"No existe resultado para id={row['id']}")

        sentiment = str(item.get("sentiment", "")).strip()
        topic = str(item.get("topic", "")).strip()
        language = str(item.get("language", "es")).strip().lower() or "es"

        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError) as exc:
            raise InvalidBatchOutputError(f"Confidence inválida para id={row['id']}") from exc

        if sentiment not in ALLOWED_SENTIMENTS:
            raise InvalidBatchOutputError(f"Sentiment inválido para id={row['id']}: {sentiment}")
        if topic not in ALLOWED_TOPICS:
            raise InvalidBatchOutputError(f"Topic inválido para id={row['id']}: {topic}")
        if confidence < 0 or confidence > 1:
            raise InvalidBatchOutputError(f"Confidence fuera de rango para id={row['id']}: {confidence}")

        validated.append(
            {
                "sentiment": sentiment,
                "topic": topic,
                "confidence": confidence,
                "language": language,
            }
        )
    return validated


def _build_success_row(record: Any, parsed: dict[str, Any]) -> dict[str, Any]:
    rating = _safe_float(record["rating"])
    sentiment = parsed["sentiment"]
    inconsistency_flag = 0
    if rating is not None and rating >= 4 and sentiment == "Negativo":
        inconsistency_flag = 1
    if rating is not None and rating <= 2 and sentiment == "Positivo":
        inconsistency_flag = 1

    return {
        "unified_id": int(record["id"]),
        "sentiment": sentiment,
        "topic": parsed["topic"],
        "confidence": float(parsed["confidence"]),
        "inconsistency_flag": inconsistency_flag,
        "status": "SUCCESS",
    }


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fallback_record(record: Any) -> dict[str, Any]:
    text = str(record["text"]).lower()
    sentiment = "Neutral"
    topic = "Instalaciones"
    confidence = 0.55

    positive_words = ("excelente", "great", "bueno", "amable", "satisfecho", "recomendado")
    negative_words = ("malo", "terrible", "sucio", "lento", "frustrante", "ruido", "poor", "noisy")
    if any(word in text for word in positive_words):
        sentiment = "Positivo"
        confidence = 0.65
    if any(word in text for word in negative_words):
        sentiment = "Negativo"
        confidence = 0.65

    topic_rules = {
        "Staff": ("staff", "personal", "recepción", "recepcion", "atención", "atencion"),
        "Limpieza": ("limpieza", "sucio", "baño", "bano", "clean"),
        "Comida": ("comida", "desayuno", "restaurante", "food"),
        "Precio": ("precio", "costoso", "caro", "tarifa"),
        "Instalaciones": ("habitación", "habitacion", "instalaciones", "room"),
        "Check-in/out": ("check-in", "check out", "check-out", "llegada", "salida"),
    }
    for candidate, words in topic_rules.items():
        if any(w in text for w in words):
            topic = candidate
            break

    language = "es"
    if any(token in text for token in ("great", "room", "poor", "noisy")):
        language = "en"
    if any(token in text for token in ("bonjour", "merci", "chambre")):
        language = "fr"

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }
