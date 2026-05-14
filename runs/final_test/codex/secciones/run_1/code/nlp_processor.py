from __future__ import annotations

import json
import re
import time
from typing import Any

import pandas as pd
from openai import OpenAI

from database import log_event, save_processed_batch

MODEL_NAME = "gpt-4o-mini"
BATCH_SIZE = 10
MAX_CHARS = 500
ALLOWED_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
ALLOWED_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}
STRICT_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "hotel_feedback_analysis",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "sentiment": {"type": "string", "enum": ["Positivo", "Neutral", "Negativo"]},
                "topic": {
                    "type": "string",
                    "enum": ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"],
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "language": {"type": "string"},
            },
            "required": ["sentiment", "topic", "confidence", "language"],
            "additionalProperties": False,
        },
    },
}


def _normalize_sentiment(value: str) -> str:
    base = (value or "").strip().lower()
    mapping = {
        "positivo": "Positivo",
        "positive": "Positivo",
        "neutral": "Neutral",
        "negativo": "Negativo",
        "negative": "Negativo",
    }
    normalized = mapping.get(base, "")
    if normalized not in ALLOWED_SENTIMENTS:
        raise ValueError(f"Sentimiento inválido: {value}")
    return normalized


def _normalize_topic(value: str) -> str:
    base = (value or "").strip().lower().replace("_", "-")
    mapping = {
        "staff": "Staff",
        "limpieza": "Limpieza",
        "comida": "Comida",
        "precio": "Precio",
        "instalaciones": "Instalaciones",
        "check-in/out": "Check-in/out",
        "check in/out": "Check-in/out",
        "check in out": "Check-in/out",
        "check-in": "Check-in/out",
        "check-out": "Check-in/out",
        "checkin/out": "Check-in/out",
    }
    normalized = mapping.get(base, "")
    if normalized not in ALLOWED_TOPICS:
        raise ValueError(f"Tópico inválido: {value}")
    return normalized


def _clip_confidence(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Confidence inválido") from exc
    return max(0.0, min(1.0, parsed))


def _detect_language_local(text: str) -> str:
    lowered = (text or "").lower()
    if re.search(r"\b(the|and|clean|room|staff)\b", lowered):
        return "en"
    if re.search(r"\b(le|la|très|chambre|service)\b", lowered):
        return "fr"
    if re.search(r"[áéíóúñ]", lowered) or re.search(r"\b(el|la|muy|hotel|limpieza|precio)\b", lowered):
        return "es"
    return "es"


def _infer_topic_local(text: str) -> str:
    lowered = (text or "").lower()
    rules = [
        ("Limpieza", ["limpieza", "sucio", "sucia", "sucias", "aseo", "higiene"]),
        ("Staff", ["staff", "personal", "recepción", "recepcion", "amable", "atención", "atencion"]),
        ("Comida", ["comida", "desayuno", "cena", "restaurante", "fría", "fria"]),
        ("Precio", ["precio", "caro", "costoso", "valor", "tarifa"]),
        ("Instalaciones", ["instalaciones", "habitación", "habitacion", "aire", "ruido", "cama"]),
        ("Check-in/out", ["check-in", "check out", "check-out", "entrada", "salida", "llegada"]),
    ]
    for topic, keywords in rules:
        if any(keyword in lowered for keyword in keywords):
            return topic
    return "Instalaciones"


def _infer_sentiment_local(text: str) -> str:
    lowered = (text or "").lower()
    positive = ["excelente", "amable", "rápido", "rapido", "bueno", "limpio", "moderno", "satisfecho"]
    negative = ["malo", "sucio", "lento", "frío", "frio", "ruido", "deficiente", "problema", "caro"]

    positive_hits = sum(token in lowered for token in positive)
    negative_hits = sum(token in lowered for token in negative)

    if positive_hits > negative_hits:
        return "Positivo"
    if negative_hits > positive_hits:
        return "Negativo"
    return "Neutral"


def local_fallback_analysis(text: str) -> dict[str, Any]:
    return {
        "sentiment": _infer_sentiment_local(text),
        "topic": _infer_topic_local(text),
        "confidence": 0.35,
        "language": _detect_language_local(text),
    }


def _build_messages(text: str, source_type: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Eres un analista NLP hotelero. Responde estrictamente en JSON válido, sin texto adicional. "
                "Debes devolver estas llaves exactas: sentiment, topic, confidence, language. "
                "sentiment permitido: Positivo, Neutral, Negativo. "
                "topic permitido: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out. "
                "confidence debe estar entre 0 y 1."
            ),
        },
        {
            "role": "user",
            "content": (
                f"source_type={source_type}\n"
                "Analiza el siguiente comentario y devuelve solo JSON:\n"
                f"{text}"
            ),
        },
    ]


def _parse_llm_json(raw_content: str) -> dict[str, Any]:
    payload = json.loads(raw_content)
    parsed = {
        "sentiment": _normalize_sentiment(payload.get("sentiment", "")),
        "topic": _normalize_topic(payload.get("topic", "")),
        "confidence": _clip_confidence(payload.get("confidence", 0.0)),
        "language": str(payload.get("language", "es")).strip().lower()[:5] or "es",
    }
    return parsed


def _inconsistency_flag(rating: Any, sentiment: str) -> int:
    try:
        value = float(rating)
    except (TypeError, ValueError):
        return 0

    if value >= 4 and sentiment == "Negativo":
        return 1
    if value <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _analyze_single_record(client: OpenAI, text: str, source_type: str) -> dict[str, Any]:
    trimmed = (text or "").strip()[:MAX_CHARS]

    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0,
                top_p=1,
                response_format=STRICT_JSON_SCHEMA,
                messages=_build_messages(trimmed, source_type),
            )
        except Exception as exc:
            raise RuntimeError(f"Error de API LLM: {exc}") from exc

        raw_content = response.choices[0].message.content or "{}"
        try:
            return _parse_llm_json(raw_content)
        except Exception as exc:
            if attempt == 0:
                continue
            log_event(f"LLM JSON inválido tras reintento: {exc}", status="FAILED")

    log_event("Fallback local activado", status="SUCCESS")
    return local_fallback_analysis(trimmed)


def process_pending_records(pending_df: pd.DataFrame, api_key: str) -> dict[str, int]:
    if pending_df.empty:
        return {"total": 0, "success": 0, "failed": 0}

    ordered_df = pending_df.copy()
    ordered_df["date"] = pd.to_datetime(ordered_df["date"], errors="coerce")
    ordered_df = ordered_df.sort_values(["date", "id"], ascending=[True, True]).reset_index(drop=True)

    client = OpenAI(api_key=api_key)

    counters = {"total": int(len(ordered_df)), "success": 0, "failed": 0}

    for start in range(0, len(ordered_df), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(ordered_df))
        batch = ordered_df.iloc[start:end]
        batch_results = []
        batch_failed = False
        started = time.perf_counter()

        try:
            temp_results = []
            for row in batch.itertuples(index=False):
                parsed = _analyze_single_record(client, row.text, row.source_type)
                sentiment = parsed["sentiment"]

                temp_results.append(
                    {
                        "unified_id": int(row.id),
                        "sentiment": sentiment,
                        "topic": parsed["topic"],
                        "confidence": parsed["confidence"],
                        "inconsistency_flag": _inconsistency_flag(row.rating, sentiment),
                        "status": "SUCCESS",
                    }
                )
            batch_results = temp_results
            counters["success"] += len(batch_results)

        except Exception as exc:
            batch_failed = True
            log_event(f"Fallo de batch NLP ({start}-{end}): {exc}", status="FAILED")
            batch_results = [
                {
                    "unified_id": int(row.id),
                    "sentiment": None,
                    "topic": None,
                    "confidence": 0.0,
                    "inconsistency_flag": 0,
                    "status": "FAILED",
                }
                for row in batch.itertuples(index=False)
            ]
            counters["failed"] += len(batch_results)

        finally:
            save_processed_batch(batch_results)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            log_event(
                event=f"Batch NLP procesado ({start}-{end})",
                status="FAILED" if batch_failed else "SUCCESS",
                latency_ms=elapsed_ms,
            )

    return counters
