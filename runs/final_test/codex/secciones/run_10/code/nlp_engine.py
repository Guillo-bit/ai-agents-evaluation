"""Procesamiento NLP con OpenAI + fallback local."""

from __future__ import annotations

import json
import time
from typing import Any

from openai import OpenAI

from config import (
    ALLOWED_SENTIMENTS,
    ALLOWED_TOPICS,
    BATCH_SIZE,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    MAX_TEXT_CHARS,
)
from database import (
    fetch_pending_feedback,
    log_event,
    mark_failed_batch,
    save_processed_batch,
)

SENTIMENT_MAP = {
    "positivo": "Positivo",
    "neutral": "Neutral",
    "neutro": "Neutral",
    "negativo": "Negativo",
}
TOPIC_MAP = {
    "staff": "Staff",
    "limpieza": "Limpieza",
    "comida": "Comida",
    "precio": "Precio",
    "instalaciones": "Instalaciones",
    "check-in/out": "Check-in/out",
    "checkin": "Check-in/out",
    "checkout": "Check-in/out",
    "check-in": "Check-in/out",
    "check-out": "Check-in/out",
}

POSITIVE_WORDS = {
    "excelente",
    "amable",
    "limpio",
    "comod",
    "recomend",
    "bueno",
    "great",
    "perfect",
    "amazing",
    "smooth",
}
NEGATIVE_WORDS = {
    "sucio",
    "malo",
    "lento",
    "frio",
    "ruido",
    "caro",
    "bad",
    "dirty",
    "slow",
    "problem",
    "terrible",
}

TOPIC_KEYWORDS = {
    "Staff": ["staff", "personal", "recepcion", "amable", "atencion"],
    "Limpieza": ["limpio", "sucio", "higiene", "baño", "bathroom"],
    "Comida": ["desayuno", "comida", "restaurante", "food", "menu"],
    "Precio": ["precio", "caro", "barato", "value", "cost"],
    "Instalaciones": ["habitación", "habitacion", "instalaciones", "aire", "piscina"],
    "Check-in/out": ["check-in", "check out", "checkout", "llegada", "salida", "fila"],
}


def _normalize_sentiment(value: str) -> str:
    clean = SENTIMENT_MAP.get(str(value).strip().lower(), "")
    return clean if clean in ALLOWED_SENTIMENTS else "Neutral"


def _normalize_topic(value: str) -> str:
    key = str(value).strip()
    if key in ALLOWED_TOPICS:
        return key
    clean = TOPIC_MAP.get(key.lower(), "")
    return clean if clean in ALLOWED_TOPICS else "Instalaciones"


def _normalize_language(value: str) -> str:
    lang = str(value).strip().lower() or "es"
    return lang[:5]


def _normalize_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        confidence = 0.5
    return max(0.0, min(1.0, confidence))


def _validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "sentiment": _normalize_sentiment(payload.get("sentiment", "Neutral")),
        "topic": _normalize_topic(payload.get("topic", "Instalaciones")),
        "confidence": _normalize_confidence(payload.get("confidence", 0.5)),
        "language": _normalize_language(payload.get("language", "es")),
    }


def _detect_language(text: str) -> str:
    lower = text.lower()
    es_hits = sum(word in lower for word in [" el ", " la ", " que ", " de ", " y ", " en "])
    en_hits = sum(word in lower for word in [" the ", " and ", " was ", " room ", " service "])
    fr_hits = sum(word in lower for word in [" le ", " la ", " et ", " chambre ", " service "])

    if es_hits >= en_hits and es_hits >= fr_hits:
        return "es"
    if en_hits >= fr_hits:
        return "en"
    return "fr"


def _fallback_topic(text: str) -> str:
    lower = text.lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(keyword in lower for keyword in keywords):
            return topic
    return "Instalaciones"


def local_fallback_analysis(text: str) -> dict[str, Any]:
    """Clasificador local simple para casos de error de JSON/API."""
    lower = text.lower()
    pos_score = sum(token in lower for token in POSITIVE_WORDS)
    neg_score = sum(token in lower for token in NEGATIVE_WORDS)

    if pos_score - neg_score >= 1:
        sentiment = "Positivo"
    elif neg_score - pos_score >= 1:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    confidence = 0.62 if sentiment != "Neutral" else 0.55
    return {
        "sentiment": sentiment,
        "topic": _fallback_topic(text),
        "confidence": confidence,
        "language": _detect_language(f" {lower} "),
    }


def _llm_call_once(client: OpenAI, text: str, source_type: str) -> dict[str, Any]:
    system_prompt = (
        "Eres un analista NLP hotelero. "
        "Debes devolver SOLO un JSON válido con las llaves: "
        "sentiment, topic, confidence, language."
    )
    user_prompt = f"""
Analiza el siguiente comentario y responde estrictamente en JSON.
Contexto de fuente: {source_type}
Reglas:
- sentiment: Positivo | Neutral | Negativo
- topic: Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out
- confidence: número entre 0.0 y 1.0
- language: código corto como es, en, fr
Comentario:
{text}
""".strip()

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        top_p=LLM_TOP_P,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_content = response.choices[0].message.content or "{}"
    payload = json.loads(raw_content)
    return _validate_payload(payload)


def analyze_record(client: OpenAI | None, text: str, source_type: str) -> dict[str, Any]:
    """Analiza un registro con 1 reintento; fallback local si falla."""
    truncated = text[:MAX_TEXT_CHARS]

    if client is None:
        return local_fallback_analysis(truncated)

    for _attempt in range(2):
        try:
            return _llm_call_once(client, truncated, source_type)
        except Exception:
            continue

    return local_fallback_analysis(truncated)


def _compute_inconsistency_flag(rating: Any, sentiment: str) -> int:
    try:
        numeric_rating = float(rating)
    except (TypeError, ValueError):
        return 0

    if numeric_rating >= 4 and sentiment == "Negativo":
        return 1
    if numeric_rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def process_all_pending(api_key: str | None) -> dict[str, int]:
    """Procesa todos los pendientes en lotes secuenciales de 10."""
    pending_df = fetch_pending_feedback()

    if pending_df.empty:
        return {"pending": 0, "processed": 0, "failed": 0}

    pending_df = pending_df.sort_values(["date", "id"], ascending=[True, True]).reset_index(drop=True)
    client = OpenAI(api_key=api_key.strip()) if api_key and api_key.strip() else None

    total_processed = 0
    total_failed = 0

    for start in range(0, len(pending_df), BATCH_SIZE):
        batch_df = pending_df.iloc[start : start + BATCH_SIZE]
        batch_ids = [int(value) for value in batch_df["id"].tolist()]
        started_at = time.perf_counter()

        try:
            batch_results: list[dict[str, Any]] = []
            for _, row in batch_df.iterrows():
                analysis = analyze_record(
                    client=client,
                    text=str(row["text"]),
                    source_type=str(row["source_type"]),
                )

                flag = _compute_inconsistency_flag(row.get("rating"), analysis["sentiment"])
                batch_results.append(
                    {
                        "unified_id": int(row["id"]),
                        "sentiment": analysis["sentiment"],
                        "topic": analysis["topic"],
                        "confidence": analysis["confidence"],
                        "inconsistency_flag": flag,
                        "status": "SUCCESS",
                    }
                )

            save_processed_batch(batch_results)
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            log_event(
                event=f"NLP_BATCH_{start // BATCH_SIZE + 1}",
                status="SUCCESS",
                latency_ms=latency_ms,
            )
            total_processed += len(batch_results)

        except Exception:
            mark_failed_batch(batch_ids)
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            log_event(
                event=f"NLP_BATCH_{start // BATCH_SIZE + 1}",
                status="FAILED",
                latency_ms=latency_ms,
            )
            total_failed += len(batch_ids)

    return {
        "pending": len(pending_df),
        "processed": total_processed,
        "failed": total_failed,
    }
