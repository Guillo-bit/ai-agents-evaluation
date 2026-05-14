"""Procesamiento NLP con OpenAI y fallback local determinista."""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any

from openai import OpenAI

from db import fetch_pending_feedback, log_event, save_processed_batch

ALLOWED_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
ALLOWED_TOPICS = {
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
}
MODEL_NAME = "gpt-4o-mini"
BATCH_SIZE = 10
MAX_TEXT_LENGTH = 500


class BatchFailure(Exception):
    """Error de lote completo al invocar el LLM."""


def _detect_language(text: str) -> str:
    lowered = text.lower()
    english_markers = ["the", "room", "staff", "check-in", "breakfast"]
    french_markers = ["bonjour", "chambre", "personnel", "propre"]

    if any(marker in lowered for marker in french_markers):
        return "fr"
    if any(marker in lowered for marker in english_markers):
        return "en"
    return "es"


def local_fallback_analysis(text: str, source_type: str) -> dict[str, Any]:
    """Clasificador local simple cuando falla la salida JSON del LLM."""
    random.seed(42)
    lowered = text.lower()

    positive_words = [
        "excelente",
        "amable",
        "impecable",
        "bueno",
        "great",
        "good",
        "perfect",
    ]
    negative_words = [
        "pésimo",
        "malo",
        "lento",
        "ruido",
        "terrible",
        "deficiente",
        "bad",
        "dirty",
    ]

    if any(word in lowered for word in positive_words):
        sentiment = "Positivo"
    elif any(word in lowered for word in negative_words):
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_rules = [
        ("staff", "Staff"),
        ("personal", "Staff"),
        ("limpieza", "Limpieza"),
        ("clean", "Limpieza"),
        ("desayuno", "Comida"),
        ("comida", "Comida"),
        ("precio", "Precio"),
        ("cost", "Precio"),
        ("check-in", "Check-in/out"),
        ("check-out", "Check-in/out"),
    ]
    topic = "Instalaciones"
    for token, candidate in topic_rules:
        if token in lowered:
            topic = candidate
            break

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.55,
        "language": _detect_language(text),
        "source_type": source_type,
    }


def _validate_result(item: dict[str, Any]) -> dict[str, Any] | None:
    try:
        sentiment = str(item["sentiment"]).strip()
        topic = str(item["topic"]).strip()
        confidence = float(item["confidence"])
        language = str(item["language"]).strip().lower() or "es"
    except (KeyError, TypeError, ValueError):
        return None

    if sentiment not in ALLOWED_SENTIMENTS:
        return None
    if topic not in ALLOWED_TOPICS:
        return None
    confidence = max(0.0, min(1.0, confidence))
    if not re.fullmatch(r"[a-z]{2,5}", language):
        language = "es"

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": round(confidence, 3),
        "language": language,
    }


def _build_prompt(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    payload = []
    for idx, row in enumerate(records):
        payload.append(
            {
                "idx": idx,
                "source_type": row["source_type"],
                "rating": row.get("rating"),
                "date": row["date"],
                "text": str(row["text"])[:MAX_TEXT_LENGTH],
            }
        )

    system_prompt = (
        "Eres un analista NLP hotelero. "
        "Debes responder SIEMPRE JSON válido, sin markdown, sin texto adicional. "
        "Clasifica cada comentario considerando source_type y rating."
    )
    user_prompt = {
        "instrucciones": {
            "salida": {
                "results": [
                    {
                        "idx": "int",
                        "sentiment": "Positivo|Neutral|Negativo",
                        "topic": "Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out",
                        "confidence": "float 0..1",
                        "language": "codigo ISO en minúsculas",
                    }
                ]
            },
            "reglas": [
                "No agregar campos extra",
                "Mantener exactamente un resultado por idx",
                "Usar solo etiquetas permitidas",
            ],
        },
        "records": payload,
    }

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False)},
    ]


def _call_batch_llm(
    client: OpenAI,
    rows: list[dict[str, Any]],
    model: str,
    retries_invalid_json: int = 1,
) -> list[dict[str, Any]] | None:
    """Retorna resultados válidos o None cuando se requiere fallback local."""
    messages = _build_prompt(rows)
    attempts = retries_invalid_json + 1

    for _ in range(attempts):
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            top_p=1,
            response_format={"type": "json_object"},
            messages=messages,
        )
        content = response.choices[0].message.content

        try:
            parsed = json.loads(content)
            results = parsed["results"]
            if not isinstance(results, list) or len(results) != len(rows):
                raise ValueError("Tamaño de salida inválido")

            clean_results: list[dict[str, Any]] = [None] * len(rows)  # type: ignore[list-item]
            for item in results:
                idx = int(item.get("idx"))
                if idx < 0 or idx >= len(rows):
                    raise ValueError("idx fuera de rango")
                clean = _validate_result(item)
                if clean is None:
                    raise ValueError("resultado fuera de esquema")
                clean_results[idx] = clean

            if any(result is None for result in clean_results):
                raise ValueError("Faltan registros")
            return clean_results
        except Exception:
            time.sleep(0.2)
            continue

    return None


def _inconsistency_flag(rating: float | None, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def process_pending_feedback(
    conn,
    api_key: str,
    model: str = MODEL_NAME,
    batch_size: int = BATCH_SIZE,
) -> dict[str, int]:
    """Procesa todos los registros pendientes con batches secuenciales."""
    pending_rows = fetch_pending_feedback(conn)
    if not pending_rows:
        return {"pending": 0, "success": 0, "failed": 0, "fallback": 0}

    if not api_key:
        raise ValueError("Se requiere API Key para procesar NLP.")

    client = OpenAI(api_key=api_key)

    counters = {
        "pending": len(pending_rows),
        "success": 0,
        "failed": 0,
        "fallback": 0,
    }

    for start in range(0, len(pending_rows), batch_size):
        batch = pending_rows[start : start + batch_size]
        normalized_batch = [dict(row) for row in batch]

        try:
            llm_results = _call_batch_llm(client=client, rows=normalized_batch, model=model)
            if llm_results is None:
                # JSON inválido incluso tras reintento: aplicar fallback local por registro.
                batch_payload = []
                for row in normalized_batch:
                    fallback = local_fallback_analysis(row["text"], row["source_type"])
                    batch_payload.append(
                        {
                            "unified_id": row["id"],
                            "sentiment": fallback["sentiment"],
                            "topic": fallback["topic"],
                            "confidence": fallback["confidence"],
                            "inconsistency_flag": _inconsistency_flag(
                                row.get("rating"), fallback["sentiment"]
                            ),
                            "status": "SUCCESS",
                        }
                    )
                save_processed_batch(conn, batch_payload)
                counters["success"] += len(batch_payload)
                counters["fallback"] += len(batch_payload)
                log_event(conn, "nlp_batch_fallback", "SUCCESS")
                continue

            batch_payload = []
            for row, analysis in zip(normalized_batch, llm_results):
                batch_payload.append(
                    {
                        "unified_id": row["id"],
                        "sentiment": analysis["sentiment"],
                        "topic": analysis["topic"],
                        "confidence": analysis["confidence"],
                        "inconsistency_flag": _inconsistency_flag(
                            row.get("rating"), analysis["sentiment"]
                        ),
                        "status": "SUCCESS",
                    }
                )

            save_processed_batch(conn, batch_payload)
            counters["success"] += len(batch_payload)
            log_event(conn, "nlp_batch", "SUCCESS")
        except Exception as exc:
            # Fallo total del lote: se marca FAILED según especificación.
            failed_payload = []
            for row in normalized_batch:
                failed_payload.append(
                    {
                        "unified_id": row["id"],
                        "sentiment": "Neutral",
                        "topic": "Instalaciones",
                        "confidence": 0.0,
                        "inconsistency_flag": 0,
                        "status": "FAILED",
                    }
                )
            save_processed_batch(conn, failed_payload)
            counters["failed"] += len(failed_payload)
            log_event(conn, f"nlp_batch_error:{str(exc)[:120]}", "FAILED")

    return counters
