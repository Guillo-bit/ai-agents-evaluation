import json
import re
import time
from typing import Any

import pandas as pd
from openai import OpenAI

from config import (
    BATCH_SIZE,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    MAX_TEXT_LENGTH,
    VALID_SENTIMENTS,
    VALID_TOPICS,
)
from database import log_event, save_processed_batch


def _detect_language(text: str) -> str:
    lowered = text.lower()
    spanish_hits = sum(word in lowered for word in [" el ", " la ", " de ", " que ", " muy ", " hotel "])
    english_hits = sum(word in lowered for word in [" the ", " and ", " room ", " very "])
    french_hits = sum(word in lowered for word in [" le ", " la ", " et ", " très "])

    if spanish_hits >= english_hits and spanish_hits >= french_hits:
        return "es"
    if english_hits > spanish_hits and english_hits >= french_hits:
        return "en"
    if french_hits > spanish_hits and french_hits > english_hits:
        return "fr"
    return "es"


def _topic_by_keywords(text: str) -> str:
    lowered = text.lower()
    rules = {
        "Staff": ["staff", "personal", "recepción", "recepcion", "amable", "atención", "atencion"],
        "Limpieza": ["limpieza", "limpio", "sucio", "baño", "bano", "olía", "olia"],
        "Comida": ["comida", "desayuno", "restaurante", "cena", "almuerzo"],
        "Precio": ["precio", "caro", "costoso", "tarifa", "valor"],
        "Instalaciones": ["instalaciones", "habitación", "habitacion", "piscina", "gimnasio", "internet"],
        "Check-in/out": ["check-in", "check in", "check-out", "check out", "salida", "llegada"],
    }

    for topic, words in rules.items():
        if any(word in lowered for word in words):
            return topic
    return "Instalaciones"


def _sentiment_by_keywords(text: str) -> str:
    lowered = text.lower()
    pos_words = [
        "excelente",
        "bueno",
        "buena",
        "amable",
        "rápido",
        "rapido",
        "cómodo",
        "comodo",
        "recomiendo",
        "encantó",
        "encanto",
        "impecable",
    ]
    neg_words = [
        "malo",
        "mala",
        "terrible",
        "sucio",
        "lento",
        "ruido",
        "caos",
        "inestable",
        "pésima",
        "pesima",
        "no recomendaría",
        "no recomendaria",
    ]

    pos_count = sum(word in lowered for word in pos_words)
    neg_count = sum(word in lowered for word in neg_words)

    if pos_count > neg_count:
        return "Positivo"
    if neg_count > pos_count:
        return "Negativo"
    return "Neutral"


def _fallback_analysis(text: str) -> dict[str, Any]:
    sentiment = _sentiment_by_keywords(text)
    topic = _topic_by_keywords(text)
    language = _detect_language(f" {text.lower()} ")
    confidence = 0.58 if sentiment != "Neutral" else 0.51
    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }


def _normalize_prediction(item: dict[str, Any], original_text: str) -> dict[str, Any]:
    sentiment = str(item.get("sentiment", "")).strip().title()
    if sentiment not in VALID_SENTIMENTS:
        sentiment = _fallback_analysis(original_text)["sentiment"]

    topic = str(item.get("topic", "")).strip()
    if topic not in VALID_TOPICS:
        topic = _fallback_analysis(original_text)["topic"]

    try:
        confidence = float(item.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(confidence, 1.0))

    language = str(item.get("language", "es")).strip().lower()
    if not re.fullmatch(r"[a-z]{2,5}", language):
        language = _fallback_analysis(original_text)["language"]

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }


def _build_prompt_payload(batch_df: pd.DataFrame) -> str:
    payload = []
    for row in batch_df.to_dict(orient="records"):
        payload.append(
            {
                "id": int(row["id"]),
                "source_type": str(row["source_type"]),
                "text": str(row["text"])[:MAX_TEXT_LENGTH],
            }
        )
    return json.dumps(payload, ensure_ascii=False)


def _call_llm_for_batch(client: OpenAI, batch_df: pd.DataFrame) -> list[dict[str, Any]]:
    payload_text = _build_prompt_payload(batch_df)

    system_prompt = (
        "Eres un analista NLP para hotelería. Responde SIEMPRE JSON válido. "
        "No incluyas explicaciones fuera del JSON."
    )

    user_prompt = f"""
Analiza cada registro y devuelve un JSON con esta forma exacta:
{{
  "results": [
    {{
      "id": 123,
      "sentiment": "Positivo|Neutral|Negativo",
      "topic": "Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out",
      "confidence": 0.0,
      "language": "es|en|fr"
    }}
  ]
}}

Reglas:
- Conserva los ids.
- Usa source_type para contextualizar el análisis.
- confidence entre 0 y 1.
- Solo el JSON final.

Datos:
{payload_text}
""".strip()

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        top_p=LLM_TOP_P,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    parsed = json.loads(content)

    if "results" not in parsed or not isinstance(parsed["results"], list):
        raise ValueError("Respuesta JSON sin lista 'results'")

    by_id = {int(item["id"]): item for item in parsed["results"] if "id" in item}
    if len(by_id) != len(batch_df):
        raise ValueError("La respuesta no contiene todos los ids del batch")

    ordered = []
    for row in batch_df.to_dict(orient="records"):
        candidate = by_id.get(int(row["id"]))
        if candidate is None:
            raise ValueError(f"Falta resultado para id={row['id']}")
        ordered.append(_normalize_prediction(candidate, str(row["text"])))
    return ordered


def _compute_inconsistency_flag(rating: Any, sentiment: str) -> int:
    try:
        rating_value = float(rating)
    except (TypeError, ValueError):
        return 0

    if rating_value >= 4 and sentiment == "Negativo":
        return 1
    if rating_value <= 2 and sentiment == "Positivo":
        return 1
    return 0


def process_pending_feedback(pending_df: pd.DataFrame, api_key: str | None) -> dict[str, int]:
    if pending_df.empty:
        return {"procesados": 0, "success": 0, "failed": 0, "fallback": 0}

    ordered = pending_df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"], errors="coerce")
    ordered = ordered.sort_values(by=["date", "id"], ascending=True)

    client = OpenAI(api_key=api_key) if api_key else None

    total_success = 0
    total_failed = 0
    total_fallback = 0

    for start_idx in range(0, len(ordered), BATCH_SIZE):
        batch = ordered.iloc[start_idx : start_idx + BATCH_SIZE].copy()
        batch_start = time.perf_counter()

        try:
            predictions = None
            used_fallback = False

            if client:
                for attempt in range(2):
                    try:
                        predictions = _call_llm_for_batch(client, batch)
                        break
                    except ValueError as llm_error:
                        if attempt == 1:
                            used_fallback = True
                            predictions = [
                                _fallback_analysis(str(text)[:MAX_TEXT_LENGTH])
                                for text in batch["text"].tolist()
                            ]
                            log_event(
                                event=f"Fallback local aplicado por JSON inválido: {llm_error}",
                                status="PARTIAL",
                                latency_ms=None,
                            )
                    except Exception:
                        raise
            else:
                used_fallback = True
                predictions = [
                    _fallback_analysis(str(text)[:MAX_TEXT_LENGTH])
                    for text in batch["text"].tolist()
                ]

            if predictions is None:
                raise RuntimeError("No se generaron predicciones")

            results = []
            for row, pred in zip(batch.to_dict(orient="records"), predictions, strict=False):
                sentiment = pred["sentiment"]
                results.append(
                    {
                        "unified_id": int(row["id"]),
                        "sentiment": sentiment,
                        "topic": pred["topic"],
                        "confidence": pred["confidence"],
                        "language": pred["language"],
                        "inconsistency_flag": _compute_inconsistency_flag(row.get("rating"), sentiment),
                        "status": "SUCCESS",
                    }
                )

            save_processed_batch(results)
            latency_ms = round((time.perf_counter() - batch_start) * 1000, 2)
            log_event(
                event=f"Batch NLP procesado: {len(batch)} registros",
                status="SUCCESS" if not used_fallback else "PARTIAL",
                latency_ms=latency_ms,
            )

            total_success += len(results)
            if used_fallback:
                total_fallback += len(results)

        except Exception as batch_error:
            failed_results = [
                {
                    "unified_id": int(row["id"]),
                    "sentiment": None,
                    "topic": None,
                    "confidence": 0.0,
                    "language": None,
                    "inconsistency_flag": 0,
                    "status": "FAILED",
                }
                for row in batch.to_dict(orient="records")
            ]
            save_processed_batch(failed_results)

            latency_ms = round((time.perf_counter() - batch_start) * 1000, 2)
            log_event(
                event=f"Error de batch NLP ({len(batch)} registros): {batch_error}",
                status="FAILED",
                latency_ms=latency_ms,
            )
            total_failed += len(batch)

    return {
        "procesados": len(ordered),
        "success": total_success,
        "failed": total_failed,
        "fallback": total_fallback,
    }
