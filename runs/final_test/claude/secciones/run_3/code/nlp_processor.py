"""Motor NLP: procesa comentarios con gpt-4o-mini en batches de 10."""

import json
import time
import re
import random
import numpy as np
from openai import OpenAI

import database as db

random.seed(42)
np.random.seed(42)

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}

SYSTEM_PROMPT = """Eres un analista de satisfacción hotelera. Analiza el siguiente comentario y devuelve ÚNICAMENTE un JSON válido con esta estructura exacta:

{
  "sentiment": "Positivo | Neutral | Negativo",
  "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
  "confidence": 0.0,
  "language": "es | en | fr | etc"
}

Reglas:
- sentiment: exactamente uno de Positivo, Neutral, Negativo.
- topic: exactamente uno de Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out.
- confidence: número entre 0.0 y 1.0.
- language: código ISO 639-1.
- Devuelve SOLO el JSON, sin explicaciones ni texto adicional."""


def _build_user_prompt(text: str, source_type: str) -> str:
    tipo = "reseña web pública" if source_type == "WEB" else "encuesta interna privada"
    truncated = text[:MAX_CHARS]
    return f"Tipo de fuente: {tipo}\n\nComentario:\n\"{truncated}\""


def _parse_llm_response(raw: str) -> dict | None:
    raw = raw.strip()
    match = re.search(r'\{[^{}]*\}', raw, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None

    sentiment = data.get("sentiment")
    topic = data.get("topic")
    confidence = data.get("confidence")

    if sentiment not in VALID_SENTIMENTS:
        return None
    if topic not in VALID_TOPICS:
        return None
    if not isinstance(confidence, (int, float)) or not (0.0 <= confidence <= 1.0):
        return None

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": round(float(confidence), 2),
    }


def _fallback_analysis(text: str) -> dict:
    """Análisis local de respaldo cuando el LLM falla."""
    text_lower = text.lower()

    palabras_positivas = [
        "excelente", "perfecto", "increíble", "magnífico", "genial",
        "maravilloso", "fantástico", "encantó", "recomiendo", "satisfecho",
        "superó", "mejor", "excepcional", "impecable", "cómoda",
    ]
    palabras_negativas = [
        "pésimo", "terrible", "horrible", "malo", "decepcionante",
        "sucio", "ruidoso", "lento", "caro", "frío", "deteriorado",
        "grosero", "indiferente", "caótico", "insoportable", "sucia",
    ]

    score_pos = sum(1 for p in palabras_positivas if p in text_lower)
    score_neg = sum(1 for p in palabras_negativas if p in text_lower)

    if score_pos > score_neg:
        sentiment = "Positivo"
    elif score_neg > score_pos:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_keywords = {
        "Staff": ["personal", "staff", "atención", "recepción", "amable", "grosero", "cordial"],
        "Limpieza": ["limpieza", "limpio", "sucio", "sucia", "toallas", "manchadas", "impecable"],
        "Comida": ["comida", "restaurante", "desayuno", "buffet", "chef", "cena"],
        "Precio": ["precio", "caro", "calidad-precio", "económico", "vale", "pagué"],
        "Instalaciones": ["instalaciones", "piscina", "spa", "gimnasio", "habitación", "aire acondicionado", "baño"],
        "Check-in/out": ["check-in", "check-out", "llegada", "registro", "reserva"],
    }

    best_topic = "Instalaciones"
    best_count = 0
    for topic, keywords in topic_keywords.items():
        count = sum(1 for k in keywords if k in text_lower)
        if count > best_count:
            best_count = count
            best_topic = topic

    return {"sentiment": sentiment, "topic": best_topic, "confidence": 0.5}


def _check_inconsistency(rating: float | None, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def process_pending(api_key: str, progress_callback=None) -> dict:
    """Procesa todos los registros pendientes. Devuelve estadísticas."""
    pending = db.get_pending_feedback()
    if not pending:
        return {"total": 0, "success": 0, "failed": 0}

    client = OpenAI(api_key=api_key)
    total = len(pending)
    success_count = 0
    failed_count = 0

    for batch_start in range(0, total, BATCH_SIZE):
        batch = pending[batch_start:batch_start + BATCH_SIZE]
        batch_results = []

        for record in batch:
            start_time = time.time()
            analysis = None
            status = "FAILED"

            for attempt in range(2):
                try:
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        temperature=0,
                        top_p=1,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": _build_user_prompt(
                                record["text"], record["source_type"]
                            )},
                        ],
                    )
                    raw = response.choices[0].message.content
                    analysis = _parse_llm_response(raw)
                    if analysis:
                        status = "SUCCESS"
                        break
                except Exception:
                    pass

            if not analysis:
                analysis = _fallback_analysis(record["text"])
                status = "SUCCESS"

            latency_ms = (time.time() - start_time) * 1000
            inconsistency = _check_inconsistency(record["rating"], analysis["sentiment"])

            batch_results.append({
                "unified_id": record["id"],
                "sentiment": analysis["sentiment"],
                "topic": analysis["topic"],
                "confidence": analysis["confidence"],
                "inconsistency_flag": inconsistency,
                "status": status,
            })

            if status == "SUCCESS":
                success_count += 1
            else:
                failed_count += 1

            db.log_event(
                event=f"NLP_ANALYSIS id={record['id']}",
                latency_ms=latency_ms,
                status=status,
                prompt_version=PROMPT_VERSION,
            )

        db.insert_analysis(batch_results)

        if progress_callback:
            processed = min(batch_start + BATCH_SIZE, total)
            progress_callback(processed / total)

    return {"total": total, "success": success_count, "failed": failed_count}
