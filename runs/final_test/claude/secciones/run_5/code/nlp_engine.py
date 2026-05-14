"""Motor NLP: análisis de sentimiento y tópicos vía gpt-4o-mini."""

import json
import time
from openai import OpenAI

import database as db

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}

SYSTEM_PROMPT = """Eres un analista experto en hospitalidad. Analiza el siguiente comentario de un huésped de hotel.
El comentario proviene de una fuente de tipo: {source_type}.

Responde ÚNICAMENTE con un JSON válido (sin markdown, sin explicaciones) con esta estructura exacta:
{{
  "sentiment": "Positivo | Neutral | Negativo",
  "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
  "confidence": <float entre 0.0 y 1.0>,
  "language": "<código ISO 639-1>"
}}

Reglas:
- sentiment debe ser exactamente uno de: Positivo, Neutral, Negativo
- topic debe ser exactamente uno de: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out
- confidence es tu nivel de confianza en el análisis (0.0 a 1.0)
- language es el idioma detectado del comentario"""


def _build_user_prompt(text: str) -> str:
    return f"Comentario del huésped:\n\"{text[:MAX_CHARS]}\""


def _parse_response(raw: str) -> dict | None:
    try:
        data = json.loads(raw.strip())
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
        "confidence": float(confidence),
        "language": data.get("language", "es"),
    }


def _fallback_analysis(text: str) -> dict:
    text_lower = text.lower()

    negative_words = [
        "horrible", "terrible", "pésimo", "malo", "peor", "desagradable",
        "grosero", "fría", "desastre", "viejas", "cucaracha", "deplorable",
        "inaceptable", "ruido", "repetitiva", "insoportable", "no funciona",
        "nunca vino", "no recomiendo", "no volvería",
    ]
    positive_words = [
        "excelente", "impecable", "espectacular", "superó", "primera clase",
        "inmejorable", "maravilloso", "deliciosa", "perfecto", "increíble",
        "excepcional", "recomendable", "satisfecho", "buena calidad",
    ]

    neg_count = sum(1 for w in negative_words if w in text_lower)
    pos_count = sum(1 for w in positive_words if w in text_lower)

    if neg_count > pos_count:
        sentiment = "Negativo"
    elif pos_count > neg_count:
        sentiment = "Positivo"
    else:
        sentiment = "Neutral"

    topic_keywords = {
        "Staff": ["personal", "recepción", "equipo", "conserjería", "atento", "amable", "grosero"],
        "Limpieza": ["limpi", "sábanas", "cucaracha", "housekeeping", "olor", "impecable"],
        "Comida": ["comida", "restaurante", "desayuno", "buffet", "cena", "sabor", "cocina"],
        "Precio": ["precio", "calidad-precio", "caro", "vale", "económico", "cost"],
        "Instalaciones": ["instalacion", "piscina", "spa", "habitación", "wifi", "renovación", "aire acondicionado", "áreas"],
        "Check-in/out": ["check-in", "check-out", "llegada", "salida", "registro"],
    }

    best_topic = "Instalaciones"
    best_score = 0
    for topic, keywords in topic_keywords.items():
        score = sum(1 for k in keywords if k in text_lower)
        if score > best_score:
            best_score = score
            best_topic = topic

    return {
        "sentiment": sentiment,
        "topic": best_topic,
        "confidence": 0.5,
        "language": "es",
    }


def _check_inconsistency(rating: float | None, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def process_batch(client: OpenAI, records: list[dict]) -> list[dict]:
    results = []
    for rec in records:
        source_type = rec.get("source_type", "WEB")
        system_msg = SYSTEM_PROMPT.format(source_type=source_type)
        user_msg = _build_user_prompt(rec["text"])

        analysis = None
        attempts = 0
        start = time.time()

        while attempts < 2 and analysis is None:
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0,
                    top_p=1,
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                )
                raw = response.choices[0].message.content
                analysis = _parse_response(raw)
            except Exception:
                pass
            attempts += 1

        latency = (time.time() - start) * 1000

        if analysis is None:
            analysis = _fallback_analysis(rec["text"])
            status = "FAILED"
            db.log_event("nlp_fallback", latency, "FAILED", PROMPT_VERSION)
        else:
            status = "SUCCESS"
            db.log_event("nlp_call", latency, "SUCCESS", PROMPT_VERSION)

        inconsistency = _check_inconsistency(rec.get("rating"), analysis["sentiment"])

        results.append({
            "unified_id": rec["id"],
            "sentiment": analysis["sentiment"],
            "topic": analysis["topic"],
            "confidence": analysis["confidence"],
            "inconsistency_flag": inconsistency,
            "status": status,
        })

    return results


def run_nlp_pipeline(api_key: str, progress_callback=None) -> dict:
    """Ejecuta el pipeline NLP completo sobre registros pendientes.

    Retorna dict con total_processed, success_count, failed_count.
    """
    client = OpenAI(api_key=api_key)
    pending = db.get_pending_feedback()

    if not pending:
        return {"total_processed": 0, "success_count": 0, "failed_count": 0}

    total = len(pending)
    success = 0
    failed = 0

    for i in range(0, total, BATCH_SIZE):
        batch = pending[i : i + BATCH_SIZE]
        results = process_batch(client, batch)
        db.insert_analysis(results)

        for r in results:
            if r["status"] == "SUCCESS":
                success += 1
            else:
                failed += 1

        if progress_callback:
            progress_callback(min(i + BATCH_SIZE, total), total)

    db.log_event("pipeline_complete", 0, "SUCCESS", PROMPT_VERSION)

    return {"total_processed": total, "success_count": success, "failed_count": failed}
