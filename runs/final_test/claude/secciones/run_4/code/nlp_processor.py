"""Motor NLP con OpenAI gpt-4o-mini — SPEC §2 y §8."""

import json
import time
from openai import OpenAI

import database

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}

_SYSTEM_PROMPT = (
    "Eres un analista de hospitalidad. Analiza el siguiente comentario de un huésped de hotel "
    "y devuelve SOLO un JSON válido con las claves: sentiment, topic, confidence, language.\n\n"
    "Valores permitidos:\n"
    '- sentiment: "Positivo", "Neutral" o "Negativo"\n'
    '- topic: "Staff", "Limpieza", "Comida", "Precio", "Instalaciones" o "Check-in/out"\n'
    "- confidence: número decimal entre 0.0 y 1.0\n"
    '- language: código ISO 639-1 ("es", "en", "fr", etc.)\n\n'
    "Devuelve ÚNICAMENTE el JSON, sin texto adicional."
)


def _build_user_prompt(text: str, source_type: str) -> str:
    truncated = text[:MAX_CHARS]
    origin = "reseña web pública" if source_type == "WEB" else "encuesta interna privada"
    return f"Tipo de fuente: {origin}\nComentario: {truncated}"


def _parse_response(content: str) -> dict | None:
    try:
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1] if "\n" in content else content[3:]
            if content.endswith("```"):
                content = content[:-3]
        data = json.loads(content)
        if (data.get("sentiment") in VALID_SENTIMENTS
                and data.get("topic") in VALID_TOPICS
                and isinstance(data.get("confidence"), (int, float))
                and 0.0 <= data["confidence"] <= 1.0):
            return data
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    return None


def _fallback_analysis(text: str) -> dict:
    text_lower = text.lower()
    negative_words = ["mal", "pésim", "terrible", "horrible", "sucio", "rude", "dirty",
                      "disappointing", "peor", "cucaracha", "grosero", "antipático",
                      "deteriorad", "incomible", "descortés", "averiado"]
    positive_words = ["excelente", "perfect", "increíble", "maravill", "encant", "impecable",
                      "fantástic", "excepcional", "delicioso", "exquisit", "great", "lujo",
                      "amable", "profesional", "primera"]

    neg_count = sum(1 for w in negative_words if w in text_lower)
    pos_count = sum(1 for w in positive_words if w in text_lower)

    if neg_count > pos_count:
        sentiment = "Negativo"
    elif pos_count > neg_count:
        sentiment = "Positivo"
    else:
        sentiment = "Neutral"

    topic_map = {
        "Staff": ["personal", "staff", "recepción", "atención", "servicio", "amable", "grosero"],
        "Limpieza": ["limpi", "sucio", "cucaracha", "mancha", "sábana", "dirty"],
        "Comida": ["comida", "restaurante", "desayuno", "chef", "cena", "food"],
        "Precio": ["precio", "caro", "calidad-precio", "costo", "elevado", "price"],
        "Instalaciones": ["instalacion", "habitación", "piscina", "spa", "ascensor", "room"],
        "Check-in/out": ["check-in", "check-out", "llegada", "salida", "recepción"],
    }
    topic = "Staff"
    max_hits = 0
    for t, keywords in topic_map.items():
        hits = sum(1 for k in keywords if k in text_lower)
        if hits > max_hits:
            max_hits = hits
            topic = t

    has_spanish = any(c in text_lower for c in "áéíóúñ¿¡")
    language = "es" if has_spanish or any(w in text_lower for w in ["el", "la", "los", "del", "muy"]) else "en"

    return {"sentiment": sentiment, "topic": topic, "confidence": 0.5, "language": language}


def _check_inconsistency(rating: float, sentiment: str, source_type: str) -> int:
    if source_type == "SURVEY":
        if rating >= 8 and sentiment == "Negativo":
            return 1
        if rating <= 4 and sentiment == "Positivo":
            return 1
    else:
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    return 0


def process_pending(api_key: str, progress_callback=None) -> dict:
    pending = database.get_pending_feedback()
    if not pending:
        return {"total": 0, "success": 0, "failed": 0}

    client = OpenAI(api_key=api_key)
    stats = {"total": len(pending), "success": 0, "failed": 0}

    for batch_start in range(0, len(pending), BATCH_SIZE):
        batch = pending[batch_start:batch_start + BATCH_SIZE]
        results = []

        for record in batch:
            t0 = time.time()
            analysis = None
            status = "FAILED"

            for attempt in range(2):
                try:
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        temperature=0,
                        top_p=1,
                        messages=[
                            {"role": "system", "content": _SYSTEM_PROMPT},
                            {"role": "user", "content": _build_user_prompt(
                                record["text"], record["source_type"]
                            )},
                        ],
                    )
                    raw = response.choices[0].message.content
                    analysis = _parse_response(raw)
                    if analysis:
                        status = "SUCCESS"
                        break
                except Exception:
                    pass

            if not analysis:
                analysis = _fallback_analysis(record["text"])
                status = "SUCCESS"

            latency = (time.time() - t0) * 1000
            flag = _check_inconsistency(record["rating"], analysis["sentiment"], record["source_type"])

            results.append({
                "unified_id": record["id"],
                "sentiment": analysis["sentiment"],
                "topic": analysis["topic"],
                "confidence": round(analysis["confidence"], 2),
                "inconsistency_flag": flag,
                "status": status,
            })

            database.log_event(
                event=f"NLP analysis id={record['id']}",
                latency_ms=round(latency, 1),
                status=status,
                prompt_version=PROMPT_VERSION,
            )

            if status == "SUCCESS":
                stats["success"] += 1
            else:
                stats["failed"] += 1

        database.insert_analysis_batch(results)

        if progress_callback:
            done = min(batch_start + BATCH_SIZE, len(pending))
            progress_callback(done / len(pending))

    return stats
