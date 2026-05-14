"""Motor NLP: análisis de sentimiento y tópicos con gpt-4o-mini, batches de 10."""

import json
import time
import re
from openai import OpenAI

import database

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}

SYSTEM_PROMPT = """Eres un analista de hospitalidad experto. Analiza el siguiente comentario de un huésped de hotel.
El comentario proviene de una fuente de tipo: {source_type}.
Responde ÚNICAMENTE con un JSON válido, sin texto adicional, con esta estructura exacta:
{{
  "sentiment": "Positivo | Neutral | Negativo",
  "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
  "confidence": 0.0,
  "language": "es | en | fr | etc"
}}
Reglas:
- sentiment debe ser exactamente uno de: Positivo, Neutral, Negativo.
- topic debe ser exactamente uno de: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out.
- confidence es un float entre 0.0 y 1.0.
- language es el código ISO 639-1 del idioma del comentario."""


def _parse_json_response(text: str) -> dict | None:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    if data.get("sentiment") not in VALID_SENTIMENTS:
        return None
    if data.get("topic") not in VALID_TOPICS:
        return None
    conf = data.get("confidence")
    if not isinstance(conf, (int, float)) or conf < 0 or conf > 1:
        return None
    return data


def _fallback_local(text: str) -> dict:
    lower = text.lower()
    neg_words = ["pésimo", "terrible", "malo", "sucia", "fría", "caro", "ruido",
                 "grosero", "deteriorad", "caótico", "lento", "cerrado", "queja",
                 "decepcion", "no recomiendo", "inaceptable"]
    pos_words = ["excelente", "increíble", "perfecto", "delicioso", "espectacular",
                 "amable", "impecable", "satisfecho", "rápido", "superó", "recomend",
                 "hermosa", "gran", "contento"]

    neg_score = sum(1 for w in neg_words if w in lower)
    pos_score = sum(1 for w in pos_words if w in lower)

    if pos_score > neg_score:
        sentiment = "Positivo"
    elif neg_score > pos_score:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_map = {
        "Staff": ["personal", "recepción", "atención", "servicio", "ayud", "staff", "grosero"],
        "Limpieza": ["limpi", "sucia", "olor", "impecable", "aseo"],
        "Comida": ["comida", "buffet", "desayuno", "restaurante", "plato", "delicioso", "sabor"],
        "Precio": ["precio", "caro", "calidad-precio", "vale", "cobr", "relación"],
        "Instalaciones": ["instalacion", "piscina", "habitación", "gimnasio", "spa", "área", "modern", "renov"],
        "Check-in/out": ["check-in", "check-out", "llegada", "salida", "registro", "espera"],
    }
    topic = "Instalaciones"
    best = 0
    for t, keywords in topic_map.items():
        score = sum(1 for k in keywords if k in lower)
        if score > best:
            best = score
            topic = t

    return {"sentiment": sentiment, "topic": topic, "confidence": 0.5, "language": "es"}


def _check_inconsistency(rating: float | None, sentiment: str, source_type: str) -> int:
    if rating is None:
        return 0
    if source_type == "SURVEY":
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    else:
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    return 0


def process_pending(api_key: str, progress_callback=None) -> dict:
    """Procesa todos los registros pendientes. Devuelve stats."""
    pending = database.get_pending_feedback()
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
            text = record["text"][:MAX_CHARS]
            source_type = record["source_type"]
            t0 = time.time()

            result = None
            for attempt in range(2):
                try:
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        temperature=0,
                        top_p=1,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT.format(source_type=source_type)},
                            {"role": "user", "content": text},
                        ],
                    )
                    raw = response.choices[0].message.content
                    result = _parse_json_response(raw)
                    if result:
                        break
                except Exception:
                    pass

            latency = (time.time() - t0) * 1000

            if result:
                flag = _check_inconsistency(record["rating"], result["sentiment"], source_type)
                batch_results.append({
                    "unified_id": record["id"],
                    "sentiment": result["sentiment"],
                    "topic": result["topic"],
                    "confidence": result["confidence"],
                    "inconsistency_flag": flag,
                    "status": "SUCCESS",
                })
                success_count += 1
                database.insert_log("NLP_ANALYSIS", latency, "SUCCESS", PROMPT_VERSION)
            else:
                fallback = _fallback_local(text)
                flag = _check_inconsistency(record["rating"], fallback["sentiment"], source_type)
                batch_results.append({
                    "unified_id": record["id"],
                    "sentiment": fallback["sentiment"],
                    "topic": fallback["topic"],
                    "confidence": fallback["confidence"],
                    "inconsistency_flag": flag,
                    "status": "FAILED",
                })
                failed_count += 1
                database.insert_log("NLP_FALLBACK", latency, "FAILED", PROMPT_VERSION)

        database.insert_analysis(batch_results)

        if progress_callback:
            processed = min(batch_start + BATCH_SIZE, total)
            progress_callback(processed, total)

    return {"total": total, "success": success_count, "failed": failed_count}
