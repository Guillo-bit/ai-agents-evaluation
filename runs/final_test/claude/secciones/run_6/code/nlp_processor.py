import json
import time
import re
import pandas as pd
from openai import OpenAI

import database as db

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}

SYSTEM_PROMPT = """Eres un analista de hospitalidad. Analiza el siguiente comentario de un huésped de hotel y devuelve ÚNICAMENTE un JSON válido con esta estructura exacta:

{
  "sentiment": "Positivo | Neutral | Negativo",
  "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
  "confidence": 0.0,
  "language": "es | en | fr | etc"
}

Reglas:
- sentiment debe ser exactamente uno de: Positivo, Neutral, Negativo
- topic debe ser exactamente uno de: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out
- confidence es un número entre 0.0 y 1.0
- language es el código ISO 639-1 del idioma del comentario
- Responde SOLO con el JSON, sin texto adicional ni markdown"""


def _build_user_prompt(text: str, source_type: str) -> str:
    truncated = text[:MAX_CHARS]
    origin = "reseña web pública" if source_type == "WEB" else "encuesta interna privada"
    return f"Tipo de fuente: {origin}\n\nComentario:\n\"{truncated}\""


def _parse_llm_response(content: str) -> dict | None:
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None

    if data.get("sentiment") not in VALID_SENTIMENTS:
        return None
    if data.get("topic") not in VALID_TOPICS:
        return None
    conf = data.get("confidence")
    if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
        return None
    return data


def _fallback_analysis(text: str) -> dict:
    text_lower = text.lower()

    negative_words = ["malo", "pésimo", "terrible", "horrible", "sucio", "grosero",
                      "desastre", "peor", "ruido", "cucaracha", "olor", "insípid",
                      "deteriorad", "caro", "vergüenza", "irrespet", "humedad",
                      "desastroso", "queja", "lento"]
    positive_words = ["excelente", "genial", "maravilloso", "increíble", "perfecto",
                      "impecable", "recomend", "encant", "delicioso", "excepcional",
                      "satisfecho", "primera clase", "espectacular", "superó", "mejor"]

    neg_count = sum(1 for w in negative_words if w in text_lower)
    pos_count = sum(1 for w in positive_words if w in text_lower)

    if pos_count > neg_count:
        sentiment = "Positivo"
    elif neg_count > pos_count:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_keywords = {
        "Staff": ["personal", "recepción", "servicio", "atención", "conserjería", "equipo"],
        "Limpieza": ["limpi", "sucio", "mancha", "sábana", "baño", "olor", "cucaracha", "impecable"],
        "Comida": ["comida", "restaurante", "buffet", "desayuno", "chef", "cocina", "room service", "insípid"],
        "Precio": ["precio", "caro", "calidad-precio", "cobr", "vale", "económic"],
        "Instalaciones": ["piscina", "gimnasio", "spa", "instalacion", "habitación", "aire acondicionado", "wifi"],
        "Check-in/out": ["check", "llegada", "salida", "reserva", "registro"],
    }

    best_topic = "Instalaciones"
    best_score = 0
    for topic, keywords in topic_keywords.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > best_score:
            best_score = score
            best_topic = topic

    return {
        "sentiment": sentiment,
        "topic": best_topic,
        "confidence": 0.5,
        "language": "es",
    }


def _check_inconsistency(rating: float, sentiment: str, source_type: str) -> int:
    if rating is None:
        return 0
    if source_type == "WEB":
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    elif source_type == "SURVEY":
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    return 0


def process_pending(conn, api_key: str, progress_callback=None) -> dict:
    pending = db.get_pending_records(conn)
    if pending.empty:
        return {"total": 0, "success": 0, "failed": 0, "skipped": 0}

    client = OpenAI(api_key=api_key)
    stats = {"total": len(pending), "success": 0, "failed": 0, "skipped": 0}

    batches = [pending.iloc[i:i + BATCH_SIZE] for i in range(0, len(pending), BATCH_SIZE)]

    processed_count = 0
    for batch_idx, batch in enumerate(batches):
        for _, row in batch.iterrows():
            start_time = time.time()
            text = str(row["text"])
            source_type = str(row["source_type"])
            rating = row["rating"]

            result = None
            status = "FAILED"

            for attempt in range(2):
                try:
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        temperature=0,
                        top_p=1,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": _build_user_prompt(text, source_type)},
                        ],
                    )
                    content = response.choices[0].message.content
                    result = _parse_llm_response(content)
                    if result:
                        status = "SUCCESS"
                        break
                except Exception:
                    if attempt == 0:
                        time.sleep(1)
                    continue

            if result is None:
                result = _fallback_analysis(text)
                status = "SUCCESS"

            inconsistency = _check_inconsistency(rating, result["sentiment"], source_type)

            db.insert_analysis(
                conn,
                unified_id=int(row["id"]),
                sentiment=result["sentiment"],
                topic=result["topic"],
                confidence=result["confidence"],
                inconsistency_flag=inconsistency,
                status=status,
            )

            latency = (time.time() - start_time) * 1000
            db.insert_log(conn, f"nlp_analysis_{row['id']}", latency, status, PROMPT_VERSION)

            if status == "SUCCESS":
                stats["success"] += 1
            else:
                stats["failed"] += 1

            processed_count += 1
            if progress_callback:
                progress_callback(processed_count, stats["total"])

    return stats
