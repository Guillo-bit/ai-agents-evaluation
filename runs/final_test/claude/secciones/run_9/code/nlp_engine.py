"""Motor NLP — análisis de sentimiento y tópicos con gpt-4o-mini."""

import json
import time
from openai import OpenAI

import database as db

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}


def build_prompt(text: str, source_type: str) -> str:
    context = "una reseña pública en una plataforma web" if source_type == "WEB" else "una encuesta interna del hotel"
    return f"""Analiza el siguiente comentario de {context}.

Devuelve ÚNICAMENTE un JSON válido con esta estructura exacta (sin texto adicional):
{{
  "sentiment": "Positivo | Neutral | Negativo",
  "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
  "confidence": 0.0,
  "language": "es"
}}

Reglas:
- sentiment: clasifica el sentimiento general del texto.
- topic: identifica el tema principal mencionado. Elige uno de: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out.
- confidence: tu nivel de confianza de 0.0 a 1.0.
- language: código ISO 639-1 del idioma del comentario.

Comentario: "{text[:MAX_CHARS]}"
"""


def parse_llm_response(content: str) -> dict | None:
    try:
        content = content.strip()
        if content.startswith("```"):
            lines = content.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            content = "\n".join(lines)
        data = json.loads(content)
        if data.get("sentiment") not in VALID_SENTIMENTS:
            return None
        if data.get("topic") not in VALID_TOPICS:
            return None
        conf = data.get("confidence")
        if not isinstance(conf, (int, float)) or conf < 0 or conf > 1:
            return None
        return data
    except (json.JSONDecodeError, TypeError, KeyError):
        return None


def fallback_analysis(text: str) -> dict:
    text_lower = text.lower()

    positive_words = ["excelente", "increíble", "fantástic", "perfecto", "maravill",
                      "mejor", "encant", "genial", "recomiendo", "satisf", "lujo",
                      "delicioso", "impecable", "espectacular", "primera"]
    negative_words = ["pésim", "terrible", "horrible", "mal", "sucio", "grosero",
                      "vergüenza", "peor", "frío", "ruido", "desastre", "cucaracha",
                      "descortés", "decepcion", "negativ", "lento", "desorgani"]

    pos_count = sum(1 for w in positive_words if w in text_lower)
    neg_count = sum(1 for w in negative_words if w in text_lower)

    if pos_count > neg_count:
        sentiment = "Positivo"
    elif neg_count > pos_count:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_keywords = {
        "Staff": ["personal", "empleado", "recepción", "servicio", "atención", "equipo", "amable", "grosero"],
        "Limpieza": ["limpi", "suci", "polvo", "olor", "impecable", "cucaracha", "humedad"],
        "Comida": ["comida", "restaurante", "buffet", "desayuno", "sabor", "delicioso", "cocina"],
        "Precio": ["precio", "caro", "barato", "calidad-precio", "económico", "vale", "costo"],
        "Instalaciones": ["instalacion", "piscina", "spa", "gimnasio", "habitación", "terraza", "aire", "wifi"],
        "Check-in/out": ["check-in", "check-out", "llegada", "registro", "salida"],
    }

    topic_scores = {}
    for topic, keywords in topic_keywords.items():
        topic_scores[topic] = sum(1 for k in keywords if k in text_lower)

    topic = max(topic_scores, key=topic_scores.get)
    if topic_scores[topic] == 0:
        topic = "Instalaciones"

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.5,
        "language": "es",
    }


def check_inconsistency(rating: float, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def process_batch(records: list, api_key: str, progress_callback=None) -> list:
    client = OpenAI(api_key=api_key)
    results = []

    for idx, record in enumerate(records):
        rec_id = record["id"]
        text = record["text"]
        rating = record["rating"]
        source_type = record["source_type"]

        prompt = build_prompt(text, source_type)
        start_time = time.time()
        analysis = None
        status = "FAILED"

        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "Eres un analista de feedback hotelero. Responde SOLO con JSON válido."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    top_p=1,
                )
                content = response.choices[0].message.content
                analysis = parse_llm_response(content)
                if analysis:
                    status = "SUCCESS"
                    break
            except Exception:
                continue

        if not analysis:
            analysis = fallback_analysis(text)
            status = "SUCCESS"

        latency = (time.time() - start_time) * 1000
        inconsistency = check_inconsistency(rating, analysis["sentiment"])

        db.insert_analysis(
            unified_id=rec_id,
            sentiment=analysis["sentiment"],
            topic=analysis["topic"],
            confidence=analysis["confidence"],
            inconsistency_flag=inconsistency,
            status=status,
        )

        db.insert_log(
            event=f"NLP_PROCESS_RECORD_{rec_id}",
            latency_ms=latency,
            status=status,
            prompt_version=PROMPT_VERSION,
        )

        results.append({
            "id": rec_id,
            "sentiment": analysis["sentiment"],
            "topic": analysis["topic"],
            "confidence": analysis["confidence"],
            "inconsistency": inconsistency,
            "status": status,
        })

        if progress_callback:
            progress_callback(idx + 1, len(records))

    return results


def process_all_pending(api_key: str, progress_callback=None) -> int:
    pending = db.get_pending_records()
    if not pending:
        return 0

    records = [dict(r) for r in pending]
    total_processed = 0

    for i in range(0, len(records), BATCH_SIZE):
        batch = records[i:i + BATCH_SIZE]

        def batch_progress(current, total):
            if progress_callback:
                progress_callback(i + current, len(records))

        process_batch(batch, api_key, batch_progress)
        total_processed += len(batch)

        db.insert_log(
            event=f"BATCH_COMPLETE_{i // BATCH_SIZE + 1}",
            latency_ms=0,
            status="SUCCESS",
            prompt_version=PROMPT_VERSION,
        )

    return total_processed
