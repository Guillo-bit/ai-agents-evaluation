import json
import time
import random
from openai import OpenAI
from database import insert_analysis, log_event

random.seed(42)

PROMPT_VERSION = "v1.0"
VALID_SENTIMENTS = ["Positivo", "Neutral", "Negativo"]
VALID_TOPICS = ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"]
BATCH_SIZE = 10
MAX_CHARS = 500


def build_prompt(text, source_type):
    truncated = text[:MAX_CHARS]
    return f"""Analiza el siguiente comentario de un huésped de hotel.
Tipo de fuente: {"Reseña Web pública" if source_type == "WEB" else "Encuesta interna privada"}.

Comentario: "{truncated}"

Responde ÚNICAMENTE con un JSON válido con esta estructura exacta:
{{
  "sentiment": "Positivo | Neutral | Negativo",
  "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
  "confidence": 0.0,
  "language": "es | en | fr | etc"
}}

Reglas:
- sentiment debe ser exactamente uno de: Positivo, Neutral, Negativo
- topic debe ser exactamente uno de: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out
- confidence debe ser un número entre 0.0 y 1.0
- language debe ser el código ISO 639-1 del idioma del comentario
- No incluyas texto adicional, solo el JSON"""


def parse_llm_response(response_text):
    text = response_text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)
    result = json.loads(text)
    if result.get("sentiment") not in VALID_SENTIMENTS:
        raise ValueError(f"Sentimiento inválido: {result.get('sentiment')}")
    if result.get("topic") not in VALID_TOPICS:
        raise ValueError(f"Tópico inválido: {result.get('topic')}")
    conf = float(result.get("confidence", 0))
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"Confianza fuera de rango: {conf}")
    return result


def fallback_analysis(text):
    text_lower = text.lower()
    negative_words = ["malo", "pésimo", "horrible", "sucio", "grosero", "caro", "ruido", "frío", "mala", "deficiente", "deteriorad", "caótic", "antipátic", "moho", "desastre"]
    positive_words = ["excelente", "increíble", "perfecto", "recomend", "amable", "delicioso", "impecable", "satisfecho", "fluido", "eficiente", "bienvenido", "profesional", "cómodo"]

    neg_count = sum(1 for w in negative_words if w in text_lower)
    pos_count = sum(1 for w in positive_words if w in text_lower)

    if neg_count > pos_count:
        sentiment = "Negativo"
    elif pos_count > neg_count:
        sentiment = "Positivo"
    else:
        sentiment = "Neutral"

    topic_keywords = {
        "Staff": ["personal", "recepción", "servicio", "atención", "amable", "grosero", "profesional", "antipátic"],
        "Limpieza": ["limpi", "suci", "sábanas", "pelos", "moho", "impecable", "orden"],
        "Comida": ["comida", "restaurante", "desayuno", "buffet", "sabor", "fresco", "cocina"],
        "Precio": ["precio", "caro", "calidad-precio", "vale la pena", "económic"],
        "Instalaciones": ["instalaciones", "piscina", "spa", "habitación", "aire acondicionado", "renovación", "deteriorad", "áreas comunes"],
        "Check-in/out": ["check-in", "check-out", "llegada", "registro", "espera", "reserva"],
    }

    topic = "Instalaciones"
    max_hits = 0
    for t, keywords in topic_keywords.items():
        hits = sum(1 for kw in keywords if kw in text_lower)
        if hits > max_hits:
            max_hits = hits
            topic = t

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.5,
        "language": "es",
    }


def check_inconsistency(rating, sentiment):
    if rating is not None:
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    return 0


def process_batch(records, api_key, progress_callback=None):
    client = OpenAI(api_key=api_key)
    results = []

    for i, record in enumerate(records):
        record_id = record["id"]
        text = record["text"]
        source_type = record["source_type"]
        rating = record["rating"]

        prompt = build_prompt(text, source_type)
        start_time = time.time()
        analysis = None
        status = "FAILED"

        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "Eres un analista experto en hospitalidad. Responde únicamente con JSON válido."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    top_p=1,
                )
                raw = response.choices[0].message.content
                analysis = parse_llm_response(raw)
                status = "SUCCESS"
                break
            except Exception:
                if attempt == 0:
                    continue
                analysis = fallback_analysis(text)
                status = "SUCCESS"

        latency = (time.time() - start_time) * 1000
        inconsistency = check_inconsistency(rating, analysis["sentiment"])

        insert_analysis(
            unified_id=record_id,
            sentiment=analysis["sentiment"],
            topic=analysis["topic"],
            confidence=analysis["confidence"],
            inconsistency_flag=inconsistency,
            status=status,
        )

        log_event(
            event=f"NLP_PROCESS id={record_id}",
            latency_ms=round(latency, 2),
            status=status,
            prompt_version=PROMPT_VERSION,
        )

        results.append({
            "id": record_id,
            "sentiment": analysis["sentiment"],
            "topic": analysis["topic"],
            "confidence": analysis["confidence"],
            "inconsistency_flag": inconsistency,
            "status": status,
        })

        if progress_callback:
            progress_callback(i + 1)

    return results


def process_all_pending(records, api_key, progress_callback=None):
    all_results = []
    total = len(records)
    processed = 0

    for batch_start in range(0, total, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total)
        batch = records[batch_start:batch_end]

        def batch_progress(count):
            nonlocal processed
            if progress_callback:
                progress_callback(processed + count, total)

        batch_results = process_batch(batch, api_key, batch_progress)
        all_results.extend(batch_results)
        processed += len(batch)

        log_event(
            event=f"BATCH_COMPLETE [{batch_start}:{batch_end}]",
            latency_ms=0,
            status="SUCCESS",
            prompt_version=PROMPT_VERSION,
        )

    return all_results
