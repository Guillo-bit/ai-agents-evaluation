import json
import time
import random
from openai import OpenAI
from database import insert_analysis, get_pending_feedback, log_event

random.seed(42)

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = ["Positivo", "Neutral", "Negativo"]
VALID_TOPICS = ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"]


def build_prompt(text, source_type):
    """Build the analysis prompt for the LLM."""
    source_context = "una reseña web pública de un huésped" if source_type == "WEB" else "una encuesta interna de satisfacción del hotel"

    return f"""Eres un analista de hospitalidad. Analiza el siguiente comentario que proviene de {source_context}.

Comentario: "{text[:MAX_CHARS]}"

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
- confidence es un float entre 0.0 y 1.0
- language es el código ISO 639-1 del idioma del comentario
- Responde SOLO el JSON, sin texto adicional ni markdown"""


def parse_llm_response(response_text):
    """Parse the LLM response and validate JSON structure."""
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    data = json.loads(cleaned)

    if data.get("sentiment") not in VALID_SENTIMENTS:
        raise ValueError(f"Invalid sentiment: {data.get('sentiment')}")
    if data.get("topic") not in VALID_TOPICS:
        raise ValueError(f"Invalid topic: {data.get('topic')}")

    conf = float(data.get("confidence", 0.0))
    if not (0.0 <= conf <= 1.0):
        conf = max(0.0, min(1.0, conf))
    data["confidence"] = conf

    return data


def fallback_analysis(text):
    """Local fallback when LLM fails."""
    text_lower = text.lower()

    negative_words = ["malo", "mala", "pésimo", "pésima", "horrible", "terrible", "sucio", "sucia",
                      "grosero", "grosera", "ruido", "lento", "frío", "fría", "caro", "cara",
                      "deteriorado", "viejo", "antipático", "decepcionante", "asqueroso", "insectos",
                      "cucarachas", "moho", "peor"]
    positive_words = ["excelente", "maravilloso", "maravillosa", "perfecto", "perfecta", "increíble",
                      "espectacular", "impecable", "delicioso", "deliciosa", "cómodo", "cómoda",
                      "amable", "rápido", "limpio", "limpia", "mejor", "hermoso", "hermosa",
                      "moderno", "moderna", "recomendable", "satisfecho", "satisfecha", "ensueño"]

    neg_count = sum(1 for w in negative_words if w in text_lower)
    pos_count = sum(1 for w in positive_words if w in text_lower)

    if neg_count > pos_count:
        sentiment = "Negativo"
    elif pos_count > neg_count:
        sentiment = "Positivo"
    else:
        sentiment = "Neutral"

    topic_keywords = {
        "Staff": ["personal", "recepción", "servicio", "atención", "amable", "grosero", "profesional", "antipático"],
        "Limpieza": ["limpio", "limpia", "limpieza", "sucio", "sucia", "moho", "pelos", "sábanas", "impecable"],
        "Comida": ["comida", "restaurante", "buffet", "desayuno", "delicioso", "cocina", "sabor"],
        "Precio": ["precio", "caro", "cara", "calidad-precio", "cobran", "vale", "elevado"],
        "Instalaciones": ["instalaciones", "habitación", "piscina", "gimnasio", "spa", "parking", "sala", "moderno"],
        "Check-in/out": ["check-in", "check-out", "llegada", "salida", "registro", "reserva", "cola"],
    }

    best_topic = "Instalaciones"
    best_count = 0
    for topic, keywords in topic_keywords.items():
        count = sum(1 for kw in keywords if kw in text_lower)
        if count > best_count:
            best_count = count
            best_topic = topic

    return {
        "sentiment": sentiment,
        "topic": best_topic,
        "confidence": 0.5,
        "language": "es"
    }


def check_inconsistency(rating, sentiment, source_type):
    """Check for rating/sentiment inconsistency."""
    if source_type == "WEB":
        if rating is not None and rating >= 4 and sentiment == "Negativo":
            return 1
        if rating is not None and rating <= 2 and sentiment == "Positivo":
            return 1
    elif source_type == "SURVEY":
        if rating is not None and rating >= 4 and sentiment == "Negativo":
            return 1
        if rating is not None and rating <= 2 and sentiment == "Positivo":
            return 1
    return 0


def process_batch(client, batch, progress_callback=None):
    """Process a batch of feedback records through the LLM."""
    results = []

    for record in batch:
        record_id = record["id"]
        text = record["text"]
        source_type = record["source_type"]
        rating = record["rating"]

        prompt = build_prompt(text, source_type)
        analysis = None
        status = "FAILED"

        for attempt in range(2):
            try:
                start_time = time.time()
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "Eres un analista de hospitalidad experto. Responde únicamente con JSON válido."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0,
                    top_p=1,
                )
                latency = (time.time() - start_time) * 1000

                response_text = response.choices[0].message.content
                analysis = parse_llm_response(response_text)
                status = "SUCCESS"

                log_event(
                    event=f"LLM_ANALYSIS_ID_{record_id}",
                    latency_ms=round(latency, 2),
                    status="SUCCESS",
                    prompt_version=PROMPT_VERSION
                )
                break

            except Exception as e:
                log_event(
                    event=f"LLM_ERROR_ID_{record_id}_ATTEMPT_{attempt+1}",
                    latency_ms=0,
                    status=f"ERROR: {str(e)[:200]}",
                    prompt_version=PROMPT_VERSION
                )
                if attempt == 1:
                    analysis = fallback_analysis(text)
                    status = "SUCCESS"
                    log_event(
                        event=f"FALLBACK_USED_ID_{record_id}",
                        latency_ms=0,
                        status="FALLBACK",
                        prompt_version=PROMPT_VERSION
                    )

        if analysis:
            inconsistency = check_inconsistency(rating, analysis["sentiment"], source_type)
            insert_analysis(
                unified_id=record_id,
                sentiment=analysis["sentiment"],
                topic=analysis["topic"],
                confidence=analysis["confidence"],
                inconsistency_flag=inconsistency,
                status=status
            )
            results.append({"id": record_id, "status": status, "analysis": analysis})
        else:
            insert_analysis(
                unified_id=record_id,
                sentiment="Neutral",
                topic="Instalaciones",
                confidence=0.0,
                inconsistency_flag=0,
                status="FAILED"
            )
            results.append({"id": record_id, "status": "FAILED", "analysis": None})

        if progress_callback:
            progress_callback()

    return results


def process_all_pending(api_key, progress_callback=None):
    """Process all pending feedback records in batches of BATCH_SIZE."""
    client = OpenAI(api_key=api_key)

    pending = get_pending_feedback()
    if not pending:
        return {"total": 0, "processed": 0, "failed": 0}

    pending_list = [dict(row) for row in pending]

    total = len(pending_list)
    processed = 0
    failed = 0

    for i in range(0, total, BATCH_SIZE):
        batch = pending_list[i:i + BATCH_SIZE]

        log_event(
            event=f"BATCH_START_{i//BATCH_SIZE + 1}",
            latency_ms=0,
            status="PROCESSING",
            prompt_version=PROMPT_VERSION
        )

        results = process_batch(client, batch, progress_callback)

        for r in results:
            if r["status"] == "SUCCESS":
                processed += 1
            else:
                failed += 1

        log_event(
            event=f"BATCH_END_{i//BATCH_SIZE + 1}",
            latency_ms=0,
            status="COMPLETED",
            prompt_version=PROMPT_VERSION
        )

    return {"total": total, "processed": processed, "failed": failed}
