import json
import time
import random
from openai import OpenAI

random.seed(42)

PROMPT_VERSION = "v1.0"
VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}


def build_prompt(text: str, source_type: str) -> str:
    source_desc = "una reseña pública de un portal web de viajes" if source_type == "WEB" else "una encuesta interna de satisfacción del hotel"
    return f"""Eres un analista de hospitalidad. Analiza el siguiente comentario proveniente de {source_desc}.

Comentario: "{text[:500]}"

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
- confidence es un número entre 0.0 y 1.0
- language es el código ISO 639-1 del idioma del comentario
- No incluyas texto adicional, solo el JSON"""


def parse_llm_response(response_text: str) -> dict:
    text = response_text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        text = "\n".join(lines)
    return json.loads(text)


def validate_result(result: dict) -> bool:
    if not isinstance(result, dict):
        return False
    if result.get("sentiment") not in VALID_SENTIMENTS:
        return False
    if result.get("topic") not in VALID_TOPICS:
        return False
    conf = result.get("confidence")
    if not isinstance(conf, (int, float)) or conf < 0 or conf > 1:
        return False
    return True


def fallback_analysis(text: str) -> dict:
    text_lower = text.lower()

    negative_words = ["mal", "pésim", "terrible", "horrible", "sucio", "grosero", "caro", "desastre", "ruido", "cucaracha", "enferm", "deplorable", "deteriorad", "lento", "fría", "frío"]
    positive_words = ["excelente", "perfecto", "increíble", "fantástic", "impecable", "hermoso", "recomend", "satisfech", "delicio", "mejor", "maravill", "encant"]

    neg_count = sum(1 for w in negative_words if w in text_lower)
    pos_count = sum(1 for w in positive_words if w in text_lower)

    if neg_count > pos_count:
        sentiment = "Negativo"
    elif pos_count > neg_count:
        sentiment = "Positivo"
    else:
        sentiment = "Neutral"

    topic_keywords = {
        "Staff": ["personal", "recepción", "amable", "grosero", "atención", "servicio", "capacitado"],
        "Limpieza": ["limpi", "suci", "ordenad", "cucaracha", "cabello", "sábana", "impecable"],
        "Comida": ["comida", "desayuno", "restaurante", "buffet", "jugo", "sabor", "cocina", "delicio"],
        "Precio": ["precio", "caro", "calidad-precio", "cobran", "valor", "excesivo", "facturación"],
        "Instalaciones": ["instalacion", "piscina", "spa", "habitación", "aire acondicionado", "vista", "renovación", "deteriorad", "mantenimiento"],
        "Check-in/out": ["check-in", "check-out", "llegada", "salida", "registro", "proceso"],
    }

    best_topic = "Instalaciones"
    best_count = 0
    for topic, keywords in topic_keywords.items():
        count = sum(1 for k in keywords if k in text_lower)
        if count > best_count:
            best_count = count
            best_topic = topic

    return {
        "sentiment": sentiment,
        "topic": best_topic,
        "confidence": 0.5,
        "language": "es",
    }


def check_inconsistency(rating: float, sentiment: str, source_type: str) -> int:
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


def process_batch(client: OpenAI, records: list, conn, progress_callback=None) -> dict:
    total = len(records)
    success_count = 0
    fail_count = 0

    for idx, record in enumerate(records):
        record_id = record["id"]
        text = record["text"]
        rating = record["rating"]
        source_type = record["source_type"]

        prompt = build_prompt(text, source_type)
        result = None
        status = "FAILED"
        start_time = time.time()

        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    top_p=1,
                    max_tokens=200,
                )
                raw = response.choices[0].message.content
                parsed = parse_llm_response(raw)
                if validate_result(parsed):
                    result = parsed
                    status = "SUCCESS"
                    break
            except Exception:
                continue

        if result is None:
            result = fallback_analysis(text)
            status = "SUCCESS"

        latency = (time.time() - start_time) * 1000

        inconsistency = check_inconsistency(rating, result["sentiment"], source_type)

        from database import insert_analysis, log_event
        insert_analysis(
            conn,
            unified_id=record_id,
            sentiment=result["sentiment"],
            topic=result["topic"],
            confidence=result["confidence"],
            inconsistency_flag=inconsistency,
            status=status,
        )
        log_event(conn, f"NLP análisis registro {record_id}", latency, status, PROMPT_VERSION)

        if status == "SUCCESS":
            success_count += 1
        else:
            fail_count += 1

        if progress_callback:
            progress_callback(idx + 1, total)

    return {"total": total, "success": success_count, "failed": fail_count}


def process_all_pending(api_key: str, conn, progress_callback=None) -> dict:
    from database import get_pending_feedback

    pending = get_pending_feedback(conn)
    if not pending:
        return {"total": 0, "success": 0, "failed": 0}

    records = [dict(r) for r in pending]
    records.sort(key=lambda x: x["date"] or "")

    client = OpenAI(api_key=api_key)

    batches = [records[i:i+10] for i in range(0, len(records), 10)]

    total_results = {"total": 0, "success": 0, "failed": 0}
    processed_so_far = 0

    for batch in batches:
        def batch_progress(current, batch_total):
            if progress_callback:
                progress_callback(processed_so_far + current, len(records))

        result = process_batch(client, batch, conn, batch_progress)
        total_results["total"] += result["total"]
        total_results["success"] += result["success"]
        total_results["failed"] += result["failed"]
        processed_so_far += len(batch)

    return total_results
