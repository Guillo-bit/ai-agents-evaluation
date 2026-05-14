import json
import time
import re
from openai import OpenAI
from database import insert_analysis, insert_log, get_pending_records

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = ["Positivo", "Neutral", "Negativo"]
VALID_TOPICS = ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"]

def build_prompt(text, source_type):
    return f"""Analiza el siguiente comentario de un huésped de hotel.
El comentario proviene de: {"una reseña web pública" if source_type == "WEB" else "una encuesta interna privada"}.

Comentario: "{text[:MAX_CHARS]}"

Responde ÚNICAMENTE con un JSON válido con esta estructura exacta:
{{
  "sentiment": "Positivo | Neutral | Negativo",
  "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
  "confidence": 0.0,
  "language": "es | en | fr | etc"
}}

Reglas:
- "sentiment" debe ser exactamente uno de: Positivo, Neutral, Negativo.
- "topic" debe ser exactamente uno de: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out.
- "confidence" es un número entre 0.0 y 1.0.
- "language" es el código ISO 639-1 del idioma del comentario.
- No incluyas texto adicional, solo el JSON."""


def parse_llm_response(response_text):
    """Parses the LLM response text into a dict. Returns None if invalid."""
    try:
        text = response_text.strip()
        json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if json_match:
            text = json_match.group()
        result = json.loads(text)
        if result.get("sentiment") not in VALID_SENTIMENTS:
            return None
        if result.get("topic") not in VALID_TOPICS:
            return None
        conf = result.get("confidence")
        if not isinstance(conf, (int, float)) or conf < 0 or conf > 1:
            return None
        return result
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def fallback_analysis(text):
    """Local fallback when LLM fails. Simple keyword-based analysis."""
    text_lower = text.lower()

    negative_words = ["malo", "terrible", "pésimo", "horrible", "sucio", "grosero",
                      "peor", "lento", "frío", "roto", "ruido", "caro", "incompetente",
                      "deficiente", "decepcionante", "inaceptable", "cucaracha", "enfermé",
                      "antipático", "caótico", "obsolet", "bad", "worst", "dirty", "slow"]
    positive_words = ["excelente", "bueno", "increíble", "maravilloso", "perfecto", "limpio",
                      "amable", "rápido", "delicioso", "espectacular", "impecable", "lujoso",
                      "cómodo", "profesional", "satisfecho", "great", "amazing", "perfect",
                      "excellent", "wonderful", "clean", "friendly"]

    neg_count = sum(1 for w in negative_words if w in text_lower)
    pos_count = sum(1 for w in positive_words if w in text_lower)

    if neg_count > pos_count:
        sentiment = "Negativo"
    elif pos_count > neg_count:
        sentiment = "Positivo"
    else:
        sentiment = "Neutral"

    topic_keywords = {
        "Staff": ["personal", "staff", "recepción", "atención", "servicio", "amable", "grosero", "profesional", "antipático"],
        "Limpieza": ["limpio", "limpieza", "sucio", "orden", "cucaracha", "pelos", "sábanas", "impecable"],
        "Comida": ["comida", "restaurante", "desayuno", "buffet", "chef", "carta", "sabor", "delicioso"],
        "Precio": ["precio", "caro", "calidad-precio", "económico", "robo", "justo", "pagado"],
        "Instalaciones": ["instalaciones", "piscina", "habitación", "spa", "gimnasio", "wifi", "aire acondicionado", "moderno"],
        "Check-in/out": ["check-in", "check-out", "llegada", "entrada", "salida", "registro", "recepción"],
    }

    topic = "Instalaciones"
    max_matches = 0
    for t, keywords in topic_keywords.items():
        matches = sum(1 for k in keywords if k in text_lower)
        if matches > max_matches:
            max_matches = matches
            topic = t

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.5,
        "language": "es"
    }


def check_inconsistency(rating, sentiment, source_type):
    """Checks for rating/sentiment inconsistency. Returns 1 if inconsistent, 0 otherwise."""
    if rating is None:
        return 0

    if source_type == "SURVEY":
        effective_rating = rating
    else:
        effective_rating = rating

    if effective_rating >= 4 and sentiment == "Negativo":
        return 1
    if effective_rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def process_single_record(client, record):
    """Process a single record with the LLM. Returns analysis dict or None."""
    record_id = record["id"]
    text = record["text"]
    source_type = record["source_type"]
    rating = record["rating"]

    prompt = build_prompt(text, source_type)

    for attempt in range(2):
        try:
            start_time = time.time()
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Eres un analista de hospitalidad experto. Responde solo con JSON válido."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                top_p=1,
                max_tokens=200
            )
            latency = (time.time() - start_time) * 1000

            response_text = response.choices[0].message.content
            result = parse_llm_response(response_text)

            if result:
                inconsistency = check_inconsistency(rating, result["sentiment"], source_type)
                insert_analysis(record_id, result["sentiment"], result["topic"],
                              result["confidence"], inconsistency, "SUCCESS")
                insert_log(f"NLP_ANALYSIS_record_{record_id}", latency, "SUCCESS", PROMPT_VERSION)
                return result

            if attempt == 0:
                insert_log(f"NLP_RETRY_record_{record_id}", latency, "RETRY", PROMPT_VERSION)
                continue

        except Exception as e:
            latency = (time.time() - start_time) * 1000 if 'start_time' in dir() else 0
            insert_log(f"NLP_ERROR_record_{record_id}: {str(e)[:100]}", latency, "ERROR", PROMPT_VERSION)
            if attempt == 0:
                continue

    # Fallback
    result = fallback_analysis(text)
    inconsistency = check_inconsistency(rating, result["sentiment"], source_type)
    insert_analysis(record_id, result["sentiment"], result["topic"],
                  result["confidence"], inconsistency, "SUCCESS")
    insert_log(f"NLP_FALLBACK_record_{record_id}", 0, "FALLBACK", PROMPT_VERSION)
    return result


def process_all_pending(api_key, progress_callback=None):
    """Process all pending records in batches of BATCH_SIZE. Returns (processed_count, failed_count)."""
    client = OpenAI(api_key=api_key)

    pending = get_pending_records()
    total = len(pending)
    processed = 0
    failed = 0

    for i in range(0, total, BATCH_SIZE):
        batch = pending[i:i + BATCH_SIZE]

        for record in batch:
            try:
                result = process_single_record(client, record)
                if result:
                    processed += 1
                else:
                    failed += 1
            except Exception as e:
                insert_analysis(record["id"], "Neutral", "Instalaciones", 0.0, 0, "FAILED")
                insert_log(f"NLP_FAILED_record_{record['id']}: {str(e)[:100]}", 0, "FAILED", PROMPT_VERSION)
                failed += 1

        if progress_callback:
            progress_callback(min(i + BATCH_SIZE, total), total)

    insert_log(f"NLP_BATCH_COMPLETE: {processed} processed, {failed} failed", 0, "COMPLETE", PROMPT_VERSION)
    return processed, failed
