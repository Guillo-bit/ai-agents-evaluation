import openai
import json
import time
import re
import database

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROMPT_VERSION = "v1.0"
MODEL = "gpt-4o-mini"
BATCH_SIZE = 10
MAX_CHARS = 500
VALID_SENTIMENTS = ["Positivo", "Neutral", "Negativo"]
VALID_TOPICS = ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"]


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
def build_prompt(text, source_type):
    """Return a (system_message, user_message) tuple for the LLM."""
    if source_type == "WEB":
        context = "reseña pública de un huésped"
    else:
        context = "encuesta interna del hotel"

    sentiments_str = ", ".join(VALID_SENTIMENTS)
    topics_str = ", ".join(VALID_TOPICS)

    system_message = (
        "Eres un analista experto en feedback hotelero. "
        f"El siguiente texto es una {context}. "
        "Analiza el texto y devuelve ÚNICAMENTE un JSON con las siguientes claves:\n"
        f'- "sentiment": uno de [{sentiments_str}]\n'
        f'- "topic": uno de [{topics_str}]\n'
        '- "confidence": un float entre 0.0 y 1.0 que indica tu nivel de confianza\n'
        '- "language": código ISO 639-1 del idioma del texto (por ejemplo "es", "en")\n\n'
        "Responde SOLO con el JSON válido, sin texto adicional ni bloques de código."
    )

    user_message = text[:MAX_CHARS]

    return system_message, user_message


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
def parse_llm_response(content):
    """Parse and validate the JSON returned by the LLM.

    Returns a dict with sentiment, topic, confidence, language on success,
    or None if parsing/validation fails.
    """
    parsed = None

    # Attempt 1: direct JSON parse
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        pass

    # Attempt 2: extract from markdown code block
    if parsed is None:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(1))
            except (json.JSONDecodeError, TypeError):
                pass

    if parsed is None:
        return None

    # Validate required fields
    sentiment = parsed.get("sentiment")
    topic = parsed.get("topic")
    confidence = parsed.get("confidence")

    if sentiment not in VALID_SENTIMENTS:
        return None
    if topic not in VALID_TOPICS:
        return None

    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return None

    if not (0.0 <= confidence <= 1.0):
        return None

    parsed["confidence"] = confidence
    return parsed


# ---------------------------------------------------------------------------
# Fallback keyword-based analysis
# ---------------------------------------------------------------------------
def fallback_analysis(text):
    """Simple keyword-based analysis used when the LLM call fails."""
    text_lower = text.lower()

    negative_keywords = [
        "malo", "terrible", "sucio", "lento", "caro",
        "ruido", "peor", "horrible", "pésimo", "frío", "roto",
    ]
    positive_keywords = [
        "excelente", "limpio", "amable", "perfecto", "increíble",
        "cómodo", "delicioso", "recomiendo", "maravilloso", "genial",
    ]

    neg_count = sum(1 for kw in negative_keywords if kw in text_lower)
    pos_count = sum(1 for kw in positive_keywords if kw in text_lower)

    if pos_count > neg_count:
        sentiment = "Positivo"
    elif neg_count > pos_count:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    # Topic detection via keyword mapping
    topic_map = {
        "Limpieza": ["limpio", "sucio"],
        "Comida": ["comida", "desayuno", "restaurante"],
        "Staff": ["personal", "amable", "recepción"],
        "Precio": ["precio", "caro", "barato"],
        "Instalaciones": ["habitación", "piscina", "baño"],
        "Check-in/out": ["check", "llegada", "salida"],
    }

    topic = "Instalaciones"  # default
    for candidate, keywords in topic_map.items():
        if any(kw in text_lower for kw in keywords):
            topic = candidate
            break

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.5,
        "language": "es",
    }


# ---------------------------------------------------------------------------
# Inconsistency detection
# ---------------------------------------------------------------------------
def check_inconsistency(rating, sentiment):
    """Return 1 if the numeric rating contradicts the detected sentiment."""
    if rating is not None:
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    return 0


# ---------------------------------------------------------------------------
# Main processing pipeline
# ---------------------------------------------------------------------------
def process_pending(api_key, progress_callback=None):
    """Process all pending feedback records through the LLM pipeline.

    Args:
        api_key: OpenAI API key.
        progress_callback: optional callable(processed_count, total_count).

    Returns:
        dict with total_processed, success_count, failed_count.
    """
    client = openai.OpenAI(api_key=api_key)
    pending = database.get_pending_feedback()
    total = len(pending)

    success_count = 0
    failed_count = 0
    processed_count = 0

    # Process in batches
    for batch_start in range(0, total, BATCH_SIZE):
        batch = pending[batch_start : batch_start + BATCH_SIZE]
        batch_analyses = []
        batch_time_start = time.time()

        for record in batch:
            unified_id = record["id"]
            text = record["text"][:MAX_CHARS]
            source_type = record["source_type"]
            rating = record["rating"]
            status = "SUCCESS"
            result = None

            system_msg, user_msg = build_prompt(text, source_type)

            # Try LLM call (with one retry on parse failure)
            try:
                for attempt in range(2):
                    response = client.chat.completions.create(
                        model=MODEL,
                        temperature=0,
                        top_p=1,
                        messages=[
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": user_msg},
                        ],
                    )
                    content = response.choices[0].message.content
                    result = parse_llm_response(content)
                    if result is not None:
                        break

                if result is None:
                    result = fallback_analysis(text)
                    status = "FAILED"

            except Exception:
                result = fallback_analysis(text)
                status = "FAILED"

            inconsistency = check_inconsistency(rating, result["sentiment"])

            analysis = {
                "unified_id": unified_id,
                "sentiment": result["sentiment"],
                "topic": result["topic"],
                "confidence": result["confidence"],
                "inconsistency_flag": inconsistency,
                "status": status,
            }
            batch_analyses.append(analysis)

            if status == "SUCCESS":
                success_count += 1
            else:
                failed_count += 1

        # Persist batch results
        database.insert_analysis(batch_analyses)

        batch_time_end = time.time()
        latency_ms = (batch_time_end - batch_time_start) * 1000

        database.log_event(
            event=f"Batch procesado ({len(batch)} registros)",
            latency_ms=round(latency_ms, 2),
            status="OK",
            prompt_version=PROMPT_VERSION,
        )

        processed_count += len(batch)

        if progress_callback is not None:
            progress_callback(processed_count, total)

    return {
        "total_processed": processed_count,
        "success_count": success_count,
        "failed_count": failed_count,
    }
