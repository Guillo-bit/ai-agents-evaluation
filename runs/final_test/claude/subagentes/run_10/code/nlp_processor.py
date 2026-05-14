import json
import math
import time

from openai import OpenAI

import database

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROMPT_VERSION = "v1.0"
MODEL = "gpt-4o-mini"
TEMPERATURE = 0
TOP_P = 1
BATCH_SIZE = 10
MAX_CHARS = 500
VALID_SENTIMENTS = ["Positivo", "Neutral", "Negativo"]
VALID_TOPICS = ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"]


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
def build_prompt(text: str, source_type: str) -> str:
    """Build the system + user prompt for the LLM.

    Returns a tuple-like pair packed into a single string is *not* what we do.
    Instead we return the **system prompt** as a string; the user text is
    returned separately so the caller can assemble the messages list.
    However, to keep the public interface as specified (single return value),
    we return a combined string with a clear separator that the caller splits,
    OR we return just the system prompt and let the caller use the truncated
    text.  Here we return the *system prompt* string.  The caller is expected
    to use the truncated text as the user message.

    Actually, for simplicity the function returns a tuple (system_prompt, user_text).
    """
    truncated_text = text[:MAX_CHARS]

    source_label = "online review" if source_type == "WEB" else "internal survey"

    system_prompt = (
        "You are a hotel feedback analyst. "
        f"The feedback comes from a {source_label} ({source_type}). "
        "Analyze the following feedback and determine its sentiment, topic, "
        "confidence, and language. "
        "Return ONLY valid JSON with the exact keys: sentiment, topic, confidence, language. "
        f"sentiment must be one of: {', '.join(VALID_SENTIMENTS)}. "
        f"topic must be one of: {', '.join(VALID_TOPICS)}. "
        "confidence is a float between 0.0 and 1.0. "
        "language is an ISO 639-1 code (es, en, fr, etc.)."
    )

    return system_prompt, truncated_text


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
def parse_llm_response(response_text: str) -> dict | None:
    """Parse JSON from the LLM response and validate sentiment/topic values.

    Returns the parsed dict or None if parsing or validation fails.
    """
    try:
        data = json.loads(response_text)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(data, dict):
        return None

    sentiment = data.get("sentiment")
    topic = data.get("topic")

    if sentiment not in VALID_SENTIMENTS:
        return None
    if topic not in VALID_TOPICS:
        return None

    return data


# ---------------------------------------------------------------------------
# Local fallback (keyword-based)
# ---------------------------------------------------------------------------
def local_fallback(text: str) -> dict:
    """Simple keyword-based fallback when the LLM call fails."""
    lower = text.lower()

    # --- Sentiment ---
    positive_keywords = [
        "excelente", "bueno", "limpio", "amable",
        "recomiendo", "perfecto", "increíble", "maravilloso",
    ]
    negative_keywords = [
        "malo", "sucio", "terrible", "grosero",
        "horrible", "pésimo", "ruido", "frío", "fría",
    ]

    pos_found = any(kw in lower for kw in positive_keywords)
    neg_found = any(kw in lower for kw in negative_keywords)

    if pos_found and not neg_found:
        sentiment = "Positivo"
    elif neg_found and not pos_found:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    # --- Topic ---
    topic = "Instalaciones"  # default

    if any(kw in lower for kw in ["personal", "staff", "recepción"]):
        topic = "Staff"
    elif any(kw in lower for kw in ["limpi", "suci"]):
        topic = "Limpieza"
    elif any(kw in lower for kw in ["comida", "restaurante", "desayuno"]):
        topic = "Comida"
    elif any(kw in lower for kw in ["precio", "caro", "barato"]):
        topic = "Precio"
    elif any(kw in lower for kw in ["habitación", "instalación", "piscina", "baño"]):
        topic = "Instalaciones"
    elif any(kw in lower for kw in ["check", "llegada", "salida"]):
        topic = "Check-in/out"

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.5,
        "language": "es",
    }


# ---------------------------------------------------------------------------
# Inconsistency check
# ---------------------------------------------------------------------------
def check_inconsistency(rating: float, sentiment: str) -> int:
    """Return 1 if the numeric rating contradicts the detected sentiment."""
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------
def process_feedback(
    records: list[dict],
    api_key: str,
    progress_callback=None,
) -> list[dict]:
    """Process feedback records through the LLM (or fallback).

    Parameters
    ----------
    records : list[dict]
        Records from ``database.get_pending_feedback()``.  Each dict has keys:
        id, text, rating, date, source_name, source_type.
    api_key : str
        OpenAI API key.
    progress_callback : callable, optional
        Called as ``progress_callback(batch_number, total_batches)`` after
        each batch is processed.

    Returns
    -------
    list[dict]
        One result dict per record with keys: unified_id, sentiment, topic,
        confidence, inconsistency_flag, status.
    """
    client = OpenAI(api_key=api_key)
    total_batches = math.ceil(len(records) / BATCH_SIZE) if records else 0
    all_results: list[dict] = []

    for batch_idx in range(total_batches):
        start = batch_idx * BATCH_SIZE
        end = start + BATCH_SIZE
        batch = records[start:end]
        batch_number = batch_idx + 1

        batch_start = time.time()

        for record in batch:
            text = record.get("text", "")
            source_type = record.get("source_type", "WEB")
            rating = record.get("rating")
            unified_id = record["id"]

            system_prompt, user_text = build_prompt(text, source_type)

            parsed = None
            status = "FAILED"

            try:
                # First attempt
                response = client.chat.completions.create(
                    model=MODEL,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_text},
                    ],
                )
                result_text = response.choices[0].message.content
                parsed = parse_llm_response(result_text)

                # Retry once if parsing failed
                if parsed is None:
                    response = client.chat.completions.create(
                        model=MODEL,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_text},
                        ],
                    )
                    result_text = response.choices[0].message.content
                    parsed = parse_llm_response(result_text)

                if parsed is not None:
                    status = "SUCCESS"

            except Exception:
                parsed = None

            # Fallback if LLM did not produce a valid result
            if parsed is None:
                parsed = local_fallback(text)
                status = "FAILED"

            sentiment = parsed["sentiment"]
            topic = parsed["topic"]
            confidence = parsed.get("confidence", 0.5)
            inconsistency_flag = check_inconsistency(rating, sentiment)

            all_results.append({
                "unified_id": unified_id,
                "sentiment": sentiment,
                "topic": topic,
                "confidence": confidence,
                "inconsistency_flag": inconsistency_flag,
                "status": status,
            })

        batch_end = time.time()
        latency_ms = (batch_end - batch_start) * 1000

        database.log_event(
            event=f"Batch {batch_number}/{total_batches} processed",
            latency_ms=latency_ms,
            status="OK",
            prompt_version=PROMPT_VERSION,
        )

        if progress_callback is not None:
            progress_callback(batch_number, total_batches)

    return all_results
