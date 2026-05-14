import json
import logging
import time
from typing import Iterable

from openai import OpenAI

from database import insert_processed_results, log_event

MODEL_NAME = "gpt-4o-mini"
BATCH_SIZE = 10
MAX_CHARS = 500
ALLOWED_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
ALLOWED_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}


def _build_prompt(text: str, source_type: str) -> list[dict]:
    system_message = (
        "Eres un clasificador de comentarios hoteleros. "
        "Devuelve SOLO un JSON valido y estricto sin texto adicional. "
        "Claves obligatorias: sentiment, topic, confidence, language. "
        "sentiment debe ser Positivo, Neutral o Negativo. "
        "topic debe ser Staff, Limpieza, Comida, Precio, Instalaciones o Check-in/out. "
        "confidence debe ser un numero entre 0.0 y 1.0. "
        "language debe ser un codigo ISO de idioma en minusculas (es, en, fr, etc)."
    )
    user_message = (
        f"source_type: {source_type}\n"
        f"comentario: {text[:MAX_CHARS]}\n"
        "Responde solo con JSON."
    )
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


def _validate_result(payload: dict) -> dict | None:
    sentiment = str(payload.get("sentiment", "")).strip()
    topic = str(payload.get("topic", "")).strip()
    language = str(payload.get("language", "")).strip().lower()

    if sentiment not in ALLOWED_SENTIMENTS:
        return None
    if topic not in ALLOWED_TOPICS:
        return None

    try:
        confidence = float(payload.get("confidence"))
    except (TypeError, ValueError):
        return None

    if not (0.0 <= confidence <= 1.0):
        return None
    if not language:
        return None

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }


def _fallback_local(text: str, rating: float | None) -> dict:
    lower_text = (text or "").lower()
    negative_tokens = ["malo", "sucio", "caro", "lento", "ruido", "bad", "dirty", "slow"]
    positive_tokens = ["excelente", "limpio", "amable", "perfecto", "good", "great", "nice"]

    neg_hits = sum(token in lower_text for token in negative_tokens)
    pos_hits = sum(token in lower_text for token in positive_tokens)

    sentiment = "Neutral"
    if rating is not None:
        if rating >= 4:
            sentiment = "Positivo"
        elif rating <= 2:
            sentiment = "Negativo"

    if pos_hits > neg_hits:
        sentiment = "Positivo"
    elif neg_hits > pos_hits:
        sentiment = "Negativo"

    topic = "Instalaciones"
    if any(word in lower_text for word in ["staff", "recepcion", "amable", "trato"]):
        topic = "Staff"
    elif any(word in lower_text for word in ["limpio", "sucio", "habitacion", "toalla"]):
        topic = "Limpieza"
    elif any(word in lower_text for word in ["desayuno", "comida", "restaurante"]):
        topic = "Comida"
    elif any(word in lower_text for word in ["precio", "caro", "barato", "cost"]):
        topic = "Precio"
    elif any(word in lower_text for word in ["check", "entrada", "salida"]):
        topic = "Check-in/out"

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.35,
        "language": "es",
    }


def _is_inconsistent(rating: float | None, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _call_llm(client: OpenAI, text: str, source_type: str) -> dict | None:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        top_p=1,
        response_format={"type": "json_object"},
        messages=_build_prompt(text=text, source_type=source_type),
    )
    raw = response.choices[0].message.content or "{}"
    parsed = json.loads(raw)
    return _validate_result(parsed)


def analyze_single_record(
    client: OpenAI, text: str, source_type: str, rating: float | None
) -> tuple[dict, bool]:
    for _ in range(2):
        try:
            llm_result = _call_llm(client=client, text=text[:MAX_CHARS], source_type=source_type)
            if llm_result:
                return llm_result, False
        except Exception:
            continue

    return _fallback_local(text=text[:MAX_CHARS], rating=rating), True


def process_pending_records(
    conn,
    pending_rows: Iterable,
    api_key: str,
    prompt_version: str = "v1.0",
) -> dict:
    rows = list(pending_rows)
    if not rows:
        return {"processed": 0, "failed": 0, "fallback_used": 0}

    client = OpenAI(api_key=api_key)
    total_processed = 0
    total_failed = 0
    total_fallback = 0

    for idx in range(0, len(rows), BATCH_SIZE):
        batch = rows[idx : idx + BATCH_SIZE]
        started = time.perf_counter()
        batch_results = []
        batch_event = f"nlp_batch_{(idx // BATCH_SIZE) + 1}"

        try:
            for row in batch:
                text = (row["text"] or "")[:MAX_CHARS]
                rating = row["rating"]
                result, used_fallback = analyze_single_record(
                    client=client,
                    text=text,
                    source_type=row["source_type"],
                    rating=rating,
                )
                inconsistency = _is_inconsistent(rating=rating, sentiment=result["sentiment"])
                batch_results.append(
                    {
                        "unified_id": row["id"],
                        "sentiment": result["sentiment"],
                        "topic": result["topic"],
                        "confidence": result["confidence"],
                        "inconsistency_flag": inconsistency,
                        "status": "SUCCESS",
                    }
                )
                total_processed += 1
                if used_fallback:
                    total_fallback += 1
        except Exception as exc:
            logging.exception("Error al procesar lote NLP: %s", exc)
            batch_results = [
                {
                    "unified_id": row["id"],
                    "sentiment": None,
                    "topic": None,
                    "confidence": None,
                    "inconsistency_flag": 0,
                    "status": "FAILED",
                }
                for row in batch
            ]
            total_failed += len(batch)

        insert_processed_results(conn, batch_results)
        latency_ms = int((time.perf_counter() - started) * 1000)
        status = "SUCCESS" if all(r["status"] == "SUCCESS" for r in batch_results) else "FAILED"
        log_event(
            conn=conn,
            event=batch_event,
            status=status,
            latency_ms=latency_ms,
            prompt_version=prompt_version,
        )

    return {"processed": total_processed, "failed": total_failed, "fallback_used": total_fallback}
