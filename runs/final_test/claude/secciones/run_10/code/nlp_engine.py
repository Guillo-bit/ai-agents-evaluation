"""Motor NLP: análisis de sentimiento y tópicos vía gpt-4o-mini."""

import json
import time
from openai import OpenAI

import database

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}

SYSTEM_PROMPT = """Eres un analista de hospitalidad. Analiza el siguiente comentario de un huésped de hotel.

Responde ÚNICAMENTE con un JSON válido con esta estructura exacta:
{
  "sentiment": "Positivo | Neutral | Negativo",
  "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
  "confidence": 0.0,
  "language": "es | en | fr | etc"
}

Reglas:
- sentiment debe ser exactamente uno de: Positivo, Neutral, Negativo.
- topic debe ser exactamente uno de: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out.
- confidence debe ser un número entre 0.0 y 1.0.
- language debe ser el código ISO 639-1 del idioma del comentario.
- No incluyas texto adicional fuera del JSON."""


def _build_user_prompt(text: str, source_type: str) -> str:
    ctx = "una reseña pública en una plataforma web" if source_type == "WEB" else "una encuesta interna del hotel"
    truncated = text[:MAX_CHARS]
    return f"El siguiente comentario proviene de {ctx}:\n\n\"{truncated}\""


def _parse_response(raw: str) -> dict | None:
    try:
        data = json.loads(raw.strip())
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


def _fallback_analysis() -> dict:
    return {
        "sentiment": "Neutral",
        "topic": "Staff",
        "confidence": 0.0,
        "language": "es",
    }


def _check_inconsistency(rating: float | None, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def analyze_batch(records: list[dict], api_key: str) -> list[dict]:
    """Analiza un lote de registros con el LLM. Retorna lista de resultados para processed_analysis."""
    client = OpenAI(api_key=api_key)
    results = []

    for record in records:
        user_prompt = _build_user_prompt(record["text"], record["source_type"])
        parsed = None

        for attempt in range(2):
            t0 = time.time()
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0,
                    top_p=1,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                raw = response.choices[0].message.content
                latency = (time.time() - t0) * 1000
                parsed = _parse_response(raw)

                if parsed:
                    database.log_event(
                        f"NLP_ANALYSIS id={record['id']} attempt={attempt + 1}",
                        latency, "SUCCESS", PROMPT_VERSION,
                    )
                    break
                else:
                    database.log_event(
                        f"NLP_PARSE_FAIL id={record['id']} attempt={attempt + 1}",
                        latency, "RETRY" if attempt == 0 else "FAILED", PROMPT_VERSION,
                    )
            except Exception as e:
                latency = (time.time() - t0) * 1000
                database.log_event(
                    f"NLP_API_ERROR id={record['id']} attempt={attempt + 1}: {str(e)[:100]}",
                    latency, "RETRY" if attempt == 0 else "FAILED", PROMPT_VERSION,
                )

        if parsed:
            inconsistency = _check_inconsistency(record.get("rating"), parsed["sentiment"])
            results.append({
                "unified_id": record["id"],
                "sentiment": parsed["sentiment"],
                "topic": parsed["topic"],
                "confidence": parsed["confidence"],
                "inconsistency_flag": inconsistency,
                "status": "SUCCESS",
            })
        else:
            fb = _fallback_analysis()
            inconsistency = _check_inconsistency(record.get("rating"), fb["sentiment"])
            results.append({
                "unified_id": record["id"],
                "sentiment": fb["sentiment"],
                "topic": fb["topic"],
                "confidence": fb["confidence"],
                "inconsistency_flag": inconsistency,
                "status": "FAILED",
            })

    return results


def process_all_pending(api_key: str, progress_callback=None) -> dict:
    """Procesa todos los registros pendientes en batches. Retorna resumen."""
    pending = database.get_pending_feedback()
    if not pending:
        return {"total": 0, "success": 0, "failed": 0}

    total_success = 0
    total_failed = 0
    total = len(pending)

    for i in range(0, total, BATCH_SIZE):
        batch = pending[i : i + BATCH_SIZE]
        results = analyze_batch(batch, api_key)
        database.insert_analysis(results)

        batch_success = sum(1 for r in results if r["status"] == "SUCCESS")
        batch_failed = len(results) - batch_success
        total_success += batch_success
        total_failed += batch_failed

        if progress_callback:
            progress_callback(min(i + BATCH_SIZE, total), total)

    database.log_event(
        f"NLP_BATCH_COMPLETE total={total} success={total_success} failed={total_failed}",
        0, "SUCCESS", PROMPT_VERSION,
    )

    return {"total": total, "success": total_success, "failed": total_failed}
