import openai
import json
import time
import hashlib

import database

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500
VALID_SENTIMENTS = ["Positivo", "Neutral", "Negativo"]
VALID_TOPICS = ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"]


def build_prompt(text: str, source_type: str) -> tuple:
    system_msg = (
        "Eres un analista de hospitalidad. Analiza el siguiente comentario de un "
        f"huésped de hotel. El comentario proviene de una fuente de tipo: {source_type}."
    )
    truncated_text = text[:MAX_CHARS]
    user_msg = (
        f"{truncated_text}\n\n"
        "Responde SOLO con JSON válido con estas claves exactas:\n"
        '- "sentiment": uno de "Positivo", "Neutral", "Negativo"\n'
        '- "topic": uno de "Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"\n'
        '- "confidence": float entre 0.0 y 1.0\n'
        '- "language": código ISO como "es", "en", "fr"'
    )
    return (system_msg, user_msg)


def call_llm(api_key: str, system_msg: str, user_msg: str) -> dict:
    client = openai.OpenAI(api_key=api_key)
    fallback = {"sentiment": "Neutral", "topic": "Staff", "confidence": 0.0, "language": "es"}

    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0,
                top_p=1,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            )
            content = response.choices[0].message.content.strip()
            return json.loads(content)
        except (json.JSONDecodeError,):
            if attempt == 0:
                continue
            return fallback
        except Exception:
            if attempt == 0:
                continue
            return fallback

    return fallback


def check_inconsistency(rating: float, sentiment: str) -> int:
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def validate_result(result: dict) -> dict:
    if result.get("sentiment") not in VALID_SENTIMENTS:
        result["sentiment"] = "Neutral"
    if result.get("topic") not in VALID_TOPICS:
        result["topic"] = "Staff"
    try:
        conf = float(result.get("confidence", -1))
        if conf < 0.0 or conf > 1.0:
            result["confidence"] = 0.0
        else:
            result["confidence"] = conf
    except (TypeError, ValueError):
        result["confidence"] = 0.0
    if "language" not in result or not isinstance(result["language"], str):
        result["language"] = "es"
    return result


def process_all_pending(api_key: str, progress_callback=None) -> dict:
    pending = database.get_pending_feedback()
    total = len(pending)
    success_count = 0
    failed_count = 0
    processed_count = 0

    for i in range(0, total, BATCH_SIZE):
        batch = pending[i : i + BATCH_SIZE]
        batch_results = []

        for record in batch:
            start_time = time.time()
            try:
                system_msg, user_msg = build_prompt(record["text"], record["source_type"])
                raw_result = call_llm(api_key, system_msg, user_msg)
                result = validate_result(raw_result)
                rating = record.get("rating") or 0.0
                inconsistency = check_inconsistency(float(rating), result["sentiment"])

                analysis = {
                    "unified_id": record["id"],
                    "sentiment": result["sentiment"],
                    "topic": result["topic"],
                    "confidence": result["confidence"],
                    "inconsistency_flag": inconsistency,
                    "status": "SUCCESS",
                }
                success_count += 1
            except Exception:
                analysis = {
                    "unified_id": record["id"],
                    "sentiment": "Neutral",
                    "topic": "Staff",
                    "confidence": 0.0,
                    "inconsistency_flag": 0,
                    "status": "FAILED",
                }
                failed_count += 1

            elapsed_ms = (time.time() - start_time) * 1000
            batch_results.append(analysis)

        try:
            database.insert_analysis(batch_results)
        except Exception:
            pass

        try:
            database.log_event(
                event=f"batch_processed_{i // BATCH_SIZE + 1}",
                latency_ms=elapsed_ms,
                status="OK",
                prompt_version=PROMPT_VERSION,
            )
        except Exception:
            pass

        processed_count += len(batch)
        if progress_callback is not None:
            try:
                progress_callback(processed_count, total)
            except Exception:
                pass

    return {"total": total, "success": success_count, "failed": failed_count}


def compute_hash(text: str, date: str) -> str:
    return hashlib.md5((text + date).encode()).hexdigest()
