import json
import time
from typing import Any

from openai import OpenAI

PROMPT_VERSION = "v1.0"
MODEL_NAME = "gpt-4o-mini"
VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}


def _truncate_text(text: str, max_chars: int = 500) -> str:
    return (text or "").strip()[:max_chars]


def _detect_language_basic(text: str) -> str:
    lowered = text.lower()
    if any(token in lowered for token in [" el ", " la ", " muy ", " excelente ", "habitación"]):
        return "es"
    if any(token in lowered for token in [" the ", " very ", " room ", " staff "]):
        return "en"
    if any(token in lowered for token in [" le ", " très ", " chambre ", " personnel "]):
        return "fr"
    return "es"


def _fallback_topic(text: str) -> str:
    lowered = text.lower()
    topic_keywords = {
        "Staff": ["staff", "personal", "recepción", "recepcion", "amable", "trato"],
        "Limpieza": ["limpieza", "sucio", "sucia", "clean", "dirty", "higiene"],
        "Comida": ["comida", "desayuno", "restaurant", "restaurante", "food", "buffet"],
        "Precio": ["precio", "caro", "barato", "cost", "rate", "valor"],
        "Instalaciones": ["habitación", "habitacion", "baño", "wifi", "instalaciones", "room"],
        "Check-in/out": ["check-in", "check out", "checkout", "espera", "fila", "entrada", "salida"],
    }
    for topic, keywords in topic_keywords.items():
        if any(keyword in lowered for keyword in keywords):
            return topic
    return "Instalaciones"


def _fallback_sentiment(text: str) -> tuple[str, float]:
    lowered = text.lower()
    positive_words = [
        "excelente",
        "muy bueno",
        "bueno",
        "amable",
        "perfecto",
        "great",
        "good",
        "clean",
        "rápido",
    ]
    negative_words = [
        "malo",
        "terrible",
        "sucio",
        "lento",
        "ruido",
        "ruidoso",
        "bad",
        "awful",
        "delay",
        "caro",
        "queja",
    ]
    pos = sum(word in lowered for word in positive_words)
    neg = sum(word in lowered for word in negative_words)
    if pos > neg:
        return "Positivo", 0.65
    if neg > pos:
        return "Negativo", 0.65
    return "Neutral", 0.55


def local_fallback_analysis(text: str) -> dict[str, Any]:
    sentiment, confidence = _fallback_sentiment(text)
    return {
        "sentiment": sentiment,
        "topic": _fallback_topic(text),
        "confidence": confidence,
        "language": _detect_language_basic(text),
    }


def _validate_item(item: dict[str, Any]) -> bool:
    if "unified_id" not in item:
        return False
    if item.get("sentiment") not in VALID_SENTIMENTS:
        return False
    if item.get("topic") not in VALID_TOPICS:
        return False
    try:
        confidence = float(item.get("confidence"))
    except (TypeError, ValueError):
        return False
    if confidence < 0.0 or confidence > 1.0:
        return False
    language = str(item.get("language", "")).strip().lower()
    if not language:
        return False
    return True


def inconsistency_flag(rating: float | None, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _build_messages(batch: list[dict[str, Any]]) -> list[dict[str, str]]:
    input_rows = [
        {
            "unified_id": row["id"],
            "source_type": row["source_type"],
            "rating": row.get("rating"),
            "text": _truncate_text(str(row.get("text", ""))),
        }
        for row in batch
    ]
    system = (
        "Eres un analista NLP hotelero. Responde únicamente en JSON válido. "
        "No agregues texto adicional."
    )
    user = (
        "Analiza cada registro y devuelve exactamente este formato JSON:\n"
        "{\n"
        '  "results": [\n'
        "    {\n"
        '      "unified_id": 123,\n'
        '      "sentiment": "Positivo|Neutral|Negativo",\n'
        '      "topic": "Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out",\n'
        '      "confidence": 0.0,\n'
        '      "language": "es|en|fr|etc"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Todos los unified_id deben aparecer exactamente una vez.\n"
        f"Datos:\n{json.dumps(input_rows, ensure_ascii=False)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _call_llm_for_batch(
    client: OpenAI, batch: list[dict[str, Any]], model_name: str
) -> dict[str, Any]:
    response = client.chat.completions.create(
        model=model_name,
        temperature=0,
        top_p=1,
        response_format={"type": "json_object"},
        messages=_build_messages(batch),
    )
    raw_content = response.choices[0].message.content or "{}"
    return json.loads(raw_content)


def process_batch(
    client: OpenAI,
    batch: list[dict[str, Any]],
    model_name: str = MODEL_NAME,
) -> tuple[list[dict[str, Any]], int, bool]:
    """
    Returns:
    - list of analysis rows to persist
    - batch latency in ms
    - used_fallback (True/False)
    """
    started = time.perf_counter()
    last_exception: Exception | None = None
    invalid_json = False

    for attempt in range(2):
        try:
            parsed = _call_llm_for_batch(client, batch, model_name=model_name)
            raw_results = parsed.get("results")
            if not isinstance(raw_results, list):
                raise ValueError("JSON sin clave 'results' válida")

            parsed_by_id: dict[int, dict[str, Any]] = {}
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                if _validate_item(item):
                    parsed_by_id[int(item["unified_id"])] = item

            final_results: list[dict[str, Any]] = []
            for row in batch:
                row_id = int(row["id"])
                text = str(row.get("text", ""))
                rating = row.get("rating")
                if row_id not in parsed_by_id:
                    fallback = local_fallback_analysis(text)
                    final_results.append(
                        {
                            "unified_id": row_id,
                            "sentiment": fallback["sentiment"],
                            "topic": fallback["topic"],
                            "confidence": fallback["confidence"],
                            "inconsistency_flag": inconsistency_flag(rating, fallback["sentiment"]),
                            "status": "SUCCESS",
                        }
                    )
                    continue

                item = parsed_by_id[row_id]
                sentiment = item["sentiment"]
                final_results.append(
                    {
                        "unified_id": row_id,
                        "sentiment": sentiment,
                        "topic": item["topic"],
                        "confidence": float(item["confidence"]),
                        "inconsistency_flag": inconsistency_flag(rating, sentiment),
                        "status": "SUCCESS",
                    }
                )

            latency_ms = int((time.perf_counter() - started) * 1000)
            return final_results, latency_ms, False
        except (json.JSONDecodeError, ValueError) as exc:
            last_exception = exc
            invalid_json = True
            if attempt == 0:
                continue
        except Exception as exc:  # network/API errors
            last_exception = exc
            if attempt == 0:
                continue

    if invalid_json:
        fallback_results = []
        for row in batch:
            fallback = local_fallback_analysis(str(row.get("text", "")))
            fallback_results.append(
                {
                    "unified_id": int(row["id"]),
                    "sentiment": fallback["sentiment"],
                    "topic": fallback["topic"],
                    "confidence": fallback["confidence"],
                    "inconsistency_flag": inconsistency_flag(row.get("rating"), fallback["sentiment"]),
                    "status": "SUCCESS",
                }
            )
        latency_ms = int((time.perf_counter() - started) * 1000)
        return fallback_results, latency_ms, True

    failed_results = [
        {
            "unified_id": int(row["id"]),
            "sentiment": None,
            "topic": None,
            "confidence": 0.0,
            "inconsistency_flag": 0,
            "status": "FAILED",
        }
        for row in batch
    ]
    latency_ms = int((time.perf_counter() - started) * 1000)
    if last_exception:
        print(f"Error batch NLP: {last_exception}")
    return failed_results, latency_ms, False


def process_pending_rows(
    pending_rows: list[dict[str, Any]],
    api_key: str,
    batch_size: int = 10,
    model_name: str = MODEL_NAME,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sorted_rows = sorted(pending_rows, key=lambda r: (str(r.get("date", "")), int(r.get("id", 0))))
    client = OpenAI(api_key=api_key)
    all_results: list[dict[str, Any]] = []
    batch_logs: list[dict[str, Any]] = []

    for index in range(0, len(sorted_rows), batch_size):
        batch = sorted_rows[index : index + batch_size]
        results, latency_ms, used_fallback = process_batch(client, batch, model_name=model_name)
        all_results.extend(results)
        status = "SUCCESS" if all(item["status"] == "SUCCESS" for item in results) else "FAILED"
        batch_logs.append(
            {
                "event": f"NLP_BATCH_{index // batch_size + 1}",
                "latency_ms": latency_ms,
                "status": status,
                "used_fallback": used_fallback,
                "prompt_version": PROMPT_VERSION,
            }
        )

    return all_results, batch_logs
