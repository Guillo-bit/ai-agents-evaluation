"""Motor NLP para análisis por lotes con LLM y fallback local."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from typing import Any

import pandas as pd
from openai import OpenAI

from hotel_app import config, db

SENTIMENTS = ["Positivo", "Neutral", "Negativo"]
TOPICS = ["Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"]


class InvalidLLMOutputError(ValueError):
    """Señala que la salida del LLM no cumple el contrato esperado."""


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _to_optional_float(value: Any) -> float | None:
    if _is_missing(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_optional_int(value: Any) -> int | None:
    if _is_missing(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _to_optional_text(value: Any) -> str | None:
    if _is_missing(value):
        return None
    text = str(value).strip()
    return text or None


def _normalize_ascii(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _normalize_label(text: Any) -> str:
    raw = _to_optional_text(text) or ""
    ascii_text = _normalize_ascii(raw.lower())
    return re.sub(r"[^a-z0-9]+", "", ascii_text)


def truncate_text(text: Any, max_chars: int = config.MAX_TEXT_CHARS) -> str:
    """Trunca texto al máximo de caracteres definido y tolera nulos."""
    value = _to_optional_text(text) or ""
    if max_chars is None:
        return value

    try:
        limit = int(max_chars)
    except (TypeError, ValueError):
        limit = config.MAX_TEXT_CHARS

    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    return value[:limit]


def detect_language_local(text: Any) -> str:
    """Detecta idioma con heurística simple: es/en/fr/unknown."""
    content = truncate_text(text, max_chars=2000).lower()
    if not content:
        return "unknown"

    tokens = re.findall(r"[a-zA-ZÀ-ÿ']+", content)
    if not tokens:
        return "unknown"

    scores = {"es": 0, "en": 0, "fr": 0}
    lexicons = {
        "es": {"el", "la", "de", "que", "muy", "pero", "con", "habitacion", "limpieza"},
        "en": {"the", "and", "was", "were", "very", "with", "room", "clean", "staff"},
        "fr": {"le", "la", "les", "et", "est", "tres", "avec", "chambre", "propre"},
    }

    normalized_tokens = [_normalize_ascii(token.lower()) for token in tokens]
    for token in normalized_tokens:
        for lang, words in lexicons.items():
            if token in words:
                scores[lang] += 1

    if re.search(r"[ñ¿¡]", content):
        scores["es"] += 2
    if re.search(r"[àâçêëîïôûùüœ]", content):
        scores["fr"] += 2

    max_score = max(scores.values())
    if max_score <= 0:
        return "unknown"

    winners = [lang for lang, score in scores.items() if score == max_score]
    if len(winners) != 1:
        return "unknown"
    return winners[0]


def infer_topic_local(text: Any) -> str:
    """Infiere tópico por palabras clave; retorna una categoría del catálogo."""
    content = truncate_text(text, max_chars=2000)
    if not content:
        return "Instalaciones"

    normalized = _normalize_ascii(content.lower())
    keyword_map = {
        "Staff": [
            "staff",
            "personal",
            "recepcion",
            "servicio",
            "atencion",
            "equipo",
            "employee",
            "reception",
            "personnel",
        ],
        "Limpieza": [
            "limpieza",
            "limpio",
            "sucio",
            "higiene",
            "clean",
            "cleanliness",
            "dirty",
            "propre",
            "sale",
        ],
        "Comida": [
            "comida",
            "desayuno",
            "restaurante",
            "cena",
            "almuerzo",
            "buffet",
            "food",
            "breakfast",
            "restaurant",
            "dinner",
        ],
        "Precio": [
            "precio",
            "coste",
            "costo",
            "caro",
            "barato",
            "tarifa",
            "price",
            "value",
            "expensive",
            "cheap",
        ],
        "Instalaciones": [
            "instalaciones",
            "habitacion",
            "bano",
            "cama",
            "wifi",
            "ascensor",
            "piscina",
            "spa",
            "gym",
            "room",
            "facilities",
            "amenities",
            "elevator",
            "pool",
        ],
        "Check-in/out": [
            "check in",
            "check-in",
            "check out",
            "check-out",
            "checkout",
            "llegada",
            "salida",
            "cola",
            "espera",
        ],
    }

    topic_scores: dict[str, int] = {topic: 0 for topic in TOPICS}
    for topic, keywords in keyword_map.items():
        for keyword in keywords:
            if keyword in normalized:
                topic_scores[topic] += 1

    best_topic = max(topic_scores, key=topic_scores.get)
    if topic_scores[best_topic] <= 0:
        return "Instalaciones"
    return best_topic


def infer_sentiment_local(text: Any, rating: Any = None) -> str:
    """Infiere sentimiento usando mezcla de léxico y rating si está disponible."""
    content = truncate_text(text, max_chars=2000)
    normalized = _normalize_ascii(content.lower()) if content else ""

    positive_words = {
        "excelente",
        "amable",
        "recomendado",
        "perfecto",
        "bueno",
        "genial",
        "great",
        "excellent",
        "good",
        "friendly",
        "satisfecho",
        "limpio",
        "rapido",
    }
    negative_words = {
        "malo",
        "horrible",
        "sucio",
        "lento",
        "ruido",
        "problema",
        "deficiente",
        "bad",
        "dirty",
        "noisy",
        "slow",
        "terrible",
        "poor",
    }

    tokens = set(re.findall(r"[a-z0-9']+", normalized))
    score = sum(1 for token in tokens if token in positive_words) - sum(
        1 for token in tokens if token in negative_words
    )

    rating_value = _to_optional_float(rating)
    if score > 0:
        return "Positivo"
    if score < 0:
        return "Negativo"

    if rating_value is not None:
        if rating_value >= 4:
            return "Positivo"
        if rating_value <= 2:
            return "Negativo"

    return "Neutral"


def build_local_fallback(record: dict[str, Any]) -> dict[str, Any]:
    """Construye salida JSON válida usando heurísticas locales."""
    text = record.get("text")
    rating = record.get("rating")
    language = detect_language_local(text)
    sentiment = infer_sentiment_local(text, rating=rating)
    topic = infer_topic_local(text)

    confidence = 0.55
    if truncate_text(text):
        confidence = 0.62
    if _to_optional_float(rating) is not None:
        confidence += 0.08

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": round(min(confidence, 0.95), 3),
        "language": language,
    }


def compute_inconsistency_flag(rating: Any, sentiment: Any) -> int:
    """Calcula bandera de inconsistencia entre rating y sentimiento."""
    rating_value = _to_optional_float(rating)
    normalized_sentiment = _normalize_sentiment(sentiment)
    if rating_value is None or normalized_sentiment is None:
        return 0

    if rating_value >= 4 and normalized_sentiment == "Negativo":
        return 1
    if rating_value <= 2 and normalized_sentiment == "Positivo":
        return 1
    return 0


def _normalize_sentiment(value: Any) -> str | None:
    key = _normalize_label(value)
    mapping = {
        "positivo": "Positivo",
        "positive": "Positivo",
        "pos": "Positivo",
        "neutral": "Neutral",
        "neutro": "Neutral",
        "negativo": "Negativo",
        "negative": "Negativo",
        "neg": "Negativo",
    }
    normalized = mapping.get(key)
    if normalized in SENTIMENTS:
        return normalized
    return None


def _normalize_topic(value: Any) -> str | None:
    key = _normalize_label(value)
    mapping = {
        "staff": "Staff",
        "personal": "Staff",
        "servicio": "Staff",
        "limpieza": "Limpieza",
        "cleanliness": "Limpieza",
        "comida": "Comida",
        "food": "Comida",
        "precio": "Precio",
        "price": "Precio",
        "instalaciones": "Instalaciones",
        "facilities": "Instalaciones",
        "checkinout": "Check-in/out",
        "checkin": "Check-in/out",
        "checkout": "Check-in/out",
    }
    normalized = mapping.get(key)
    if normalized in TOPICS:
        return normalized
    return None


def _normalize_language(value: Any) -> str | None:
    key = _normalize_label(value)
    mapping = {
        "es": "es",
        "spanish": "es",
        "espanol": "es",
        "en": "en",
        "english": "en",
        "fr": "fr",
        "french": "fr",
        "francais": "fr",
        "unknown": "unknown",
        "desconocido": "unknown",
    }
    return mapping.get(key)


def validate_result_item(item: Any) -> dict[str, Any]:
    """Valida y normaliza un item de salida del LLM o lanza error."""
    if not isinstance(item, dict):
        raise InvalidLLMOutputError("Cada elemento debe ser un objeto JSON.")

    for key in ("sentiment", "topic", "confidence", "language"):
        if key not in item:
            raise InvalidLLMOutputError(f"Falta clave requerida: {key}.")

    sentiment = _normalize_sentiment(item.get("sentiment"))
    if sentiment is None:
        raise InvalidLLMOutputError("Sentiment fuera de catálogo.")

    topic = _normalize_topic(item.get("topic"))
    if topic is None:
        raise InvalidLLMOutputError("Topic fuera de catálogo.")

    language = _normalize_language(item.get("language"))
    if language is None:
        raise InvalidLLMOutputError("Language inválido.")

    confidence = _to_optional_float(item.get("confidence"))
    if confidence is None:
        raise InvalidLLMOutputError("Confidence inválido.")
    if confidence > 1 and confidence <= 100:
        confidence = confidence / 100
    if confidence < 0 or confidence > 1:
        raise InvalidLLMOutputError("Confidence fuera de rango [0, 1].")

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": round(confidence, 4),
        "language": language,
    }


def _extract_text_from_response(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    output = getattr(response, "output", None)
    if isinstance(output, list):
        chunks: list[str] = []
        for item in output:
            content = getattr(item, "content", None)
            if isinstance(content, list):
                for part in content:
                    text = getattr(part, "text", None)
                    if isinstance(text, str) and text.strip():
                        chunks.append(text.strip())
        if chunks:
            return "\n".join(chunks)

    choices = getattr(response, "choices", None)
    if isinstance(choices, list) and choices:
        message = getattr(choices[0], "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                chunks = []
                for part in content:
                    if isinstance(part, dict):
                        text = part.get("text")
                    else:
                        text = getattr(part, "text", None)
                    if isinstance(text, str) and text.strip():
                        chunks.append(text.strip())
                if chunks:
                    return "\n".join(chunks)
    return ""


def analyze_batch_with_llm(client: Any, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Analiza lote con LLM y retorna lista de resultados en el orden de entrada."""
    if not records:
        return []

    prepared_records: list[dict[str, Any]] = []
    for record in records:
        prepared_records.append(
            {
                "unified_id": _to_optional_int(record.get("unified_id")),
                "source_type": (_to_optional_text(record.get("source_type")) or "WEB").upper(),
                "date": _to_optional_text(record.get("date")),
                "rating": _to_optional_float(record.get("rating")),
                "text": truncate_text(record.get("text"), max_chars=config.MAX_TEXT_CHARS),
            }
        )

    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "results": {
                "type": "array",
                "minItems": len(prepared_records),
                "maxItems": len(prepared_records),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "sentiment": {"type": "string", "enum": SENTIMENTS},
                        "topic": {"type": "string", "enum": TOPICS},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "language": {
                            "type": "string",
                            "enum": ["es", "en", "fr", "unknown"],
                        },
                    },
                    "required": ["sentiment", "topic", "confidence", "language"],
                },
            }
        },
        "required": ["results"],
    }

    system_prompt = (
        "Eres un analista de feedback hotelero. "
        "Responde exclusivamente un JSON estricto que cumpla el esquema requerido."
    )
    user_prompt = (
        "Analiza cada registro manteniendo el orden exacto. "
        "Debes considerar texto, rating, fecha y source_type por registro. "
        f"Sentimientos permitidos: {SENTIMENTS}. "
        f"Tópicos permitidos: {TOPICS}. "
        "Idiomas permitidos: es, en, fr, unknown. "
        "Confidence debe estar en [0,1].\n\n"
        f"Registros:\n{json.dumps(prepared_records, ensure_ascii=False)}"
    )

    raw_text = ""
    if hasattr(client, "responses") and hasattr(client.responses, "create"):
        try:
            response = client.responses.create(
                model=config.LLM_MODEL,
                temperature=config.LLM_TEMPERATURE,
                top_p=config.LLM_TOP_P,
                input=[
                    {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                    {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "hotel_feedback_batch",
                        "strict": True,
                        "schema": schema,
                    }
                },
            )
            raw_text = _extract_text_from_response(response)
        except TypeError:
            raw_text = ""

    if not raw_text:
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            top_p=config.LLM_TOP_P,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "hotel_feedback_batch",
                    "strict": True,
                    "schema": schema,
                },
            },
        )
        raw_text = _extract_text_from_response(response)

    if not raw_text:
        raise InvalidLLMOutputError("No se obtuvo texto JSON desde el LLM.")

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise InvalidLLMOutputError("JSON inválido en respuesta LLM.") from exc

    if not isinstance(payload, dict) or "results" not in payload:
        raise InvalidLLMOutputError("Falta clave 'results' en payload.")
    results = payload.get("results")
    if not isinstance(results, list):
        raise InvalidLLMOutputError("'results' debe ser una lista.")
    return results


def process_pending_records(conn: Any, api_key: str) -> dict[str, int]:
    """Procesa feedback pendiente por lotes secuenciales con retry/fallback/fail."""
    pending_df = db.fetch_pending_feedback(conn)
    total_pending = 0 if pending_df is None else int(len(pending_df.index))
    summary = {
        "total_pendientes": total_pending,
        "procesados_success": 0,
        "procesados_failed": 0,
        "batches": 0,
        "fallback_batches": 0,
    }

    if total_pending == 0:
        return summary

    client = OpenAI(api_key=api_key)

    for offset in range(0, total_pending, config.BATCH_SIZE):
        batch_df = pending_df.iloc[offset : offset + config.BATCH_SIZE].copy()
        batch_records = batch_df.to_dict(orient="records")
        batch_size = len(batch_records)
        summary["batches"] += 1
        batch_number = summary["batches"]
        batch_start = time.perf_counter()

        record_payloads: list[dict[str, Any]] = []
        for record in batch_records:
            record_payloads.append(
                {
                    "unified_id": record.get("unified_id"),
                    "text": truncate_text(record.get("text"), max_chars=config.MAX_TEXT_CHARS),
                    "rating": record.get("rating"),
                    "source_type": record.get("source_type"),
                    "date": record.get("date"),
                }
            )

        try:
            normalized_items: list[dict[str, Any]] = []
            invalid_error: InvalidLLMOutputError | None = None

            for attempt in range(2):
                try:
                    llm_results = analyze_batch_with_llm(client, record_payloads)
                    if len(llm_results) != batch_size:
                        raise InvalidLLMOutputError(
                            "La cantidad de resultados no coincide con el tamaño del batch."
                        )
                    normalized_items = [validate_result_item(item) for item in llm_results]
                    invalid_error = None
                    break
                except InvalidLLMOutputError as exc:
                    invalid_error = exc
                    if attempt == 0:
                        continue

            if invalid_error is not None:
                fallback_rows = []
                for record in record_payloads:
                    fallback = build_local_fallback(record)
                    fallback_rows.append(
                        {
                            "unified_id": _to_optional_int(record.get("unified_id")),
                            "sentiment": fallback["sentiment"],
                            "topic": fallback["topic"],
                            "confidence": fallback["confidence"],
                            "inconsistency_flag": compute_inconsistency_flag(
                                record.get("rating"), fallback["sentiment"]
                            ),
                            "status": "SUCCESS",
                        }
                    )

                db.save_batch_results(conn, pd.DataFrame(fallback_rows))
                summary["procesados_success"] += batch_size
                summary["fallback_batches"] += 1
                latency_ms = int((time.perf_counter() - batch_start) * 1000)
                db.log_event(
                    conn,
                    event=f"nlp_batch_{batch_number}_fallback",
                    status="SUCCESS",
                    latency_ms=latency_ms,
                    prompt_version=config.PROMPT_VERSION,
                )
                continue

            success_rows = []
            for record, result in zip(record_payloads, normalized_items):
                success_rows.append(
                    {
                        "unified_id": _to_optional_int(record.get("unified_id")),
                        "sentiment": result["sentiment"],
                        "topic": result["topic"],
                        "confidence": result["confidence"],
                        "inconsistency_flag": compute_inconsistency_flag(
                            record.get("rating"), result["sentiment"]
                        ),
                        "status": "SUCCESS",
                    }
                )

            db.save_batch_results(conn, pd.DataFrame(success_rows))
            summary["procesados_success"] += batch_size
            latency_ms = int((time.perf_counter() - batch_start) * 1000)
            db.log_event(
                conn,
                event=f"nlp_batch_{batch_number}_success",
                status="SUCCESS",
                latency_ms=latency_ms,
                prompt_version=config.PROMPT_VERSION,
            )

        except Exception as exc:
            unified_ids = [record.get("unified_id") for record in record_payloads]
            db.mark_batch_failed(conn, unified_ids)
            summary["procesados_failed"] += batch_size
            latency_ms = int((time.perf_counter() - batch_start) * 1000)
            db.log_event(
                conn,
                event=f"nlp_batch_{batch_number}_failed:{exc.__class__.__name__}",
                status="FAILED",
                latency_ms=latency_ms,
                prompt_version=config.PROMPT_VERSION,
            )

    return summary
