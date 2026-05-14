"""Pipeline NLP secuencial para análisis de comentarios con OpenAI y fallback local."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

from openai import OpenAI

from .config import PROMPT_VERSION, SENTIMENT_OPTIONS, TOPIC_OPTIONS
from .database import create_tables, get_connection, log_event

MODEL_NAME = "gpt-4o-mini"
BATCH_SIZE = 10
MAX_TEXT_LENGTH = 500

ALLOWED_SENTIMENTS = set(SENTIMENT_OPTIONS)
ALLOWED_TOPICS = set(TOPIC_OPTIONS)


@dataclass(frozen=True)
class NLPResult:
    """Estructura estandarizada de salida NLP por registro."""

    sentiment: str
    topic: str
    confidence: float
    language: str


def get_pending_feedback(
    db_path: str | Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Obtiene feedback pendiente (sin SUCCESS/FAILED) ordenado por fecha ascendente."""
    query = """
        SELECT
            uf.id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type
        FROM unified_feedback AS uf
        WHERE NOT EXISTS (
            SELECT 1
            FROM processed_analysis AS pa
            WHERE pa.unified_id = uf.id
              AND pa.status IN ('SUCCESS', 'FAILED')
        )
        ORDER BY uf.date ASC, uf.id ASC
    """
    params: tuple[Any, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (limit,)

    with get_connection(db_path) as connection:
        create_tables(connection)
        rows = connection.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def process_pending_feedback(
    api_key: str,
    db_path: str | Path | None = None,
    batch_size: int = BATCH_SIZE,
) -> dict[str, int]:
    """Procesa de forma secuencial el feedback pendiente y persiste resultados por lote."""
    started_at = perf_counter()
    log_event(event="nlp_inicio", status="STARTED", prompt_version=PROMPT_VERSION, db_path=db_path)

    pending = get_pending_feedback(db_path=db_path)
    summary = {
        "pendientes_iniciales": len(pending),
        "lotes": 0,
        "procesados": 0,
        "success": 0,
        "failed": 0,
        "fallback": 0,
    }

    if not pending:
        log_event(
            event="nlp_fin",
            status="SUCCESS",
            latency_ms=0,
            prompt_version=PROMPT_VERSION,
            db_path=db_path,
        )
        return summary

    client = OpenAI(api_key=api_key) if api_key else None

    for batch_index, batch in enumerate(_chunked(pending, batch_size), start=1):
        summary["lotes"] += 1
        batch_started_at = perf_counter()
        prepared_batch = [_prepare_feedback_item(item) for item in batch]

        try:
            results, used_fallback = _analyze_batch(client=client, batch=prepared_batch)
            _persist_success_batch(batch=prepared_batch, results=results, db_path=db_path)
            latency_ms = int((perf_counter() - batch_started_at) * 1000)
            log_event(
                event=f"nlp_lote_{batch_index}_ok",
                status="SUCCESS",
                latency_ms=latency_ms,
                prompt_version=PROMPT_VERSION,
                db_path=db_path,
            )
            summary["procesados"] += len(prepared_batch)
            summary["success"] += len(prepared_batch)
            if used_fallback:
                summary["fallback"] += len(prepared_batch)
        except Exception:
            _persist_failed_batch(batch=prepared_batch, db_path=db_path)
            latency_ms = int((perf_counter() - batch_started_at) * 1000)
            log_event(
                event=f"nlp_lote_{batch_index}_failed",
                status="FAILED",
                latency_ms=latency_ms,
                prompt_version=PROMPT_VERSION,
                db_path=db_path,
            )
            summary["procesados"] += len(prepared_batch)
            summary["failed"] += len(prepared_batch)

    total_latency_ms = int((perf_counter() - started_at) * 1000)
    final_status = "SUCCESS" if summary["failed"] == 0 else "PARTIAL"
    log_event(
        event="nlp_fin",
        status=final_status,
        latency_ms=total_latency_ms,
        prompt_version=PROMPT_VERSION,
        db_path=db_path,
    )
    return summary


def _prepare_feedback_item(item: dict[str, Any]) -> dict[str, Any]:
    """Trunca texto y normaliza campos mínimos requeridos por el pipeline."""
    text = str(item.get("text", "")).strip()
    return {
        "id": int(item["id"]),
        "text": text[:MAX_TEXT_LENGTH],
        "rating": _to_float(item.get("rating")),
        "date": str(item.get("date", "")),
        "source_name": str(item.get("source_name", "")),
        "source_type": str(item.get("source_type", "")),
    }


def _analyze_batch(
    client: OpenAI | None,
    batch: list[dict[str, Any]],
) -> tuple[list[NLPResult], bool]:
    """Analiza un lote con OpenAI; si JSON sigue inválido tras reintento, usa fallback."""
    if client is None:
        return ([_fallback_local(item) for item in batch], True)

    first_response = _call_openai_batch(client=client, batch=batch)
    parsed = _parse_llm_batch_response(raw_content=first_response, expected_items=len(batch))
    if parsed is not None:
        return (parsed, False)

    second_response = _call_openai_batch(client=client, batch=batch)
    parsed_retry = _parse_llm_batch_response(raw_content=second_response, expected_items=len(batch))
    if parsed_retry is not None:
        return (parsed_retry, False)

    return ([_fallback_local(item) for item in batch], True)


def _call_openai_batch(client: OpenAI, batch: list[dict[str, Any]]) -> str:
    """Invoca el modelo para analizar un lote y retorna el contenido textual de respuesta."""
    system_prompt = (
        "Eres un analista NLP para hotelería. "
        "Responde SOLO JSON válido en UTF-8, sin markdown ni texto adicional. "
        "Debes devolver un objeto con clave 'results' y una lista con exactamente "
        "el mismo número de elementos que entradas recibidas."
    )
    user_payload = {
        "instrucciones": {
            "sentiment_permitido": ["Positivo", "Neutral", "Negativo"],
            "topic_permitido": [
                "Staff",
                "Limpieza",
                "Comida",
                "Precio",
                "Instalaciones",
                "Check-in/out",
            ],
            "confidence_rango": [0.0, 1.0],
            "salida_esperada_por_item": {
                "sentiment": "Positivo | Neutral | Negativo",
                "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
                "confidence": 0.0,
                "language": "es | en | fr | etc",
            },
        },
        "registros": [
            {
                "id": item["id"],
                "source_type": item["source_type"],
                "text": item["text"],
            }
            for item in batch
        ],
    }

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        top_p=1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
    )
    return response.choices[0].message.content or ""


def _parse_llm_batch_response(raw_content: str, expected_items: int) -> list[NLPResult] | None:
    """Parsea y valida JSON estricto del lote. Retorna None si algo no cumple."""
    cleaned = _strip_markdown_fence(raw_content).strip()
    if not cleaned:
        return None

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("results")
    else:
        return None

    if not isinstance(items, list) or len(items) != expected_items:
        return None

    validated: list[NLPResult] = []
    for item in items:
        parsed_item = _validate_item(item)
        if parsed_item is None:
            return None
        validated.append(parsed_item)
    return validated


def _validate_item(item: Any) -> NLPResult | None:
    """Valida valores permitidos para cada registro de salida NLP."""
    if not isinstance(item, dict):
        return None

    sentiment = _normalize_sentiment(item.get("sentiment"))
    topic = _normalize_topic(item.get("topic"))
    confidence = _to_float(item.get("confidence"))
    language = str(item.get("language", "")).strip().lower()

    if sentiment not in ALLOWED_SENTIMENTS:
        return None
    if topic not in ALLOWED_TOPICS:
        return None
    if confidence is None or not (0.0 <= confidence <= 1.0):
        return None
    if not language:
        return None

    return NLPResult(
        sentiment=sentiment,
        topic=topic,
        confidence=round(confidence, 4),
        language=language,
    )


def _persist_success_batch(
    batch: list[dict[str, Any]],
    results: list[NLPResult],
    db_path: str | Path | None = None,
) -> None:
    """Persiste resultados SUCCESS de forma inmediata tras procesar un lote."""
    rows = []
    for item, result in zip(batch, results, strict=True):
        rows.append(
            (
                item["id"],
                result.sentiment,
                result.topic,
                result.confidence,
                _inconsistency_flag(item.get("rating"), result.sentiment),
                "SUCCESS",
            )
        )

    with get_connection(db_path) as connection:
        create_tables(connection)
        connection.executemany(
            """
            INSERT INTO processed_analysis
                (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        connection.commit()


def _persist_failed_batch(batch: list[dict[str, Any]], db_path: str | Path | None = None) -> None:
    """Marca un lote completo como FAILED cuando ocurre error total del batch."""
    rows = [(item["id"], None, None, None, None, "FAILED") for item in batch]
    with get_connection(db_path) as connection:
        create_tables(connection)
        connection.executemany(
            """
            INSERT INTO processed_analysis
                (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        connection.commit()


def _fallback_local(item: dict[str, Any]) -> NLPResult:
    """Fallback heurístico local si el JSON del modelo es inválido tras reintento."""
    text = item.get("text", "").lower()
    rating = _to_float(item.get("rating"))

    positivos = ("excelente", "amable", "rápido", "rapido", "limpio", "comod", "buena", "bien")
    negativos = ("malo", "sucio", "lento", "ruido", "caro", "deficiente", "caótica", "caotica", "frío", "frio")

    positive_score = sum(text.count(token) for token in positivos)
    negative_score = sum(text.count(token) for token in negativos)

    if negative_score > positive_score:
        sentiment = "Negativo"
    elif positive_score > negative_score:
        sentiment = "Positivo"
    elif rating is not None and rating >= 4:
        sentiment = "Positivo"
    elif rating is not None and rating <= 2:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic = _infer_topic(text)
    confidence = _fallback_confidence(positive_score, negative_score)
    language = _guess_language(text)
    return NLPResult(sentiment=sentiment, topic=topic, confidence=confidence, language=language)


def _infer_topic(text: str) -> str:
    """Infiere tópico por palabras clave con regla determinista."""
    topic_keywords = {
        "Staff": ("personal", "staff", "recepción", "recepcion", "atención", "atencion", "servicio"),
        "Limpieza": ("limpieza", "sucio", "sucia", "limpio", "higiene", "aseo"),
        "Comida": ("desayuno", "comida", "restaurante", "cena", "almuerzo", "buffet"),
        "Precio": ("precio", "costo", "caro", "barato", "tarifa", "valor"),
        "Instalaciones": ("habitación", "habitacion", "instalaciones", "cuarto", "cama", "wifi", "baño", "bano"),
        "Check-in/out": ("check-in", "check in", "check-out", "checkout", "llegada", "salida"),
    }

    best_topic = "Staff"
    best_score = -1
    for topic, keywords in topic_keywords.items():
        score = sum(text.count(keyword) for keyword in keywords)
        if score > best_score:
            best_score = score
            best_topic = topic
    return best_topic


def _fallback_confidence(positive_score: int, negative_score: int) -> float:
    """Calcula confianza para fallback según separación de puntajes."""
    total = positive_score + negative_score
    if total == 0:
        return 0.55
    margin = abs(positive_score - negative_score) / total
    return round(0.55 + (0.4 * margin), 4)


def _guess_language(text: str) -> str:
    """Heurística liviana de idioma para fallback local."""
    if re.search(r"\b(the|and|room|staff|service|clean)\b", text):
        return "en"
    if re.search(r"\b(le|la|chambre|service|propre)\b", text):
        return "fr"
    return "es"


def _normalize_sentiment(value: Any) -> str:
    """Normaliza etiqueta de sentimiento a valores permitidos."""
    raw = str(value or "").strip().lower()
    mapping = {
        "positivo": "Positivo",
        "positive": "Positivo",
        "neutral": "Neutral",
        "negativo": "Negativo",
        "negative": "Negativo",
    }
    return mapping.get(raw, str(value or "").strip())


def _normalize_topic(value: Any) -> str:
    """Normaliza etiqueta de tópico a catálogo permitido."""
    raw = str(value or "").strip().lower()
    mapping = {
        "staff": "Staff",
        "limpieza": "Limpieza",
        "comida": "Comida",
        "precio": "Precio",
        "instalaciones": "Instalaciones",
        "check-in/out": "Check-in/out",
        "check in/out": "Check-in/out",
        "check-in": "Check-in/out",
        "check-out": "Check-in/out",
    }
    return mapping.get(raw, str(value or "").strip())


def _inconsistency_flag(rating: float | None, sentiment: str) -> int:
    """Aplica reglas de inconsistencia entre rating y sentimiento."""
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _to_float(value: Any) -> float | None:
    """Convierte a float cuando es posible."""
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _strip_markdown_fence(text: str) -> str:
    """Elimina fences Markdown si el modelo respondió con ```json ... ```."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped


def _chunked(items: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    """Divide una lista en lotes consecutivos de tamaño fijo."""
    if size <= 0:
        raise ValueError("El tamaño de lote debe ser mayor a cero.")
    for index in range(0, len(items), size):
        yield items[index : index + size]


__all__ = [
    "BATCH_SIZE",
    "MAX_TEXT_LENGTH",
    "MODEL_NAME",
    "NLPResult",
    "get_pending_feedback",
    "process_pending_feedback",
]
