"""NLP processing pipeline for pending hotel feedback records."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from openai import OpenAI

from . import db

PathLike = str | Path

MODEL_NAME = "gpt-4o-mini"
TEMPERATURE = 0
TOP_P = 1
BATCH_SIZE = 10
MAX_TEXT_CHARS = 500

ALLOWED_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
ALLOWED_TOPICS = {
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
}

logger = logging.getLogger(__name__)


class BatchAPIError(RuntimeError):
    """Raised when an API error should fail the entire current batch."""


@dataclass(frozen=True)
class NLPResult:
    """Validated NLP output ready for persistence."""

    sentiment: str
    topic: str
    confidence: float
    language: str


@dataclass(frozen=True)
class BatchInputRow:
    """Input row for batch inference and persistence."""

    unified_id: int
    source_type: str
    text: str
    rating: Any


def _chunked(rows: list[Any], size: int) -> Iterable[list[Any]]:
    """Yield ordered chunks of rows with fixed max size."""
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _normalize_sentiment(value: Any) -> str | None:
    """Map sentiment variants to the required canonical labels."""
    if value is None:
        return None
    text = str(value).strip().lower()
    mapping = {
        "positivo": "Positivo",
        "positive": "Positivo",
        "neutral": "Neutral",
        "neutro": "Neutral",
        "negativo": "Negativo",
        "negative": "Negativo",
    }
    return mapping.get(text)


def _normalize_topic(value: Any) -> str | None:
    """Map topic variants to one of the expected categories."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    lower = raw.lower()
    mapping = {
        "staff": "Staff",
        "personal": "Staff",
        "service": "Staff",
        "servicio": "Staff",
        "limpieza": "Limpieza",
        "cleanliness": "Limpieza",
        "comida": "Comida",
        "food": "Comida",
        "precio": "Precio",
        "price": "Precio",
        "instalaciones": "Instalaciones",
        "facilities": "Instalaciones",
        "check-in/out": "Check-in/out",
        "check in/out": "Check-in/out",
        "check-in": "Check-in/out",
        "check-out": "Check-in/out",
        "check in": "Check-in/out",
        "check out": "Check-in/out",
        "check-in/check-out": "Check-in/out",
    }
    normalized = mapping.get(lower, raw)
    return normalized if normalized in ALLOWED_TOPICS else None


def _normalize_confidence(value: Any) -> float | None:
    """Convert confidence to a float bounded to [0, 1]."""
    if value is None:
        return None
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(confidence) or math.isinf(confidence):
        return None
    if confidence < 0.0 or confidence > 1.0:
        return None
    return round(confidence, 4)


def _normalize_language(value: Any) -> str | None:
    """Normalize language tag to lowercase letters and dashes."""
    if value is None:
        return None
    language = str(value).strip().lower()
    if not language:
        return None
    if language in {"español", "spanish"}:
        return "es"
    if language in {"english", "inglés", "ingles"}:
        return "en"
    if language in {"français", "french"}:
        return "fr"
    if re.fullmatch(r"[a-z]{2,8}(?:-[a-z0-9]{2,8})*", language):
        return language
    return None


def _validate_json_payload(payload: Any) -> NLPResult | None:
    """Validate strict JSON structure and required semantic values."""
    if not isinstance(payload, dict):
        return None

    expected_keys = {"sentiment", "topic", "confidence", "language"}
    if set(payload.keys()) != expected_keys:
        return None

    sentiment = _normalize_sentiment(payload.get("sentiment"))
    topic = _normalize_topic(payload.get("topic"))
    confidence = _normalize_confidence(payload.get("confidence"))
    language = _normalize_language(payload.get("language"))

    if sentiment is None or topic is None or confidence is None or language is None:
        return None

    return NLPResult(
        sentiment=sentiment,
        topic=topic,
        confidence=confidence,
        language=language,
    )


def _normalize_unified_id(value: Any) -> int | None:
    """Return unified_id when it is a positive integer, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    try:
        unified_id = int(value)
    except (TypeError, ValueError):
        return None
    if unified_id <= 0:
        return None
    return unified_id


def _validate_batch_json_payload(
    payload: Any,
    *,
    expected_ids: set[int],
    expected_count: int,
) -> dict[int, NLPResult] | None:
    """Validate strict batch JSON structure and semantic constraints."""
    if not isinstance(payload, dict):
        return None
    if set(payload.keys()) != {"results"}:
        return None

    results = payload.get("results")
    if not isinstance(results, list):
        return None
    if len(results) != expected_count:
        return None

    parsed_by_id: dict[int, NLPResult] = {}
    expected_keys = {"unified_id", "sentiment", "topic", "confidence", "language"}
    for item in results:
        if not isinstance(item, dict):
            return None
        if set(item.keys()) != expected_keys:
            return None

        unified_id = _normalize_unified_id(item.get("unified_id"))
        if unified_id is None or unified_id not in expected_ids:
            return None
        if unified_id in parsed_by_id:
            return None

        parsed_result = _validate_json_payload(
            {
                "sentiment": item.get("sentiment"),
                "topic": item.get("topic"),
                "confidence": item.get("confidence"),
                "language": item.get("language"),
            }
        )
        if parsed_result is None:
            return None
        parsed_by_id[unified_id] = parsed_result

    if set(parsed_by_id.keys()) != expected_ids:
        return None
    return parsed_by_id


def _detect_language(text: str) -> str:
    """Estimate language heuristically for fallback mode."""
    tokens = re.findall(r"[a-zA-ZÀ-ÿ']+", text.lower())
    token_set = set(tokens)

    score_es = len(
        token_set.intersection(
            {
                "que",
                "muy",
                "pero",
                "aunque",
                "atencion",
                "atención",
                "habitacion",
                "habitación",
                "limpieza",
                "precio",
                "desayuno",
                "llegada",
            }
        )
    )
    score_en = len(
        token_set.intersection(
            {
                "the",
                "and",
                "very",
                "staff",
                "room",
                "clean",
                "price",
                "food",
                "check",
                "service",
            }
        )
    )
    score_fr = len(
        token_set.intersection(
            {
                "très",
                "tres",
                "chambre",
                "personnel",
                "propre",
                "prix",
                "arrivée",
                "arrivee",
                "service",
            }
        )
    )

    if score_es >= score_en and score_es >= score_fr and score_es > 0:
        return "es"
    if score_en >= score_fr and score_en > 0:
        return "en"
    if score_fr > 0:
        return "fr"
    return "und"


def _infer_sentiment(text: str) -> str:
    """Infer sentiment from a keyword balance heuristic."""
    lower = text.lower()
    positive_terms = [
        "excelente",
        "amable",
        "satisfecho",
        "buena",
        "bueno",
        "perfecto",
        "rapida",
        "rápida",
        "recomend",
        "great",
        "good",
        "clean",
        "comfortable",
    ]
    negative_terms = [
        "mala",
        "malo",
        "deficiente",
        "ruido",
        "lento",
        "frustrante",
        "pesimo",
        "pésimo",
        "queja",
        "problema",
        "bad",
        "dirty",
        "slow",
    ]

    positive_score = sum(lower.count(term) for term in positive_terms)
    negative_score = sum(lower.count(term) for term in negative_terms)

    if positive_score > negative_score:
        return "Positivo"
    if negative_score > positive_score:
        return "Negativo"
    return "Neutral"


def _infer_topic(text: str) -> str:
    """Infer topic category using hotel-domain keyword groups."""
    lower = text.lower()
    topic_keywords: list[tuple[str, list[str]]] = [
        (
            "Check-in/out",
            [
                "check-in",
                "check in",
                "check-out",
                "check out",
                "recepcion",
                "recepción",
                "llegada",
                "entrada",
                "salida",
            ],
        ),
        (
            "Staff",
            [
                "staff",
                "personal",
                "atencion",
                "atención",
                "servicio",
                "trato",
                "equipo",
                "amable",
                "amabilidad",
            ],
        ),
        (
            "Limpieza",
            [
                "limpieza",
                "limpio",
                "limpia",
                "sucio",
                "sucia",
                "dirty",
                "clean",
                "higiene",
                "olia",
                "olía",
            ],
        ),
        (
            "Comida",
            [
                "desayuno",
                "comida",
                "restaurante",
                "food",
                "meal",
                "dinner",
                "almuerzo",
            ],
        ),
        (
            "Precio",
            [
                "precio",
                "caro",
                "barato",
                "cost",
                "rate",
                "tarifa",
                "valor",
            ],
        ),
        (
            "Instalaciones",
            [
                "instalaciones",
                "habitacion",
                "habitación",
                "aire",
                "wifi",
                "piscina",
                "gimnasio",
                "facilities",
                "room",
            ],
        ),
    ]

    best_topic = "Instalaciones"
    best_score = 0
    for topic, keywords in topic_keywords:
        score = sum(lower.count(keyword) for keyword in keywords)
        if score > best_score:
            best_topic = topic
            best_score = score
    return best_topic


def _fallback_local_analysis(text: str) -> NLPResult:
    """Generate low-confidence local NLP output when model output is unusable."""
    clean_text = " ".join((text or "").split())
    return NLPResult(
        sentiment=_infer_sentiment(clean_text),
        topic=_infer_topic(clean_text),
        confidence=0.25,
        language=_detect_language(clean_text),
    )


def _call_openai_batch_once(
    client: OpenAI,
    *,
    batch_items: list[BatchInputRow],
    prompt_version: str,
) -> dict[int, NLPResult] | None:
    """Call the model once for an entire batch and validate strict output."""
    system_prompt = (
        "Eres un clasificador NLP para feedback hotelero. "
        "Responde solo JSON valido y sin texto adicional. "
        "Salida obligatoria exacta: "
        '{"results":[{"unified_id":123,"sentiment":"Positivo","topic":"Staff",'
        '"confidence":0.9,"language":"es"}]}. '
        "No incluyas claves extra. "
        "Valores permitidos: "
        "sentiment=Positivo|Neutral|Negativo; "
        "topic=Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out; "
        "confidence=numero entre 0.0 y 1.0; "
        "language=codigo de idioma corto como es,en,fr."
    )
    user_prompt = json.dumps(
        {
            "prompt_version": prompt_version,
            "records": [
                {
                    "unified_id": row.unified_id,
                    "source_type": row.source_type,
                    "text": row.text,
                }
                for row in batch_items
            ],
        },
        ensure_ascii=False,
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except Exception as exc:  # pragma: no cover - network/runtime path
        raise BatchAPIError(str(exc)) from exc

    raw_content = response.choices[0].message.content if response.choices else None
    if not raw_content:
        return None

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError:
        return None

    return _validate_batch_json_payload(
        parsed,
        expected_ids={item.unified_id for item in batch_items},
        expected_count=len(batch_items),
    )


def _analyze_batch(
    client: OpenAI,
    *,
    batch_items: list[BatchInputRow],
    prompt_version: str,
) -> dict[int, NLPResult]:
    """Analyze one batch with one retry for invalid/incomplete JSON output."""
    for attempt in range(2):
        parsed = _call_openai_batch_once(
            client,
            batch_items=batch_items,
            prompt_version=prompt_version,
        )
        if parsed is not None:
            return parsed
        logger.warning(
            "Invalid or incomplete batch JSON output (attempt=%s).",
            attempt + 1,
        )

    logger.warning(
        "Batch JSON remained invalid after retry; applying local fallback for %s rows.",
        len(batch_items),
    )
    return {
        item.unified_id: _fallback_local_analysis(item.text) for item in batch_items
    }


def _compute_inconsistency_flag(rating: Any, sentiment: str) -> int:
    """Return 1 for inconsistent rating/sentiment combinations, else 0."""
    if rating is None:
        return 0
    try:
        numeric_rating = float(rating)
    except (TypeError, ValueError):
        return 0
    if math.isnan(numeric_rating) or math.isinf(numeric_rating):
        return 0
    if numeric_rating >= 4.0 and sentiment == "Negativo":
        return 1
    if numeric_rating <= 2.0 and sentiment == "Positivo":
        return 1
    return 0


def process_all_pending(
    db_path: PathLike,
    api_key: str,
    prompt_version: str,
) -> dict[str, int]:
    """Process pending NLP records in sequential batches and persist each batch."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO)

    started_at = time.perf_counter()
    db.init_db(db_path)
    pending = db.get_pending_nlp(db_path)
    eligible_rows = [
        row
        for row in pending
        if str(row["source_type"]).strip().upper() in {"WEB", "SURVEY"}
    ]

    summary: dict[str, int] = {
        "total": len(eligible_rows),
        "success": 0,
        "failed": 0,
        "batches": 0,
        "duration_ms": 0,
    }
    if not eligible_rows:
        summary["duration_ms"] = int((time.perf_counter() - started_at) * 1000)
        logger.info("No pending WEB/SURVEY rows to process.")
        return summary

    client: OpenAI | None = None
    clean_api_key = str(api_key or "").strip()
    if clean_api_key:
        client = OpenAI(api_key=clean_api_key)
    else:
        logger.error("Missing OpenAI API key. All batches will be marked as FAILED.")

    for batch_number, batch_rows in enumerate(_chunked(eligible_rows, BATCH_SIZE), start=1):
        summary["batches"] += 1
        logger.info(
            "Processing NLP batch %s with %s rows.",
            batch_number,
            len(batch_rows),
        )

        if client is None:
            failed_payload = [
                {
                    "unified_id": int(row["id"]),
                    "sentiment": None,
                    "topic": None,
                    "confidence": None,
                    "inconsistency_flag": 0,
                    "status": "FAILED",
                }
                for row in batch_rows
            ]
            db.save_nlp_results_batch(db_path, failed_payload)
            summary["failed"] += len(batch_rows)
            continue

        batch_inputs = [
            BatchInputRow(
                unified_id=int(row["id"]),
                source_type=str(row["source_type"] or "").strip().upper(),
                text=str(row["text"] or "").strip()[:MAX_TEXT_CHARS],
                rating=row["rating"],
            )
            for row in batch_rows
        ]

        try:
            analyzed_by_id = _analyze_batch(
                client,
                batch_items=batch_inputs,
                prompt_version=prompt_version,
            )

            batch_payload: list[dict[str, Any]] = []
            for row in batch_inputs:
                analyzed = analyzed_by_id[row.unified_id]
                batch_payload.append(
                    {
                        "unified_id": row.unified_id,
                        "sentiment": analyzed.sentiment,
                        "topic": analyzed.topic,
                        "confidence": analyzed.confidence,
                        "inconsistency_flag": _compute_inconsistency_flag(
                            row.rating, analyzed.sentiment
                        ),
                        "status": "SUCCESS",
                    }
                )
        except BatchAPIError as exc:
            logger.error(
                "Batch %s failed due to API error: %s. Marking batch as FAILED.",
                batch_number,
                exc,
            )
            failed_payload = [
                {
                    "unified_id": int(row["id"]),
                    "sentiment": None,
                    "topic": None,
                    "confidence": None,
                    "inconsistency_flag": 0,
                    "status": "FAILED",
                }
                for row in batch_rows
            ]
            db.save_nlp_results_batch(db_path, failed_payload)
            summary["failed"] += len(batch_rows)
            continue

        db.save_nlp_results_batch(db_path, batch_payload)
        summary["success"] += len(batch_payload)
        logger.info(
            "Batch %s persisted with status SUCCESS for %s rows.",
            batch_number,
            len(batch_payload),
        )

    summary["duration_ms"] = int((time.perf_counter() - started_at) * 1000)
    logger.info(
        "NLP run completed. total=%s success=%s failed=%s batches=%s duration_ms=%s",
        summary["total"],
        summary["success"],
        summary["failed"],
        summary["batches"],
        summary["duration_ms"],
    )
    return summary
