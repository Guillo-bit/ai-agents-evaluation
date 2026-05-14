"""Pipeline NLP para analisis de feedback con LLM y fallback local."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
import unicodedata
from typing import Any

import pandas as pd

from .config import (
    BATCH_SIZE,
    MAX_TEXT_CHARS,
    MODEL,
    PROMPT_VERSION,
    TEMPERATURE,
    TOP_P,
)
from .db import log_event

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - fallback si no esta disponible en runtime.
    OpenAI = None


logger = logging.getLogger(__name__)

_ALLOWED_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
_ALLOWED_TOPICS = {
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
}
_REQUIRED_KEYS = {"sentiment", "topic", "confidence", "language"}

_SYSTEM_PROMPT = (
    "Eres un clasificador NLP para feedback hotelero. "
    "Debes responder solo un JSON valido, sin texto extra. "
    "prompt_version={prompt_version}. "
    "Campos exactos requeridos: "
    '{"sentiment":"Positivo|Neutral|Negativo","topic":"Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out","confidence":0.0-1.0,"language":"es|en|fr|..."}'
)


def fetch_pending_feedback(conn: sqlite3.Connection) -> pd.DataFrame:
    """Obtiene registros no analizados aun, ordenados por fecha ascendente."""
    query = """
        SELECT
            uf.id AS unified_id,
            uf.text AS text,
            uf.rating AS rating,
            uf.date AS date,
            uf.source_type AS source_type
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa
            ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL
        ORDER BY uf.date ASC, uf.id ASC
    """
    return pd.read_sql_query(query, conn)


def process_pending_feedback(
    conn: sqlite3.Connection, api_key: str | None
) -> dict[str, int]:
    """Procesa feedback pendiente en lotes secuenciales con LLM + fallback local."""
    pipeline_start = time.perf_counter()
    log_event(
        conn,
        event="nlp_pipeline",
        status="STARTED",
        prompt_version=PROMPT_VERSION,
    )

    pending_df = fetch_pending_feedback(conn)
    total_pending = int(len(pending_df))

    summary = {
        "pending": total_pending,
        "processed_success": 0,
        "processed_failed": 0,
        "llm_success": 0,
        "fallback_used": 0,
        "batches": 0,
    }

    if total_pending == 0:
        latency_ms = int((time.perf_counter() - pipeline_start) * 1000)
        log_event(
            conn,
            event="nlp_pipeline",
            status="SUCCESS",
            latency_ms=latency_ms,
            prompt_version=PROMPT_VERSION,
        )
        return summary

    client = _build_openai_client(api_key)
    batches = _iter_batches(pending_df, BATCH_SIZE)
    summary["batches"] = len(batches)

    for batch_idx, batch_df in enumerate(batches, start=1):
        batch_start = time.perf_counter()
        event_name = f"nlp_batch_{batch_idx}"
        batch_ids = [int(value) for value in batch_df["unified_id"].tolist()]

        log_event(
            conn,
            event=event_name,
            status="STARTED",
            prompt_version=PROMPT_VERSION,
        )

        try:
            batch_payload: list[tuple[Any, ...]] = []

            for row in batch_df.itertuples(index=False):
                text = _truncate_text(row.text)
                analysis: dict[str, Any] | None = None

                if client is not None:
                    analysis = _analyze_with_retry(
                        client=client,
                        text=text,
                        source_type=row.source_type,
                    )
                    if analysis is not None:
                        summary["llm_success"] += 1

                if analysis is None:
                    analysis = validate_analysis_json(local_fallback_analysis(text))
                    summary["fallback_used"] += 1

                inconsistency = _compute_inconsistency_flag(row.rating, analysis["sentiment"])
                batch_payload.append(
                    (
                        int(row.unified_id),
                        analysis["sentiment"],
                        analysis["topic"],
                        float(analysis["confidence"]),
                        inconsistency,
                        "SUCCESS",
                    )
                )

            _persist_batch(conn, batch_payload)
            summary["processed_success"] += len(batch_payload)
            latency_ms = int((time.perf_counter() - batch_start) * 1000)
            log_event(
                conn,
                event=event_name,
                status="SUCCESS",
                latency_ms=latency_ms,
                prompt_version=PROMPT_VERSION,
            )
        except Exception:
            logger.exception("Fallo batch completo #%s. Se marcan registros como FAILED.", batch_idx)
            failed_payload = [
                (unified_id, None, None, None, 0, "FAILED") for unified_id in batch_ids
            ]
            _persist_batch(conn, failed_payload)
            summary["processed_failed"] += len(failed_payload)
            latency_ms = int((time.perf_counter() - batch_start) * 1000)
            log_event(
                conn,
                event=event_name,
                status="FAILED",
                latency_ms=latency_ms,
                prompt_version=PROMPT_VERSION,
            )

    pipeline_latency_ms = int((time.perf_counter() - pipeline_start) * 1000)
    pipeline_status = "SUCCESS" if summary["processed_failed"] == 0 else "PARTIAL_FAILED"
    log_event(
        conn,
        event="nlp_pipeline",
        status=pipeline_status,
        latency_ms=pipeline_latency_ms,
        prompt_version=PROMPT_VERSION,
    )
    return summary


def analyze_record_with_llm(
    client: Any, text: str, source_type: str
) -> dict[str, Any]:
    """Solicita analisis de un registro al modelo configurado."""
    prompt = (
        f"source_type={source_type}\n"
        f"texto={_truncate_text(text)}\n\n"
        "Clasifica el feedback y responde solo JSON."
    )
    response = client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT.format(prompt_version=PROMPT_VERSION)},
            {"role": "user", "content": prompt},
        ],
    )
    raw_content = response.choices[0].message.content
    if not raw_content:
        raise ValueError("Respuesta vacia del LLM.")

    if isinstance(raw_content, list):
        raw_content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in raw_content
        )

    return json.loads(str(raw_content))


def validate_analysis_json(obj: Any) -> dict[str, Any]:
    """Valida estructura/valores y retorna JSON normalizado."""
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError as exc:
            raise ValueError("JSON invalido.") from exc

    if not isinstance(obj, dict):
        raise ValueError("El analisis debe ser un objeto JSON.")

    keys = set(obj.keys())
    if keys != _REQUIRED_KEYS:
        raise ValueError(f"Claves invalidas. Esperadas={_REQUIRED_KEYS}, recibidas={keys}")

    sentiment_raw = str(obj["sentiment"]).strip().lower()
    sentiment_map = {
        "positivo": "Positivo",
        "neutral": "Neutral",
        "negativo": "Negativo",
    }
    if sentiment_raw not in sentiment_map:
        raise ValueError("sentiment invalido.")
    sentiment = sentiment_map[sentiment_raw]

    topic_raw = str(obj["topic"]).strip()
    topic_lookup = {value.lower(): value for value in _ALLOWED_TOPICS}
    topic = topic_lookup.get(topic_raw.lower())
    if not topic:
        raise ValueError("topic invalido.")

    try:
        confidence = float(obj["confidence"])
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence debe ser numerico.") from exc
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence fuera de rango [0, 1].")

    language = str(obj["language"]).strip().lower()
    if not re.fullmatch(r"[a-z]{2,5}(?:-[a-z]{2,5})?", language):
        raise ValueError("language invalido.")

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": round(confidence, 4),
        "language": language,
    }


def local_fallback_analysis(text: str) -> dict[str, Any]:
    """Analisis heuristico local cuando el LLM no esta disponible o falla."""
    clean_text = _normalize_text(text)
    if not clean_text:
        return {
            "sentiment": "Neutral",
            "topic": "Instalaciones",
            "confidence": 0.55,
            "language": "es",
        }

    tokens = re.findall(r"[a-z]+", clean_text)
    sentiment = _detect_sentiment(tokens)
    topic = _detect_topic(tokens)
    language = _detect_language(tokens)
    confidence = _fallback_confidence(tokens, sentiment)

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }


def _build_openai_client(api_key: str | None) -> Any | None:
    if not api_key or not str(api_key).strip() or OpenAI is None:
        return None
    return OpenAI(api_key=api_key)


def _analyze_with_retry(client: Any, text: str, source_type: str) -> dict[str, Any] | None:
    """Reintenta una vez si la salida LLM no pasa validacion estricta."""
    for attempt in range(2):
        try:
            llm_obj = analyze_record_with_llm(client, text, source_type)
            return validate_analysis_json(llm_obj)
        except Exception:
            logger.exception(
                "Analisis LLM invalido (attempt=%s, source_type=%s).",
                attempt + 1,
                source_type,
            )
    return None


def _persist_batch(conn: sqlite3.Connection, payload: list[tuple[Any, ...]]) -> None:
    """Persiste resultados de un lote y confirma inmediatamente."""
    if not payload:
        return
    conn.executemany(
        """
        INSERT INTO processed_analysis
        (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        payload,
    )
    conn.commit()


def _iter_batches(df: pd.DataFrame, batch_size: int) -> list[pd.DataFrame]:
    return [df.iloc[i : i + batch_size].copy() for i in range(0, len(df), batch_size)]


def _truncate_text(value: Any) -> str:
    return str(value or "")[:MAX_TEXT_CHARS]


def _compute_inconsistency_flag(rating: Any, sentiment: str) -> int:
    try:
        numeric_rating = float(rating)
    except (TypeError, ValueError):
        return 0
    if numeric_rating >= 4 and sentiment == "Negativo":
        return 1
    if numeric_rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or ""))
    normalized = normalized.encode("ascii", "ignore").decode("ascii")
    return normalized.lower()


def _detect_sentiment(tokens: list[str]) -> str:
    positive_words = {
        "excelente",
        "amable",
        "comod",
        "limpio",
        "bueno",
        "perfecto",
        "rapido",
        "agradable",
        "great",
        "good",
        "clean",
        "friendly",
        "amazing",
        "love",
    }
    negative_words = {
        "malo",
        "pesimo",
        "sucio",
        "lento",
        "demora",
        "ruido",
        "caro",
        "terrible",
        "bad",
        "dirty",
        "slow",
        "noisy",
        "expensive",
        "horrible",
    }

    positive_score = sum(1 for token in tokens if any(token.startswith(p) for p in positive_words))
    negative_score = sum(1 for token in tokens if any(token.startswith(n) for n in negative_words))
    score = positive_score - negative_score

    if score > 0:
        return "Positivo"
    if score < 0:
        return "Negativo"
    return "Neutral"


def _detect_topic(tokens: list[str]) -> str:
    topic_keywords = {
        "Staff": {
            "staff",
            "personal",
            "recepcion",
            "servicio",
            "atencion",
            "amable",
            "team",
        },
        "Limpieza": {"limpieza", "limpio", "sucio", "higiene", "clean", "dirty"},
        "Comida": {"comida", "desayuno", "cena", "almuerzo", "restaurant", "food", "breakfast"},
        "Precio": {"precio", "caro", "barato", "cost", "value", "price", "expensive"},
        "Instalaciones": {
            "habitacion",
            "cama",
            "wifi",
            "ducha",
            "bano",
            "room",
            "facilities",
            "instalaciones",
        },
        "Check-in/out": {
            "checkin",
            "checkout",
            "check-in",
            "check-out",
            "llegada",
            "salida",
            "entrada",
        },
    }

    scores = {topic: 0 for topic in topic_keywords}
    for token in tokens:
        for topic, keywords in topic_keywords.items():
            if token in keywords:
                scores[topic] += 1

    best_topic, best_score = max(scores.items(), key=lambda item: item[1])
    return best_topic if best_score > 0 else "Instalaciones"


def _detect_language(tokens: list[str]) -> str:
    es_markers = {"el", "la", "de", "que", "muy", "pero", "hotel", "habitacion"}
    en_markers = {"the", "and", "very", "room", "staff", "was", "were", "hotel"}
    fr_markers = {"le", "la", "et", "tres", "chambre", "hotel", "personnel"}

    counts = {
        "es": sum(1 for token in tokens if token in es_markers),
        "en": sum(1 for token in tokens if token in en_markers),
        "fr": sum(1 for token in tokens if token in fr_markers),
    }
    language, score = max(counts.items(), key=lambda item: item[1])
    return language if score > 0 else "es"


def _fallback_confidence(tokens: list[str], sentiment: str) -> float:
    positive_words = {"excelente", "bueno", "amable", "great", "good", "clean"}
    negative_words = {"malo", "pesimo", "lento", "dirty", "bad", "noisy"}
    pos = sum(1 for token in tokens if token in positive_words)
    neg = sum(1 for token in tokens if token in negative_words)
    strength = abs(pos - neg)

    if sentiment == "Neutral":
        base = 0.6
    else:
        base = 0.65
    confidence = min(0.95, base + (strength * 0.08))
    return round(confidence, 4)

