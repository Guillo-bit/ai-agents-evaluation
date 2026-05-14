"""Procesamiento NLP con OpenAI y fallback local."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from database import PROMPT_VERSION, log_event

ALLOWED_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
ALLOWED_TOPICS = {
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
}


@dataclass
class NLPResult:
    sentiment: str
    topic: str
    confidence: float
    language: str
    status: str
    used_fallback: bool


def _parse_json_response(content: str) -> dict[str, Any]:
    raw = (content or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    if "{" in raw and "}" in raw:
        raw = raw[raw.find("{") : raw.rfind("}") + 1]
    return json.loads(raw)


def _normalize_label(value: Any, allowed: set[str], aliases: dict[str, str]) -> str:
    if value is None:
        raise ValueError("Campo obligatorio ausente en respuesta JSON.")

    text = str(value).strip()
    if text in allowed:
        return text

    lowered = text.lower()
    if lowered in aliases:
        candidate = aliases[lowered]
        if candidate in allowed:
            return candidate

    raise ValueError(f"Valor no permitido: {text}")


def _validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    required_keys = {"sentiment", "topic", "confidence", "language"}
    if not required_keys.issubset(set(payload.keys())):
        raise ValueError("JSON inválido: faltan campos requeridos.")

    sentiment_aliases = {
        "positivo": "Positivo",
        "neutral": "Neutral",
        "negativo": "Negativo",
    }
    topic_aliases = {
        "staff": "Staff",
        "limpieza": "Limpieza",
        "comida": "Comida",
        "precio": "Precio",
        "instalaciones": "Instalaciones",
        "check-in/out": "Check-in/out",
        "check in/out": "Check-in/out",
        "checkin/out": "Check-in/out",
    }

    sentiment = _normalize_label(
        payload.get("sentiment"),
        ALLOWED_SENTIMENTS,
        sentiment_aliases,
    )
    topic = _normalize_label(
        payload.get("topic"),
        ALLOWED_TOPICS,
        topic_aliases,
    )

    confidence = payload.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        raise ValueError("JSON inválido: confidence debe ser numérico.")
    confidence = max(0.0, min(1.0, confidence))

    language = str(payload.get("language", "es")).strip().lower() or "es"
    if len(language) > 5:
        language = language[:5]

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }


def _detect_language_local(text: str) -> str:
    lower = text.lower()
    if any(token in lower for token in ["the", "and", "room", "breakfast", "staff"]):
        return "en"
    if any(token in lower for token in ["très", "personnel", "chambre", "accueil"]):
        return "fr"
    return "es"


def _fallback_local(text: str) -> NLPResult:
    lower = text.lower()

    positive_words = [
        "excelente",
        "encant",
        "fantástico",
        "perfect",
        "great",
        "impecable",
        "recomendar",
        "bon",
    ]
    negative_words = [
        "terrible",
        "mala",
        "sucio",
        "decepcion",
        "demora",
        "lento",
        "grosero",
        "pésimo",
    ]

    score = 0
    for token in positive_words:
        if token in lower:
            score += 1
    for token in negative_words:
        if token in lower:
            score -= 1

    if score > 0:
        sentiment = "Positivo"
    elif score < 0:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_rules = {
        "Limpieza": ["limpieza", "sucio", "baño", "olor"],
        "Staff": ["staff", "personal", "recepción", "atención", "personnel"],
        "Comida": ["comida", "desayuno", "breakfast", "restaurant"],
        "Precio": ["precio", "cost", "caro", "value"],
        "Check-in/out": ["check-in", "check out", "check-out", "facturación"],
        "Instalaciones": ["habitación", "instalaciones", "room", "wifi"],
    }

    topic = "Instalaciones"
    for candidate, keywords in topic_rules.items():
        if any(token in lower for token in keywords):
            topic = candidate
            break

    return NLPResult(
        sentiment=sentiment,
        topic=topic,
        confidence=0.35,
        language=_detect_language_local(text),
        status="SUCCESS",
        used_fallback=True,
    )


def _build_messages(text: str, source_type: str) -> list[dict[str, str]]:
    system_prompt = (
        "Eres un clasificador de sentimiento hotelero. "
        "Responde SOLO con JSON estricto y sin texto adicional."
    )

    user_prompt = (
        "Analiza el siguiente comentario y clasifícalo. "
        f"source_type={source_type}. "
        "Devuelve exactamente este esquema JSON: "
        '{"sentiment":"Positivo|Neutral|Negativo",'
        '"topic":"Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out",'
        '"confidence":0.0,"language":"es|en|fr|etc"}. '
        "No agregues campos extra. Comentario: "
        f"{text}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _call_llm(client: OpenAI, text: str, source_type: str) -> dict[str, Any]:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        top_p=1,
        response_format={"type": "json_object"},
        messages=_build_messages(text=text, source_type=source_type),
    )
    content = response.choices[0].message.content or "{}"
    payload = _parse_json_response(content)
    return _validate_payload(payload)


def _calculate_inconsistency(rating: float | None, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _save_analysis(
    conn,
    unified_id: int,
    sentiment: str,
    topic: str,
    confidence: float,
    inconsistency_flag: int,
    status: str,
) -> None:
    conn.execute(
        """
        INSERT INTO processed_analysis
        (unified_id, sentiment, topic, confidence, inconsistency_flag, status)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(unified_id) DO UPDATE SET
            sentiment=excluded.sentiment,
            topic=excluded.topic,
            confidence=excluded.confidence,
            inconsistency_flag=excluded.inconsistency_flag,
            status=excluded.status
        """,
        (unified_id, sentiment, topic, confidence, inconsistency_flag, status),
    )


def _fetch_pending(conn) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT uf.id, uf.text, uf.rating, uf.date, uf.source_type, uf.source_name
        FROM unified_feedback uf
        LEFT JOIN processed_analysis pa ON pa.unified_id = uf.id
        WHERE pa.unified_id IS NULL
        ORDER BY uf.date ASC, uf.id ASC
        """
    ).fetchall()
    return [dict(row) for row in rows]


def process_pending_feedback(
    conn,
    api_key: str,
    batch_size: int = 10,
    max_chars: int = 500,
) -> dict[str, int]:
    """Procesa todos los registros pendientes en lotes secuenciales."""
    pending = _fetch_pending(conn)
    if not pending:
        return {"total": 0, "success": 0, "failed": 0, "fallback": 0}

    client = OpenAI(api_key=api_key) if api_key else None

    total = len(pending)
    success = 0
    failed = 0
    fallback = 0

    for start in range(0, total, batch_size):
        batch = pending[start : start + batch_size]
        batch_start = time.perf_counter()

        try:
            for record in batch:
                record_start = time.perf_counter()
                unified_id = int(record["id"])
                source_type = str(record["source_type"])
                text = str(record["text"] or "")[:max_chars]
                rating = record["rating"]
                rating = float(rating) if rating is not None else None

                result: NLPResult | None = None

                # Intento LLM + 1 reintento si JSON inválido.
                if client is not None:
                    for _ in range(2):
                        try:
                            payload = _call_llm(client=client, text=text, source_type=source_type)
                            result = NLPResult(
                                sentiment=payload["sentiment"],
                                topic=payload["topic"],
                                confidence=payload["confidence"],
                                language=payload["language"],
                                status="SUCCESS",
                                used_fallback=False,
                            )
                            break
                        except Exception:
                            result = None

                if result is None:
                    result = _fallback_local(text)
                    fallback += 1

                inconsistency_flag = _calculate_inconsistency(rating, result.sentiment)
                _save_analysis(
                    conn=conn,
                    unified_id=unified_id,
                    sentiment=result.sentiment,
                    topic=result.topic,
                    confidence=result.confidence,
                    inconsistency_flag=inconsistency_flag,
                    status=result.status,
                )
                success += 1

                latency_ms = int((time.perf_counter() - record_start) * 1000)
                log_event(
                    conn,
                    event=f"NLP_RECORD_{unified_id}",
                    status=result.status,
                    latency_ms=latency_ms,
                    prompt_version=PROMPT_VERSION,
                )

            conn.commit()
            batch_latency = int((time.perf_counter() - batch_start) * 1000)
            log_event(
                conn,
                event=f"NLP_BATCH_{start // batch_size + 1}",
                status="SUCCESS",
                latency_ms=batch_latency,
                prompt_version=PROMPT_VERSION,
            )

        except Exception:
            # Si el lote falla por excepción no controlada, marcar registros como FAILED.
            for record in batch:
                unified_id = int(record["id"])
                _save_analysis(
                    conn=conn,
                    unified_id=unified_id,
                    sentiment="Neutral",
                    topic="Instalaciones",
                    confidence=0.0,
                    inconsistency_flag=0,
                    status="FAILED",
                )
                failed += 1

            conn.commit()
            batch_latency = int((time.perf_counter() - batch_start) * 1000)
            log_event(
                conn,
                event=f"NLP_BATCH_{start // batch_size + 1}",
                status="FAILED",
                latency_ms=batch_latency,
                prompt_version=PROMPT_VERSION,
            )

    return {
        "total": total,
        "success": success,
        "failed": failed,
        "fallback": fallback,
    }
