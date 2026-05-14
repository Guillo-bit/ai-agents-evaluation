"""Procesamiento NLP de feedback pendiente con LLM y fallback local."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from openai import OpenAI

from config import BATCH_SIZE, MAX_CHARS, MODEL_NAME
from database import fetch_pending_feedback, log_event, save_processed_analysis_batch

ALLOWED_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
ALLOWED_TOPICS = {
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
}
REQUIRED_FIELDS = {"sentiment", "topic", "confidence", "language"}


class BatchAnalysisError(RuntimeError):
    """Error para fallas globales del batch (API o parsing global)."""


def truncate_text(text: Any, max_chars: int = MAX_CHARS) -> str:
    """Trunca texto a un maximo de caracteres, preservando orden."""
    value = "" if text is None else str(text)
    if max_chars <= 0:
        return ""
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rstrip()


def fallback_local_analysis(text: Any) -> dict[str, Any]:
    """Analisis local determinista cuando falla el parseo o no hay API key."""
    normalized = truncate_text(text).lower()

    positive_words = {
        "excelente",
        "bueno",
        "buena",
        "amable",
        "rapido",
        "rápido",
        "limpio",
        "recomendado",
        "perfecto",
        "great",
        "good",
        "clean",
        "friendly",
        "fast",
    }
    negative_words = {
        "malo",
        "mala",
        "lento",
        "sucio",
        "sucia",
        "ruido",
        "caro",
        "pesimo",
        "pésimo",
        "terrible",
        "bad",
        "dirty",
        "slow",
        "expensive",
        "broken",
    }

    positive_score = sum(1 for word in positive_words if word in normalized)
    negative_score = sum(1 for word in negative_words if word in normalized)

    if positive_score > negative_score:
        sentiment = "Positivo"
        confidence = 0.70 if positive_score - negative_score >= 2 else 0.60
    elif negative_score > positive_score:
        sentiment = "Negativo"
        confidence = 0.70 if negative_score - positive_score >= 2 else 0.60
    else:
        sentiment = "Neutral"
        confidence = 0.55

    topic_keywords: list[tuple[str, tuple[str, ...]]] = [
        (
            "Check-in/out",
            (
                "check-in",
                "check out",
                "checkout",
                "checkin",
                "recepcion",
                "recepción",
                "llegada",
                "salida",
                "registro",
            ),
        ),
        (
            "Limpieza",
            (
                "limpieza",
                "limpio",
                "limpia",
                "sucio",
                "sucia",
                "higiene",
                "baño",
                "bano",
            ),
        ),
        (
            "Comida",
            (
                "comida",
                "desayuno",
                "restaurante",
                "cena",
                "buffet",
                "food",
                "breakfast",
                "dinner",
            ),
        ),
        (
            "Precio",
            (
                "precio",
                "costo",
                "coste",
                "tarifa",
                "caro",
                "barato",
                "value",
                "price",
            ),
        ),
        (
            "Staff",
            (
                "staff",
                "personal",
                "empleado",
                "amable",
                "servicio",
                "trato",
                "atencion",
                "atención",
                "team",
            ),
        ),
        (
            "Instalaciones",
            (
                "instalaciones",
                "habitacion",
                "habitación",
                "cama",
                "aire",
                "wifi",
                "piscina",
                "gimnasio",
                "room",
                "facility",
            ),
        ),
    ]

    topic = "Instalaciones"
    for candidate, keywords in topic_keywords:
        if any(keyword in normalized for keyword in keywords):
            topic = candidate
            break

    spanish_hints = {
        " el ",
        " la ",
        " los ",
        " las ",
        " de ",
        " que ",
        " y ",
        " para ",
    }
    english_hints = {
        " the ",
        " and ",
        " very ",
        " with ",
        " room ",
        " clean ",
        " staff ",
    }

    wrapped = f" {normalized} "
    has_spanish = any(token in wrapped for token in spanish_hints) or bool(
        re.search(r"[áéíóúñ]", normalized)
    )
    has_english = any(token in wrapped for token in english_hints)
    language = "es" if has_spanish or not has_english else "en"

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": float(confidence),
        "language": language,
    }


def validate_analysis_payload(payload: Any) -> bool:
    """Valida estructura y dominio permitido del payload de analisis."""
    if not isinstance(payload, dict):
        return False

    if set(payload.keys()) != REQUIRED_FIELDS:
        return False

    sentiment = payload.get("sentiment")
    topic = payload.get("topic")
    language = payload.get("language")
    confidence = payload.get("confidence")

    if sentiment not in ALLOWED_SENTIMENTS:
        return False
    if topic not in ALLOWED_TOPICS:
        return False
    if not isinstance(language, str) or not language.strip():
        return False

    try:
        confidence_value = float(confidence)
    except (TypeError, ValueError):
        return False

    if not 0 <= confidence_value <= 1:
        return False

    return True


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normaliza payload validado para uso interno."""
    return {
        "sentiment": payload["sentiment"],
        "topic": payload["topic"],
        "confidence": float(payload["confidence"]),
        "language": str(payload["language"]).strip(),
    }


def _strip_json_fences(content: str) -> str:
    """Elimina fences Markdown si el modelo responde con ```json ...```."""
    text = content.strip()
    if not text.startswith("```"):
        return text

    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()

    return text


def _response_to_text(response: Any) -> str:
    """Extrae texto de una respuesta del SDK moderno de OpenAI."""
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    output = getattr(response, "output", None)
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            content = getattr(item, "content", None)
            if not isinstance(content, list):
                continue
            for block in content:
                block_text = getattr(block, "text", None)
                if isinstance(block_text, str):
                    parts.append(block_text)
        joined = "\n".join(parts).strip()
        if joined:
            return joined

    raise BatchAnalysisError("La respuesta del modelo no contiene texto util.")


def _build_batch_prompts(records: list[dict[str, Any]]) -> tuple[str, str]:
    """Construye prompts para clasificar un batch completo."""
    system_prompt = (
        "Eres un clasificador de feedback hotelero. "
        "Responde UNICAMENTE con un arreglo JSON valido, sin markdown, "
        "sin texto adicional y en el mismo orden de entrada. "
        "Cada elemento debe ser un objeto con campos exactos: "
        "{sentiment, topic, confidence, language}. "
        "Valores permitidos de sentiment: Positivo, Neutral, Negativo. "
        "Valores permitidos de topic: Staff, Limpieza, Comida, Precio, "
        "Instalaciones, Check-in/out. "
        "confidence debe estar entre 0 y 1."
    )

    lines: list[str] = [
        "Clasifica los siguientes registros. Usa source_type como contexto:",
    ]
    for idx, record in enumerate(records, start=1):
        text = truncate_text(record.get("text"))
        source_type = record.get("source_type") or "desconocido"
        rating = record.get("rating")
        safe_text = json.dumps(text, ensure_ascii=False)
        lines.append(
            f"{idx}. source_type={source_type}; rating={rating}; texto={safe_text}"
        )

    user_prompt = "\n".join(lines)
    return system_prompt, user_prompt


def _build_single_prompts(record: dict[str, Any]) -> tuple[str, str]:
    """Construye prompts para clasificar un solo registro."""
    system_prompt = (
        "Eres un clasificador de feedback hotelero. "
        "Responde SOLO un objeto JSON valido con campos exactos: "
        "{sentiment, topic, confidence, language}. "
        "sentiment permitido: Positivo, Neutral, Negativo. "
        "topic permitido: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out. "
        "confidence entre 0 y 1."
    )
    text = truncate_text(record.get("text"))
    source_type = record.get("source_type") or "desconocido"
    rating = record.get("rating")
    user_prompt = (
        f"source_type={source_type}\n"
        f"rating={rating}\n"
        f"texto={json.dumps(text, ensure_ascii=False)}"
    )
    return system_prompt, user_prompt


def _request_llm_json(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str,
) -> Any:
    """Solicita analisis al LLM con parametros deterministas."""
    response = client.responses.create(
        model=MODEL_NAME,
        temperature=0,
        top_p=1,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    text = _strip_json_fences(_response_to_text(response))
    return json.loads(text)


def analyze_batch_with_llm(
    client: OpenAI,
    records: list[dict[str, Any]],
) -> list[dict[str, Any] | None]:
    """Analiza un batch con LLM y marca registros invalidos como None."""
    if not records:
        return []

    system_prompt, user_prompt = _build_batch_prompts(records)

    try:
        payload = _request_llm_json(client, system_prompt, user_prompt)
    except Exception as exc:  # noqa: BLE001
        raise BatchAnalysisError(f"Fallo de API/parsing global: {exc}") from exc

    if not isinstance(payload, list):
        raise BatchAnalysisError("La respuesta de batch no es un arreglo JSON.")
    if len(payload) != len(records):
        raise BatchAnalysisError("Cantidad de objetos distinta al tamano del batch.")

    normalized_results: list[dict[str, Any] | None] = []
    for item in payload:
        if not validate_analysis_payload(item):
            normalized_results.append(None)
            continue
        normalized_results.append(_normalize_payload(item))

    return normalized_results


def analyze_single_with_retry(
    client: OpenAI,
    record: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Reintenta 1 vez si el JSON es invalido; luego usa fallback local."""
    system_prompt, user_prompt = _build_single_prompts(record)

    parse_failures = 0
    while parse_failures < 2:
        try:
            payload = _request_llm_json(client, system_prompt, user_prompt)
            if validate_analysis_payload(payload):
                return _normalize_payload(payload), False
            parse_failures += 1
            continue
        except (json.JSONDecodeError, ValueError):
            parse_failures += 1
            continue
        except Exception:  # noqa: BLE001
            break

    return fallback_local_analysis(record.get("text")), True


def _compute_inconsistency_flag(rating: Any, sentiment: str) -> int:
    """Calcula bandera de inconsistencia entre rating y sentimiento."""
    try:
        rating_value = float(rating)
    except (TypeError, ValueError):
        return 0

    if rating_value >= 4 and sentiment == "Negativo":
        return 1
    if rating_value <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _build_failed_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construye filas FAILED para un batch con fallo global."""
    failed_rows: list[dict[str, Any]] = []
    for record in records:
        failed_rows.append(
            {
                "unified_id": record["id"],
                "sentiment": None,
                "topic": None,
                "confidence": None,
                "inconsistency_flag": 0,
                "status": "FAILED",
            }
        )
    return failed_rows


def process_pending_feedback(conn: Any, api_key: str | None) -> dict[str, int]:
    """Procesa feedback pendiente de forma secuencial y persiste por batch."""
    pending_records = fetch_pending_feedback(conn)
    summary = {
        "total": len(pending_records),
        "success": 0,
        "failed": 0,
        "fallback": 0,
    }

    log_event(
        conn,
        event=f"nlp_inicio_pendientes={summary['total']}",
        status="INFO",
        latency_ms=0,
    )

    if not pending_records:
        return summary

    has_api_key = bool(api_key and api_key.strip())
    client = OpenAI(api_key=api_key) if has_api_key else None

    for batch_number, start in enumerate(range(0, len(pending_records), BATCH_SIZE), start=1):
        batch = pending_records[start : start + BATCH_SIZE]

        if client is None:
            fallback_start = time.perf_counter()
            rows = []
            for record in batch:
                payload = fallback_local_analysis(record.get("text"))
                rows.append(
                    {
                        "unified_id": record["id"],
                        "sentiment": payload["sentiment"],
                        "topic": payload["topic"],
                        "confidence": payload["confidence"],
                        "inconsistency_flag": _compute_inconsistency_flag(
                            record.get("rating"),
                            payload["sentiment"],
                        ),
                        "status": "SUCCESS",
                    }
                )

            save_processed_analysis_batch(conn, rows)
            latency_ms = (time.perf_counter() - fallback_start) * 1000
            log_event(
                conn,
                event=f"nlp_batch_{batch_number}_fallback_sin_api_key",
                status="INFO",
                latency_ms=latency_ms,
            )

            summary["success"] += len(rows)
            summary["fallback"] += len(rows)
            continue

        batch_start = time.perf_counter()
        try:
            batch_result = analyze_batch_with_llm(client, batch)
            latency_ms = (time.perf_counter() - batch_start) * 1000
            log_event(
                conn,
                event=f"nlp_batch_{batch_number}_llm_ok",
                status="INFO",
                latency_ms=latency_ms,
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - batch_start) * 1000
            log_event(
                conn,
                event=f"nlp_batch_{batch_number}_failed_global:{type(exc).__name__}",
                status="ERROR",
                latency_ms=latency_ms,
            )
            failed_rows = _build_failed_rows(batch)
            save_processed_analysis_batch(conn, failed_rows)
            summary["failed"] += len(failed_rows)
            continue

        rows = []
        for record, payload in zip(batch, batch_result):
            used_fallback = False
            if payload is None:
                retry_start = time.perf_counter()
                payload, used_fallback = analyze_single_with_retry(client, record)
                retry_latency = (time.perf_counter() - retry_start) * 1000
                log_event(
                    conn,
                    event=f"nlp_registro_{record['id']}_reintento",
                    status="WARNING" if used_fallback else "INFO",
                    latency_ms=retry_latency,
                )

            rows.append(
                {
                    "unified_id": record["id"],
                    "sentiment": payload["sentiment"],
                    "topic": payload["topic"],
                    "confidence": payload["confidence"],
                    "inconsistency_flag": _compute_inconsistency_flag(
                        record.get("rating"),
                        payload["sentiment"],
                    ),
                    "status": "SUCCESS",
                }
            )

            summary["success"] += 1
            if used_fallback:
                summary["fallback"] += 1

        save_start = time.perf_counter()
        save_processed_analysis_batch(conn, rows)
        save_latency = (time.perf_counter() - save_start) * 1000
        log_event(
            conn,
            event=f"nlp_batch_{batch_number}_guardado",
            status="INFO",
            latency_ms=save_latency,
        )

    log_event(
        conn,
        event=(
            "nlp_fin "
            f"total={summary['total']} "
            f"success={summary['success']} "
            f"failed={summary['failed']} "
            f"fallback={summary['fallback']}"
        ),
        status="INFO",
        latency_ms=0,
    )

    return summary

