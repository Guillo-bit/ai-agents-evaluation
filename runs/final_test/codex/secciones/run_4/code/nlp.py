from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
from openai import OpenAI

SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}


def truncate_text(text: str, max_chars: int = 500) -> str:
    return (text or "")[:max_chars]


def detect_language(text: str) -> str:
    lowered = (text or "").lower()
    if any(token in lowered for token in [" the ", " and ", " room ", "service"]):
        return "en"
    if any(token in lowered for token in [" le ", " la ", " merci ", "chambre"]):
        return "fr"
    return "es"


def fallback_local_analysis(text: str) -> dict[str, Any]:
    lowered = (text or "").lower()
    positive_words = [
        "excelente",
        "bueno",
        "limpio",
        "rápido",
        "rapido",
        "cordial",
        "recomendado",
        "comfortable",
        "great",
    ]
    negative_words = [
        "malo",
        "sucio",
        "lento",
        "caro",
        "ruido",
        "problema",
        "terrible",
        "bad",
        "dirty",
        "slow",
    ]

    pos_hits = sum(1 for w in positive_words if w in lowered)
    neg_hits = sum(1 for w in negative_words if w in lowered)
    if pos_hits > neg_hits:
        sentiment = "Positivo"
    elif neg_hits > pos_hits:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_rules = {
        "Staff": ["staff", "personal", "recepción", "recepcion", "atención", "atencion"],
        "Limpieza": ["limpieza", "limpio", "sucio", "higiene"],
        "Comida": ["desayuno", "comida", "restaurante", "buffet"],
        "Precio": ["precio", "costo", "caro", "barato", "valor"],
        "Instalaciones": ["instalaciones", "habitación", "habitacion", "piscina", "spa", "aire"],
        "Check-in/out": ["check-in", "check out", "check-out", "llegada", "salida"],
    }
    topic = "Instalaciones"
    for candidate, keywords in topic_rules.items():
        if any(keyword in lowered for keyword in keywords):
            topic = candidate
            break

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.45,
        "language": detect_language(text),
    }


def _is_valid_result(item: dict[str, Any]) -> bool:
    if item.get("sentiment") not in SENTIMENTS:
        return False
    if item.get("topic") not in TOPICS:
        return False

    confidence = item.get("confidence")
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return False
    if not (0.0 <= confidence <= 1.0):
        return False

    language = item.get("language")
    if not isinstance(language, str) or not language.strip():
        return False
    return True


def _extract_json(content: str) -> dict[str, Any] | None:
    cleaned = (content or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return None
    except json.JSONDecodeError:
        return None


def _build_messages(batch: list[dict[str, Any]]) -> list[dict[str, str]]:
    instructions = (
        "Eres un analista de experiencia hotelera. "
        "Debes responder SOLO en JSON válido con el formato: "
        '{"results":[{"id":123,"sentiment":"Positivo|Neutral|Negativo","topic":"Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out","confidence":0.0,"language":"es"}]} '
        "sin texto adicional."
    )
    payload = []
    for item in batch:
        payload.append(
            {
                "id": int(item["id"]),
                "source_type": item["source_type"],
                "text": truncate_text(str(item["text"]), 500),
            }
        )

    return [
        {"role": "system", "content": instructions},
        {
            "role": "user",
            "content": (
                "Analiza cada comentario y devuelve un objeto JSON con la clave results.\n"
                f"Comentarios: {json.dumps(payload, ensure_ascii=False)}"
            ),
        },
    ]


def _compute_inconsistency(rating: float | None, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _normalize_result(item: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        "sentiment": str(item["sentiment"]),
        "topic": str(item["topic"]),
        "confidence": float(item["confidence"]),
        "language": str(item["language"]).strip().lower(),
    }
    return normalized


def _failed_batch_rows(batch_df: pd.DataFrame) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for _, row in batch_df.iterrows():
        output.append(
            {
                "unified_id": int(row["id"]),
                "sentiment": None,
                "topic": None,
                "confidence": 0.0,
                "language": None,
                "inconsistency_flag": 0,
                "status": "FAILED",
            }
        )
    return output


def _fallback_batch_rows(batch_df: pd.DataFrame) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for _, row in batch_df.iterrows():
        analysis = fallback_local_analysis(str(row["text"]))
        output.append(
            {
                "unified_id": int(row["id"]),
                "sentiment": analysis["sentiment"],
                "topic": analysis["topic"],
                "confidence": analysis["confidence"],
                "language": analysis["language"],
                "inconsistency_flag": _compute_inconsistency(row["rating"], analysis["sentiment"]),
                "status": "SUCCESS",
            }
        )
    return output


def _parse_batch_response(
    response_text: str,
    expected_ids: list[int],
) -> dict[int, dict[str, Any]] | None:
    parsed = _extract_json(response_text)
    if not parsed:
        return None
    results = parsed.get("results")
    if not isinstance(results, list):
        return None

    by_id: dict[int, dict[str, Any]] = {}
    for item in results:
        if not isinstance(item, dict):
            return None
        if "id" not in item:
            return None
        try:
            record_id = int(item["id"])
        except (TypeError, ValueError):
            return None
        if not _is_valid_result(item):
            return None
        by_id[record_id] = _normalize_result(item)

    if sorted(by_id.keys()) != sorted(expected_ids):
        return None
    return by_id


def _call_llm_batch(
    client: OpenAI,
    batch: list[dict[str, Any]],
) -> str:
    messages = _build_messages(batch)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        top_p=1,
        response_format={"type": "json_object"},
        messages=messages,
    )
    return response.choices[0].message.content or ""


def process_pending_dataframe(
    pending_df: pd.DataFrame,
    api_key: str | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Procesa registros pendientes en lotes de 10, secuencialmente.
    Retorna (resultados, métricas de ejecución).
    """
    if pending_df.empty:
        return [], {"total": 0, "success": 0, "failed": 0, "fallback": 0}

    pending_df = pending_df.copy()
    pending_df["date"] = pd.to_datetime(pending_df["date"], errors="coerce")
    pending_df = pending_df.sort_values(by=["date", "id"], ascending=[True, True]).reset_index(drop=True)

    client = OpenAI(api_key=api_key) if api_key else None
    all_results: list[dict[str, Any]] = []
    success_count = 0
    failed_count = 0
    fallback_count = 0

    for start in range(0, len(pending_df), 10):
        batch_df = pending_df.iloc[start : start + 10].copy()
        batch_payload = [
            {
                "id": int(row["id"]),
                "source_type": row["source_type"],
                "text": truncate_text(str(row["text"]), 500),
            }
            for _, row in batch_df.iterrows()
        ]

        if client is None:
            # Sin API key: el lote queda fallido para mantener trazabilidad operacional.
            failed_rows = _failed_batch_rows(batch_df)
            all_results.extend(failed_rows)
            failed_count += len(failed_rows)
            continue

        try:
            attempt = 0
            parsed_by_id: dict[int, dict[str, Any]] | None = None
            expected_ids = [item["id"] for item in batch_payload]
            while attempt < 2 and parsed_by_id is None:
                response_text = _call_llm_batch(client, batch_payload)
                parsed_by_id = _parse_batch_response(response_text, expected_ids)
                attempt += 1

            if parsed_by_id is None:
                fallback_rows = _fallback_batch_rows(batch_df)
                all_results.extend(fallback_rows)
                success_count += len(fallback_rows)
                fallback_count += len(fallback_rows)
                continue

            for _, row in batch_df.iterrows():
                rid = int(row["id"])
                analysis = parsed_by_id[rid]
                result = {
                    "unified_id": rid,
                    "sentiment": analysis["sentiment"],
                    "topic": analysis["topic"],
                    "confidence": analysis["confidence"],
                    "language": analysis["language"],
                    "inconsistency_flag": _compute_inconsistency(row["rating"], analysis["sentiment"]),
                    "status": "SUCCESS",
                }
                all_results.append(result)
                success_count += 1

        except Exception:
            # Falla operativa del batch.
            failed_rows = _failed_batch_rows(batch_df)
            all_results.extend(failed_rows)
            failed_count += len(failed_rows)

        # Sin paralelismo y con ritmo estable de requests.
        time.sleep(0.05)

    metrics = {
        "total": len(all_results),
        "success": success_count,
        "failed": failed_count,
        "fallback": fallback_count,
    }
    return all_results, metrics
