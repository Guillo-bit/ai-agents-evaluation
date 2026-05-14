import json
import re
from typing import Any, Iterable

from openai import OpenAI

SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}
MAX_CHARS = 500
BATCH_SIZE = 10

SYSTEM_PROMPT = """
Eres un clasificador de comentarios hoteleros.
Responde EXCLUSIVAMENTE JSON válido (sin markdown y sin texto extra).

Debes clasificar cada registro con este formato:
{
  "id": <int>,
  "sentiment": "Positivo|Neutral|Negativo",
  "topic": "Staff|Limpieza|Comida|Precio|Instalaciones|Check-in/out",
  "confidence": <float de 0 a 1>,
  "language": "<código ISO aproximado como es,en,fr>"
}

Devuelve un JSON raíz con la clave "items":
{
  "items": [ ... ]
}
"""


def _truncate(text: str, limit: int = MAX_CHARS) -> str:
    text = (text or "").strip()
    return text[:limit]


def _looks_spanish(text: str) -> bool:
    return bool(re.search(r"[áéíóúñ¿¡]", text.lower())) or " que " in f" {text.lower()} "


def _fallback_topic(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["staff", "personal", "recepción", "recepcion", "trato", "amable"]):
        return "Staff"
    if any(k in t for k in ["limpieza", "sucia", "sucio", "higiene"]):
        return "Limpieza"
    if any(k in t for k in ["comida", "desayuno", "cena", "restaurante"]):
        return "Comida"
    if any(k in t for k in ["precio", "caro", "costoso", "barato", "valor"]):
        return "Precio"
    if any(k in t for k in ["instalaciones", "habitación", "habitacion", "infraestructura"]):
        return "Instalaciones"
    return "Check-in/out"


def local_fallback(text: str) -> dict[str, Any]:
    t = (text or "").lower()
    negative_signals = [
        "malo",
        "mala",
        "pésimo",
        "pesimo",
        "sucio",
        "sucia",
        "caro",
        "demora",
        "lento",
        "terrible",
    ]
    positive_signals = [
        "excelente",
        "amable",
        "rápido",
        "rapido",
        "limpio",
        "fantástico",
        "fantastico",
        "bueno",
        "gran experiencia",
    ]
    sentiment = "Neutral"
    if any(s in t for s in negative_signals):
        sentiment = "Negativo"
    elif any(s in t for s in positive_signals):
        sentiment = "Positivo"
    return {
        "sentiment": sentiment,
        "topic": _fallback_topic(t),
        "confidence": 0.55,
        "language": "es" if _looks_spanish(t) else "en",
    }


def _validate_item(item: dict[str, Any]) -> dict[str, Any]:
    sentiment = str(item.get("sentiment", "Neutral")).strip()
    if sentiment not in SENTIMENTS:
        sentiment = "Neutral"

    topic = str(item.get("topic", "Check-in/out")).strip()
    if topic not in TOPICS:
        topic = "Check-in/out"

    confidence = item.get("confidence", 0.5)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    language = str(item.get("language", "es")).strip() or "es"
    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }


def _build_prompt(records: list[dict[str, Any]]) -> str:
    payload = []
    for r in records:
        payload.append(
            {
                "id": r["id"],
                "source_type": r.get("source_type", "WEB"),
                "date": r.get("date", ""),
                "rating": r.get("rating"),
                "text": _truncate(str(r.get("text", "")), MAX_CHARS),
            }
        )
    return (
        "Clasifica cada registro considerando su source_type para contextualizar.\n"
        "Debe existir exactamente una salida por id y sin ids extra.\n"
        f"Registros:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def _invoke_llm_batch(client: OpenAI, records: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        top_p=1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_prompt(records)},
        ],
    )
    content = completion.choices[0].message.content or "{}"
    parsed = json.loads(content)
    items = parsed.get("items")
    if not isinstance(items, list):
        raise ValueError("Respuesta JSON sin lista 'items'.")

    out: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict) or "id" not in item:
            continue
        try:
            rec_id = int(item["id"])
        except (TypeError, ValueError):
            continue
        out[rec_id] = _validate_item(item)
    return out


def _batch_failed_payload(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failed: list[dict[str, Any]] = []
    for rec in records:
        failed.append(
            {
                "unified_id": rec["id"],
                "sentiment": None,
                "topic": None,
                "confidence": None,
                "language": None,
                "status": "FAILED",
            }
        )
    return failed


def analyze_batch(records: list[dict[str, Any]], api_key: str) -> list[dict[str, Any]]:
    if not records:
        return []

    if not api_key.strip():
        output = []
        for rec in records:
            fb = local_fallback(_truncate(str(rec.get("text", "")), MAX_CHARS))
            output.append({"unified_id": rec["id"], **fb, "status": "SUCCESS"})
        return output

    client = OpenAI(api_key=api_key.strip())

    try:
        llm_map = _invoke_llm_batch(client, records)
    except (json.JSONDecodeError, ValueError):
        # Reintento único por JSON/salida estructural inválida.
        try:
            llm_map = _invoke_llm_batch(client, records)
        except (json.JSONDecodeError, ValueError):
            # Si vuelve a fallar por JSON/salida inválida, usar fallback local.
            output = []
            for rec in records:
                fb = local_fallback(_truncate(str(rec.get("text", "")), MAX_CHARS))
                output.append({"unified_id": rec["id"], **fb, "status": "SUCCESS"})
            return output
        except Exception:
            # Si en el reintento ocurre falla de lote, marcar FAILED.
            return _batch_failed_payload(records)
    except Exception:
        # Falla de lote (API/conectividad/otros): marcar FAILED
        return _batch_failed_payload(records)

    output = []
    for rec in records:
        rec_id = rec["id"]
        if rec_id not in llm_map:
            fb = local_fallback(_truncate(str(rec.get("text", "")), MAX_CHARS))
            output.append({"unified_id": rec_id, **fb, "status": "SUCCESS"})
            continue
        output.append({"unified_id": rec_id, **llm_map[rec_id], "status": "SUCCESS"})
    return output


def process_in_batches(
    records: Iterable[dict[str, Any]],
    api_key: str,
    batch_size: int = BATCH_SIZE,
) -> Iterable[list[dict[str, Any]]]:
    ordered = sorted(records, key=lambda x: (str(x.get("date", "")), int(x.get("id", 0))))
    for i in range(0, len(ordered), batch_size):
        yield analyze_batch(ordered[i : i + batch_size], api_key=api_key)
