"""Motor NLP: análisis de sentimiento y tópicos con gpt-4o-mini."""

import json
import time
from openai import OpenAI

import database as db

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}


def _build_prompt(records: list[dict]) -> str:
    items = []
    for r in records:
        items.append(
            f'  {{"id": {r["id"]}, "source_type": "{r["source_type"]}", "text": "{r["text"][:500]}"}}'
        )
    items_str = ",\n".join(items)

    return f"""Eres un analista de hospitalidad. Analiza cada comentario de hotel y devuelve SOLO un JSON array.

Para cada elemento del array de entrada, devuelve un objeto con:
- "id": el mismo id del registro
- "sentiment": exactamente uno de "Positivo", "Neutral", "Negativo"
- "topic": exactamente uno de "Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"
- "confidence": float entre 0.0 y 1.0
- "language": código ISO 639-1 del idioma del texto (ej: "es", "en", "fr")

Contexto: source_type "WEB" son reseñas públicas de plataformas; source_type "SURVEY" son encuestas internas del hotel.

Entrada:
[
{items_str}
]

Responde ÚNICAMENTE con el JSON array, sin texto adicional, sin markdown."""


def _fallback_analysis(record: dict) -> dict:
    text_lower = record["text"].lower()
    neg_words = ["mal", "terrible", "sucio", "lento", "caro", "roto", "antipático",
                 "decepcionante", "mediocre", "ruido", "frío", "perdió", "inservible",
                 "desorganizada", "excesivo"]
    pos_words = ["excelente", "perfecto", "impecable", "espectacular", "increíble",
                 "recomend", "memorable", "excepcional", "delicioso", "profesional",
                 "eficiente", "cómoda", "satisfecho"]

    neg_count = sum(1 for w in neg_words if w in text_lower)
    pos_count = sum(1 for w in pos_words if w in text_lower)

    if pos_count > neg_count:
        sentiment = "Positivo"
    elif neg_count > pos_count:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_map = {
        "Staff": ["personal", "recepción", "conserjería", "equipo", "atención", "profesional", "antipático"],
        "Limpieza": ["limpi", "sábana", "toalla", "mancha", "sucio", "cabello", "impecable"],
        "Comida": ["comida", "desayuno", "buffet", "restaurante", "plato", "sabor", "frío"],
        "Precio": ["precio", "caro", "calidad-precio", "pagar", "excesivo", "vale"],
        "Instalaciones": ["piscina", "gimnasio", "spa", "elevador", "habitación", "aire acondicionado", "wifi", "equipos"],
        "Check-in/out": ["check-in", "check-out", "llegada", "esperar", "llaves", "tarjeta de acceso"],
    }
    topic = "Staff"
    max_hits = 0
    for t, keywords in topic_map.items():
        hits = sum(1 for k in keywords if k in text_lower)
        if hits > max_hits:
            max_hits = hits
            topic = t

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.5,
        "language": "es",
    }


def _parse_response(content: str, batch_ids: set[int]) -> dict:
    content = content.strip()
    if content.startswith("```"):
        lines = content.split("\n")
        content = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    parsed = json.loads(content)
    result = {}
    for item in parsed:
        rid = item.get("id")
        if rid not in batch_ids:
            continue
        sentiment = item.get("sentiment", "Neutral")
        topic = item.get("topic", "Staff")
        confidence = float(item.get("confidence", 0.0))
        if sentiment not in VALID_SENTIMENTS:
            sentiment = "Neutral"
        if topic not in VALID_TOPICS:
            topic = "Staff"
        confidence = max(0.0, min(1.0, confidence))
        result[rid] = {
            "sentiment": sentiment,
            "topic": topic,
            "confidence": confidence,
            "language": item.get("language", "es"),
        }
    return result


def _check_inconsistency(rating: float, sentiment: str, source_type: str) -> int:
    if rating is None:
        return 0
    if source_type == "SURVEY":
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    else:
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    return 0


def process_all(api_key: str, progress_callback=None) -> dict:
    """Procesa todos los registros pendientes. Devuelve estadísticas."""
    client = OpenAI(api_key=api_key)
    pending_ids = db.get_pending_ids()
    total = len(pending_ids)

    if total == 0:
        return {"total": 0, "success": 0, "failed": 0}

    stats = {"total": total, "success": 0, "failed": 0}

    for batch_start in range(0, total, BATCH_SIZE):
        batch_ids_list = pending_ids[batch_start:batch_start + BATCH_SIZE]
        records = db.get_feedback_by_ids(batch_ids_list)
        batch_ids = {r["id"] for r in records}

        t0 = time.time()
        prompt = _build_prompt(records)
        llm_results = {}
        attempt = 0
        success = False

        while attempt < 2 and not success:
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0,
                    top_p=1,
                    messages=[{"role": "user", "content": prompt}],
                )
                content = response.choices[0].message.content
                llm_results = _parse_response(content, batch_ids)
                success = True
            except Exception:
                attempt += 1

        latency = (time.time() - t0) * 1000

        analysis_rows = []
        for rec in records:
            rid = rec["id"]
            if rid in llm_results:
                res = llm_results[rid]
                flag = _check_inconsistency(rec["rating"], res["sentiment"], rec["source_type"])
                analysis_rows.append({
                    "unified_id": rid,
                    "sentiment": res["sentiment"],
                    "topic": res["topic"],
                    "confidence": res["confidence"],
                    "inconsistency_flag": flag,
                    "status": "SUCCESS",
                })
                stats["success"] += 1
            else:
                fb = _fallback_analysis(rec)
                flag = _check_inconsistency(rec["rating"], fb["sentiment"], rec["source_type"])
                analysis_rows.append({
                    "unified_id": rid,
                    "sentiment": fb["sentiment"],
                    "topic": fb["topic"],
                    "confidence": fb["confidence"],
                    "inconsistency_flag": flag,
                    "status": "FAILED" if not success else "SUCCESS",
                })
                if not success:
                    stats["failed"] += 1
                else:
                    stats["success"] += 1

        db.insert_analysis(analysis_rows)
        db.insert_log(
            event=f"batch_{batch_start//BATCH_SIZE + 1}",
            latency_ms=latency,
            status="SUCCESS" if success else "FAILED",
            prompt_version=PROMPT_VERSION,
        )

        if progress_callback:
            processed = min(batch_start + BATCH_SIZE, total)
            progress_callback(processed / total)

    return stats
