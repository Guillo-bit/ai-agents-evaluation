"""Procesamiento NLP con gpt-4o-mini — batches de 10, JSON estricto, fallback local."""

import json
import time
import re
from openai import OpenAI

PROMPT_VERSION = "v1.0"

VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}

SYSTEM_PROMPT = """Eres un analista de hospitalidad. Analiza cada comentario de huéspedes de hotel y devuelve EXCLUSIVAMENTE un JSON array.

Para cada comentario, devuelve un objeto con:
- "sentiment": exactamente uno de "Positivo", "Neutral", "Negativo"
- "topic": exactamente uno de "Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"
- "confidence": número entre 0.0 y 1.0
- "language": código ISO 639-1 del idioma del comentario (ej: "es", "en", "fr")

Responde SOLO con el JSON array, sin texto adicional, sin markdown, sin backticks."""


def _build_user_prompt(records: list[dict]) -> str:
    lines = []
    for i, r in enumerate(records):
        text = r["text"][:500]
        src = r["source_type"]
        lines.append(f"[{i}] (source_type={src}) {text}")
    return "\n".join(lines)


def _parse_llm_response(raw: str, count: int) -> list[dict] | None:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, list) or len(parsed) != count:
        return None

    results = []
    for item in parsed:
        if not isinstance(item, dict):
            return None
        sentiment = item.get("sentiment", "")
        topic = item.get("topic", "")
        confidence = item.get("confidence", 0.0)
        language = item.get("language", "es")

        if sentiment not in VALID_SENTIMENTS:
            return None
        if topic not in VALID_TOPICS:
            return None
        if not isinstance(confidence, (int, float)) or not (0.0 <= confidence <= 1.0):
            confidence = max(0.0, min(1.0, float(confidence)))

        results.append({
            "sentiment": sentiment,
            "topic": topic,
            "confidence": round(float(confidence), 2),
            "language": language,
        })
    return results


def _fallback_analysis(text: str) -> dict:
    text_lower = text.lower()

    positive_words = ["excelente", "perfecto", "increíble", "impecable", "encantó",
                      "buena", "bueno", "recomendable", "delicioso", "hermosa",
                      "profesional", "rápido", "superó", "alta calidad", "bien"]
    negative_words = ["pésimo", "terrible", "grosero", "sucia", "sucio", "caro",
                      "vergüenza", "inaceptable", "moho", "manchadas", "frío",
                      "antipático", "excesivos", "polvo", "problemas", "no funcionaba",
                      "no hubo", "nunca", "fría", "repetitiva", "descuidado"]

    pos_count = sum(1 for w in positive_words if w in text_lower)
    neg_count = sum(1 for w in negative_words if w in text_lower)

    if pos_count > neg_count:
        sentiment = "Positivo"
    elif neg_count > pos_count:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_keywords = {
        "Staff": ["personal", "recepción", "atención", "servicio", "amable", "grosero", "antipático", "profesional"],
        "Limpieza": ["limpia", "limpieza", "sucia", "sucio", "impecable", "moho", "manchadas", "polvo", "pelos", "toallas"],
        "Comida": ["comida", "restaurante", "desayuno", "buffet", "gourmet", "delicioso", "frío", "sabor", "cocina"],
        "Precio": ["precio", "caro", "valor", "calidad-precio", "económico", "excesivos", "barato"],
        "Instalaciones": ["piscina", "gimnasio", "spa", "habitación", "instalaciones", "aire acondicionado", "fontanería", "renovación"],
        "Check-in/out": ["check-in", "check-out", "registro", "llegada", "fila", "tardó"],
    }

    best_topic = "Staff"
    best_score = 0
    for topic, keywords in topic_keywords.items():
        score = sum(1 for k in keywords if k in text_lower)
        if score > best_score:
            best_score = score
            best_topic = topic

    return {
        "sentiment": sentiment,
        "topic": best_topic,
        "confidence": 0.5,
        "language": "es",
    }


def process_batch(client: OpenAI, records: list[dict]) -> list[dict]:
    user_prompt = _build_user_prompt(records)
    count = len(records)

    for attempt in range(2):
        try:
            start = time.time()
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0,
                top_p=1,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            latency = (time.time() - start) * 1000
            raw = response.choices[0].message.content
            parsed = _parse_llm_response(raw, count)
            if parsed is not None:
                return parsed
        except Exception:
            latency = 0

    return [_fallback_analysis(r["text"]) for r in records]


def compute_inconsistency(rating: float, sentiment: str, source_type: str) -> int:
    if rating is None or sentiment is None:
        return 0
    if source_type == "WEB":
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    elif source_type == "SURVEY":
        if rating >= 4 and sentiment == "Negativo":
            return 1
        if rating <= 2 and sentiment == "Positivo":
            return 1
    return 0
