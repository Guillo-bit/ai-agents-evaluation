import json
import time

import openai

PROMPT_VERSION = "v1.0"


def _build_prompt(text: str, source_type: str) -> list[dict]:
    system_message = (
        "Eres un analista de hospitalidad experto. Analiza el siguiente "
        f"comentario de un huésped de hotel (fuente: {source_type}). "
        "Responde ÚNICAMENTE con un JSON válido, sin texto adicional."
    )
    user_message = (
        f'Comentario: "{text}"\n\n'
        'Responde con este formato JSON exacto:\n'
        '{"sentiment": "Positivo | Neutral | Negativo", '
        '"topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out", '
        '"confidence": 0.0, "language": "es"}\n\n'
        'Donde sentiment es el sentimiento detectado, topic es el tema principal '
        'del comentario, confidence es un valor entre 0.0 y 1.0, y language es '
        'el código ISO del idioma.'
    )
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


def _parse_response(content: str) -> dict | None:
    text = content.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _fallback_analysis(text: str) -> dict:
    lower = text.lower()

    positive_keywords = [
        "excelente", "perfecto", "maravilloso", "encantó", "fantástico",
        "increíble", "sobresaliente", "impecable", "recomendable", "satisfecho",
    ]
    negative_keywords = [
        "pésimo", "terrible", "horrible", "sucio", "sucia", "malo", "mala",
        "decepcionante", "problema", "desastre", "ruido", "ruidosa",
    ]

    pos_count = sum(1 for kw in positive_keywords if kw in lower)
    neg_count = sum(1 for kw in negative_keywords if kw in lower)

    if neg_count > pos_count:
        sentiment = "Negativo"
    elif pos_count > neg_count:
        sentiment = "Positivo"
    else:
        sentiment = "Neutral"

    topic_map = {
        "Staff": ["personal", "atención", "servicio", "amable", "grosero"],
        "Limpieza": ["limpio", "sucio", "limpieza", "sábana"],
        "Comida": ["comida", "restaurante", "desayuno", "buffet"],
        "Precio": ["precio", "caro", "barato", "calidad-precio"],
        "Instalaciones": ["habitación", "instalaciones", "piscina", "spa", "baño"],
        "Check-in/out": ["check-in", "check-out", "llegada", "recepción"],
    }

    topic = "Instalaciones"
    for topic_name, keywords in topic_map.items():
        if any(kw in lower for kw in keywords):
            topic = topic_name
            break

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": 0.5,
        "language": "es",
    }


def _check_inconsistency(rating: float, sentiment: str) -> int:
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def process_batch(
    records: list[dict], api_key: str, batch_size: int = 10
) -> tuple[list[dict], list[dict]]:
    client = openai.OpenAI(api_key=api_key)
    results: list[dict] = []
    logs: list[dict] = []

    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        batch_start = time.time()

        for record in batch:
            text = record["text"][:500]
            messages = _build_prompt(text, record["source_type"])
            parsed = None
            status = "SUCCESS"

            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0,
                    top_p=1,
                    messages=messages,
                )
                content = response.choices[0].message.content
                parsed = _parse_response(content)

                if parsed is None:
                    retry_response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        temperature=0,
                        top_p=1,
                        messages=messages,
                    )
                    retry_content = retry_response.choices[0].message.content
                    parsed = _parse_response(retry_content)

                if parsed is None:
                    parsed = _fallback_analysis(text)
                    status = "FAILED"
            except Exception:
                parsed = _fallback_analysis(text)
                status = "FAILED"

            results.append({
                "unified_id": record["id"],
                "sentiment": parsed["sentiment"],
                "topic": parsed["topic"],
                "confidence": parsed["confidence"],
                "inconsistency_flag": _check_inconsistency(
                    record["rating"], parsed["sentiment"]
                ),
                "status": status,
            })

        batch_end = time.time()
        latency_ms = round((batch_end - batch_start) * 1000, 2)
        logs.append({
            "event": f"batch_{i // batch_size}",
            "latency_ms": latency_ms,
            "status": "completed",
        })

    return results, logs
