"""Motor NLP – análisis de sentimiento y tópicos con gpt-4o-mini."""

import json
import time
from openai import OpenAI
import database as db

PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500

VALID_SENTIMENTS = {"Positivo", "Neutral", "Negativo"}
VALID_TOPICS = {"Staff", "Limpieza", "Comida", "Precio", "Instalaciones", "Check-in/out"}

SYSTEM_PROMPT = """Eres un analista de hospitalidad. Analiza el siguiente comentario de un huésped de hotel.
El comentario proviene de: {source_type}.
Responde ÚNICAMENTE con un JSON válido con esta estructura exacta:
{{
  "sentiment": "Positivo | Neutral | Negativo",
  "topic": "Staff | Limpieza | Comida | Precio | Instalaciones | Check-in/out",
  "confidence": 0.0,
  "language": "es | en | fr | etc"
}}
Reglas:
- sentiment: clasifica el sentimiento general del texto.
- topic: elige el tema principal del comentario entre las opciones dadas.
- confidence: tu nivel de confianza entre 0.0 y 1.0.
- language: código ISO 639-1 del idioma del texto.
- NO incluyas texto adicional, solo el JSON."""


def _build_prompt(text: str, source_type: str) -> str:
    return SYSTEM_PROMPT.format(
        source_type="Reseña Web pública" if source_type == "WEB" else "Encuesta interna privada"
    )


def _parse_response(content: str) -> dict | None:
    try:
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1] if "\n" in content else content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
        data = json.loads(content)
        if data.get("sentiment") not in VALID_SENTIMENTS:
            return None
        if data.get("topic") not in VALID_TOPICS:
            return None
        conf = data.get("confidence", 0.0)
        if not (0.0 <= float(conf) <= 1.0):
            return None
        data["confidence"] = round(float(conf), 2)
        return data
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def _fallback_analysis(text: str) -> dict:
    text_lower = text.lower()
    palabras_positivas = ["excelente", "increíble", "perfecto", "bueno", "genial",
                          "delicioso", "impecable", "satisfecho", "recomiendo", "maravilloso",
                          "excepcional", "primer nivel", "primera calidad", "rápido"]
    palabras_negativas = ["pésimo", "horrible", "malo", "terrible", "decepcionante",
                          "sucio", "grosero", "caro", "carísimo", "vergüenza", "lento",
                          "deteriorado", "ruido", "inaceptable", "caótico", "insoportable"]

    pos = sum(1 for p in palabras_positivas if p in text_lower)
    neg = sum(1 for p in palabras_negativas if p in text_lower)

    if pos > neg:
        sentiment = "Positivo"
    elif neg > pos:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    topic_map = {
        "Staff": ["personal", "recepción", "staff", "atención", "servicio", "amable", "grosero", "profesional"],
        "Limpieza": ["limpieza", "sucia", "sucio", "impecable", "sábanas", "pelos", "habitación"],
        "Comida": ["comida", "restaurante", "buffet", "desayuno", "delicioso", "cocina", "caliente"],
        "Precio": ["precio", "caro", "carísimo", "calidad-precio", "barato", "excesivo"],
        "Instalaciones": ["instalaciones", "piscina", "spa", "gimnasio", "aire acondicionado", "renovación", "fotos"],
        "Check-in/out": ["check-in", "check-out", "llegada", "registro", "recepción"],
    }
    best_topic = "Staff"
    best_score = 0
    for topic, keywords in topic_map.items():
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


def _check_inconsistency(rating: float, sentiment: str) -> int:
    if rating is None:
        return 0
    if rating >= 4 and sentiment == "Negativo":
        return 1
    if rating <= 2 and sentiment == "Positivo":
        return 1
    return 0


def process_feedback(api_key: str, progress_callback=None) -> dict:
    pending = db.get_pending_feedback()
    if not pending:
        return {"processed": 0, "success": 0, "failed": 0, "message": "No hay registros pendientes."}

    client = OpenAI(api_key=api_key)
    total = len(pending)
    success_count = 0
    failed_count = 0

    for batch_start in range(0, total, BATCH_SIZE):
        batch = pending[batch_start:batch_start + BATCH_SIZE]
        batch_results = []

        for record in batch:
            text = record["text"][:MAX_CHARS]
            source_type = record["source_type"]
            system_msg = _build_prompt(text, source_type)

            result = None
            start_time = time.time()

            for attempt in range(2):
                try:
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        temperature=0,
                        top_p=1,
                        messages=[
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": text},
                        ],
                    )
                    content = response.choices[0].message.content
                    result = _parse_response(content)
                    if result is not None:
                        break
                except Exception:
                    if attempt == 0:
                        time.sleep(1)
                        continue
                    break

            latency = (time.time() - start_time) * 1000

            if result is None:
                result = _fallback_analysis(text)
                status = "FAILED"
                failed_count += 1
                db.log_event(
                    f"NLP fallback uid={record['id']}", latency, "FAILED", PROMPT_VERSION
                )
            else:
                status = "SUCCESS"
                success_count += 1
                db.log_event(
                    f"NLP ok uid={record['id']}", latency, "SUCCESS", PROMPT_VERSION
                )

            inconsistency = _check_inconsistency(record["rating"], result["sentiment"])

            batch_results.append({
                "unified_id": record["id"],
                "sentiment": result["sentiment"],
                "topic": result["topic"],
                "confidence": result["confidence"],
                "inconsistency_flag": inconsistency,
                "status": status,
            })

        db.save_analysis(batch_results)

        if progress_callback:
            processed_so_far = min(batch_start + BATCH_SIZE, total)
            progress_callback(processed_so_far, total)

    return {
        "processed": total,
        "success": success_count,
        "failed": failed_count,
        "message": f"Procesados {total} registros: {success_count} exitosos, {failed_count} con fallback.",
    }
