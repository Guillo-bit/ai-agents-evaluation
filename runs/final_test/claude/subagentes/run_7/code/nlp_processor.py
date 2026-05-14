"""
Modulo de procesamiento NLP para feedback hotelero.
Utiliza OpenAI gpt-4o-mini para analizar sentimiento, tema, confianza e idioma
de resenas y encuestas de hoteles.
"""

import json
import time

from openai import OpenAI

from database import (
    get_connection,
    get_pending_records,
    insert_analysis_results,
    insert_log,
)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
PROMPT_VERSION = "v1.0"
BATCH_SIZE = 10
MAX_CHARS = 500
VALID_SENTIMENTS = ["Positivo", "Neutral", "Negativo"]
VALID_TOPICS = [
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
]


# ---------------------------------------------------------------------------
# Construccion del prompt
# ---------------------------------------------------------------------------
def build_prompt(text: str, source_type: str) -> tuple[str, str]:
    """
    Construye el prompt del sistema y el mensaje de usuario para el LLM.

    Args:
        text: Texto del feedback del huesped.
        source_type: Tipo de fuente ('WEB' o 'SURVEY').

    Returns:
        Tupla (system_prompt, user_message) lista para enviar al modelo.
    """
    truncated_text = text[:MAX_CHARS] if text else ""

    system_prompt = (
        "Eres un analista experto en hospitalidad. Analiza el siguiente feedback "
        f"de un huesped de hotel. La fuente del feedback es de tipo {source_type}. "
        "Debes responder UNICAMENTE con un objeto JSON valido (sin texto adicional) "
        "con las siguientes claves:\n"
        '- "sentiment": uno de ["Positivo", "Neutral", "Negativo"]\n'
        '- "topic": uno de ["Staff", "Limpieza", "Comida", "Precio", '
        '"Instalaciones", "Check-in/out"]\n'
        '- "confidence": un numero decimal entre 0.0 y 1.0 que indica tu '
        "nivel de confianza en el analisis\n"
        '- "language": codigo ISO 639-1 del idioma detectado en el texto '
        '(por ejemplo "es", "en", "fr")\n'
    )

    user_message = truncated_text

    return system_prompt, user_message


# ---------------------------------------------------------------------------
# Llamada al LLM
# ---------------------------------------------------------------------------
def call_llm(client: OpenAI, text: str, source_type: str) -> dict:
    """
    Envia el feedback al modelo gpt-4o-mini y parsea la respuesta JSON.

    Si el JSON es invalido, reintenta una vez. Si sigue fallando, devuelve
    un analisis de respaldo.

    Args:
        client: Instancia del cliente OpenAI.
        text: Texto del feedback.
        source_type: Tipo de fuente ('WEB' o 'SURVEY').

    Returns:
        Diccionario con claves sentiment, topic, confidence y language.
    """
    fallback = {
        "sentiment": "Neutral",
        "topic": "Staff",
        "confidence": 0.0,
        "language": "es",
    }

    system_prompt, user_message = build_prompt(text, source_type)

    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=0,
                top_p=1,
            )
            content = response.choices[0].message.content.strip()
            parsed = json.loads(content)
            return parsed
        except (json.JSONDecodeError, Exception):
            if attempt == 0:
                continue
            return fallback

    return fallback


# ---------------------------------------------------------------------------
# Deteccion de inconsistencias
# ---------------------------------------------------------------------------
def check_inconsistency(
    rating: float | None,
    sentiment: str,
    source_type: str,
) -> int:
    """
    Verifica si existe una inconsistencia entre la calificacion numerica
    y el sentimiento detectado por el LLM.

    Args:
        rating: Calificacion numerica del feedback (puede ser None).
        sentiment: Sentimiento detectado ('Positivo', 'Neutral', 'Negativo').
        source_type: Tipo de fuente ('WEB' o 'SURVEY').

    Returns:
        1 si hay inconsistencia, 0 en caso contrario.
    """
    if source_type == "WEB":
        if rating is not None and rating >= 4 and sentiment == "Negativo":
            return 1
        if rating is not None and rating <= 2 and sentiment == "Positivo":
            return 1
    elif source_type == "SURVEY":
        if rating is not None and rating >= 4 and sentiment == "Negativo":
            return 1
        if rating is not None and rating <= 2 and sentiment == "Positivo":
            return 1

    return 0


# ---------------------------------------------------------------------------
# Analisis de respaldo basado en reglas
# ---------------------------------------------------------------------------
def fallback_analysis(text: str) -> dict:
    """
    Analisis simple basado en palabras clave en espanol.
    Se usa cuando el LLM no esta disponible o falla repetidamente.

    Args:
        text: Texto del feedback.

    Returns:
        Diccionario con sentiment, topic, confidence y language.
    """
    positive_keywords = [
        "excelente",
        "bueno",
        "maravilloso",
        "increíble",
        "perfecto",
        "encantó",
        "fantástico",
        "genial",
        "recomiendo",
        "limpio",
    ]
    negative_keywords = [
        "malo",
        "terrible",
        "horrible",
        "pésimo",
        "sucio",
        "ruidoso",
        "caro",
        "lento",
        "grosero",
        "decepcionante",
        "cucaracha",
        "inaceptable",
    ]

    text_lower = text.lower() if text else ""

    positive_count = sum(1 for kw in positive_keywords if kw in text_lower)
    negative_count = sum(1 for kw in negative_keywords if kw in text_lower)

    if positive_count > negative_count:
        sentiment = "Positivo"
    elif negative_count > positive_count:
        sentiment = "Negativo"
    else:
        sentiment = "Neutral"

    return {
        "sentiment": sentiment,
        "topic": "Staff",
        "confidence": 0.5,
        "language": "es",
    }


# ---------------------------------------------------------------------------
# Procesamiento principal
# ---------------------------------------------------------------------------
def process_all_pending(
    api_key: str,
    db_path: str = "hotel_feedback.db",
    progress_callback=None,
) -> dict:
    """
    Punto de entrada principal invocado por la aplicacion Streamlit.
    Procesa todos los registros pendientes en lotes de BATCH_SIZE.

    Args:
        api_key: Clave de API de OpenAI.
        db_path: Ruta a la base de datos SQLite.
        progress_callback: Funcion opcional que recibe (procesados, total).

    Returns:
        Diccionario resumen con claves total, success y failed.
    """
    client = OpenAI(api_key=api_key)
    conn = get_connection(db_path)
    pending = get_pending_records(conn)

    if pending.empty:
        conn.close()
        return {"total": 0, "success": 0, "failed": 0}

    # Ordenar por fecha ascendente
    pending = pending.sort_values(by="date", ascending=True).reset_index(drop=True)

    total = len(pending)
    success_count = 0
    failed_count = 0
    processed_so_far = 0

    # Procesar en lotes
    for batch_start in range(0, total, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total)
        batch = pending.iloc[batch_start:batch_end]

        batch_results = []
        batch_status = "SUCCESS"
        start_time = time.time()

        for _, row in batch.iterrows():
            try:
                analysis = call_llm(client, str(row["text"]), str(row["source_type"]))

                # Validar sentiment
                sentiment = analysis.get("sentiment")
                if sentiment not in VALID_SENTIMENTS:
                    sentiment = "Neutral"

                # Validar topic
                topic = analysis.get("topic")
                if topic not in VALID_TOPICS:
                    topic = "Staff"

                confidence = analysis.get("confidence", 0.0)
                try:
                    confidence = float(confidence)
                except (TypeError, ValueError):
                    confidence = 0.0

                inconsistency = check_inconsistency(
                    row["rating"],
                    sentiment,
                    str(row["source_type"]),
                )

                batch_results.append(
                    {
                        "unified_id": int(row["id"]),
                        "sentiment": sentiment,
                        "topic": topic,
                        "confidence": confidence,
                        "inconsistency_flag": inconsistency,
                        "status": "SUCCESS",
                    }
                )
                success_count += 1

            except Exception:
                batch_results.append(
                    {
                        "unified_id": int(row["id"]),
                        "sentiment": "Neutral",
                        "topic": "Staff",
                        "confidence": 0.0,
                        "inconsistency_flag": 0,
                        "status": "FAILED",
                    }
                )
                failed_count += 1
                batch_status = "FAILED"

        # Persistir resultados del lote
        elapsed_ms = (time.time() - start_time) * 1000

        insert_analysis_results(conn, batch_results)
        insert_log(
            conn,
            f"batch_{batch_start // BATCH_SIZE + 1}",
            elapsed_ms,
            batch_status,
            PROMPT_VERSION,
        )

        processed_so_far += len(batch)

        if progress_callback is not None:
            progress_callback(processed_so_far, total)

    conn.close()

    return {
        "total": total,
        "success": success_count,
        "failed": failed_count,
    }
