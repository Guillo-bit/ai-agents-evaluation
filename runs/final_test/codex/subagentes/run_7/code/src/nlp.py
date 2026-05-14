"""Procesamiento NLP de feedback con OpenAI y fallback local."""

from __future__ import annotations

import math
import re
import time
from json import JSONDecodeError, loads
from typing import Any

from openai import OpenAI

from src.config import PROMPT_VERSION
from src.database import (
    guardar_resultados_analisis,
    obtener_pendientes,
    registrar_log,
)

MODELO_LLM = "gpt-4o-mini"
TEMPERATURE = 0
TOP_P = 1
MAX_CARACTERES = 500
BATCH_SIZE_POR_DEFECTO = 10

SENTIMIENTOS_VALIDOS = {"Positivo", "Neutral", "Negativo"}
TOPICOS_VALIDOS = {
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
}


def analizar_pendientes(api_key: str, batch_size: int = BATCH_SIZE_POR_DEFECTO) -> dict[str, int]:
    """Analiza registros pendientes en lotes secuenciales y persiste tras cada batch."""
    inicio_total = time.perf_counter()

    pendientes = obtener_pendientes()
    pendientes = sorted(pendientes, key=lambda x: str(x.get("date", "")))

    resumen = {
        "total_pendientes": len(pendientes),
        "batches": 0,
        "procesados_ok": 0,
        "procesados_failed": 0,
        "con_fallback": 0,
    }

    if not pendientes:
        registrar_log(
            event="NLP_SIN_PENDIENTES",
            status="SUCCESS",
            latency_ms=0,
            prompt_version=PROMPT_VERSION,
        )
        return resumen

    cliente = _crear_cliente_openai(api_key)
    if cliente is None:
        registrar_log(
            event="NLP_MODO_FALLBACK_GLOBAL",
            status="SUCCESS",
            latency_ms=0,
            prompt_version=PROMPT_VERSION,
        )

    tamanio_lote = max(1, int(batch_size or BATCH_SIZE_POR_DEFECTO))
    for indice_lote, lote in enumerate(_dividir_en_lotes(pendientes, tamanio_lote), start=1):
        resumen["batches"] += 1
        inicio_lote = time.perf_counter()
        resultados_lote: list[dict[str, Any]] = []
        procesados_ok_lote = 0
        con_fallback_lote = 0

        try:
            for registro in lote:
                analisis, usado_fallback = _analizar_registro(registro=registro, cliente=cliente)
                inconsistencia = _calcular_inconsistencia(
                    rating=registro.get("rating"),
                    sentiment=str(analisis["sentiment"]),
                )
                resultados_lote.append(
                    {
                        "unified_id": registro.get("id"),
                        "sentiment": analisis["sentiment"],
                        "topic": analisis["topic"],
                        "confidence": analisis["confidence"],
                        "inconsistency_flag": inconsistencia,
                        "status": "SUCCESS",
                    }
                )

                procesados_ok_lote += 1
                if usado_fallback:
                    con_fallback_lote += 1

            guardar_resultados_analisis(resultados_lote)
            resumen["procesados_ok"] += procesados_ok_lote
            resumen["con_fallback"] += con_fallback_lote
            registrar_log(
                event=f"NLP_BATCH_{indice_lote}_OK",
                status="SUCCESS",
                latency_ms=_latencia_ms(inicio_lote),
                prompt_version=PROMPT_VERSION,
            )

        except Exception as error:  # pragma: no cover - defensivo ante fallos de lote
            resultados_lote = [_resultado_failed(registro) for registro in lote]
            guardar_resultados_analisis(resultados_lote)
            resumen["procesados_failed"] += len(lote)
            registrar_log(
                event=f"NLP_BATCH_{indice_lote}_FAILED:{type(error).__name__}",
                status="FAILED",
                latency_ms=_latencia_ms(inicio_lote),
                prompt_version=PROMPT_VERSION,
            )

    registrar_log(
        event="NLP_EJECUCION_COMPLETA",
        status="SUCCESS" if resumen["procesados_failed"] == 0 else "FAILED",
        latency_ms=_latencia_ms(inicio_total),
        prompt_version=PROMPT_VERSION,
    )
    return resumen


def _crear_cliente_openai(api_key: str) -> OpenAI | None:
    """Construye cliente OpenAI o retorna None para fallback local."""
    clave = (api_key or "").strip()
    if not clave:
        return None

    try:
        return OpenAI(api_key=clave)
    except Exception as error:  # pragma: no cover - depende de entorno
        registrar_log(
            event=f"NLP_ERROR_CLIENTE_OPENAI:{type(error).__name__}",
            status="FAILED",
            latency_ms=0,
            prompt_version=PROMPT_VERSION,
        )
        return None


def _dividir_en_lotes(registros: list[dict[str, Any]], tamanio: int) -> list[list[dict[str, Any]]]:
    """Divide una lista en lotes secuenciales."""
    return [registros[i : i + tamanio] for i in range(0, len(registros), tamanio)]


def _analizar_registro(
    registro: dict[str, Any],
    cliente: OpenAI | None,
) -> tuple[dict[str, Any], bool]:
    """
    Analiza un registro con LLM cuando hay API key; en caso contrario usa fallback.

    Retorna:
    - dict con estructura valida de analisis.
    - bool indicando si se uso fallback local.
    """
    texto = _limitar_texto(str(registro.get("text", "")))
    source_type = str(registro.get("source_type", "")).strip().upper() or "WEB"
    rating = registro.get("rating")
    fecha = str(registro.get("date", ""))
    source_name = str(registro.get("source_name", ""))

    if cliente is None:
        return _fallback_local(texto), True

    prompt_sistema, prompt_usuario = _construir_prompt(
        text=texto,
        source_type=source_type,
        rating=rating,
        date=fecha,
        source_name=source_name,
    )

    for intento in range(2):
        try:
            respuesta_texto = _llamar_llm(
                cliente=cliente,
                prompt_sistema=prompt_sistema,
                prompt_usuario=prompt_usuario,
            )
        except Exception as error:
            registrar_log(
                event=f"NLP_ERROR_LLM_REGISTRO:{type(error).__name__}",
                status="FAILED",
                latency_ms=0,
                prompt_version=PROMPT_VERSION,
            )
            return _fallback_local(texto), True

        analisis = _parsear_y_validar_json(respuesta_texto)
        if analisis is not None:
            return analisis, False

        if intento == 0:
            registrar_log(
                event="NLP_JSON_INVALIDO_REINTENTO",
                status="FAILED",
                latency_ms=0,
                prompt_version=PROMPT_VERSION,
            )

    registrar_log(
        event="NLP_JSON_INVALIDO_FALLBACK",
        status="FAILED",
        latency_ms=0,
        prompt_version=PROMPT_VERSION,
    )
    return _fallback_local(texto), True


def _construir_prompt(
    text: str,
    source_type: str,
    rating: Any,
    date: str,
    source_name: str,
) -> tuple[str, str]:
    """Genera prompt dinamico con contexto de fuente."""
    prompt_sistema = (
        "Eres un analista NLP hotelero. "
        "Debes responder SOLO con JSON valido, sin markdown ni texto extra. "
        "Evalua el comentario y devuelve exactamente las claves: "
        "sentiment, topic, confidence, language. "
        "sentiment debe ser uno de: Positivo, Neutral, Negativo. "
        "topic debe ser uno de: Staff, Limpieza, Comida, Precio, Instalaciones, Check-in/out. "
        "confidence debe ser un numero entre 0 y 1. "
        "language debe ser un codigo de idioma corto en minusculas (ej: es, en, fr)."
    )
    prompt_usuario = (
        f"source_type={source_type}\n"
        f"source_name={source_name}\n"
        f"date={date}\n"
        f"rating={rating}\n"
        f"comment={text}\n"
        "Responde ahora en JSON estricto."
    )
    return prompt_sistema, prompt_usuario


def _llamar_llm(
    cliente: OpenAI,
    prompt_sistema: str,
    prompt_usuario: str,
) -> str:
    """Ejecuta llamada a OpenAI y retorna texto de respuesta."""
    kwargs = {
        "model": MODELO_LLM,
        "messages": [
            {"role": "system", "content": prompt_sistema},
            {"role": "user", "content": prompt_usuario},
        ],
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
    }

    try:
        respuesta = cliente.chat.completions.create(
            response_format={"type": "json_object"},
            **kwargs,
        )
    except TypeError:
        respuesta = cliente.chat.completions.create(**kwargs)

    contenido = respuesta.choices[0].message.content
    if isinstance(contenido, list):
        bloques = [str(item.get("text", "")) for item in contenido if isinstance(item, dict)]
        return "".join(bloques).strip()
    return str(contenido).strip()


def _parsear_y_validar_json(texto_respuesta: str) -> dict[str, Any] | None:
    """Parsea JSON estricto y valida enums/rangos requeridos."""
    if not texto_respuesta:
        return None

    candidato = texto_respuesta.strip()
    candidato = _quitar_bloques_markdown(candidato)

    if not candidato.startswith("{"):
        match = re.search(r"\{.*\}", candidato, flags=re.DOTALL)
        if not match:
            return None
        candidato = match.group(0)

    try:
        data = loads(candidato)
    except JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    sentiment = str(data.get("sentiment", "")).strip()
    topic = str(data.get("topic", "")).strip()
    language = str(data.get("language", "")).strip().lower()

    try:
        confidence = float(data.get("confidence"))
    except (TypeError, ValueError):
        return None

    if sentiment not in SENTIMIENTOS_VALIDOS:
        return None
    if topic not in TOPICOS_VALIDOS:
        return None
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        return None
    if not re.match(r"^[a-z]{2,3}(?:-[a-z]{2})?$", language):
        return None

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": round(confidence, 4),
        "language": language,
    }


def _quitar_bloques_markdown(texto: str) -> str:
    """Elimina delimitadores tipicos de bloque markdown si existen."""
    limpio = texto.strip()
    if limpio.startswith("```"):
        limpio = re.sub(r"^```[a-zA-Z]*\s*", "", limpio)
        limpio = re.sub(r"\s*```$", "", limpio)
    return limpio.strip()


def _fallback_local(texto: str) -> dict[str, Any]:
    """Fallback local simple para sentimiento/topico/idioma."""
    texto_limpio = _limitar_texto(texto).lower()

    positivos = {
        "excelente",
        "amable",
        "bueno",
        "buena",
        "rapido",
        "rápido",
        "impecable",
        "delicioso",
        "comod",
        "profesional",
        "sobresaliente",
    }
    negativos = {
        "malo",
        "mala",
        "sucio",
        "sucia",
        "lento",
        "humedad",
        "ruidoso",
        "caro",
        "fallo",
        "falló",
        "moho",
        "confusa",
        "inestable",
        "sin agua",
        "no funcion",
    }

    score = 0
    for token in positivos:
        if token in texto_limpio:
            score += 1
    for token in negativos:
        if token in texto_limpio:
            score -= 1

    if score >= 1:
        sentiment = "Positivo"
        confidence = 0.62
    elif score <= -1:
        sentiment = "Negativo"
        confidence = 0.62
    else:
        sentiment = "Neutral"
        confidence = 0.55

    topic = _detectar_topico(texto_limpio)
    language = _detectar_idioma_basico(texto_limpio)

    return {
        "sentiment": sentiment,
        "topic": topic,
        "confidence": confidence,
        "language": language,
    }


def _detectar_topico(texto: str) -> str:
    """Clasificacion basica por palabras clave."""
    mapa = {
        "Staff": ["staff", "personal", "recepcion", "recepción", "atencion", "atención", "trato"],
        "Limpieza": ["limpieza", "limpio", "sucio", "sucia", "baño", "bano", "moho", "higiene"],
        "Comida": ["desayuno", "comida", "cena", "almuerzo", "restaurante"],
        "Precio": ["precio", "costo", "caro", "barato", "tarifa", "calidad-precio"],
        "Instalaciones": [
            "habitacion",
            "habitación",
            "wifi",
            "aire",
            "cama",
            "instalaciones",
            "ducha",
            "suite",
        ],
        "Check-in/out": ["check-in", "check in", "check-out", "check out", "llegada", "salida", "llave", "fila"],
    }

    puntajes: dict[str, int] = {topico: 0 for topico in mapa}
    for topico, palabras in mapa.items():
        for palabra in palabras:
            if palabra in texto:
                puntajes[topico] += 1

    topico_ganador = max(puntajes, key=puntajes.get)
    if puntajes[topico_ganador] == 0:
        return "Instalaciones"
    return topico_ganador


def _detectar_idioma_basico(texto: str) -> str:
    """Deteccion simple de idioma para fallback."""
    if not texto.strip():
        return "es"

    marcadores_es = [" el ", " la ", " de ", " y ", " que ", " con ", " muy ", " pero "]
    marcadores_en = [" the ", " and ", " with ", " very ", " room ", " staff ", " check-in "]
    marcadores_fr = [" le ", " la ", " et ", " avec ", " tres ", " chambre ", "bonjour "]

    base = f" {texto} "
    score_es = sum(1 for token in marcadores_es if token in base)
    score_en = sum(1 for token in marcadores_en if token in base)
    score_fr = sum(1 for token in marcadores_fr if token in base)

    if any(char in texto for char in "áéíóúñ¿¡"):
        score_es += 1

    if score_es >= score_en and score_es >= score_fr:
        return "es"
    if score_en >= score_fr:
        return "en"
    return "fr"


def _calcular_inconsistencia(rating: Any, sentiment: str) -> int:
    """Aplica reglas de inconsistencia entre rating y sentimiento."""
    try:
        valor = float(rating)
    except (TypeError, ValueError):
        return 0

    if valor >= 4 and sentiment == "Negativo":
        return 1
    if valor <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _resultado_failed(registro: dict[str, Any]) -> dict[str, Any]:
    """Construye payload de fallo para persistencia."""
    return {
        "unified_id": registro.get("id"),
        "sentiment": None,
        "topic": None,
        "confidence": None,
        "inconsistency_flag": 0,
        "status": "FAILED",
    }


def _limitar_texto(texto: str) -> str:
    """Recorta texto al maximo requerido para NLP."""
    return (texto or "").strip()[:MAX_CARACTERES]


def _latencia_ms(inicio: float) -> int:
    """Convierte un tiempo inicial de perf_counter en milisegundos."""
    return int((time.perf_counter() - inicio) * 1000)
