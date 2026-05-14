"""Funciones de ingestion y transformacion para feedback unificado."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import pandas as pd

from src.database import (
    guardar_metricas_encuesta,
    insertar_unified_feedback,
    obtener_ids_unified_por_hashes,
)


def cargar_archivo_tabular(
    ruta: str | Path | None = None,
    uploaded_file: Any | None = None,
) -> pd.DataFrame:
    """Carga CSV o Excel desde ruta local o archivo subido."""
    if ruta is None and uploaded_file is None:
        raise ValueError("Debes enviar una ruta o un uploaded_file.")

    extension = _resolver_extension(ruta=ruta, uploaded_file=uploaded_file)
    try:
        if ruta is not None:
            return _leer_por_extension(extension, ruta)
        buffer = _buffer_desde_uploaded_file(uploaded_file)
        return _leer_por_extension(extension, buffer)
    except Exception as error:  # pragma: no cover - manejo defensivo
        raise ValueError(f"No se pudo leer el archivo tabular: {error}") from error


def normalizar_fechas_y_ordenar(df: pd.DataFrame, columna_fecha: str) -> pd.DataFrame:
    """Normaliza fecha a YYYY-MM-DD, descarta invalidas y ordena ascendente."""
    if columna_fecha not in df.columns:
        raise ValueError(f"La columna de fecha '{columna_fecha}' no existe.")

    copia = df.copy()
    copia[columna_fecha] = copia[columna_fecha].apply(_normalizar_fecha_iso)
    copia = copia.dropna(subset=[columna_fecha])
    copia = copia.sort_values(by=columna_fecha, ascending=True).reset_index(drop=True)
    return copia


def transformar_web_a_unified_feedback(
    df: pd.DataFrame,
    mapeo: dict[str, str],
) -> list[dict[str, Any]]:
    """Transforma reseñas web a formato unified_feedback."""
    _validar_mapeo(df, mapeo, requeridos=["texto", "rating", "fecha", "fuente"])
    datos = normalizar_fechas_y_ordenar(df, mapeo["fecha"])

    registros: list[dict[str, Any]] = []
    for _, fila in datos.iterrows():
        texto = _normalizar_texto(fila.get(mapeo["texto"]))
        fecha = fila.get(mapeo["fecha"])
        if not texto or not isinstance(fecha, str):
            continue
        rating = _a_float(fila.get(mapeo["rating"]))
        fuente = str(fila.get(mapeo["fuente"], "")).strip() or "WEB"
        hash_registro = calcular_hash_feedback(texto, fecha)
        registros.append(
            {
                "text": texto,
                "rating": rating,
                "date": fecha,
                "source_name": fuente,
                "source_type": "WEB",
                "hash": hash_registro,
            }
        )
    return registros


def transformar_survey_a_unified_feedback(
    df: pd.DataFrame,
    mapeo: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Transforma encuestas a registros unificados y metricas auxiliares."""
    _validar_mapeo(df, mapeo, requeridos=["texto", "fecha", "id"])
    datos = normalizar_fechas_y_ordenar(df, mapeo["fecha"])

    columna_nps = mapeo.get("nps")
    columna_csat = mapeo.get("csat")
    columna_llegada = mapeo.get("llegada")
    columna_rating_pref = mapeo.get("rating_preferente")

    for columna_opcional in [columna_nps, columna_csat, columna_llegada, columna_rating_pref]:
        if columna_opcional and columna_opcional not in datos.columns:
            raise ValueError(f"La columna '{columna_opcional}' no existe en el dataframe.")

    registros: list[dict[str, Any]] = []
    metricas_por_hash: dict[str, dict[str, Any]] = {}

    for _, fila in datos.iterrows():
        texto = _normalizar_texto(fila.get(mapeo["texto"]))
        fecha = fila.get(mapeo["fecha"])
        if not texto or not isinstance(fecha, str):
            continue

        survey_id = str(fila.get(mapeo["id"], "")).strip() or "SURVEY"
        nps = _a_float(fila.get(columna_nps)) if columna_nps else None
        csat = _a_float(fila.get(columna_csat)) if columna_csat else None
        llegada = _a_float(fila.get(columna_llegada)) if columna_llegada else None
        ces = llegada
        rating = _resolver_rating_encuesta(
            fila=fila,
            columna_rating_preferente=columna_rating_pref,
            csat=csat,
            nps=nps,
            llegada=llegada,
        )

        hash_registro = calcular_hash_feedback(texto, fecha)
        registros.append(
            {
                "text": texto,
                "rating": rating,
                "date": fecha,
                "source_name": survey_id,
                "source_type": "SURVEY",
                "hash": hash_registro,
            }
        )
        metricas_por_hash[hash_registro] = {
            "hash": hash_registro,
            "survey_id": survey_id,
            "nps": nps,
            "csat": csat,
            "llegada": llegada,
            "ces": ces,
        }

    return registros, list(metricas_por_hash.values())


def ingestar_dataframe_en_db(
    df: pd.DataFrame,
    source_type: str,
    mapeo: dict[str, str],
) -> dict[str, int]:
    """Ingesta un dataframe en SQLite y retorna resumen de insercion."""
    if df.empty:
        return {
            "total_transformados": 0,
            "insertados": 0,
            "ignorados": 0,
            "metricas_guardadas": 0,
        }

    tipo = source_type.strip().upper()
    if tipo == "WEB":
        registros = transformar_web_a_unified_feedback(df=df, mapeo=mapeo)
        insertados, ignorados = insertar_unified_feedback(registros)
        return {
            "total_transformados": len(registros),
            "insertados": insertados,
            "ignorados": ignorados,
            "metricas_guardadas": 0,
        }

    if tipo == "SURVEY":
        registros, metricas_temporales = transformar_survey_a_unified_feedback(df=df, mapeo=mapeo)
        insertados, ignorados = insertar_unified_feedback(registros)
        hash_to_id = obtener_ids_unified_por_hashes([m["hash"] for m in metricas_temporales])

        metricas_a_guardar: list[dict[str, Any]] = []
        for metrica in metricas_temporales:
            unified_id = hash_to_id.get(metrica["hash"])
            if unified_id is None:
                continue
            metricas_a_guardar.append(
                {
                    "unified_id": unified_id,
                    "survey_id": metrica["survey_id"],
                    "nps": metrica["nps"],
                    "csat": metrica["csat"],
                    "llegada": metrica["llegada"],
                    "ces": metrica["ces"],
                }
            )
        metricas_guardadas = guardar_metricas_encuesta(metricas_a_guardar)
        return {
            "total_transformados": len(registros),
            "insertados": insertados,
            "ignorados": ignorados,
            "metricas_guardadas": metricas_guardadas,
        }

    raise ValueError("source_type debe ser 'WEB' o 'SURVEY'.")


def calcular_hash_feedback(texto: str, fecha_iso: str) -> str:
    """Genera hash md5 determinista a partir de texto + fecha."""
    base = f"{texto}{fecha_iso}".encode("utf-8")
    return hashlib.md5(base).hexdigest()  # nosec - requerido por especificacion


def _resolver_extension(
    ruta: str | Path | None,
    uploaded_file: Any | None,
) -> str:
    if ruta is not None:
        return Path(ruta).suffix.lower()
    nombre = getattr(uploaded_file, "name", "")
    return Path(nombre).suffix.lower()


def _leer_por_extension(extension: str, origen: str | Path | io.BytesIO) -> pd.DataFrame:
    if extension == ".csv":
        return pd.read_csv(origen)
    if extension in {".xlsx", ".xls"}:
        return pd.read_excel(origen)
    raise ValueError(f"Formato no soportado: {extension}")


def _buffer_desde_uploaded_file(uploaded_file: Any | None) -> io.BytesIO:
    if uploaded_file is None:
        raise ValueError("uploaded_file no puede ser None.")
    if hasattr(uploaded_file, "getvalue"):
        contenido = uploaded_file.getvalue()
        return io.BytesIO(contenido)
    if hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        contenido = uploaded_file.read()
        if isinstance(contenido, str):
            contenido = contenido.encode("utf-8")
        return io.BytesIO(contenido)
    raise ValueError("uploaded_file no es un buffer valido.")


def _validar_mapeo(df: pd.DataFrame, mapeo: dict[str, str], requeridos: list[str]) -> None:
    faltantes_mapeo = [campo for campo in requeridos if not mapeo.get(campo)]
    if faltantes_mapeo:
        raise ValueError(f"Faltan claves en mapeo: {faltantes_mapeo}")

    faltantes_df = [mapeo[campo] for campo in requeridos if mapeo[campo] not in df.columns]
    if faltantes_df:
        raise ValueError(f"Columnas no encontradas en dataframe: {faltantes_df}")


def _normalizar_texto(valor: Any) -> str:
    if pd.isna(valor):
        return ""
    texto = str(valor).strip()
    if texto.lower() in {"nan", "none"}:
        return ""
    return texto[:500]


def _normalizar_fecha_iso(valor: Any) -> str | None:
    fecha = pd.to_datetime(valor, errors="coerce")
    if pd.isna(fecha):
        fecha = pd.to_datetime(valor, errors="coerce", dayfirst=True)
    if pd.isna(fecha):
        return None
    return fecha.date().isoformat()


def _a_float(valor: Any) -> float | None:
    if valor is None or pd.isna(valor):
        return None
    try:
        if isinstance(valor, str):
            valor = valor.strip().replace(",", ".")
        return float(valor)
    except (TypeError, ValueError):
        return None


def _resolver_rating_encuesta(
    fila: pd.Series,
    columna_rating_preferente: str | None,
    csat: float | None,
    nps: float | None,
    llegada: float | None,
) -> float | None:
    if columna_rating_preferente:
        rating_pref = _a_float(fila.get(columna_rating_preferente))
        if rating_pref is not None:
            return rating_pref
    if csat is not None:
        return csat
    if nps is not None:
        return _escalar_nps_a_cinco(nps)
    return llegada


def _escalar_nps_a_cinco(nps: float) -> float:
    escala = 1 + (max(min(nps, 10.0), 0.0) / 10.0) * 4.0
    return round(escala, 2)
