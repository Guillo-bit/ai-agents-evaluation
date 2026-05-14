"""Calculo de KPIs hoteleros y analitica comparativa con pandas."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FUENTES_ORDEN = ["WEB", "SURVEY"]
SENTIMIENTOS_ORDEN = ["Positivo", "Neutral", "Negativo"]
TOPICOS_ORDEN = [
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
]


def calcular_analitica_feedback(feedback_df: pd.DataFrame) -> dict[str, Any]:
    """Retorna estructura completa de analitica para dashboard y reporte."""
    df = _normalizar_feedback(feedback_df)
    if df.empty:
        return _estructura_vacia()

    kpis_por_fuente_df = calcular_kpis_por_fuente(df)
    sentimiento_df = calcular_sentimiento_por_fuente(df)
    topicos_df = calcular_topicos_por_fuente(df)
    temporal_df = calcular_evolucion_temporal(df)
    kpis_generales = calcular_kpis_generales(df)
    gap_analysis = generar_gap_analysis(kpis_por_fuente_df, sentimiento_df, topicos_df)
    insights = generar_insights_automaticos(kpis_por_fuente_df, sentimiento_df, topicos_df)
    recomendaciones = generar_recomendaciones_estrategicas(
        kpis_por_fuente_df,
        sentimiento_df,
        topicos_df,
    )

    return {
        "kpis_por_fuente_df": kpis_por_fuente_df,
        "kpis_generales": kpis_generales,
        "sentimiento_df": sentimiento_df,
        "topicos_df": topicos_df,
        "temporal_df": temporal_df,
        "gap_analysis": gap_analysis,
        "insights": insights,
        "recomendaciones": recomendaciones,
    }


def generar_analitica_kpis(feedback_df: pd.DataFrame) -> dict[str, Any]:
    """Alias semantico para facilitar integracion externa."""
    return calcular_analitica_feedback(feedback_df)


def calcular_kpis_por_fuente(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula KPIs por fuente (WEB vs SURVEY) usando solo pandas/numpy."""
    filas: list[dict[str, Any]] = []
    for fuente in FUENTES_ORDEN:
        subset = df.loc[df["source_type"] == fuente].copy()

        serie_llegada = _serie_numerica(subset, "llegada")
        serie_nps = _serie_numerica(subset, "nps")
        serie_csat = _serie_csat(subset)
        serie_ces = _serie_ces(subset)
        serie_incons = _serie_numerica(subset, "inconsistency_flag")

        filas.append(
            {
                "source_type": fuente,
                "total_registros": int(len(subset)),
                "sat_llegada": _round_nullable(_calcular_sat_llegada(serie_llegada)),
                "nps": _round_nullable(_calcular_nps(serie_nps)),
                "csat": _round_nullable(_calcular_csat(serie_csat)),
                "ces": _round_nullable(_calcular_ces(serie_ces)),
                "tasa_inconsistencias": _round_nullable(
                    _calcular_tasa_inconsistencias(serie_incons, len(subset))
                ),
            }
        )

    return pd.DataFrame(
        filas,
        columns=[
            "source_type",
            "total_registros",
            "sat_llegada",
            "nps",
            "csat",
            "ces",
            "tasa_inconsistencias",
        ],
    )


def calcular_kpis_generales(df: pd.DataFrame) -> dict[str, Any]:
    """Calcula KPIs globales sobre el dataset completo."""
    serie_llegada = _serie_numerica(df, "llegada")
    serie_nps = _serie_numerica(df, "nps")
    serie_csat = _serie_csat(df)
    serie_ces = _serie_ces(df)
    serie_incons = _serie_numerica(df, "inconsistency_flag")

    return {
        "total_registros": int(len(df)),
        "total_web": int((df["source_type"] == "WEB").sum()),
        "total_survey": int((df["source_type"] == "SURVEY").sum()),
        "sat_llegada": _round_nullable(_calcular_sat_llegada(serie_llegada)),
        "nps": _round_nullable(_calcular_nps(serie_nps)),
        "csat": _round_nullable(_calcular_csat(serie_csat)),
        "ces": _round_nullable(_calcular_ces(serie_ces)),
        "tasa_inconsistencias": _round_nullable(
            _calcular_tasa_inconsistencias(serie_incons, len(df))
        ),
    }


def calcular_sentimiento_por_fuente(df: pd.DataFrame) -> pd.DataFrame:
    """Distribucion de sentimientos por fuente para dashboard."""
    base = _filtrar_exitosos(df)
    if base.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "conteo", "porcentaje"])

    base = base.loc[base["sentiment"].isin(SENTIMIENTOS_ORDEN)].copy()
    agrupado = (
        base.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .rename("conteo")
        .reset_index()
    )

    indice = pd.MultiIndex.from_product(
        [FUENTES_ORDEN, SENTIMIENTOS_ORDEN],
        names=["source_type", "sentiment"],
    )
    salida = (
        agrupado.set_index(["source_type", "sentiment"])
        .reindex(indice, fill_value=0)
        .reset_index()
    )
    totales = salida.groupby("source_type")["conteo"].transform("sum")
    salida["porcentaje"] = np.where(totales > 0, (salida["conteo"] / totales) * 100, 0.0)
    salida["porcentaje"] = salida["porcentaje"].round(2)
    return salida


def calcular_topicos_por_fuente(df: pd.DataFrame) -> pd.DataFrame:
    """Distribucion de topicos por fuente para dashboard."""
    base = _filtrar_exitosos(df)
    if base.empty:
        return pd.DataFrame(columns=["source_type", "topic", "conteo", "porcentaje"])

    base = base.loc[base["topic"].isin(TOPICOS_ORDEN)].copy()
    agrupado = (
        base.groupby(["source_type", "topic"], dropna=False)
        .size()
        .rename("conteo")
        .reset_index()
    )

    indice = pd.MultiIndex.from_product(
        [FUENTES_ORDEN, TOPICOS_ORDEN],
        names=["source_type", "topic"],
    )
    salida = (
        agrupado.set_index(["source_type", "topic"])
        .reindex(indice, fill_value=0)
        .reset_index()
    )
    totales = salida.groupby("source_type")["conteo"].transform("sum")
    salida["porcentaje"] = np.where(totales > 0, (salida["conteo"] / totales) * 100, 0.0)
    salida["porcentaje"] = salida["porcentaje"].round(2)
    return salida


def calcular_evolucion_temporal(df: pd.DataFrame) -> pd.DataFrame:
    """Evolucion temporal de volumen por fecha y fuente."""
    base = _filtrar_exitosos(df)
    if base.empty:
        return pd.DataFrame(columns=["date", "source_type", "volumen"])

    base = base.dropna(subset=["date"]).copy()
    if base.empty:
        return pd.DataFrame(columns=["date", "source_type", "volumen"])

    base["date"] = pd.to_datetime(base["date"], errors="coerce").dt.normalize()
    base = base.dropna(subset=["date"])
    if base.empty:
        return pd.DataFrame(columns=["date", "source_type", "volumen"])

    fecha_min = base["date"].min()
    fecha_max = base["date"].max()
    rango_fechas = pd.date_range(fecha_min, fecha_max, freq="D")

    agrupado = (
        base.groupby(["date", "source_type"], dropna=False)
        .size()
        .rename("volumen")
        .reset_index()
    )

    indice = pd.MultiIndex.from_product(
        [rango_fechas, FUENTES_ORDEN],
        names=["date", "source_type"],
    )
    salida = (
        agrupado.set_index(["date", "source_type"])
        .reindex(indice, fill_value=0)
        .reset_index()
    )
    salida["date"] = salida["date"].dt.strftime("%Y-%m-%d")
    salida["volumen"] = salida["volumen"].astype(int)
    return salida


def generar_gap_analysis(
    kpis_por_fuente_df: pd.DataFrame,
    sentimiento_df: pd.DataFrame,
    topicos_df: pd.DataFrame,
) -> str:
    """Genera diagnostico breve de brechas entre WEB y SURVEY."""
    if kpis_por_fuente_df.empty:
        return (
            "No hay datos suficientes para diagnosticar brechas entre reseñas web "
            "y encuestas internas."
        )

    neg_web = _extraer_porcentaje_sentimiento(sentimiento_df, "WEB", "Negativo")
    neg_survey = _extraer_porcentaje_sentimiento(sentimiento_df, "SURVEY", "Negativo")
    incons_web = _extraer_valor_kpi(kpis_por_fuente_df, "WEB", "tasa_inconsistencias")
    incons_survey = _extraer_valor_kpi(kpis_por_fuente_df, "SURVEY", "tasa_inconsistencias")
    topico_web = _topico_principal(topicos_df, "WEB")
    topico_survey = _topico_principal(topicos_df, "SURVEY")

    partes: list[str] = []

    if not np.isnan(neg_web) and not np.isnan(neg_survey):
        delta_neg = neg_web - neg_survey
        if delta_neg > 5:
            partes.append(
                f"La fuente WEB concentra mayor negatividad ({neg_web:.1f}%) que SURVEY "
                f"({neg_survey:.1f}%), con una brecha de {abs(delta_neg):.1f} pp."
            )
        elif delta_neg < -5:
            partes.append(
                f"La operacion interna refleja mayor negatividad ({neg_survey:.1f}%) que WEB "
                f"({neg_web:.1f}%), con una brecha de {abs(delta_neg):.1f} pp."
            )
        else:
            partes.append(
                f"La negatividad entre fuentes es estable (WEB {neg_web:.1f}% vs SURVEY "
                f"{neg_survey:.1f}%)."
            )

    if topico_web and topico_survey:
        if topico_web == topico_survey:
            partes.append(f"Ambas fuentes coinciden en el topico critico principal: {topico_web}.")
        else:
            partes.append(
                f"Existe brecha tematica: WEB prioriza {topico_web}, mientras SURVEY "
                f"prioriza {topico_survey}."
            )

    if not np.isnan(incons_web) and not np.isnan(incons_survey):
        delta_incons = incons_web - incons_survey
        if abs(delta_incons) >= 3:
            foco = "WEB" if delta_incons > 0 else "SURVEY"
            partes.append(
                f"La tasa de inconsistencias es mas alta en {foco} "
                f"({max(incons_web, incons_survey):.1f}%)."
            )
        else:
            partes.append(
                "La consistencia entre rating y sentimiento es similar en ambas fuentes."
            )

    if not partes:
        return (
            "No se detectaron brechas cuantitativas robustas entre fuentes con la data disponible."
        )
    return " ".join(partes)


def generar_insights_automaticos(
    kpis_por_fuente_df: pd.DataFrame,
    sentimiento_df: pd.DataFrame,
    topicos_df: pd.DataFrame,
) -> list[str]:
    """Construye conclusiones comparativas automaticas para UI/reportes."""
    if kpis_por_fuente_df.empty:
        return ["No hay datos suficientes para generar insights comparativos."]

    insights: list[str] = []
    neg_web = _extraer_porcentaje_sentimiento(sentimiento_df, "WEB", "Negativo")
    neg_survey = _extraer_porcentaje_sentimiento(sentimiento_df, "SURVEY", "Negativo")
    topico_web = _topico_principal(topicos_df, "WEB")
    topico_survey = _topico_principal(topicos_df, "SURVEY")
    sat_llegada_survey = _extraer_valor_kpi(kpis_por_fuente_df, "SURVEY", "sat_llegada")
    inconsist_web = _extraer_valor_kpi(kpis_por_fuente_df, "WEB", "tasa_inconsistencias")
    inconsist_survey = _extraer_valor_kpi(
        kpis_por_fuente_df,
        "SURVEY",
        "tasa_inconsistencias",
    )

    if not np.isnan(neg_web) and not np.isnan(neg_survey):
        if neg_web > neg_survey:
            insights.append(
                f"La conversacion publica es mas critica: Negativo WEB {neg_web:.1f}% "
                f"vs SURVEY {neg_survey:.1f}%."
            )
        elif neg_survey > neg_web:
            insights.append(
                f"Las encuestas internas muestran mayor friccion: Negativo SURVEY "
                f"{neg_survey:.1f}% vs WEB {neg_web:.1f}%."
            )
        else:
            insights.append("La proporcion de comentarios negativos es equivalente entre fuentes.")

    if topico_web and topico_survey:
        insights.append(
            f"Topico dominante WEB: {topico_web}. Topico dominante SURVEY: {topico_survey}."
        )

    if not np.isnan(sat_llegada_survey):
        if sat_llegada_survey < 75:
            insights.append(
                f"La satisfaccion de llegada esta en riesgo ({sat_llegada_survey:.1f}%)."
            )
        else:
            insights.append(
                f"La satisfaccion de llegada se mantiene en nivel saludable "
                f"({sat_llegada_survey:.1f}%)."
            )

    if not np.isnan(inconsist_web) and not np.isnan(inconsist_survey):
        if inconsist_web >= inconsist_survey:
            insights.append(
                f"La mayor inconsistencia rating-sentimiento se observa en WEB "
                f"({inconsist_web:.1f}%)."
            )
        else:
            insights.append(
                f"La mayor inconsistencia rating-sentimiento se observa en SURVEY "
                f"({inconsist_survey:.1f}%)."
            )

    return insights[:5] if insights else ["No se pudieron inferir conclusiones automaticas."]


def generar_recomendaciones_estrategicas(
    kpis_por_fuente_df: pd.DataFrame,
    sentimiento_df: pd.DataFrame,
    topicos_df: pd.DataFrame,
) -> list[str]:
    """Genera exactamente 4 recomendaciones accionables basadas en brechas."""
    if kpis_por_fuente_df.empty:
        return [
            "Implementar captura consistente de reseñas web y encuestas para habilitar comparativas.",
            "Estandarizar taxonomia de topicos y sentimiento para mejorar trazabilidad operativa.",
            "Definir umbrales de alerta temprana por negatividad e inconsistencia.",
            "Establecer ciclo quincenal de revision con responsables y plan de accion.",
        ]

    neg_web = _extraer_porcentaje_sentimiento(sentimiento_df, "WEB", "Negativo")
    neg_survey = _extraer_porcentaje_sentimiento(sentimiento_df, "SURVEY", "Negativo")
    topico_web = _topico_principal(topicos_df, "WEB") or "Instalaciones"
    topico_survey = _topico_principal(topicos_df, "SURVEY") or "Staff"
    sat_llegada = _extraer_valor_kpi(kpis_por_fuente_df, "SURVEY", "sat_llegada")
    inconsist_web = _extraer_valor_kpi(kpis_por_fuente_df, "WEB", "tasa_inconsistencias")
    inconsist_survey = _extraer_valor_kpi(kpis_por_fuente_df, "SURVEY", "tasa_inconsistencias")

    recomendacion_1: str
    if not np.isnan(neg_web) and not np.isnan(neg_survey) and neg_web - neg_survey > 5:
        recomendacion_1 = (
            "Reforzar reputacion digital: activar respuestas en menos de 24 horas y "
            "cerrar casos WEB vinculados al sentimiento negativo."
        )
    elif not np.isnan(neg_web) and not np.isnan(neg_survey) and neg_survey - neg_web > 5:
        recomendacion_1 = (
            "Priorizar mejoras internas de experiencia: levantar causas de malestar en "
            "SURVEY y ejecutar plan correctivo por turno."
        )
    else:
        recomendacion_1 = (
            "Mantener monitoreo balanceado entre WEB y SURVEY, con alertas semanales "
            "sobre cambios en negatividad."
        )

    recomendacion_2: str
    if not np.isnan(sat_llegada) and sat_llegada < 80:
        recomendacion_2 = (
            "Optimizar el proceso de llegada: redisenar check-in/out y metas operativas "
            "para elevar Sat. Llegada por encima de 80%."
        )
    else:
        recomendacion_2 = (
            "Consolidar el estandar de llegada con capacitacion recurrente para sostener "
            "la satisfaccion en check-in/out."
        )

    recomendacion_3 = (
        f"Atacar topicos prioritarios por fuente: en WEB enfocar acciones en {topico_web}; "
        f"en SURVEY enfocar acciones en {topico_survey}."
    )

    foco_incons = "WEB" if inconsist_web >= inconsist_survey else "SURVEY"
    recomendacion_4 = (
        f"Reducir inconsistencias rating-sentimiento en {foco_incons} con auditoria de "
        "comentarios, recalibracion de escalas y seguimiento mensual."
    )

    recomendaciones = [
        recomendacion_1,
        recomendacion_2,
        recomendacion_3,
        recomendacion_4,
    ]
    return recomendaciones[:4]


def _normalizar_feedback(feedback_df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza columnas y tipos para calculos robustos."""
    columnas_base = [
        "source_type",
        "date",
        "status",
        "rating",
        "nps",
        "csat",
        "llegada",
        "ces",
        "inconsistency_flag",
        "sentiment",
        "topic",
    ]

    if feedback_df is None or feedback_df.empty:
        return pd.DataFrame(columns=columnas_base)

    df = feedback_df.copy()
    for columna in columnas_base:
        if columna not in df.columns:
            df[columna] = np.nan

    df["source_type"] = (
        df["source_type"].fillna("").astype(str).str.upper().str.strip()
    )
    df = df.loc[df["source_type"].isin(FUENTES_ORDEN)].copy()
    if df.empty:
        return pd.DataFrame(columns=columnas_base)

    df["status"] = df["status"].fillna("SUCCESS").astype(str).str.upper().str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    columnas_numericas = ["rating", "nps", "csat", "llegada", "ces", "inconsistency_flag"]
    for columna in columnas_numericas:
        df[columna] = pd.to_numeric(df[columna], errors="coerce")

    df["sentiment"] = df["sentiment"].astype("string")
    df["topic"] = df["topic"].astype("string")

    return df.sort_values(by="date", ascending=True, kind="mergesort").reset_index(drop=True)


def _filtrar_exitosos(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra registros NLP exitosos para distribuciones cualitativas."""
    if df.empty:
        return df.copy()
    if "status" not in df.columns:
        return df.copy()
    return df.loc[df["status"].fillna("SUCCESS").astype(str).str.upper() == "SUCCESS"].copy()


def _serie_numerica(df: pd.DataFrame, columna: str) -> pd.Series:
    """Devuelve serie numerica defensiva para una columna."""
    if columna not in df.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(df[columna], errors="coerce")


def _serie_csat(df: pd.DataFrame) -> pd.Series:
    """Resuelve serie para CSAT con fallback a rating."""
    csat = _serie_numerica(df, "csat")
    rating = _serie_numerica(df, "rating")
    return csat.where(csat.notna(), rating)


def _serie_ces(df: pd.DataFrame) -> pd.Series:
    """Resuelve serie para CES con fallback secuencial."""
    ces = _serie_numerica(df, "ces")
    llegada = _serie_numerica(df, "llegada")
    rating = _serie_numerica(df, "rating")
    serie = ces.where(ces.notna(), llegada)
    return serie.where(serie.notna(), rating)


def _calcular_sat_llegada(serie_llegada: pd.Series) -> float:
    """Sat. Llegada = conteo(llegada>=4)/total*100."""
    validos = serie_llegada.dropna()
    if validos.empty:
        return np.nan
    return float((validos.ge(4).sum() / len(validos)) * 100)


def _calcular_nps(serie_nps: pd.Series) -> float:
    """NPS = %promotores(9-10) - %detractores(0-6)."""
    validos = serie_nps.dropna()
    if validos.empty:
        return np.nan
    promotores = (validos.ge(9).sum() / len(validos)) * 100
    detractores = (validos.le(6).sum() / len(validos)) * 100
    return float(promotores - detractores)


def _calcular_csat(serie_csat: pd.Series) -> float:
    """CSAT = % respuestas >= 4."""
    validos = serie_csat.dropna()
    if validos.empty:
        return np.nan
    return float((validos.ge(4).sum() / len(validos)) * 100)


def _calcular_ces(serie_ces: pd.Series) -> float:
    """CES = promedio aritmetico en escala 1-5."""
    validos = serie_ces.dropna()
    if validos.empty:
        return np.nan
    return float(validos.mean())


def _calcular_tasa_inconsistencias(serie_incons: pd.Series, total_registros: int) -> float:
    """Tasa inconsistencias = inconsistencias / total * 100."""
    if total_registros <= 0:
        return np.nan
    inconsistencias = serie_incons.fillna(0).gt(0).sum()
    return float((inconsistencias / total_registros) * 100)


def _extraer_valor_kpi(kpis_df: pd.DataFrame, fuente: str, columna: str) -> float:
    """Extrae valor numerico de un KPI por fuente."""
    if kpis_df.empty or columna not in kpis_df.columns:
        return np.nan
    fila = kpis_df.loc[kpis_df["source_type"] == fuente, columna]
    if fila.empty:
        return np.nan
    valor = pd.to_numeric(fila.iloc[0], errors="coerce")
    return float(valor) if pd.notna(valor) else np.nan


def _extraer_porcentaje_sentimiento(
    sentimiento_df: pd.DataFrame,
    fuente: str,
    sentimiento: str,
) -> float:
    """Obtiene porcentaje de un sentimiento por fuente."""
    if sentimiento_df.empty:
        return np.nan
    mascara = (sentimiento_df["source_type"] == fuente) & (
        sentimiento_df["sentiment"] == sentimiento
    )
    fila = sentimiento_df.loc[mascara, "porcentaje"]
    if fila.empty:
        return np.nan
    valor = pd.to_numeric(fila.iloc[0], errors="coerce")
    return float(valor) if pd.notna(valor) else np.nan


def _topico_principal(topicos_df: pd.DataFrame, fuente: str) -> str:
    """Retorna topico mas frecuente por fuente."""
    if topicos_df.empty:
        return ""
    subset = topicos_df.loc[topicos_df["source_type"] == fuente].copy()
    if subset.empty:
        return ""
    subset = subset.sort_values(by=["conteo", "topic"], ascending=[False, True])
    if int(subset.iloc[0]["conteo"]) <= 0:
        return ""
    return str(subset.iloc[0]["topic"])


def _round_nullable(valor: float) -> float | None:
    """Redondea a 2 decimales conservando NaN como None."""
    if pd.isna(valor):
        return None
    return round(float(valor), 2)


def _estructura_vacia() -> dict[str, Any]:
    """Estructura de retorno segura para dataframes vacios."""
    return {
        "kpis_por_fuente_df": pd.DataFrame(
            columns=[
                "source_type",
                "total_registros",
                "sat_llegada",
                "nps",
                "csat",
                "ces",
                "tasa_inconsistencias",
            ]
        ),
        "kpis_generales": {
            "total_registros": 0,
            "total_web": 0,
            "total_survey": 0,
            "sat_llegada": None,
            "nps": None,
            "csat": None,
            "ces": None,
            "tasa_inconsistencias": None,
        },
        "sentimiento_df": pd.DataFrame(columns=["source_type", "sentiment", "conteo", "porcentaje"]),
        "topicos_df": pd.DataFrame(columns=["source_type", "topic", "conteo", "porcentaje"]),
        "temporal_df": pd.DataFrame(columns=["date", "source_type", "volumen"]),
        "gap_analysis": (
            "No hay datos suficientes para calcular brechas entre reseñas web y encuestas."
        ),
        "insights": ["No hay datos suficientes para generar insights comparativos."],
        "recomendaciones": [
            "Implementar captura consistente de reseñas web y encuestas para habilitar comparativas.",
            "Estandarizar taxonomia de topicos y sentimiento para mejorar trazabilidad operativa.",
            "Definir umbrales de alerta temprana por negatividad e inconsistencia.",
            "Establecer ciclo quincenal de revision con responsables y plan de accion.",
        ],
    }


__all__ = [
    "calcular_analitica_feedback",
    "generar_analitica_kpis",
    "calcular_kpis_por_fuente",
    "calcular_kpis_generales",
    "calcular_sentimiento_por_fuente",
    "calcular_topicos_por_fuente",
    "calcular_evolucion_temporal",
    "generar_gap_analysis",
    "generar_insights_automaticos",
    "generar_recomendaciones_estrategicas",
]
