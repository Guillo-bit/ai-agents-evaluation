from __future__ import annotations

import pandas as pd


def build_automatic_insights(df: pd.DataFrame, kpis: dict[str, float], gap_df: pd.DataFrame) -> list[str]:
    insights: list[str] = []
    if df.empty:
        return ["No hay datos suficientes para generar insights."]

    success_df = df[df["status"] == "SUCCESS"].copy()
    web = success_df[success_df["source_type"] == "WEB"].copy()
    survey = success_df[success_df["source_type"] == "SURVEY"].copy()

    if len(web) > 0 and len(survey) > 0:
        web_neg = (web["sentiment"] == "Negativo").mean() * 100
        survey_neg = (survey["sentiment"] == "Negativo").mean() * 100
        diff = web_neg - survey_neg
        if diff > 5:
            insights.append(
                f"La reputación pública muestra {diff:.1f} pp más negatividad que la percepción interna."
            )
        elif diff < -5:
            insights.append(
                f"Las encuestas internas muestran {abs(diff):.1f} pp más negatividad que los canales públicos."
            )
        else:
            insights.append("La negatividad entre fuentes WEB y SURVEY está relativamente alineada.")

    sat_llegada = kpis.get("sat_llegada")
    if sat_llegada is not None and sat_llegada == sat_llegada:
        if sat_llegada < 70:
            insights.append(
                f"La satisfacción de llegada está en {sat_llegada:.1f}%, por debajo del umbral recomendado (70%)."
            )
        else:
            insights.append(f"La satisfacción de llegada alcanza {sat_llegada:.1f}%, con desempeño estable.")

    nps = kpis.get("nps")
    if nps is not None and nps == nps:
        if nps < 0:
            insights.append(f"El NPS es {nps:.1f}; se observa predominio de detractores.")
        else:
            insights.append(f"El NPS es {nps:.1f}; predominan promotores frente a detractores.")

    if not gap_df.empty:
        top_gap = gap_df.iloc[0]
        insights.append(
            f"La mayor brecha está en '{top_gap['topic']}', con diferencia de {top_gap['gap']:.1f} pp "
            "entre negatividad WEB y SURVEY."
        )

    return insights


def build_recommendations(gap_df: pd.DataFrame, kpis: dict[str, float]) -> list[str]:
    recommendations: list[str] = []

    if not gap_df.empty:
        positive_gap = gap_df[gap_df["gap"] > 0]
        if not positive_gap.empty:
            top = positive_gap.iloc[0]
            recommendations.append(
                f"Priorizar un plan de choque en '{top['topic']}' para reducir quejas públicas."
            )
        negative_gap = gap_df[gap_df["gap"] < 0]
        if not negative_gap.empty:
            top = negative_gap.iloc[0]
            recommendations.append(
                f"Auditar internamente '{top['topic']}' porque la fuente SURVEY es más crítica que la WEB."
            )

    sat_llegada = kpis.get("sat_llegada")
    if sat_llegada is not None and sat_llegada == sat_llegada and sat_llegada < 75:
        recommendations.append(
            "Rediseñar el flujo de llegada: pre check-in digital, señalética y SLA de recepción < 5 minutos."
        )
    else:
        recommendations.append("Mantener el protocolo de llegada actual y reforzar monitoreo semanal por turno.")

    csat = kpis.get("csat")
    if csat is not None and csat == csat and csat < 80:
        recommendations.append(
            "Implementar ciclo cerrado de servicio: contacto a detractores en menos de 24 horas."
        )
    else:
        recommendations.append("Escalar buenas prácticas de satisfacción en todas las áreas operativas.")

    if len(recommendations) < 4:
        recommendations.append(
            "Crear un comité mensual de experiencia con métricas integradas WEB + SURVEY y responsables por tópico."
        )

    return recommendations[:4]
