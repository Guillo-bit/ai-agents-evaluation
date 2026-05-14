"""Generacion de insights automaticos y gap analysis WEB vs SURVEY."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SOURCE_ORDER = ("WEB", "SURVEY")
QUALITATIVE_COLUMNS = ("source_type", "sentiment", "topic", "status")


def generate_gap_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Compara distribuciones cualitativas WEB vs SURVEY y resume brechas."""
    qualitative_df = _prepare_qualitative_df(df)
    if qualitative_df.empty:
        empty_distribution = {"WEB": {}, "SURVEY": {}}
        return {
            "status": "empty",
            "sentiment_distribution": empty_distribution,
            "topic_distribution": empty_distribution,
            "sentiment_gaps": [],
            "topic_gaps": [],
            "summary_text": (
                "No hay datos cualitativos con estado SUCCESS para comparar WEB vs SURVEY."
            ),
        }

    sentiment_distribution = _distribution_by_source(qualitative_df, "sentiment")
    topic_distribution = _distribution_by_source(qualitative_df, "topic")
    sentiment_gaps = _build_gap_list(sentiment_distribution, "sentimiento")
    topic_gaps = _build_gap_list(topic_distribution, "topico")

    summary_lines = [
        "Brechas de sentimiento:",
        _format_gap_line(sentiment_gaps, "sentimiento"),
        "Brechas de topico:",
        _format_gap_line(topic_gaps, "topico"),
    ]

    return {
        "status": "ok",
        "sentiment_distribution": sentiment_distribution,
        "topic_distribution": topic_distribution,
        "sentiment_gaps": sentiment_gaps,
        "topic_gaps": topic_gaps,
        "summary_text": "\n".join(summary_lines),
    }


def generate_automatic_insights(df: pd.DataFrame, kpi_summary: dict[str, Any]) -> list[str]:
    """Genera conclusiones automaticas basadas en KPIs y brechas por fuente."""
    insights: list[str] = []
    prepared_df = _prepare_base_df(df)

    total_rows = int(len(prepared_df))
    web_rows = int((prepared_df["source_type"] == "WEB").sum())
    survey_rows = int((prepared_df["source_type"] == "SURVEY").sum())
    if total_rows > 0:
        web_share = (web_rows / total_rows) * 100.0
        survey_share = (survey_rows / total_rows) * 100.0
        insights.append(
            f"El volumen se distribuye en WEB {web_share:.1f}% y SURVEY {survey_share:.1f}% "
            f"(n={total_rows})."
        )
    else:
        insights.append("No hay registros para construir conclusiones de volumen por fuente.")

    total_metrics = kpi_summary.get("global_metrics", {}) if isinstance(kpi_summary, dict) else {}
    nps_value = _safe_metric(total_metrics.get("nps"))
    csat_value = _safe_metric(total_metrics.get("csat"))
    ces_value = _safe_metric(total_metrics.get("ces"))
    arrival_value = _safe_metric(total_metrics.get("sat_llegada"))
    inconsistency_value = _safe_metric(total_metrics.get("tasa_inconsistencias"))

    if not np.isnan(nps_value):
        insights.append(f"El NPS total de SURVEY es {nps_value:.2f}, reflejando el balance promotores-detractores.")
    if not np.isnan(csat_value):
        insights.append(f"El CSAT total se ubica en {csat_value:.2f}% y la satisfaccion de llegada en {arrival_value:.2f}%.")
    if not np.isnan(ces_value):
        insights.append(f"El CES promedio de llegada es {ces_value:.2f} sobre 5, util para monitorear friccion operativa.")
    if not np.isnan(inconsistency_value):
        insights.append(
            f"La tasa de inconsistencias cualitativas (solo SUCCESS) es {inconsistency_value:.2f}%, "
            "indicando nivel de desalineacion entre tono y calificacion."
        )

    gap = generate_gap_analysis(prepared_df)
    if gap["status"] == "ok":
        strongest_sentiment_gap = _pick_strongest_gap(gap.get("sentiment_gaps", []))
        strongest_topic_gap = _pick_strongest_gap(gap.get("topic_gaps", []))
        if strongest_sentiment_gap:
            insights.append(
                "La mayor brecha de sentimiento aparece en "
                f"{strongest_sentiment_gap['categoria']}: diferencia de "
                f"{abs(strongest_sentiment_gap['gap_pp']):.2f} pp entre fuentes."
            )
        if strongest_topic_gap:
            insights.append(
                "El topico con mayor diferencia de peso entre canales es "
                f"{strongest_topic_gap['categoria']} ({abs(strongest_topic_gap['gap_pp']):.2f} pp)."
            )
    else:
        insights.append(gap["summary_text"])

    return insights


def generate_strategic_recommendations(gap: dict[str, Any]) -> list[str]:
    """Devuelve exactamente 4 recomendaciones estrategicas basadas en brechas detectadas."""
    sentiment_gap = _pick_strongest_gap(gap.get("sentiment_gaps", []))
    topic_gap = _pick_strongest_gap(gap.get("topic_gaps", []))

    sentiment_focus = (
        sentiment_gap["categoria"] if sentiment_gap else "sentimiento dominante"
    )
    topic_focus = topic_gap["categoria"] if topic_gap else "topico principal"

    recommendations = [
        (
            "Implementar un circuito cerrado semanal de voz del cliente, priorizando casos del "
            f"segmento {sentiment_focus} y asignando responsables por area para ejecutar acciones "
            "correctivas con SLA definido."
        ),
        (
            "Diseñar un plan operativo por tema para "
            f"{topic_focus}, con indicadores de causa-raiz, responsables de ejecucion y metas "
            "mensuales de reduccion de incidencias en ambos canales."
        ),
        (
            "Unificar criterios de captura WEB y SURVEY mediante un tablero comun de distribuciones "
            "de sentimiento/topicos, para detectar desviaciones tempranas y alinear decisiones entre "
            "equipos de operaciones y experiencia."
        ),
        (
            "Fortalecer gobernanza de datos cualitativos con auditorias quincenales de inconsistencias, "
            "retroalimentacion al modelo de clasificacion y reglas de escalamiento para brechas superiores "
            "al umbral definido por negocio."
        ),
    ]
    return recommendations


def _prepare_base_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=QUALITATIVE_COLUMNS)

    prepared_df = df.copy()
    for column in QUALITATIVE_COLUMNS:
        if column not in prepared_df.columns:
            prepared_df[column] = np.nan

    prepared_df["source_type"] = (
        prepared_df["source_type"]
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"NAN": "UNKNOWN"})
    )
    prepared_df["source_type"] = prepared_df["source_type"].replace(
        {"INTERNAL_SURVEY": "SURVEY", "ENCUESTA": "SURVEY", "REVIEW": "WEB", "REVIEWS": "WEB"}
    )
    prepared_df["status"] = (
        prepared_df["status"]
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"NAN": ""})
    )
    return prepared_df


def _prepare_qualitative_df(df: pd.DataFrame) -> pd.DataFrame:
    prepared_df = _prepare_base_df(df)
    filtered_df = prepared_df.loc[
        prepared_df["source_type"].isin(SOURCE_ORDER)
        & (prepared_df["status"] == "SUCCESS")
        & prepared_df["sentiment"].notna()
        & prepared_df["topic"].notna()
    ].copy()
    if filtered_df.empty:
        return filtered_df

    filtered_df["sentiment"] = filtered_df["sentiment"].astype(str).str.strip()
    filtered_df["topic"] = filtered_df["topic"].astype(str).str.strip()
    filtered_df = filtered_df.loc[
        (filtered_df["sentiment"] != "") & (filtered_df["topic"] != "")
    ]
    return filtered_df


def _distribution_by_source(df: pd.DataFrame, column: str) -> dict[str, dict[str, float]]:
    if df.empty:
        return {"WEB": {}, "SURVEY": {}}

    distribution: dict[str, dict[str, float]] = {"WEB": {}, "SURVEY": {}}
    grouped_counts = df.groupby(["source_type", column]).size().rename("count").reset_index()

    for source in SOURCE_ORDER:
        source_rows = grouped_counts.loc[grouped_counts["source_type"] == source]
        total_source = int(source_rows["count"].sum())
        if total_source == 0:
            distribution[source] = {}
            continue
        source_dist = {
            str(row[column]): round((int(row["count"]) / total_source) * 100.0, 2)
            for _, row in source_rows.iterrows()
        }
        distribution[source] = source_dist

    return distribution


def _build_gap_list(
    distribution: dict[str, dict[str, float]],
    dimension: str,
) -> list[dict[str, Any]]:
    web_dist = distribution.get("WEB", {})
    survey_dist = distribution.get("SURVEY", {})
    categories = sorted(set(web_dist.keys()).union(survey_dist.keys()))

    gaps: list[dict[str, Any]] = []
    for category in categories:
        web_pct = float(web_dist.get(category, 0.0))
        survey_pct = float(survey_dist.get(category, 0.0))
        gap_pp = round(survey_pct - web_pct, 2)
        gaps.append(
            {
                "dimension": dimension,
                "categoria": category,
                "web_pct": round(web_pct, 2),
                "survey_pct": round(survey_pct, 2),
                "gap_pp": gap_pp,
                "abs_gap_pp": round(abs(gap_pp), 2),
            }
        )

    gaps.sort(key=lambda item: item["abs_gap_pp"], reverse=True)
    return gaps


def _format_gap_line(gaps: list[dict[str, Any]], label: str) -> str:
    if not gaps:
        return f"Sin brechas de {label} por falta de datos comparables."
    top = gaps[0]
    direction = "SURVEY sobre WEB" if top["gap_pp"] >= 0 else "WEB sobre SURVEY"
    return (
        f"Mayor diferencia en {top['categoria']}: {top['abs_gap_pp']:.2f} pp "
        f"({direction})."
    )


def _pick_strongest_gap(gaps: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not gaps:
        return None
    return max(gaps, key=lambda item: float(item.get("abs_gap_pp", 0.0)))


def _safe_metric(value: Any) -> float:
    if value is None:
        return np.nan
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return np.nan
    if np.isnan(numeric_value):
        return np.nan
    return numeric_value

