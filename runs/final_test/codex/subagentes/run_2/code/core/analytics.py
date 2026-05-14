"""Analytics utilities for KPI computation and dashboard reporting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_EXPECTED_COLUMNS = (
    "unified_id",
    "text",
    "rating",
    "date",
    "source_name",
    "source_type",
    "sentiment",
    "topic",
    "confidence",
    "inconsistency_flag",
    "analysis_status",
    "nps",
    "csat",
    "llegada",
)

_NUMERIC_COLUMNS = ("rating", "confidence", "nps", "csat", "llegada", "inconsistency_flag")
_SUCCESS_STATUSES = {"SUCCESS"}
_SOURCES = ("WEB", "SURVEY", "GLOBAL")


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize types, sort by date, and keep qualitative fields for successful analyses."""
    if df is None or df.empty:
        return pd.DataFrame(columns=_EXPECTED_COLUMNS)

    prepared = df.copy()
    for column in _EXPECTED_COLUMNS:
        if column not in prepared.columns:
            prepared[column] = np.nan

    prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")

    for column in _NUMERIC_COLUMNS:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    prepared["source_type"] = prepared["source_type"].astype(str).str.strip().str.upper()
    prepared["analysis_status"] = prepared["analysis_status"].astype(str).str.strip().str.upper()

    prepared["sentiment"] = prepared["sentiment"].astype("string").str.strip()
    prepared["topic"] = prepared["topic"].astype("string").str.strip()

    prepared["inconsistency_flag"] = (
        prepared["inconsistency_flag"].fillna(0).clip(lower=0, upper=1).astype(float)
    )

    qualitative_mask = prepared["analysis_status"].isin(_SUCCESS_STATUSES)
    prepared.loc[~qualitative_mask, ["sentiment", "topic", "confidence"]] = np.nan

    prepared = prepared.sort_values(by=["date", "unified_id"], ascending=[True, True], kind="mergesort")
    prepared = prepared.reset_index(drop=True)
    return prepared


def compute_kpis_by_source(df: pd.DataFrame) -> pd.DataFrame:
    """Compute KPI table for WEB, SURVEY and GLOBAL sources."""
    prepared = prepare_dataset(df)
    columns = [
        "source_type",
        "sat_llegada_pct",
        "nps",
        "csat_pct",
        "ces_promedio",
        "inconsistencia_pct",
    ]
    if prepared.empty:
        return pd.DataFrame(
            {
                "source_type": list(_SOURCES),
                "sat_llegada_pct": [0.0, 0.0, 0.0],
                "nps": [0.0, 0.0, 0.0],
                "csat_pct": [0.0, 0.0, 0.0],
                "ces_promedio": [0.0, 0.0, 0.0],
                "inconsistencia_pct": [0.0, 0.0, 0.0],
            },
            columns=columns,
        )

    work = prepared.copy()
    is_survey = work["source_type"].eq("SURVEY")

    work["sat_llegada_hit"] = work["llegada"].ge(4).fillna(False).astype(float)

    promoters = (
        (is_survey & work["nps"].between(9, 10, inclusive="both"))
        | (~is_survey & work["rating"].ge(4))
    )
    detractors = (
        (is_survey & work["nps"].between(0, 6, inclusive="both"))
        | (~is_survey & work["rating"].le(2))
    )
    work["promoters"] = promoters.fillna(False).astype(float)
    work["detractors"] = detractors.fillna(False).astype(float)

    csat_base = work["csat"].where(work["csat"].notna(), work["rating"])
    ces_base = work["llegada"].where(work["llegada"].notna(), work["rating"])
    work["csat_hit"] = csat_base.ge(4).fillna(False).astype(float)
    work["ces_value"] = pd.to_numeric(ces_base, errors="coerce")
    work["inconsistency_flag"] = work["inconsistency_flag"].fillna(0.0)

    source_subset = work[work["source_type"].isin(["WEB", "SURVEY"])].copy()
    grouped = _aggregate_kpis(source_subset, "source_type")
    grouped = grouped.reindex(["WEB", "SURVEY"]).fillna(0.0)

    global_row = _aggregate_kpis(work.assign(source_type="GLOBAL"), "source_type").reindex(
        ["GLOBAL"]
    )
    result = pd.concat([grouped, global_row], axis=0).fillna(0.0).reset_index()
    return result[columns]


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return sentiment counts by source type for successful qualitative analyses."""
    qualitative = _qualitative_subset(df, "sentiment")
    if qualitative.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "count"])

    dist = (
        qualitative.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["source_type", "count", "sentiment"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    return dist


def topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return topic counts by source type for successful qualitative analyses."""
    qualitative = _qualitative_subset(df, "topic")
    if qualitative.empty:
        return pd.DataFrame(columns=["source_type", "topic", "count"])

    dist = (
        qualitative.groupby(["source_type", "topic"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["source_type", "count", "topic"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    return dist


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Return temporal volume (rows per day and source type)."""
    prepared = prepare_dataset(df)
    if prepared.empty:
        return pd.DataFrame(columns=["date", "source_type", "count"])

    temporal = prepared.dropna(subset=["date"]).copy()
    if temporal.empty:
        return pd.DataFrame(columns=["date", "source_type", "count"])

    temporal["date"] = temporal["date"].dt.normalize()
    volume = (
        temporal.groupby(["date", "source_type"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["date", "source_type"], ascending=[True, True])
        .reset_index(drop=True)
    )
    return volume


def build_gap_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Compare WEB vs SURVEY sentiment/topic gaps and provide a Spanish summary."""
    qualitative = _qualitative_subset(df, "sentiment", "topic")
    web = _source_gap_metrics(qualitative, "WEB")
    survey = _source_gap_metrics(qualitative, "SURVEY")

    negative_gap_pp = web["negative_pct"] - survey["negative_pct"]
    positive_gap_pp = web["positive_pct"] - survey["positive_pct"]

    if web["total"] == 0 and survey["total"] == 0:
        summary = (
            "No hay registros cualitativos con análisis exitoso para comparar WEB vs SURVEY."
        )
    elif web["total"] == 0 or survey["total"] == 0:
        missing_source = "WEB" if web["total"] == 0 else "SURVEY"
        summary = (
            f"Comparación parcial: {missing_source} no tiene suficiente análisis cualitativo exitoso."
        )
    else:
        neg_side = "WEB" if negative_gap_pp >= 0 else "SURVEY"
        pos_side = "WEB" if positive_gap_pp >= 0 else "SURVEY"
        if web["top_topic"] == survey["top_topic"] and web["top_topic"] is not None:
            topic_clause = f"Ambas fuentes comparten el tópico dominante: {web['top_topic']}."
        elif web["top_topic"] is None and survey["top_topic"] is None:
            topic_clause = "No se identificó tópico dominante en ninguna fuente."
        else:
            topic_clause = (
                f"El tópico dominante difiere: WEB={web['top_topic'] or 'N/D'} "
                f"vs SURVEY={survey['top_topic'] or 'N/D'}."
            )

        summary = (
            f"Negatividad mayor en {neg_side} por {abs(negative_gap_pp):.1f} pp; "
            f"positividad mayor en {pos_side} por {abs(positive_gap_pp):.1f} pp. "
            f"{topic_clause}"
        )

    return {
        "web": web,
        "survey": survey,
        "differences": {
            "negative_gap_pp": float(negative_gap_pp),
            "positive_gap_pp": float(positive_gap_pp),
            "same_top_topic": bool(web["top_topic"] == survey["top_topic"]),
        },
        "summary": summary,
    }


def build_automatic_insights(kpi_table: pd.DataFrame, gap: dict[str, Any]) -> list[str]:
    """Generate 3-6 automatic insights in Spanish using KPIs and gap analysis."""
    insights: list[str] = []
    gap_summary = gap.get("summary", "sin información") if isinstance(gap, dict) else "sin información"
    if kpi_table is None or kpi_table.empty:
        return [
            "No hay datos KPI para generar conclusiones automáticas.",
            "Se requiere información de WEB y/o SURVEY para comparar desempeño.",
            f"Resumen cualitativo disponible: {gap_summary}.",
        ]

    table = kpi_table.copy()
    if "source_type" not in table.columns:
        table = table.reset_index().rename(columns={table.index.name or "index": "source_type"})

    table["source_type"] = table["source_type"].astype(str).str.upper()
    metric_map = table.set_index("source_type").to_dict(orient="index")

    web = metric_map.get("WEB", {})
    survey = metric_map.get("SURVEY", {})
    global_metrics = metric_map.get("GLOBAL", {})

    if web and survey:
        nps_diff = float(web.get("nps", 0.0) - survey.get("nps", 0.0))
        csat_diff = float(web.get("csat_pct", 0.0) - survey.get("csat_pct", 0.0))
        sat_diff = float(web.get("sat_llegada_pct", 0.0) - survey.get("sat_llegada_pct", 0.0))
        inconsistency_diff = float(
            web.get("inconsistencia_pct", 0.0) - survey.get("inconsistencia_pct", 0.0)
        )

        nps_winner = "WEB" if nps_diff >= 0 else "SURVEY"
        csat_winner = "WEB" if csat_diff >= 0 else "SURVEY"
        sat_winner = "WEB" if sat_diff >= 0 else "SURVEY"
        inconsistency_side = "WEB" if inconsistency_diff >= 0 else "SURVEY"

        insights.append(
            f"{nps_winner} lidera en NPS por {abs(nps_diff):.1f} pp frente a la otra fuente."
        )
        insights.append(
            f"{csat_winner} muestra mejor CSAT (>=4) por {abs(csat_diff):.1f} pp."
        )
        insights.append(
            f"La satisfacción de llegada es mayor en {sat_winner} por {abs(sat_diff):.1f} pp."
        )
        insights.append(
            f"La mayor tasa de inconsistencias se concentra en {inconsistency_side} "
            f"con una brecha de {abs(inconsistency_diff):.1f} pp."
        )
    else:
        insights.append("No hay datos suficientes en WEB y SURVEY para una comparación completa.")

    if global_metrics:
        insights.append(
            "Globalmente, NPS="
            f"{float(global_metrics.get('nps', 0.0)):.1f}, "
            f"CSAT={float(global_metrics.get('csat_pct', 0.0)):.1f}% y "
            f"CES promedio={float(global_metrics.get('ces_promedio', 0.0)):.2f}."
        )

    if gap_summary:
        insights.append(f"Brecha cualitativa: {gap_summary}")

    while len(insights) < 3:
        insights.append("Se recomienda ampliar muestra para obtener comparativas más estables.")
    return insights[:6]


def _qualitative_subset(df: pd.DataFrame, *required_columns: str) -> pd.DataFrame:
    """Return only qualitative rows with successful analysis and required non-null fields."""
    prepared = prepare_dataset(df)
    if prepared.empty:
        return prepared

    subset = prepared[prepared["analysis_status"].isin(_SUCCESS_STATUSES)].copy()
    if subset.empty:
        return subset

    if required_columns:
        subset = subset.dropna(subset=list(required_columns))
    return subset


def _aggregate_kpis(df: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """Aggregate KPI building blocks and derive percentage metrics."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "sat_llegada_pct",
                "nps",
                "csat_pct",
                "ces_promedio",
                "inconsistencia_pct",
            ]
        )

    grouped = df.groupby(group_column, dropna=False).agg(
        total=("source_type", "size"),
        sat_hits=("sat_llegada_hit", "sum"),
        promoters=("promoters", "sum"),
        detractors=("detractors", "sum"),
        csat_hits=("csat_hit", "sum"),
        ces_promedio=("ces_value", "mean"),
        inconsistency_sum=("inconsistency_flag", "sum"),
    )

    safe_total = grouped["total"].replace(0, np.nan)
    result = pd.DataFrame(index=grouped.index)
    result["sat_llegada_pct"] = grouped["sat_hits"] / safe_total * 100.0
    result["nps"] = (grouped["promoters"] / safe_total - grouped["detractors"] / safe_total) * 100.0
    result["csat_pct"] = grouped["csat_hits"] / safe_total * 100.0
    result["ces_promedio"] = grouped["ces_promedio"]
    result["inconsistencia_pct"] = grouped["inconsistency_sum"] / safe_total * 100.0
    return result.fillna(0.0)


def _source_gap_metrics(qualitative_df: pd.DataFrame, source: str) -> dict[str, Any]:
    """Compute sentiment/topic metrics for one source."""
    source_df = qualitative_df[qualitative_df["source_type"].eq(source)].copy()
    total = int(len(source_df.index))
    if total == 0:
        return {
            "total": 0,
            "negative_pct": 0.0,
            "positive_pct": 0.0,
            "top_topic": None,
        }

    sentiment_norm = source_df["sentiment"].astype(str).str.strip().str.lower()
    negative_pct = float(sentiment_norm.isin(["negativo", "negative"]).mean() * 100.0)
    positive_pct = float(sentiment_norm.isin(["positivo", "positive"]).mean() * 100.0)

    topic_counts = source_df["topic"].dropna().astype(str).str.strip().value_counts()
    top_topic = None if topic_counts.empty else str(topic_counts.index[0])

    return {
        "total": total,
        "negative_pct": negative_pct,
        "positive_pct": positive_pct,
        "top_topic": top_topic,
    }
