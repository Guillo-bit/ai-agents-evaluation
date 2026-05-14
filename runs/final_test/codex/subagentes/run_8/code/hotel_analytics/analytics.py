"""Modulo de analitica para KPIs, brechas cualitativas e insights."""

from __future__ import annotations

import sqlite3
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_REQUIRED_COLUMNS = [
    "source_type",
    "date",
    "rating",
    "nps",
    "csat",
    "llegada",
    "ces",
    "sentiment",
    "topic",
    "inconsistency_flag",
    "status",
]

_KPI_COLUMNS = [
    "sat_llegada_pct",
    "nps_score",
    "csat_pct",
    "ces_promedio",
    "tasa_inconsistencias_pct",
]

_PLOTLY_TEMPLATE = "plotly_white"


def load_analysis_dataframe(conn: sqlite3.Connection) -> pd.DataFrame:
    """Carga dataframe base uniendo unified_feedback y processed_analysis."""
    query = """
        SELECT
            uf.source_type AS source_type,
            uf.date AS date,
            uf.rating AS rating,
            uf.nps AS nps,
            uf.csat AS csat,
            uf.llegada AS llegada,
            uf.ces AS ces,
            pa.sentiment AS sentiment,
            pa.topic AS topic,
            pa.inconsistency_flag AS inconsistency_flag,
            pa.status AS status
        FROM unified_feedback uf
        LEFT JOIN (
            SELECT pa_inner.*
            FROM processed_analysis pa_inner
            INNER JOIN (
                SELECT unified_id, MAX(id) AS max_id
                FROM processed_analysis
                GROUP BY unified_id
            ) latest
                ON latest.max_id = pa_inner.id
        ) pa
            ON pa.unified_id = uf.id
        ORDER BY uf.date ASC, uf.id ASC
    """
    df = pd.read_sql_query(query, conn)
    return _normalize_analysis_df(df)


def compute_global_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Calcula KPIs globales con operaciones pandas."""
    working_df = _filter_failed_rows(_normalize_analysis_df(df))
    total = len(working_df)

    if total == 0:
        return {
            "total": 0.0,
            "sat_llegada_pct": 0.0,
            "nps_score": 0.0,
            "csat_pct": 0.0,
            "ces_promedio": 0.0,
            "tasa_inconsistencias_pct": 0.0,
        }

    llegada_valid_total = int(working_df["llegada"].notna().sum())
    sat_llegada_count = int(working_df["llegada"].ge(4).sum())
    sat_llegada_pct = _safe_percentage(sat_llegada_count, llegada_valid_total)

    nps_valid_total = int(working_df["nps"].between(0, 10, inclusive="both").sum())
    promoters_count = int(working_df["nps"].between(9, 10, inclusive="both").sum())
    detractors_count = int(working_df["nps"].between(0, 6, inclusive="both").sum())
    promoters_pct = _safe_percentage(promoters_count, nps_valid_total)
    detractors_pct = _safe_percentage(detractors_count, nps_valid_total)
    nps_score = promoters_pct - detractors_pct

    csat_valid_total = int(working_df["csat"].notna().sum())
    csat_count = int(working_df["csat"].ge(4).sum())
    csat_pct = _safe_percentage(csat_count, csat_valid_total)

    ces_promedio = working_df["ces"].mean()
    if pd.isna(ces_promedio):
        ces_promedio = 0.0

    inconsistency_count = int(working_df["inconsistency_flag"].fillna(0).ge(1).sum())
    tasa_inconsistencias_pct = _safe_percentage(inconsistency_count, total)

    return {
        "total": float(total),
        "sat_llegada_pct": round(float(sat_llegada_pct), 2),
        "nps_score": round(float(nps_score), 2),
        "csat_pct": round(float(csat_pct), 2),
        "ces_promedio": round(float(ces_promedio), 2),
        "tasa_inconsistencias_pct": round(float(tasa_inconsistencias_pct), 2),
    }


def compute_kpis_by_source(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula KPIs por fuente para comparar WEB vs SURVEY."""
    working_df = _filter_failed_rows(_normalize_analysis_df(df))

    empty_result = pd.DataFrame(
        columns=["source_type", "total", *_KPI_COLUMNS],
    )
    if working_df.empty:
        return empty_result

    grouped = working_df.groupby("source_type", dropna=False, sort=True)
    totals = grouped.size().rename("total")

    kpi_df = totals.to_frame()

    llegada_valid_totals = grouped["llegada"].apply(lambda s: s.notna().sum())
    sat_llegada_counts = grouped["llegada"].apply(lambda s: s.ge(4).sum())
    kpi_df["sat_llegada_pct"] = _safe_percentage_series(
        sat_llegada_counts,
        llegada_valid_totals,
    )

    nps_valid_totals = grouped["nps"].apply(lambda s: s.between(0, 10, inclusive="both").sum())
    promoters_counts = grouped["nps"].apply(
        lambda s: s.between(9, 10, inclusive="both").sum()
    )
    detractors_counts = grouped["nps"].apply(
        lambda s: s.between(0, 6, inclusive="both").sum()
    )
    promoters_pct = _safe_percentage_series(promoters_counts, nps_valid_totals)
    detractors_pct = _safe_percentage_series(detractors_counts, nps_valid_totals)
    kpi_df["nps_score"] = promoters_pct - detractors_pct

    csat_valid_totals = grouped["csat"].apply(lambda s: s.notna().sum())
    csat_counts = grouped["csat"].apply(lambda s: s.ge(4).sum())
    kpi_df["csat_pct"] = _safe_percentage_series(csat_counts, csat_valid_totals)

    kpi_df["ces_promedio"] = grouped["ces"].mean().fillna(0)
    inconsistency_counts = grouped["inconsistency_flag"].apply(
        lambda s: s.fillna(0).ge(1).sum()
    )
    kpi_df["tasa_inconsistencias_pct"] = _safe_percentage_series(inconsistency_counts, totals)

    kpi_df = kpi_df.reset_index()
    kpi_df = _sort_source_rows(kpi_df)

    numeric_cols = ["total", *_KPI_COLUMNS]
    for col in numeric_cols:
        kpi_df[col] = pd.to_numeric(kpi_df[col], errors="coerce").fillna(0.0)

    kpi_df["total"] = kpi_df["total"].astype(float)
    for col in _KPI_COLUMNS:
        kpi_df[col] = kpi_df[col].round(2)

    return kpi_df


def compute_gap_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Compara brechas cualitativas entre WEB y SURVEY."""
    working_df = _filter_failed_rows(_normalize_analysis_df(df))
    working_df = working_df[working_df["source_type"].isin(["WEB", "SURVEY"])].copy()

    sentiment_gap = _compute_distribution_gap(
        df=working_df,
        group_col="sentiment",
        valid_values=["Positivo", "Neutral", "Negativo"],
    )
    topic_gap = _compute_distribution_gap(
        df=working_df,
        group_col="topic",
        valid_values=None,
    )

    negative_topic_gap = _compute_negative_topic_gap(working_df)
    top_negative_topics: list[dict[str, float | str]] = []

    if not negative_topic_gap.empty:
        top_negative_topics = (
            negative_topic_gap[negative_topic_gap["gap_survey_minus_web"] > 0]
            .head(3)
            .to_dict(orient="records")
        )

    return {
        "source_totals": (
            working_df.groupby("source_type").size().sort_index().astype(int).to_dict()
        ),
        "sentiment_gap": sentiment_gap,
        "topic_gap": topic_gap,
        "negative_topic_gap": negative_topic_gap,
        "top_negative_topics": top_negative_topics,
    }


def build_sentiment_figure(df: pd.DataFrame) -> go.Figure:
    """Construye grafica de sentimiento por fuente."""
    working_df = _filter_failed_rows(_normalize_analysis_df(df))
    plot_df = working_df.dropna(subset=["sentiment"]).copy()

    if plot_df.empty:
        return _empty_figure("Distribucion de sentimiento por fuente")

    counts = (
        plot_df.groupby(["source_type", "sentiment"])
        .size()
        .reset_index(name="volumen")
    )

    fig = px.bar(
        counts,
        x="source_type",
        y="volumen",
        color="sentiment",
        barmode="group",
        category_orders={
            "source_type": ["WEB", "SURVEY"],
            "sentiment": ["Negativo", "Neutral", "Positivo"],
        },
        title="Distribucion de sentimiento por fuente",
        template=_PLOTLY_TEMPLATE,
    )
    fig.update_layout(xaxis_title="Fuente", yaxis_title="Volumen")
    return fig


def build_topic_figure(df: pd.DataFrame) -> go.Figure:
    """Construye grafica de topicos por fuente."""
    working_df = _filter_failed_rows(_normalize_analysis_df(df))
    plot_df = working_df.dropna(subset=["topic"]).copy()

    if plot_df.empty:
        return _empty_figure("Distribucion de topicos por fuente")

    counts = (
        plot_df.groupby(["topic", "source_type"])
        .size()
        .reset_index(name="volumen")
    )
    topic_order = (
        counts.groupby("topic")["volumen"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig = px.bar(
        counts,
        x="topic",
        y="volumen",
        color="source_type",
        barmode="group",
        category_orders={"topic": topic_order, "source_type": ["WEB", "SURVEY"]},
        title="Distribucion de topicos por fuente",
        template=_PLOTLY_TEMPLATE,
    )
    fig.update_layout(xaxis_title="Topico", yaxis_title="Volumen")
    return fig


def build_volume_timeline_figure(df: pd.DataFrame) -> go.Figure:
    """Construye serie temporal del volumen de feedback."""
    working_df = _filter_failed_rows(_normalize_analysis_df(df))
    plot_df = working_df.dropna(subset=["date"]).copy()

    if plot_df.empty:
        return _empty_figure("Evolucion temporal del volumen")

    volume = (
        plot_df.assign(date=plot_df["date"].dt.floor("D"))
        .groupby(["date", "source_type"])
        .size()
        .reset_index(name="volumen")
        .sort_values(["date", "source_type"], kind="stable")
    )

    fig = px.line(
        volume,
        x="date",
        y="volumen",
        color="source_type",
        markers=True,
        category_orders={"source_type": ["WEB", "SURVEY"]},
        title="Evolucion temporal del volumen",
        template=_PLOTLY_TEMPLATE,
    )
    fig.update_layout(xaxis_title="Fecha", yaxis_title="Volumen")
    return fig


def generate_automatic_insights(
    global_kpis: dict[str, float],
    by_source_df: pd.DataFrame,
    gap_data: dict[str, Any],
) -> list[str]:
    """Genera insights automaticos en espanol basados en comparativa de fuentes."""
    insights: list[str] = []

    insights.append(
        (
            "KPIs globales: Sat. Llegada {sat:.1f}%, NPS {nps:.1f}, "
            "CSAT {csat:.1f}%, CES {ces:.2f}/5, inconsistencias {inc:.1f}%."
        ).format(
            sat=float(global_kpis.get("sat_llegada_pct", 0.0)),
            nps=float(global_kpis.get("nps_score", 0.0)),
            csat=float(global_kpis.get("csat_pct", 0.0)),
            ces=float(global_kpis.get("ces_promedio", 0.0)),
            inc=float(global_kpis.get("tasa_inconsistencias_pct", 0.0)),
        )
    )

    source_df = by_source_df.copy() if by_source_df is not None else pd.DataFrame()
    if not source_df.empty and "source_type" in source_df.columns:
        source_df = _sort_source_rows(source_df)
        web_row = source_df[source_df["source_type"] == "WEB"]
        survey_row = source_df[source_df["source_type"] == "SURVEY"]

        if not web_row.empty and not survey_row.empty:
            web = web_row.iloc[0]
            survey = survey_row.iloc[0]

            nps_delta = float(survey.get("nps_score", 0.0)) - float(web.get("nps_score", 0.0))
            csat_delta = float(survey.get("csat_pct", 0.0)) - float(web.get("csat_pct", 0.0))
            incons_delta = float(survey.get("tasa_inconsistencias_pct", 0.0)) - float(
                web.get("tasa_inconsistencias_pct", 0.0)
            )

            if nps_delta < 0:
                insights.append(
                    "SURVEY presenta NPS {:.1f} puntos por debajo de WEB; revisar "
                    "fricciones del proceso interno de experiencia.".format(abs(nps_delta))
                )
            elif nps_delta > 0:
                insights.append(
                    "SURVEY supera a WEB en NPS por {:.1f} puntos, lo que sugiere "
                    "mejor lealtad reportada en encuestas internas.".format(nps_delta)
                )

            if csat_delta < 0:
                insights.append(
                    "CSAT en SURVEY esta {:.1f} puntos por debajo de WEB; conviene "
                    "priorizar quick wins operativos en el journey encuestado.".format(
                        abs(csat_delta)
                    )
                )
            elif csat_delta > 0:
                insights.append(
                    "CSAT en SURVEY supera a WEB por {:.1f} puntos; la percepcion "
                    "interna es mas favorable que la publicada en canales web.".format(
                        csat_delta
                    )
                )

            if incons_delta > 0:
                insights.append(
                    "La tasa de inconsistencias es mayor en SURVEY (+{:.1f} pp vs WEB), "
                    "indicando respuestas potencialmente contradictorias en encuestas.".format(
                        incons_delta
                    )
                )
            elif incons_delta < 0:
                insights.append(
                    "WEB muestra mas inconsistencias (+{:.1f} pp vs SURVEY), posible "
                    "desalineacion entre rating y sentimiento en reviews publicas.".format(
                        abs(incons_delta)
                    )
                )

    sentiment_gap_df = gap_data.get("sentiment_gap") if isinstance(gap_data, dict) else None
    if isinstance(sentiment_gap_df, pd.DataFrame) and not sentiment_gap_df.empty:
        negative_row = sentiment_gap_df[sentiment_gap_df["dimension"] == "Negativo"]
        if not negative_row.empty:
            neg_gap = float(negative_row.iloc[0]["gap_survey_minus_web"])
            if neg_gap > 0:
                insights.append(
                    "SURVEY concentra {:.1f} pp mas sentimiento negativo que WEB, "
                    "senalando una brecha cualitativa desfavorable en encuestas.".format(neg_gap)
                )
            elif neg_gap < 0:
                insights.append(
                    "WEB concentra {:.1f} pp mas sentimiento negativo que SURVEY, "
                    "lo que apunta a mayor criticidad en canales publicos.".format(abs(neg_gap))
                )

    top_negative_topics = gap_data.get("top_negative_topics", []) if isinstance(gap_data, dict) else []
    if isinstance(top_negative_topics, list) and top_negative_topics:
        top_item = top_negative_topics[0]
        insights.append(
            "La mayor brecha negativa por topico aparece en '{topic}' (+{gap:.1f} pp "
            "SURVEY vs WEB).".format(
                topic=str(top_item.get("dimension", "N/A")),
                gap=float(top_item.get("gap_survey_minus_web", 0.0)),
            )
        )

    # Deduplicacion simple conservando orden para mantener salida estable.
    stable_insights = list(dict.fromkeys(insights))
    return stable_insights


def _normalize_analysis_df(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy() if df is not None else pd.DataFrame()

    for col in _REQUIRED_COLUMNS:
        if col not in normalized.columns:
            normalized[col] = pd.NA

    normalized = normalized[_REQUIRED_COLUMNS].copy()
    normalized["source_type"] = normalized["source_type"].astype("string").str.upper().fillna("UNKNOWN")
    normalized["status"] = normalized["status"].astype("string").str.upper().fillna("PENDING")
    normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")

    numeric_cols = ["rating", "nps", "csat", "llegada", "ces", "inconsistency_flag"]
    for col in numeric_cols:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce")

    normalized = normalized.sort_values("date", ascending=True, kind="stable")
    normalized = normalized.reset_index(drop=True)
    return normalized


def _filter_failed_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"].fillna("PENDING").ne("FAILED")].copy()


def _safe_percentage(numerator: float | int, denominator: float | int) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator) * 100.0


def _safe_percentage_series(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    num = pd.to_numeric(numerator, errors="coerce").fillna(0.0)
    den = pd.to_numeric(denominator.reindex(num.index), errors="coerce").fillna(0.0)

    pct = pd.Series(0.0, index=num.index, dtype="float64")
    valid = den.gt(0)
    pct.loc[valid] = (num.loc[valid] / den.loc[valid]) * 100.0
    return pct


def _sort_source_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "source_type" not in df.columns:
        return df

    preferred_order = ["WEB", "SURVEY"]
    other_sources = [
        source
        for source in sorted(df["source_type"].dropna().astype(str).unique().tolist())
        if source not in preferred_order
    ]
    ordered = preferred_order + other_sources

    sorted_df = df.copy()
    sorted_df["source_type"] = pd.Categorical(
        sorted_df["source_type"],
        categories=ordered,
        ordered=True,
    )
    sorted_df = sorted_df.sort_values("source_type", kind="stable").reset_index(drop=True)
    sorted_df["source_type"] = sorted_df["source_type"].astype("string")
    return sorted_df


def _compute_distribution_gap(
    df: pd.DataFrame,
    group_col: str,
    valid_values: list[str] | None,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "dimension",
                "web_pct",
                "survey_pct",
                "gap_survey_minus_web",
                "abs_gap",
            ]
        )

    base_df = df.dropna(subset=[group_col]).copy()
    if valid_values is not None:
        base_df = base_df[base_df[group_col].isin(valid_values)]

    if base_df.empty:
        return pd.DataFrame(
            columns=[
                "dimension",
                "web_pct",
                "survey_pct",
                "gap_survey_minus_web",
                "abs_gap",
            ]
        )

    counts = (
        base_df.groupby([group_col, "source_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["WEB", "SURVEY"], fill_value=0)
    )

    if valid_values is not None:
        counts = counts.reindex(valid_values, fill_value=0)

    totals = counts.sum(axis=0).replace(0, pd.NA)
    shares = counts.div(totals, axis=1).fillna(0) * 100

    result = pd.DataFrame(
        {
            "dimension": shares.index.astype(str),
            "web_pct": shares["WEB"].astype(float),
            "survey_pct": shares["SURVEY"].astype(float),
        }
    )
    result["gap_survey_minus_web"] = result["survey_pct"] - result["web_pct"]
    result["abs_gap"] = result["gap_survey_minus_web"].abs()

    return result.sort_values(["abs_gap", "dimension"], ascending=[False, True], kind="stable")


def _compute_negative_topic_gap(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "dimension",
                "web_pct",
                "survey_pct",
                "gap_survey_minus_web",
                "abs_gap",
            ]
        )

    negative_df = df[df["sentiment"] == "Negativo"].dropna(subset=["topic"]).copy()
    if negative_df.empty:
        return pd.DataFrame(
            columns=[
                "dimension",
                "web_pct",
                "survey_pct",
                "gap_survey_minus_web",
                "abs_gap",
            ]
        )

    counts = (
        negative_df.groupby(["topic", "source_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["WEB", "SURVEY"], fill_value=0)
    )
    totals = counts.sum(axis=0).replace(0, pd.NA)
    shares = counts.div(totals, axis=1).fillna(0) * 100

    result = pd.DataFrame(
        {
            "dimension": shares.index.astype(str),
            "web_pct": shares["WEB"].astype(float),
            "survey_pct": shares["SURVEY"].astype(float),
        }
    )
    result["gap_survey_minus_web"] = result["survey_pct"] - result["web_pct"]
    result["abs_gap"] = result["gap_survey_minus_web"].abs()

    return result.sort_values(
        ["gap_survey_minus_web", "dimension"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)


def _empty_figure(title: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        template=_PLOTLY_TEMPLATE,
        title=title,
        xaxis_title="",
        yaxis_title="",
        annotations=[
            {
                "text": "Sin datos disponibles",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
            }
        ],
    )
    return figure


__all__ = [
    "load_analysis_dataframe",
    "compute_global_kpis",
    "compute_kpis_by_source",
    "compute_gap_analysis",
    "build_sentiment_figure",
    "build_topic_figure",
    "build_volume_timeline_figure",
    "generate_automatic_insights",
]
