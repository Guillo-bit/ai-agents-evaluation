"""KPI and gap analysis helpers using pandas only."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from hotel_analytics.config import ALLOWED_SENTIMENTS, ALLOWED_TOPICS


SOURCE_TYPES: tuple[str, str] = ("WEB", "SURVEY")
KPI_COLUMNS: tuple[str, ...] = (
    "sat_llegada_pct",
    "nps",
    "csat_pct",
    "ces_promedio",
    "inconsistencia_pct",
)


def build_analysis_dataset(
    unified_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    survey_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build the analysis dataset by merging unified, NLP and survey metrics."""
    unified = _ensure_dataframe(unified_df, ("id", "source_type", "date", "rating")).copy()
    processed = _ensure_dataframe(
        processed_df,
        ("unified_id", "sentiment", "topic", "confidence", "inconsistency_flag"),
    ).copy()
    survey_metrics = _ensure_dataframe(
        survey_metrics_df,
        ("unified_id", "nps", "csat", "llegada", "ces"),
    ).copy()

    unified["id"] = pd.to_numeric(unified["id"], errors="coerce")
    unified["unified_id"] = unified["id"]
    unified["source_type"] = unified["source_type"].astype(str).str.upper().str.strip()
    unified.loc[~unified["source_type"].isin(SOURCE_TYPES), "source_type"] = np.nan
    unified["date"] = pd.to_datetime(unified["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    unified["rating"] = pd.to_numeric(unified["rating"], errors="coerce")

    processed["unified_id"] = pd.to_numeric(processed["unified_id"], errors="coerce")
    processed["confidence"] = pd.to_numeric(processed["confidence"], errors="coerce")
    processed["inconsistency_flag"] = pd.to_numeric(
        processed["inconsistency_flag"], errors="coerce"
    )

    survey_metrics["unified_id"] = pd.to_numeric(survey_metrics["unified_id"], errors="coerce")
    numeric_survey_columns = ["nps", "csat", "llegada", "ces"]
    survey_metrics[numeric_survey_columns] = survey_metrics[numeric_survey_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    analysis = (
        unified[["unified_id", "source_type", "date", "rating"]]
        .merge(
            processed[
                ["unified_id", "sentiment", "topic", "confidence", "inconsistency_flag"]
            ],
            on="unified_id",
            how="left",
        )
        .merge(
            survey_metrics[["unified_id", "nps", "csat", "llegada", "ces"]],
            on="unified_id",
            how="left",
        )
        .sort_values(["date", "unified_id"], ascending=[True, True], kind="stable")
        .reset_index(drop=True)
    )

    return analysis[
        [
            "unified_id",
            "source_type",
            "date",
            "rating",
            "sentiment",
            "topic",
            "confidence",
            "inconsistency_flag",
            "nps",
            "csat",
            "llegada",
            "ces",
        ]
    ]


def compute_kpis_by_source(dataset: pd.DataFrame) -> pd.DataFrame:
    """Compute WEB and SURVEY KPIs using vectorized pandas operations."""
    frame = _ensure_dataframe(
        dataset,
        ("source_type", "llegada", "nps", "csat", "ces", "inconsistency_flag"),
    ).copy()
    frame["source_type"] = frame["source_type"].astype(str).str.upper().str.strip()
    frame = frame[frame["source_type"].isin(SOURCE_TYPES)].copy()

    numeric_columns = ["llegada", "nps", "csat", "ces", "inconsistency_flag"]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")

    totals = frame.groupby("source_type").size().reindex(SOURCE_TYPES, fill_value=0).astype(float)

    total_llegada = (
        frame["llegada"]
        .notna()
        .groupby(frame["source_type"])
        .sum()
        .reindex(SOURCE_TYPES, fill_value=0)
        .astype(float)
    )
    llegada_satisfechos = (
        frame["llegada"]
        .ge(4)
        .groupby(frame["source_type"])
        .sum()
        .reindex(SOURCE_TYPES, fill_value=0)
        .astype(float)
    )
    sat_llegada_pct = llegada_satisfechos.div(total_llegada).mul(100.0)
    sat_llegada_pct = sat_llegada_pct.where(total_llegada > 0, np.nan)

    total_nps = (
        frame["nps"]
        .notna()
        .groupby(frame["source_type"])
        .sum()
        .reindex(SOURCE_TYPES, fill_value=0)
        .astype(float)
    )
    promotores = (
        frame["nps"]
        .between(9, 10, inclusive="both")
        .groupby(frame["source_type"])
        .sum()
        .reindex(SOURCE_TYPES, fill_value=0)
        .astype(float)
    )
    detractores = (
        frame["nps"]
        .between(0, 6, inclusive="both")
        .groupby(frame["source_type"])
        .sum()
        .reindex(SOURCE_TYPES, fill_value=0)
        .astype(float)
    )
    nps = promotores.div(total_nps).mul(100.0).sub(detractores.div(total_nps).mul(100.0))
    nps = nps.where(total_nps > 0, np.nan)

    total_csat = (
        frame["csat"]
        .notna()
        .groupby(frame["source_type"])
        .sum()
        .reindex(SOURCE_TYPES, fill_value=0)
        .astype(float)
    )
    csat_satisfechos = (
        frame["csat"]
        .ge(4)
        .groupby(frame["source_type"])
        .sum()
        .reindex(SOURCE_TYPES, fill_value=0)
        .astype(float)
    )
    csat_pct = csat_satisfechos.div(total_csat).mul(100.0)
    csat_pct = csat_pct.where(total_csat > 0, np.nan)

    ces_promedio = (
        frame.groupby("source_type")["ces"].mean().reindex(SOURCE_TYPES).astype(float)
    )

    inconsistency_count = (
        frame["inconsistency_flag"]
        .fillna(0.0)
        .groupby(frame["source_type"])
        .sum()
        .reindex(SOURCE_TYPES, fill_value=0)
        .astype(float)
    )
    inconsistencia_pct = inconsistency_count.div(totals).mul(100.0)
    inconsistencia_pct = inconsistencia_pct.where(totals > 0, np.nan)

    kpis_df = pd.DataFrame(
        {
            "source_type": list(SOURCE_TYPES),
            "total_registros": totals.to_numpy(dtype=int),
            "sat_llegada_pct": sat_llegada_pct.to_numpy(),
            "nps": nps.to_numpy(),
            "csat_pct": csat_pct.to_numpy(),
            "ces_promedio": ces_promedio.to_numpy(),
            "inconsistencia_pct": inconsistencia_pct.to_numpy(),
        }
    )
    return _round_columns(
        kpis_df,
        ("sat_llegada_pct", "nps", "csat_pct", "ces_promedio", "inconsistencia_pct"),
    )


def compute_sentiment_distribution(dataset: pd.DataFrame) -> pd.DataFrame:
    """Compute sentiment count and percentage by source type."""
    frame = _ensure_dataframe(dataset, ("source_type", "sentiment")).copy()
    frame["source_type"] = frame["source_type"].astype(str).str.upper().str.strip()
    frame["sentiment"] = frame["sentiment"].astype(str).str.strip()
    frame = frame[
        frame["source_type"].isin(SOURCE_TYPES) & frame["sentiment"].isin(ALLOWED_SENTIMENTS)
    ]

    counts = frame.groupby(["source_type", "sentiment"]).size().rename("conteo")
    full_index = pd.MultiIndex.from_product(
        [SOURCE_TYPES, ALLOWED_SENTIMENTS],
        names=["source_type", "sentiment"],
    )
    result = counts.reindex(full_index, fill_value=0).reset_index()

    totals = (
        result.groupby("source_type", as_index=False)["conteo"]
        .sum()
        .rename(columns={"conteo": "total_source"})
    )
    result = result.merge(totals, on="source_type", how="left")
    result["pct_source"] = np.where(
        result["total_source"] > 0,
        result["conteo"] / result["total_source"] * 100.0,
        np.nan,
    )

    result["conteo"] = result["conteo"].astype(int)
    result["pct_source"] = result["pct_source"].round(2)
    return result[["source_type", "sentiment", "conteo", "pct_source"]]


def compute_topic_distribution(dataset: pd.DataFrame) -> pd.DataFrame:
    """Compute topic count and percentage by source type."""
    frame = _ensure_dataframe(dataset, ("source_type", "topic")).copy()
    frame["source_type"] = frame["source_type"].astype(str).str.upper().str.strip()
    frame["topic"] = frame["topic"].astype(str).str.strip()
    frame = frame[frame["source_type"].isin(SOURCE_TYPES) & frame["topic"].isin(ALLOWED_TOPICS)]

    counts = frame.groupby(["source_type", "topic"]).size().rename("conteo")
    full_index = pd.MultiIndex.from_product(
        [SOURCE_TYPES, ALLOWED_TOPICS],
        names=["source_type", "topic"],
    )
    result = counts.reindex(full_index, fill_value=0).reset_index()

    totals = (
        result.groupby("source_type", as_index=False)["conteo"]
        .sum()
        .rename(columns={"conteo": "total_source"})
    )
    result = result.merge(totals, on="source_type", how="left")
    result["pct_source"] = np.where(
        result["total_source"] > 0,
        result["conteo"] / result["total_source"] * 100.0,
        np.nan,
    )

    result["conteo"] = result["conteo"].astype(int)
    result["pct_source"] = result["pct_source"].round(2)
    return result[["source_type", "topic", "conteo", "pct_source"]]


def compute_volume_evolution(dataset: pd.DataFrame) -> pd.DataFrame:
    """Compute temporal evolution of record volume by source type."""
    frame = _ensure_dataframe(dataset, ("source_type", "date")).copy()
    frame["source_type"] = frame["source_type"].astype(str).str.upper().str.strip()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    frame = frame[frame["source_type"].isin(SOURCE_TYPES) & frame["date"].notna()]

    if frame.empty:
        return pd.DataFrame(columns=["date", "source_type", "volumen"])

    counts = frame.groupby(["date", "source_type"]).size().rename("volumen")
    dates = pd.Index(frame["date"].drop_duplicates().sort_values(), name="date")
    full_index = pd.MultiIndex.from_product(
        [dates, SOURCE_TYPES],
        names=["date", "source_type"],
    )

    result = counts.reindex(full_index, fill_value=0).reset_index()
    result["date"] = result["date"].dt.strftime("%Y-%m-%d")
    result["volumen"] = result["volumen"].astype(int)
    return result.sort_values(["date", "source_type"], kind="stable").reset_index(drop=True)


def build_gap_analysis(kpis_df: pd.DataFrame) -> pd.DataFrame:
    """Build a WEB vs SURVEY KPI comparison table."""
    frame = _ensure_dataframe(kpis_df, ("source_type", *KPI_COLUMNS)).copy()
    frame["source_type"] = frame["source_type"].astype(str).str.upper().str.strip()

    frame[list(KPI_COLUMNS)] = frame[list(KPI_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    pivot = (
        frame.drop_duplicates(subset=["source_type"], keep="last")
        .set_index("source_type")
        .reindex(SOURCE_TYPES)
    )
    selected = pivot[list(KPI_COLUMNS)]
    gap = selected.loc["SURVEY"].sub(selected.loc["WEB"])

    result = pd.DataFrame(
        {
            "kpi": list(KPI_COLUMNS),
            "web": selected.loc["WEB"].to_numpy(),
            "survey": selected.loc["SURVEY"].to_numpy(),
            "gap_survey_minus_web": gap.to_numpy(),
        }
    )
    return _round_columns(result, ("web", "survey", "gap_survey_minus_web"))


def build_automatic_insights(
    kpis_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    topic_df: pd.DataFrame,
) -> list[str]:
    """Generate automatic narrative insights from KPI and distribution tables."""
    insights: list[str] = []

    kpis_frame = _ensure_dataframe(
        kpis_df,
        ("source_type", "total_registros", *KPI_COLUMNS),
    ).copy()
    kpis_frame["source_type"] = kpis_frame["source_type"].astype(str).str.upper().str.strip()
    numeric_kpis = ["total_registros", *KPI_COLUMNS]
    kpis_frame[numeric_kpis] = kpis_frame[numeric_kpis].apply(pd.to_numeric, errors="coerce")
    kpis_pivot = (
        kpis_frame.drop_duplicates(subset=["source_type"], keep="last")
        .set_index("source_type")
        .reindex(SOURCE_TYPES)
    )

    total_web = kpis_pivot.at["WEB", "total_registros"]
    total_survey = kpis_pivot.at["SURVEY", "total_registros"]
    if pd.isna(total_web) and pd.isna(total_survey):
        return ["No hay datos consolidados para generar insights automaticos."]

    nps_web = kpis_pivot.at["WEB", "nps"]
    nps_survey = kpis_pivot.at["SURVEY", "nps"]
    if pd.notna(nps_web) and pd.notna(nps_survey):
        delta_nps = nps_survey - nps_web
        if delta_nps > 0:
            insights.append(
                f"NPS de SURVEY supera a WEB en {delta_nps:.2f} puntos, posible brecha entre percepcion interna y publica."
            )
        elif delta_nps < 0:
            insights.append(
                f"NPS de WEB supera a SURVEY en {abs(delta_nps):.2f} puntos, posible brecha de experiencia operativa interna."
            )
        else:
            insights.append("NPS WEB y SURVEY estan alineados sin brecha relevante.")

    incons_web = kpis_pivot.at["WEB", "inconsistencia_pct"]
    incons_survey = kpis_pivot.at["SURVEY", "inconsistencia_pct"]
    if pd.notna(incons_web) and pd.notna(incons_survey):
        delta_incons = incons_survey - incons_web
        if delta_incons > 0:
            insights.append(
                f"SURVEY muestra {delta_incons:.2f} puntos mas de inconsistencias que WEB; conviene revisar calidad del dato interno."
            )
        elif delta_incons < 0:
            insights.append(
                f"WEB muestra {abs(delta_incons):.2f} puntos mas de inconsistencias que SURVEY; conviene auditar reputacion publica."
            )
        else:
            insights.append("La tasa de inconsistencias es equivalente entre WEB y SURVEY.")

    sentiment_frame = _ensure_dataframe(
        sentiment_df,
        ("source_type", "sentiment", "conteo"),
    ).copy()
    sentiment_frame["source_type"] = (
        sentiment_frame["source_type"].astype(str).str.upper().str.strip()
    )
    sentiment_frame["sentiment"] = sentiment_frame["sentiment"].astype(str).str.strip()
    sentiment_frame["conteo"] = pd.to_numeric(sentiment_frame["conteo"], errors="coerce").fillna(0)
    sentiment_frame = sentiment_frame[
        sentiment_frame["source_type"].isin(SOURCE_TYPES)
        & sentiment_frame["sentiment"].isin(ALLOWED_SENTIMENTS)
    ]
    if not sentiment_frame.empty:
        top_sentiment = (
            sentiment_frame.sort_values(
                ["source_type", "conteo", "sentiment"],
                ascending=[True, False, True],
                kind="stable",
            )
            .drop_duplicates(subset=["source_type"], keep="first")
            .set_index("source_type")
        )
        top_web = top_sentiment["sentiment"].get("WEB")
        top_survey = top_sentiment["sentiment"].get("SURVEY")
        if isinstance(top_web, str) and isinstance(top_survey, str):
            insights.append(
                f"Sentimiento dominante WEB: {top_web}; sentimiento dominante SURVEY: {top_survey}."
            )
        elif isinstance(top_web, str):
            insights.append(f"Sentimiento dominante en WEB: {top_web}.")
        elif isinstance(top_survey, str):
            insights.append(f"Sentimiento dominante en SURVEY: {top_survey}.")

    topic_frame = _ensure_dataframe(topic_df, ("topic", "conteo")).copy()
    topic_frame["topic"] = topic_frame["topic"].astype(str).str.strip()
    topic_frame["conteo"] = pd.to_numeric(topic_frame["conteo"], errors="coerce").fillna(0)
    topic_frame = topic_frame[topic_frame["topic"].isin(ALLOWED_TOPICS)]
    if not topic_frame.empty:
        topic_global = (
            topic_frame.groupby("topic", as_index=False)["conteo"].sum().sort_values(
                ["conteo", "topic"],
                ascending=[False, True],
                kind="stable",
            )
        )
        top_topic = topic_global.iloc[0]
        total_topics = topic_global["conteo"].sum()
        share = (
            (float(top_topic["conteo"]) / float(total_topics) * 100.0)
            if total_topics > 0
            else np.nan
        )
        if pd.notna(share):
            insights.append(
                f"El topico mas frecuente es {top_topic['topic']} ({share:.2f}% del total de menciones)."
            )

    if not insights:
        insights.append("No hay datos suficientes para generar insights automaticos detallados.")
    return insights


def _ensure_dataframe(
    frame: pd.DataFrame | None,
    required_columns: Sequence[str],
) -> pd.DataFrame:
    """Return a dataframe that always contains the required columns."""
    if frame is None:
        normalized = pd.DataFrame(columns=list(required_columns))
    else:
        normalized = frame.copy()

    missing_columns = pd.Index(required_columns).difference(normalized.columns)
    for column in missing_columns:
        normalized[column] = np.nan
    return normalized


def _round_columns(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Round selected numeric columns to two decimals."""
    rounded = frame.copy()
    selected = [column for column in columns if column in rounded.columns]
    if selected:
        rounded[selected] = rounded[selected].round(2)
    return rounded


__all__ = [
    "build_analysis_dataset",
    "build_automatic_insights",
    "build_gap_analysis",
    "compute_kpis_by_source",
    "compute_sentiment_distribution",
    "compute_topic_distribution",
    "compute_volume_evolution",
]
