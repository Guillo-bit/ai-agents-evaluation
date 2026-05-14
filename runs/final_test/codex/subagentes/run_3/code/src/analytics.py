"""Analytical KPI and insight module based on pandas operations."""

from __future__ import annotations

import sqlite3
from typing import Any

import pandas as pd

from .database import get_connection

SOURCE_WEB = "WEB"
SOURCE_SURVEY = "SURVEY"
SUCCESS_STATUS = "SUCCESS"

UNIFIED_COLUMNS = [
    "unified_id",
    "text",
    "rating",
    "date",
    "source_name",
    "source_type",
]
PROCESSED_COLUMNS = [
    "unified_id",
    "sentiment",
    "topic",
    "confidence",
    "inconsistency_flag",
    "status",
]
SURVEY_COLUMNS = ["unified_id", "nps", "csat", "llegada"]
ANALYSIS_COLUMNS = UNIFIED_COLUMNS + PROCESSED_COLUMNS[1:] + SURVEY_COLUMNS[1:]
NUMERIC_COLUMNS = [
    "rating",
    "confidence",
    "inconsistency_flag",
    "nps",
    "csat",
    "llegada",
]


def load_analysis_dataframe() -> pd.DataFrame:
    """
    Load a unified dataframe from SQLite for analytical processing.

    Data is merged from:
    - unified_feedback
    - processed_analysis (if table exists)
    - survey_metrics (if table exists)
    """
    connection = get_connection()
    try:
        if not _table_exists(connection, "unified_feedback"):
            return _empty_analysis_dataframe()

        unified_df = _safe_read_sql(
            connection,
            """
            SELECT
                id AS unified_id,
                text,
                rating,
                date,
                source_name,
                source_type
            FROM unified_feedback
            """,
            UNIFIED_COLUMNS,
        )

        processed_df = pd.DataFrame(columns=PROCESSED_COLUMNS)
        if _table_exists(connection, "processed_analysis"):
            processed_raw = _safe_read_sql(
                connection,
                """
                SELECT
                    id AS processed_id,
                    unified_id,
                    sentiment,
                    topic,
                    confidence,
                    inconsistency_flag,
                    status
                FROM processed_analysis
                """,
                ["processed_id"] + PROCESSED_COLUMNS,
            )
            if not processed_raw.empty:
                processed_df = (
                    processed_raw.sort_values("processed_id")
                    .drop_duplicates(subset=["unified_id"], keep="last")
                    .drop(columns=["processed_id"])
                )

        survey_df = pd.DataFrame(columns=SURVEY_COLUMNS)
        if _table_exists(connection, "survey_metrics"):
            survey_df = _safe_read_sql(
                connection,
                """
                SELECT
                    unified_id,
                    nps,
                    csat,
                    llegada
                FROM survey_metrics
                """,
                SURVEY_COLUMNS,
            )
    finally:
        connection.close()

    if unified_df.empty:
        return _empty_analysis_dataframe()

    merged = unified_df.merge(processed_df, on="unified_id", how="left")
    merged = merged.merge(survey_df, on="unified_id", how="left")
    merged = merged.sort_values("unified_id").reset_index(drop=True)

    return _sanitize_dataframe(merged)


def compute_overall_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute overall KPIs using pandas only."""
    working = _sanitize_dataframe(df)
    if working.empty:
        return {
            "sat_llegada_pct": 0.0,
            "nps": 0.0,
            "csat_pct": 0.0,
            "ces": 0.0,
            "inconsistency_rate_pct": 0.0,
        }

    survey_df = working[_source_mask(working, SOURCE_SURVEY)]
    total_survey = len(survey_df)

    sat_llegada_n = (survey_df["llegada"] >= 4).sum()
    sat_llegada_pct = _safe_pct(float(sat_llegada_n), float(total_survey))

    nps_valid = survey_df["nps"].dropna()
    promoters = ((nps_valid >= 9) & (nps_valid <= 10)).sum()
    detractors = ((nps_valid >= 0) & (nps_valid <= 6)).sum()
    promoters_pct = _safe_pct(float(promoters), float(len(nps_valid)))
    detractors_pct = _safe_pct(float(detractors), float(len(nps_valid)))
    nps_score = promoters_pct - detractors_pct

    csat_valid = survey_df["csat"].dropna()
    csat_top_box = (csat_valid >= 4).sum()
    csat_pct = _safe_pct(float(csat_top_box), float(len(csat_valid)))

    ces_value = _safe_mean(survey_df["llegada"])

    inconsistency_n = (
        working[_success_mask(working)]["inconsistency_flag"].fillna(0).eq(1).sum()
    )
    inconsistency_rate_pct = _safe_pct(float(inconsistency_n), float(len(working)))

    return {
        "sat_llegada_pct": round(sat_llegada_pct, 2),
        "nps": round(nps_score, 2),
        "csat_pct": round(csat_pct, 2),
        "ces": round(ces_value, 2),
        "inconsistency_rate_pct": round(inconsistency_rate_pct, 2),
    }


def compute_source_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare WEB vs SURVEY source KPIs.

    Columns:
    - source_type
    - total_records
    - positive_pct
    - negative_pct
    - inconsistency_rate_pct
    - average_rating
    """
    working = _sanitize_dataframe(df)
    rows: list[dict[str, Any]] = []

    for source in (SOURCE_WEB, SOURCE_SURVEY):
        source_df = working[_source_mask(working, source)]
        total_records = len(source_df)
        success_df = source_df[_success_mask(source_df)]

        positive_n = _sentiment_mask(success_df, "POSITIVO").sum()
        negative_n = _sentiment_mask(success_df, "NEGATIVO").sum()
        positive_pct = _safe_pct(float(positive_n), float(len(success_df)))
        negative_pct = _safe_pct(float(negative_n), float(len(success_df)))

        inconsistency_n = success_df["inconsistency_flag"].fillna(0).eq(1).sum()
        inconsistency_rate_pct = _safe_pct(float(inconsistency_n), float(total_records))

        rows.append(
            {
                "source_type": source,
                "total_records": int(total_records),
                "positive_pct": round(positive_pct, 2),
                "negative_pct": round(negative_pct, 2),
                "inconsistency_rate_pct": round(inconsistency_rate_pct, 2),
                "average_rating": round(_safe_mean(source_df["rating"]), 2),
            }
        )

    return pd.DataFrame(rows)


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return sentiment distribution by source for successful analysis rows."""
    working = _sanitize_dataframe(df)
    filtered = working[_success_mask(working) & working["sentiment"].notna()].copy()
    if filtered.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "count", "pct_by_source"])

    grouped = (
        filtered.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    totals = grouped.groupby("source_type")["count"].transform("sum")
    grouped["pct_by_source"] = (
        grouped["count"].astype(float).div(totals.where(totals > 0, pd.NA)) * 100.0
    ).fillna(0.0)

    grouped["pct_by_source"] = grouped["pct_by_source"].round(2)
    grouped = grouped.sort_values(
        by=["source_type", "count", "sentiment"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    return grouped


def topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return topic distribution by source for successful analysis rows."""
    working = _sanitize_dataframe(df)
    filtered = working[_success_mask(working) & working["topic"].notna()].copy()
    if filtered.empty:
        return pd.DataFrame(columns=["source_type", "topic", "count", "pct_by_source"])

    grouped = (
        filtered.groupby(["source_type", "topic"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    totals = grouped.groupby("source_type")["count"].transform("sum")
    grouped["pct_by_source"] = (
        grouped["count"].astype(float).div(totals.where(totals > 0, pd.NA)) * 100.0
    ).fillna(0.0)

    grouped["pct_by_source"] = grouped["pct_by_source"].round(2)
    grouped = grouped.sort_values(
        by=["source_type", "count", "topic"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    return grouped


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Return row volume by date and source_type."""
    working = _sanitize_dataframe(df)
    if working.empty:
        return pd.DataFrame(columns=["date", "source_type", "count"])

    volume_df = working.copy()
    volume_df["date"] = pd.to_datetime(volume_df["date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    volume_df = volume_df[volume_df["date"].notna()]
    if volume_df.empty:
        return pd.DataFrame(columns=["date", "source_type", "count"])

    result = (
        volume_df.groupby(["date", "source_type"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    result = result.sort_values(by=["date", "source_type"]).reset_index(drop=True)
    return result


def build_gap_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Build structured WEB vs SURVEY gap analysis."""
    comparison = compute_source_comparison(df)
    web_row = _source_row(comparison, SOURCE_WEB)
    survey_row = _source_row(comparison, SOURCE_SURVEY)

    gaps = {
        "total_records_web_minus_survey": int(
            web_row["total_records"] - survey_row["total_records"]
        ),
        "positive_pct_web_minus_survey": round(
            web_row["positive_pct"] - survey_row["positive_pct"], 2
        ),
        "negative_pct_web_minus_survey": round(
            web_row["negative_pct"] - survey_row["negative_pct"], 2
        ),
        "inconsistency_rate_web_minus_survey": round(
            web_row["inconsistency_rate_pct"] - survey_row["inconsistency_rate_pct"], 2
        ),
        "average_rating_web_minus_survey": round(
            web_row["average_rating"] - survey_row["average_rating"], 2
        ),
    }

    summary_parts: list[str] = []
    volume_gap = gaps["total_records_web_minus_survey"]
    if volume_gap > 0:
        summary_parts.append(f"WEB tiene mas volumen que SURVEY por {volume_gap} registros.")
    elif volume_gap < 0:
        summary_parts.append(
            f"SURVEY tiene mas volumen que WEB por {abs(volume_gap)} registros."
        )
    else:
        summary_parts.append("WEB y SURVEY tienen el mismo volumen de registros.")

    positive_gap = gaps["positive_pct_web_minus_survey"]
    if positive_gap > 0:
        summary_parts.append(f"WEB supera a SURVEY en positivos por {positive_gap:.2f} pp.")
    elif positive_gap < 0:
        summary_parts.append(
            f"SURVEY supera a WEB en positivos por {abs(positive_gap):.2f} pp."
        )
    else:
        summary_parts.append("No hay brecha de sentimiento positivo entre WEB y SURVEY.")

    return {
        "web": web_row,
        "survey": survey_row,
        "gaps": gaps,
        "summary": " ".join(summary_parts),
    }


def build_automatic_insights(df: pd.DataFrame) -> list[str]:
    """Generate deterministic automatic insights in Spanish (ASCII only)."""
    working = _sanitize_dataframe(df)
    if working.empty:
        return ["No hay datos para generar insights automaticos."]

    kpis = compute_overall_kpis(working)
    comparison = compute_source_comparison(working)
    topics = topic_distribution(working)
    volume = temporal_volume(working)

    web_row = _source_row(comparison, SOURCE_WEB)
    survey_row = _source_row(comparison, SOURCE_SURVEY)

    insights: list[str] = []
    insights.append(
        "Se analizaron "
        f"{len(working)} registros: {web_row['total_records']} WEB y "
        f"{survey_row['total_records']} SURVEY."
    )
    insights.append(
        "KPI encuesta: "
        f"sat_llegada={kpis['sat_llegada_pct']:.2f}%, "
        f"nps={kpis['nps']:.2f}, "
        f"csat={kpis['csat_pct']:.2f}%, "
        f"ces={kpis['ces']:.2f}."
    )

    if kpis["nps"] >= 50:
        insights.append("El NPS es alto y sugiere una base solida de promotores.")
    elif kpis["nps"] >= 0:
        insights.append("El NPS es positivo, pero aun existe espacio para mejora.")
    else:
        insights.append("El NPS es negativo y refleja mayor peso de detractores.")

    positive_gap = survey_row["positive_pct"] - web_row["positive_pct"]
    if positive_gap > 5:
        insights.append(
            "SURVEY muestra una percepcion mas positiva que WEB por "
            f"{positive_gap:.2f} puntos porcentuales."
        )
    elif positive_gap < -5:
        insights.append(
            "WEB muestra una percepcion mas positiva que SURVEY por "
            f"{abs(positive_gap):.2f} puntos porcentuales."
        )
    else:
        insights.append("La brecha de sentimiento positivo entre fuentes es acotada.")

    inconsistency_rate = kpis["inconsistency_rate_pct"]
    if inconsistency_rate > 0:
        insights.append(
            f"La tasa de inconsistencia global es {inconsistency_rate:.2f}% y requiere monitoreo."
        )
    else:
        insights.append("No se detectaron inconsistencias entre rating y sentimiento.")

    if not topics.empty:
        top_topic = (
            topics.sort_values(by=["count", "topic"], ascending=[False, True])
            .iloc[0]
            .to_dict()
        )
        insights.append(
            "El tema dominante es "
            f"{top_topic['topic']} con {int(top_topic['count'])} menciones."
        )

    if not volume.empty:
        latest_date = str(volume["date"].max())
        latest_total = int(volume[volume["date"] == latest_date]["count"].sum())
        insights.append(
            "La fecha mas reciente con actividad es "
            f"{latest_date} con {latest_total} registros."
        )

    return insights


def _empty_analysis_dataframe() -> pd.DataFrame:
    return pd.DataFrame(columns=ANALYSIS_COLUMNS)


def _table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    row = connection.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        LIMIT 1
        """,
        (table_name,),
    ).fetchone()
    return row is not None


def _safe_read_sql(
    connection: sqlite3.Connection,
    query: str,
    expected_columns: list[str],
) -> pd.DataFrame:
    try:
        df = pd.read_sql_query(query, connection)
        return _ensure_columns(df, expected_columns)
    except Exception:
        return pd.DataFrame(columns=expected_columns)


def _sanitize_dataframe(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None:
        return _empty_analysis_dataframe()

    working = _ensure_columns(df.copy(), ANALYSIS_COLUMNS)

    for column in NUMERIC_COLUMNS:
        working[column] = pd.to_numeric(working[column], errors="coerce")

    for column in ("text", "source_name", "sentiment", "topic", "date"):
        working[column] = working[column].map(_clean_text_or_none)

    working["source_type"] = working["source_type"].map(_clean_upper_or_none)
    working["status"] = working["status"].map(_clean_upper_or_none)

    return working[ANALYSIS_COLUMNS]


def _ensure_columns(df: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    for column in expected_columns:
        if column not in df.columns:
            df[column] = pd.NA
    return df[expected_columns]


def _clean_text_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _clean_upper_or_none(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip().upper()
    return text if text else None


def _source_mask(df: pd.DataFrame, source: str) -> pd.Series:
    return df["source_type"].fillna("").eq(source)


def _success_mask(df: pd.DataFrame) -> pd.Series:
    return df["status"].fillna("").eq(SUCCESS_STATUS)


def _sentiment_mask(df: pd.DataFrame, sentiment_upper: str) -> pd.Series:
    return df["sentiment"].fillna("").str.upper().eq(sentiment_upper)


def _safe_pct(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return (numerator / denominator) * 100.0


def _safe_mean(series: pd.Series) -> float:
    if series.empty:
        return 0.0
    mean_value = series.dropna().mean()
    if pd.isna(mean_value):
        return 0.0
    return float(mean_value)


def _source_row(comparison_df: pd.DataFrame, source: str) -> dict[str, float | int | str]:
    row = comparison_df[comparison_df["source_type"] == source]
    if row.empty:
        return {
            "source_type": source,
            "total_records": 0,
            "positive_pct": 0.0,
            "negative_pct": 0.0,
            "inconsistency_rate_pct": 0.0,
            "average_rating": 0.0,
        }
    values = row.iloc[0]
    return {
        "source_type": source,
        "total_records": int(values["total_records"]),
        "positive_pct": float(values["positive_pct"]),
        "negative_pct": float(values["negative_pct"]),
        "inconsistency_rate_pct": float(values["inconsistency_rate_pct"]),
        "average_rating": float(values["average_rating"]),
    }

