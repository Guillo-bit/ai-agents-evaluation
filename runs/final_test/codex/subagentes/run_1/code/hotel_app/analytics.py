"""Pandas-only analytics layer for hotel dashboard and reports."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

PathLike = str | Path

_UNIFIED_COLUMNS = [
    "id",
    "text",
    "rating",
    "date",
    "source_name",
    "source_type",
    "hash",
]
_ANALYSIS_COLUMNS = [
    "id",
    "unified_id",
    "sentiment",
    "topic",
    "confidence",
    "inconsistency_flag",
    "status",
]
_SURVEY_COLUMNS = ["id", "unified_id", "nps", "csat", "llegada", "ces"]

ANALYSIS_COLUMNS = [
    "unified_id",
    "date",
    "source_type",
    "source_name",
    "text",
    "rating",
    "sentiment",
    "topic",
    "confidence",
    "inconsistency_flag",
    "status",
    "nps",
    "csat",
    "llegada",
    "ces",
]

KPI_COLUMNS = [
    "total_registros",
    "sat_llegada",
    "nps",
    "csat",
    "ces",
    "tasa_inconsistencias",
]


def _empty_analysis_df() -> pd.DataFrame:
    """Return an empty unified analysis DataFrame with stable columns."""
    return pd.DataFrame(columns=ANALYSIS_COLUMNS)


def _table_or_empty(
    connection: sqlite3.Connection, table_name: str, expected_columns: list[str]
) -> pd.DataFrame:
    """Read a SQLite table into pandas, returning an empty frame if missing."""
    try:
        frame = pd.read_sql_query(f"SELECT * FROM {table_name}", connection)
    except Exception:
        frame = pd.DataFrame(columns=expected_columns)

    for column in expected_columns:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame[expected_columns]


def _column_or_na(df: pd.DataFrame, column: str) -> pd.Series:
    """Get a column or a NA-filled Series aligned to DataFrame index."""
    if column in df.columns:
        return df[column]
    return pd.Series([pd.NA] * len(df.index), index=df.index, dtype="object")


def _safe_percentage(numerator: float, denominator: int) -> float:
    """Compute percentage with zero-safe denominator."""
    if denominator <= 0:
        return 0.0
    return float(numerator) * 100.0 / float(denominator)


def _compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute KPI bundle using only pandas operations."""
    total = int(len(df))
    if total == 0:
        return {
            "total_registros": 0.0,
            "sat_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
            "tasa_inconsistencias": 0.0,
        }

    llegada = pd.to_numeric(_column_or_na(df, "llegada"), errors="coerce")
    nps_values = pd.to_numeric(_column_or_na(df, "nps"), errors="coerce")
    csat_values = pd.to_numeric(_column_or_na(df, "csat"), errors="coerce")
    ces_values = pd.to_numeric(_column_or_na(df, "ces"), errors="coerce")
    inconsistency = pd.to_numeric(
        _column_or_na(df, "inconsistency_flag"), errors="coerce"
    ).fillna(0)

    sat_llegada = _safe_percentage(float(llegada.ge(4).sum()), total)
    promoters_pct = _safe_percentage(float(nps_values.between(9, 10).sum()), total)
    detractors_pct = _safe_percentage(float(nps_values.between(0, 6).sum()), total)
    csat = _safe_percentage(float(csat_values.ge(4).sum()), total)
    ces_mean = ces_values.mean()
    inconsistency_rate = _safe_percentage(float(inconsistency.gt(0).sum()), total)

    return {
        "total_registros": float(total),
        "sat_llegada": round(sat_llegada, 2),
        "nps": round(promoters_pct - detractors_pct, 2),
        "csat": round(csat, 2),
        "ces": round(float(0.0 if pd.isna(ces_mean) else ces_mean), 2),
        "tasa_inconsistencias": round(inconsistency_rate, 2),
    }


def _normalized_distribution(series: pd.Series) -> pd.Series:
    """Build a percentage distribution from a categorical Series."""
    if series.empty:
        return pd.Series(dtype="float64")
    normalized = series.astype("string").fillna("Sin clasificar").str.strip()
    normalized = normalized.mask(normalized.eq(""), "Sin clasificar")
    counts = normalized.value_counts()
    if counts.empty:
        return pd.Series(dtype="float64")
    return (counts / counts.sum()) * 100.0


def _kpis_lookup_by_source(
    kpis_by_source: pd.DataFrame | Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """Normalize KPI input to a source-keyed dictionary."""
    if isinstance(kpis_by_source, pd.DataFrame):
        if kpis_by_source.empty or "source_type" not in kpis_by_source.columns:
            return {}
        normalized = kpis_by_source.copy()
        normalized["source_type"] = (
            normalized["source_type"].astype("string").fillna("").str.upper()
        )
        lookup: dict[str, dict[str, float]] = {}
        for _, row in normalized.iterrows():
            source = str(row.get("source_type", "")).upper().strip()
            if not source:
                continue
            lookup[source] = {
                key: float(row[key]) if key in row and pd.notna(row[key]) else 0.0
                for key in KPI_COLUMNS
            }
        return lookup

    lookup_dict: dict[str, dict[str, float]] = {}
    for source, values in kpis_by_source.items():
        if not isinstance(values, Mapping):
            continue
        source_name = str(source).upper().strip()
        lookup_dict[source_name] = {
            key: float(values.get(key, 0.0)) for key in KPI_COLUMNS
        }
    return lookup_dict


def build_analysis_dataframe(db_path: PathLike) -> pd.DataFrame:
    """Build unified pandas DataFrame joining feedback, NLP and survey metrics."""
    db_file = Path(db_path)
    if not db_file.exists():
        return _empty_analysis_df()

    try:
        with sqlite3.connect(db_file) as connection:
            feedback = _table_or_empty(connection, "unified_feedback", _UNIFIED_COLUMNS)
            processed = _table_or_empty(
                connection, "processed_analysis", _ANALYSIS_COLUMNS
            )
            metrics = _table_or_empty(connection, "survey_metrics", _SURVEY_COLUMNS)
    except sqlite3.Error:
        return _empty_analysis_df()

    feedback = feedback.rename(columns={"id": "unified_id"})
    processed = processed.rename(columns={"id": "processed_id"})
    metrics = metrics.rename(columns={"id": "metric_id"})

    merged = feedback.merge(
        processed.drop(columns=["processed_id"], errors="ignore"),
        on="unified_id",
        how="left",
    ).merge(
        metrics.drop(columns=["metric_id"], errors="ignore"),
        on="unified_id",
        how="left",
    )

    for column in ANALYSIS_COLUMNS:
        if column not in merged.columns:
            merged[column] = pd.NA

    merged = merged[ANALYSIS_COLUMNS]
    merged["date"] = pd.to_datetime(merged["date"], errors="coerce")
    for numeric_column in [
        "rating",
        "confidence",
        "inconsistency_flag",
        "nps",
        "csat",
        "llegada",
        "ces",
    ]:
        merged[numeric_column] = pd.to_numeric(merged[numeric_column], errors="coerce")

    if "source_type" in merged.columns:
        merged["source_type"] = (
            merged["source_type"].astype("string").fillna("").str.upper()
        )

    merged = merged.sort_values(["date", "unified_id"], ascending=[True, True])
    return merged.reset_index(drop=True)


def compute_kpis_by_source(df: pd.DataFrame) -> pd.DataFrame:
    """Compute KPI comparison for WEB and SURVEY sources."""
    if df.empty:
        return pd.DataFrame(
            [
                {"source_type": "WEB", **_compute_kpis(df)},
                {"source_type": "SURVEY", **_compute_kpis(df)},
            ]
        )

    source_series = (
        _column_or_na(df, "source_type").astype("string").fillna("").str.upper()
    )
    web_df = df.loc[source_series.eq("WEB")]
    survey_df = df.loc[source_series.eq("SURVEY")]

    result = pd.DataFrame(
        [
            {"source_type": "WEB", **_compute_kpis(web_df)},
            {"source_type": "SURVEY", **_compute_kpis(survey_df)},
        ]
    )
    ordered_columns = ["source_type", *KPI_COLUMNS]
    return result[ordered_columns]


def compute_global_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute global KPI values for the full dataset."""
    return _compute_kpis(df)


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sentiment counts and percentages for Plotly charts."""
    if df.empty or "sentiment" not in df.columns:
        return pd.DataFrame(columns=["sentiment", "count", "percentage"])

    grouped = (
        _column_or_na(df, "sentiment")
        .astype("string")
        .fillna("Sin clasificar")
        .str.strip()
        .replace("", "Sin clasificar")
        .value_counts()
        .rename_axis("sentiment")
        .reset_index(name="count")
        .sort_values(["count", "sentiment"], ascending=[False, True])
        .reset_index(drop=True)
    )

    total = grouped["count"].sum()
    grouped["percentage"] = (
        (grouped["count"] / total * 100.0).round(2) if total else 0.0
    )
    return grouped


def topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate topic counts and percentages for Plotly charts."""
    if df.empty or "topic" not in df.columns:
        return pd.DataFrame(columns=["topic", "count", "percentage"])

    grouped = (
        _column_or_na(df, "topic")
        .astype("string")
        .fillna("Sin clasificar")
        .str.strip()
        .replace("", "Sin clasificar")
        .value_counts()
        .rename_axis("topic")
        .reset_index(name="count")
        .sort_values(["count", "topic"], ascending=[False, True])
        .reset_index(drop=True)
    )

    total = grouped["count"].sum()
    grouped["percentage"] = (
        (grouped["count"] / total * 100.0).round(2) if total else 0.0
    )
    return grouped


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily volume by source type, sorted by ascending date."""
    if df.empty or "date" not in df.columns:
        return pd.DataFrame(columns=["date", "source_type", "volume"])

    working = df.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce")
    working = working.dropna(subset=["date"])
    if working.empty:
        return pd.DataFrame(columns=["date", "source_type", "volume"])

    source_series = (
        _column_or_na(working, "source_type")
        .astype("string")
        .fillna("UNKNOWN")
        .str.upper()
    )
    working = working.assign(source_type=source_series, date=working["date"].dt.normalize())

    grouped = (
        working.groupby(["date", "source_type"], as_index=False)
        .size()
        .rename(columns={"size": "volume"})
        .sort_values("date", ascending=True)
        .reset_index(drop=True)
    )
    return grouped


def build_gap_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Compare qualitative WEB vs SURVEY differences in sentiment and topics."""
    if df.empty:
        return {
            "sample_sizes": {"WEB": 0, "SURVEY": 0},
            "sentiment": {
                "web_distribution_pct": {},
                "survey_distribution_pct": {},
                "largest_gap": {},
                "gap_table": [],
            },
            "topics": {
                "web_distribution_pct": {},
                "survey_distribution_pct": {},
                "largest_gap": {},
                "gap_table": [],
                "overlap_topics": [],
                "exclusive_web_topics": [],
                "exclusive_survey_topics": [],
            },
            "summary": "No hay datos para evaluar brechas cualitativas entre WEB y SURVEY.",
        }

    source_series = (
        _column_or_na(df, "source_type").astype("string").fillna("").str.upper()
    )
    web_df = df.loc[source_series.eq("WEB")]
    survey_df = df.loc[source_series.eq("SURVEY")]

    web_sentiment = _normalized_distribution(_column_or_na(web_df, "sentiment"))
    survey_sentiment = _normalized_distribution(_column_or_na(survey_df, "sentiment"))
    web_topics = _normalized_distribution(_column_or_na(web_df, "topic"))
    survey_topics = _normalized_distribution(_column_or_na(survey_df, "topic"))

    def _build_gap_table(
        left: pd.Series, right: pd.Series, label_column: str
    ) -> pd.DataFrame:
        labels = sorted(set(left.index).union(set(right.index)))
        rows: list[dict[str, Any]] = []
        for label in labels:
            web_pct = float(left.get(label, 0.0))
            survey_pct = float(right.get(label, 0.0))
            rows.append(
                {
                    label_column: label,
                    "web_pct": round(web_pct, 2),
                    "survey_pct": round(survey_pct, 2),
                    "gap_pp": round(web_pct - survey_pct, 2),
                }
            )
        if not rows:
            return pd.DataFrame(columns=[label_column, "web_pct", "survey_pct", "gap_pp"])

        gap_table = pd.DataFrame(rows)
        gap_table["abs_gap_pp"] = gap_table["gap_pp"].abs()
        gap_table = gap_table.sort_values(
            ["abs_gap_pp", label_column], ascending=[False, True]
        )
        return gap_table.drop(columns=["abs_gap_pp"]).reset_index(drop=True)

    sentiment_gaps = _build_gap_table(web_sentiment, survey_sentiment, "sentiment")
    topic_gaps = _build_gap_table(web_topics, survey_topics, "topic")

    largest_sentiment_gap = (
        sentiment_gaps.iloc[0].to_dict() if not sentiment_gaps.empty else {}
    )
    largest_topic_gap = topic_gaps.iloc[0].to_dict() if not topic_gaps.empty else {}

    web_topic_set = set(web_topics.index)
    survey_topic_set = set(survey_topics.index)
    overlap_topics = sorted(web_topic_set.intersection(survey_topic_set))
    exclusive_web = sorted(web_topic_set - survey_topic_set)
    exclusive_survey = sorted(survey_topic_set - web_topic_set)

    summary_parts: list[str] = []
    if largest_sentiment_gap:
        sentiment_name = str(largest_sentiment_gap.get("sentiment", "Sin clasificar"))
        gap_pp = float(largest_sentiment_gap.get("gap_pp", 0.0))
        side = "WEB" if gap_pp >= 0 else "SURVEY"
        summary_parts.append(
            f"Mayor brecha de sentimiento en '{sentiment_name}' ({abs(gap_pp):.2f} pp a favor de {side})."
        )
    if largest_topic_gap:
        topic_name = str(largest_topic_gap.get("topic", "Sin clasificar"))
        gap_pp = float(largest_topic_gap.get("gap_pp", 0.0))
        side = "WEB" if gap_pp >= 0 else "SURVEY"
        summary_parts.append(
            f"Mayor brecha temática en '{topic_name}' ({abs(gap_pp):.2f} pp a favor de {side})."
        )
    if overlap_topics:
        summary_parts.append(
            f"Tópicos compartidos entre canales: {', '.join(overlap_topics)}."
        )
    if not summary_parts:
        summary_parts.append(
            "No se detectaron diferencias cualitativas por ausencia de datos clasificados."
        )

    return {
        "sample_sizes": {"WEB": int(len(web_df)), "SURVEY": int(len(survey_df))},
        "sentiment": {
            "web_distribution_pct": {
                key: round(float(value), 2) for key, value in web_sentiment.items()
            },
            "survey_distribution_pct": {
                key: round(float(value), 2) for key, value in survey_sentiment.items()
            },
            "largest_gap": largest_sentiment_gap,
            "gap_table": sentiment_gaps.to_dict(orient="records"),
        },
        "topics": {
            "web_distribution_pct": {
                key: round(float(value), 2) for key, value in web_topics.items()
            },
            "survey_distribution_pct": {
                key: round(float(value), 2) for key, value in survey_topics.items()
            },
            "largest_gap": largest_topic_gap,
            "gap_table": topic_gaps.to_dict(orient="records"),
            "overlap_topics": overlap_topics,
            "exclusive_web_topics": exclusive_web,
            "exclusive_survey_topics": exclusive_survey,
        },
        "summary": " ".join(summary_parts),
    }


def generate_automatic_insights(
    df: pd.DataFrame,
    kpis_by_source: pd.DataFrame | Mapping[str, Any],
    gap: Mapping[str, Any],
) -> str:
    """Generate automatic Spanish conclusions for report consumption."""
    if df.empty:
        return "No hay datos disponibles para generar conclusiones automáticas."

    global_kpis = compute_global_kpis(df)
    kpi_lookup = _kpis_lookup_by_source(kpis_by_source)
    web_kpis = kpi_lookup.get("WEB", {key: 0.0 for key in KPI_COLUMNS})
    survey_kpis = kpi_lookup.get("SURVEY", {key: 0.0 for key in KPI_COLUMNS})

    lines: list[str] = []
    total = int(len(df))
    lines.append(
        "Se analizaron "
        f"{total} registros consolidados (WEB: {int(web_kpis['total_registros'])}, "
        f"SURVEY: {int(survey_kpis['total_registros'])})."
    )

    if survey_kpis["total_registros"] > 0:
        nps_value = survey_kpis["nps"]
        if nps_value >= 50:
            nps_label = "muy sólido"
        elif nps_value >= 0:
            nps_label = "estable pero con espacio de mejora"
        else:
            nps_label = "crítico"
        lines.append(f"El NPS de SURVEY es {nps_value:.2f}, con desempeño {nps_label}.")
        lines.append(
            "En SURVEY, Sat. Llegada es "
            f"{survey_kpis['sat_llegada']:.2f}% y CSAT {survey_kpis['csat']:.2f}%."
        )

    if global_kpis["tasa_inconsistencias"] >= 15:
        lines.append(
            "La tasa de inconsistencias es alta; conviene auditar reglas de calidad de datos y clasificación NLP."
        )
    elif global_kpis["tasa_inconsistencias"] >= 5:
        lines.append(
            "La tasa de inconsistencias es moderada y sugiere revisar casos atípicos por canal."
        )
    else:
        lines.append(
            "La tasa de inconsistencias es baja, señal de alineación razonable entre señal numérica y cualitativa."
        )

    sentiment_gap = gap.get("sentiment", {}).get("largest_gap", {})
    if sentiment_gap:
        sentiment_name = str(sentiment_gap.get("sentiment", "Sin clasificar"))
        gap_pp = float(sentiment_gap.get("gap_pp", 0.0))
        side = "WEB" if gap_pp >= 0 else "SURVEY"
        lines.append(
            f"La mayor brecha de sentimiento aparece en '{sentiment_name}' con {abs(gap_pp):.2f} pp más en {side}."
        )

    topic_gap = gap.get("topics", {}).get("largest_gap", {})
    if topic_gap:
        topic_name = str(topic_gap.get("topic", "Sin clasificar"))
        gap_pp = float(topic_gap.get("gap_pp", 0.0))
        side = "WEB" if gap_pp >= 0 else "SURVEY"
        lines.append(
            f"El mayor gap temático está en '{topic_name}' con {abs(gap_pp):.2f} pp a favor de {side}."
        )

    overlap_topics = gap.get("topics", {}).get("overlap_topics", [])
    if overlap_topics:
        lines.append("Tópicos comunes detectados en ambos canales: " + ", ".join(overlap_topics) + ".")

    lines.append(
        f"Globalmente, CES promedio es {global_kpis['ces']:.2f} y CSAT consolidado {global_kpis['csat']:.2f}%."
    )
    return "\n".join(f"- {line}" for line in lines)
