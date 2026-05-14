"""Calculo de KPIs para feedback unificado usando pandas."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = (
    "source_type",
    "nps",
    "csat",
    "llegada",
    "inconsistency_flag",
    "date",
    "sentiment",
    "topic",
    "status",
    "id",
)
SOURCE_ORDER = ("WEB", "SURVEY")
SURVEY_METRIC_KEYS = ("sat_llegada", "nps", "csat", "ces")
KPI_LABELS = {
    "volumen_feedback": "Volumen feedback",
    "sat_llegada": "Sat. Llegada (%)",
    "nps": "NPS",
    "csat": "CSAT (%)",
    "ces": "CES (1-5)",
    "tasa_inconsistencias": "Tasa inconsistencias (%)",
}


def build_kpi_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Construye resumen de KPIs globales, por fuente y volumenes por fecha."""
    prepared_df = _prepare_feedback_df(df)
    web_metrics = _compute_source_metrics(prepared_df, "WEB")
    survey_metrics = _compute_source_metrics(prepared_df, "SURVEY")
    total_metrics = _compute_total_metrics(prepared_df)
    volumes_by_date = _build_volumes_by_date(prepared_df)
    comparative_table = _assemble_comparative_table(web_metrics, survey_metrics, total_metrics)

    return {
        "global_metrics": total_metrics,
        "by_source": {
            "WEB": web_metrics,
            "SURVEY": survey_metrics,
        },
        "volumes_by_date": volumes_by_date,
        "comparative_table": comparative_table,
    }


def build_comparative_kpi_table(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve tabla comparativa WEB vs SURVEY vs TOTAL lista para visualizar."""
    summary = build_kpi_summary(df)
    table = summary["comparative_table"]
    return table.copy()


def _prepare_feedback_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    prepared_df = df.copy()
    for column in EXPECTED_COLUMNS:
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
        {
            "INTERNAL_SURVEY": "SURVEY",
            "ENCUESTA": "SURVEY",
            "REVIEW": "WEB",
            "REVIEWS": "WEB",
        }
    )

    prepared_df["status"] = (
        prepared_df["status"]
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"NAN": ""})
    )
    prepared_df["nps"] = pd.to_numeric(prepared_df["nps"], errors="coerce")
    prepared_df["csat"] = pd.to_numeric(prepared_df["csat"], errors="coerce")
    prepared_df["llegada"] = pd.to_numeric(prepared_df["llegada"], errors="coerce")
    prepared_df["inconsistency_flag"] = pd.to_numeric(
        prepared_df["inconsistency_flag"], errors="coerce"
    ).fillna(0.0)
    prepared_df["date"] = pd.to_datetime(prepared_df["date"], errors="coerce")
    return prepared_df


def _compute_source_metrics(prepared_df: pd.DataFrame, source: str) -> dict[str, Any]:
    source_df = prepared_df.loc[prepared_df["source_type"] == source]
    metrics = _base_metrics(source_df)

    if source == "WEB":
        for metric_key in SURVEY_METRIC_KEYS:
            metrics[metric_key] = np.nan
        metrics["n_nps"] = 0
        metrics["n_csat"] = 0
        metrics["n_llegada"] = 0

    return metrics


def _compute_total_metrics(prepared_df: pd.DataFrame) -> dict[str, Any]:
    all_metrics = _base_metrics(prepared_df)
    survey_df = prepared_df.loc[prepared_df["source_type"] == "SURVEY"]
    survey_metrics = _base_metrics(survey_df)

    for metric_key in SURVEY_METRIC_KEYS:
        all_metrics[metric_key] = survey_metrics[metric_key]
    all_metrics["n_nps"] = survey_metrics["n_nps"]
    all_metrics["n_csat"] = survey_metrics["n_csat"]
    all_metrics["n_llegada"] = survey_metrics["n_llegada"]
    return all_metrics


def _base_metrics(data: pd.DataFrame) -> dict[str, Any]:
    total_rows = int(len(data))
    llegada_series = data["llegada"].dropna()
    nps_series = data["nps"].dropna()
    csat_series = data["csat"].dropna()
    qualitative_df = data.loc[data["status"] == "SUCCESS"]

    sat_llegada = _safe_percent((llegada_series >= 4).sum(), len(llegada_series))
    promoters_pct = _safe_percent((nps_series >= 9).sum(), len(nps_series))
    detractors_pct = _safe_percent((nps_series <= 6).sum(), len(nps_series))
    nps_value = np.nan
    if not np.isnan(promoters_pct) and not np.isnan(detractors_pct):
        nps_value = promoters_pct - detractors_pct

    csat_value = _safe_percent((csat_series >= 4).sum(), len(csat_series))
    ces_value = float(llegada_series.mean()) if len(llegada_series) > 0 else np.nan

    inconsistency_num = int((qualitative_df["inconsistency_flag"] > 0).sum())
    inconsistency_den = int(len(qualitative_df))
    inconsistency_rate = _safe_percent(inconsistency_num, inconsistency_den)

    return {
        "volumen_feedback": total_rows,
        "sat_llegada": _round_metric(sat_llegada),
        "nps": _round_metric(nps_value),
        "csat": _round_metric(csat_value),
        "ces": _round_metric(ces_value),
        "tasa_inconsistencias": _round_metric(inconsistency_rate),
        "inconsistencias": inconsistency_num,
        "n_cualitativo_success": inconsistency_den,
        "n_nps": int(len(nps_series)),
        "n_csat": int(len(csat_series)),
        "n_llegada": int(len(llegada_series)),
    }


def _assemble_comparative_table(
    web_metrics: dict[str, Any],
    survey_metrics: dict[str, Any],
    total_metrics: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    metric_order = (
        "volumen_feedback",
        "sat_llegada",
        "nps",
        "csat",
        "ces",
        "tasa_inconsistencias",
    )
    for metric_key in metric_order:
        rows.append(
            {
                "KPI": KPI_LABELS[metric_key],
                "WEB": web_metrics.get(metric_key, np.nan),
                "SURVEY": survey_metrics.get(metric_key, np.nan),
                "TOTAL": total_metrics.get(metric_key, np.nan),
            }
        )
    return pd.DataFrame(rows, columns=["KPI", "WEB", "SURVEY", "TOTAL"])


def _build_volumes_by_date(prepared_df: pd.DataFrame) -> pd.DataFrame:
    if prepared_df.empty:
        return pd.DataFrame(columns=["date", *SOURCE_ORDER, "TOTAL"])

    dated_df = prepared_df.loc[prepared_df["date"].notna(), ["date", "source_type"]].copy()
    if dated_df.empty:
        return pd.DataFrame(columns=["date", *SOURCE_ORDER, "TOTAL"])

    dated_df["date"] = dated_df["date"].dt.date.astype(str)
    grouped = (
        dated_df.groupby(["date", "source_type"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(SOURCE_ORDER), fill_value=0)
        .reset_index()
        .sort_values("date")
    )
    grouped["TOTAL"] = grouped[list(SOURCE_ORDER)].sum(axis=1)
    return grouped


def _safe_percent(numerator: float | int, denominator: float | int) -> float:
    if denominator == 0:
        return np.nan
    return (float(numerator) / float(denominator)) * 100.0


def _round_metric(value: float) -> float:
    if np.isnan(value):
        return np.nan
    return round(float(value), 2)

