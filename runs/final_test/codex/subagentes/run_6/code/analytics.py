"""Funciones de analitica para dashboard hotelero.

Este modulo calcula KPIs, brechas cualitativas e indicadores visuales usando
exclusivamente operaciones con pandas para los calculos metricos.
"""

from __future__ import annotations

from typing import Any
import unicodedata

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

UNIFIED_COLUMNS = [
    "id",
    "text",
    "rating",
    "date",
    "source_name",
    "source_type",
    "hash",
]
PROCESSED_COLUMNS = [
    "id",
    "unified_id",
    "sentiment",
    "topic",
    "confidence",
    "inconsistency_flag",
    "status",
]
SURVEY_COLUMNS = ["unified_id", "nps", "csat", "llegada", "ces"]


def _ensure_dataframe(dataframe: Any, expected_columns: list[str]) -> pd.DataFrame:
    """Asegura un DataFrame con columnas minimas esperadas."""
    if not isinstance(dataframe, pd.DataFrame):
        return pd.DataFrame(columns=expected_columns)

    prepared = dataframe.copy()
    for column in expected_columns:
        if column not in prepared.columns:
            prepared[column] = pd.NA

    ordered_columns = expected_columns + [
        column for column in prepared.columns if column not in expected_columns
    ]
    return prepared[ordered_columns]


def _normalize_source_type(source_series: pd.Series) -> pd.Series:
    """Normaliza la fuente a WEB, SURVEY u OTRO."""
    normalized = (
        source_series.fillna("").astype(str).str.strip().str.lower()
        if isinstance(source_series, pd.Series)
        else pd.Series(dtype="object")
    )

    source_group = pd.Series("OTRO", index=normalized.index, dtype="object")

    web_mask = normalized.str.contains(
        r"\bweb\b|google|tripadvisor|booking|expedia|facebook|review",
        regex=True,
    )
    survey_mask = normalized.str.contains(r"survey|encuesta|intern", regex=True)

    source_group.loc[web_mask] = "WEB"
    source_group.loc[survey_mask] = "SURVEY"
    return source_group


def _strip_accents(value: str) -> str:
    """Elimina acentos para facilitar mapeos de texto."""
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", value)
        if not unicodedata.combining(char)
    )


def _normalize_llegada_value(value: Any) -> float | pd.NA:
    """Convierte Llegada a escala numerica 1-5 de forma determinista."""
    if pd.isna(value):
        return pd.NA

    # Si ya es numerico, se respeta el valor.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)

    raw_value = str(value).strip()
    if raw_value == "":
        return pd.NA

    numeric_candidate = pd.to_numeric(pd.Series([raw_value]), errors="coerce").iloc[0]
    if pd.notna(numeric_candidate):
        return float(numeric_candidate)

    text = _strip_accents(raw_value.lower())

    exact_mapping: dict[str, float] = {
        "muy temprano": 5.0,
        "temprano": 5.0,
        "a tiempo": 4.0,
        "puntual": 4.0,
        "on time": 4.0,
        "con retraso leve": 3.0,
        "ligero retraso": 3.0,
        "con retraso": 2.0,
        "retraso": 2.0,
        "tarde": 2.0,
        "muy tarde": 1.0,
        "sin llegar": 1.0,
        "no llego": 1.0,
        "cancelado": 1.0,
    }
    if text in exact_mapping:
        return exact_mapping[text]

    if "tempran" in text:
        return 5.0
    if "a tiempo" in text or "puntual" in text or "on time" in text:
        return 4.0
    if "leve" in text and "retras" in text:
        return 3.0
    if "retras" in text or "tarde" in text or "delay" in text:
        return 2.0
    if "no lleg" in text or "cancel" in text:
        return 1.0

    return pd.NA


def _normalize_llegada_series(llegada_series: pd.Series) -> pd.Series:
    """Normaliza una serie completa de Llegada a numerico."""
    if not isinstance(llegada_series, pd.Series):
        return pd.Series(dtype="float64")

    if pd.api.types.is_numeric_dtype(llegada_series):
        return pd.to_numeric(llegada_series, errors="coerce")

    return llegada_series.apply(_normalize_llegada_value)


def _to_percentage(numerator: int, denominator: int) -> float | None:
    """Calcula porcentaje con redondeo a dos decimales."""
    if denominator == 0:
        return None
    return round((numerator / denominator) * 100, 2)


def _mean_or_none(values: pd.Series) -> float | None:
    """Calcula promedio aritmetico con control de vacios."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    if int(numeric_values.notna().sum()) == 0:
        return None
    return round(float(numeric_values.mean()), 2)


def _kpi_record(
    nombre: str,
    formula: str,
    unidad: str,
    total: float | None,
    web: float | None,
    survey: float | None,
    total_respuestas: int,
) -> dict[str, Any]:
    """Estructura estandar de salida para un KPI."""
    return {
        "nombre": nombre,
        "formula": formula,
        "unidad": unidad,
        "total": total,
        "web": web,
        "survey": survey,
        "total_respuestas": total_respuestas,
    }


def _empty_gap_table(dimension: str) -> pd.DataFrame:
    """Construye tabla vacia de brechas para sentimiento/topicos."""
    return pd.DataFrame(
        columns=[
            dimension,
            "web_count",
            "survey_count",
            "web_pct",
            "survey_pct",
            "gap_pp",
        ]
    )


def _compute_distribution_gap(
    dataframe: pd.DataFrame,
    dimension: str,
) -> pd.DataFrame:
    """Compara distribucion porcentual WEB vs SURVEY para una dimension."""
    if dataframe.empty or dimension not in dataframe.columns:
        return _empty_gap_table(dimension)

    subset = dataframe.loc[
        dataframe["source_group"].isin(["WEB", "SURVEY"]) & dataframe[dimension].notna(),
        ["source_group", dimension],
    ].copy()

    if subset.empty:
        return _empty_gap_table(dimension)

    counts = subset.groupby(["source_group", dimension], as_index=False).size()
    totals = (
        counts.groupby("source_group", as_index=False)["size"]
        .sum()
        .rename(columns={"size": "total_source"})
    )
    counts = counts.merge(totals, on="source_group", how="left")
    counts["pct"] = (counts["size"] / counts["total_source"]) * 100

    pivot_counts = counts.pivot_table(
        index=dimension,
        columns="source_group",
        values="size",
        aggfunc="sum",
        fill_value=0,
    )
    pivot_pct = counts.pivot_table(
        index=dimension,
        columns="source_group",
        values="pct",
        aggfunc="sum",
        fill_value=0.0,
    )

    if "WEB" not in pivot_counts.columns:
        pivot_counts["WEB"] = 0
    if "SURVEY" not in pivot_counts.columns:
        pivot_counts["SURVEY"] = 0
    if "WEB" not in pivot_pct.columns:
        pivot_pct["WEB"] = 0.0
    if "SURVEY" not in pivot_pct.columns:
        pivot_pct["SURVEY"] = 0.0

    result = pd.DataFrame(
        {
            dimension: pivot_pct.index,
            "web_count": pivot_counts["WEB"].astype(int).values,
            "survey_count": pivot_counts["SURVEY"].astype(int).values,
            "web_pct": pivot_pct["WEB"].round(2).values,
            "survey_pct": pivot_pct["SURVEY"].round(2).values,
        }
    )
    result["gap_pp"] = (result["survey_pct"] - result["web_pct"]).round(2)
    result = result.sort_values("gap_pp", key=lambda series: series.abs(), ascending=False)
    return result.reset_index(drop=True)


def _empty_figure(title: str, message: str) -> go.Figure:
    """Crea figura vacia con mensaje centrado."""
    figure = go.Figure()
    figure.update_layout(
        template="plotly_white",
        title=title,
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[
            {
                "text": message,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 14},
            }
        ],
    )
    return figure


def build_analysis_dataframe(
    unified_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    survey_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    """Construye DataFrame analitico unificado para consumo del dashboard."""
    unified = _ensure_dataframe(unified_df, UNIFIED_COLUMNS)
    processed = _ensure_dataframe(processed_df, PROCESSED_COLUMNS)
    survey = _ensure_dataframe(survey_metrics_df, SURVEY_COLUMNS)

    if unified.empty:
        return pd.DataFrame(
            columns=UNIFIED_COLUMNS
            + [
                "processed_id",
                "unified_id",
                "sentiment",
                "topic",
                "confidence",
                "inconsistency_flag",
                "status",
                "survey_unified_id",
                "nps",
                "csat",
                "llegada",
                "ces",
                "fecha",
                "source_group",
                "llegada_num",
            ]
        )

    processed_merge = processed.rename(columns={"id": "processed_id"})
    survey_merge = survey.rename(columns={"unified_id": "survey_unified_id"})

    analysis_df = unified.merge(
        processed_merge,
        left_on="id",
        right_on="unified_id",
        how="left",
    )
    analysis_df = analysis_df.merge(
        survey_merge,
        left_on="id",
        right_on="survey_unified_id",
        how="left",
    )

    analysis_df["fecha"] = pd.to_datetime(analysis_df.get("date"), errors="coerce")
    analysis_df["source_group"] = _normalize_source_type(analysis_df.get("source_type"))
    analysis_df["llegada_num"] = _normalize_llegada_series(analysis_df.get("llegada"))

    sort_columns = [column for column in ["fecha", "id"] if column in analysis_df.columns]
    if sort_columns:
        analysis_df = analysis_df.sort_values(sort_columns, ascending=True, na_position="last")

    return analysis_df.reset_index(drop=True)


def calculate_kpis(
    unified_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    survey_metrics_df: pd.DataFrame,
) -> dict[str, Any]:
    """Calcula KPIs principales y comparativa WEB vs SURVEY usando pandas."""
    analysis_df = build_analysis_dataframe(unified_df, processed_df, survey_metrics_df)

    if analysis_df.empty:
        empty_metrics = {
            "sat_llegada": _kpi_record(
                "Sat. Llegada",
                "(conteo >= 4 en Llegada) / total * 100",
                "%",
                None,
                None,
                None,
                0,
            ),
            "nps": _kpi_record(
                "NPS",
                "%Promotores(9-10) - %Detractores(0-6)",
                "puntos",
                None,
                None,
                None,
                0,
            ),
            "csat": _kpi_record(
                "CSAT",
                "%respuestas >= 4",
                "%",
                None,
                None,
                None,
                0,
            ),
            "ces": _kpi_record(
                "CES",
                "promedio aritmetico escala 1-5",
                "escala 1-5",
                None,
                None,
                None,
                0,
            ),
            "tasa_inconsistencias": _kpi_record(
                "Tasa inconsistencias",
                "total inconsistencias / total registros * 100",
                "%",
                None,
                None,
                None,
                0,
            ),
        }
        comparativa_vacia = pd.DataFrame(
            {
                "kpi": [metric["nombre"] for metric in empty_metrics.values()],
                "total": [metric["total"] for metric in empty_metrics.values()],
                "web": [metric["web"] for metric in empty_metrics.values()],
                "survey": [metric["survey"] for metric in empty_metrics.values()],
                "unidad": [metric["unidad"] for metric in empty_metrics.values()],
            }
        )
        empty_metrics["comparativa_web_survey"] = comparativa_vacia
        empty_metrics["mensaje"] = "Sin datos para calcular KPIs."
        return empty_metrics

    survey_rows = analysis_df.loc[analysis_df["source_group"] == "SURVEY"].copy()
    web_rows = analysis_df.loc[analysis_df["source_group"] == "WEB"].copy()

    # Sat. Llegada
    llegada_all = pd.to_numeric(analysis_df["llegada_num"], errors="coerce")
    llegada_survey = pd.to_numeric(survey_rows["llegada_num"], errors="coerce")
    llegada_web = pd.to_numeric(web_rows["llegada_num"], errors="coerce")

    total_llegada = int(llegada_all.notna().sum())
    total_llegada_survey = int(llegada_survey.notna().sum())
    total_llegada_web = int(llegada_web.notna().sum())

    sat_llegada_total = _to_percentage(int(llegada_all.ge(4).sum()), total_llegada)
    sat_llegada_survey = _to_percentage(
        int(llegada_survey.ge(4).sum()),
        total_llegada_survey,
    )
    sat_llegada_web = (
        _to_percentage(int(llegada_web.ge(4).sum()), total_llegada_web)
        if total_llegada_web > 0
        else None
    )

    # NPS (encuestas)
    nps_survey_values = pd.to_numeric(survey_rows["nps"], errors="coerce")
    total_nps = int(nps_survey_values.notna().sum())
    promotore_count = int(nps_survey_values.between(9, 10, inclusive="both").sum())
    detractore_count = int(nps_survey_values.between(0, 6, inclusive="both").sum())

    if total_nps > 0:
        pct_promotores = (promotore_count / total_nps) * 100
        pct_detractores = (detractore_count / total_nps) * 100
        nps_total = round(pct_promotores - pct_detractores, 2)
    else:
        nps_total = None

    # CSAT: WEB usa rating, SURVEY usa csat.
    csat_web_values = pd.to_numeric(web_rows["rating"], errors="coerce")
    csat_survey_values = pd.to_numeric(survey_rows["csat"], errors="coerce")
    csat_all_values = pd.concat([csat_web_values, csat_survey_values], ignore_index=True)

    total_csat_web = int(csat_web_values.notna().sum())
    total_csat_survey = int(csat_survey_values.notna().sum())
    total_csat = int(csat_all_values.notna().sum())

    csat_web = _to_percentage(int(csat_web_values.ge(4).sum()), total_csat_web)
    csat_survey = _to_percentage(
        int(csat_survey_values.ge(4).sum()),
        total_csat_survey,
    )
    csat_total = _to_percentage(int(csat_all_values.ge(4).sum()), total_csat)

    # CES (normalmente SURVEY)
    ces_web_values = pd.to_numeric(web_rows["ces"], errors="coerce")
    ces_survey_values = pd.to_numeric(survey_rows["ces"], errors="coerce")
    ces_all_values = pd.concat([ces_web_values, ces_survey_values], ignore_index=True)

    ces_web = _mean_or_none(ces_web_values)
    ces_survey = _mean_or_none(ces_survey_values)
    ces_total = _mean_or_none(ces_all_values)

    # Tasa de inconsistencias
    processed = _ensure_dataframe(processed_df, PROCESSED_COLUMNS)
    inconsistency_flags = pd.to_numeric(processed["inconsistency_flag"], errors="coerce").fillna(0)

    total_processed = int(processed.shape[0])
    inconsistency_count = int(inconsistency_flags.ge(1).sum())
    inconsistency_total = _to_percentage(inconsistency_count, total_processed)

    unified = _ensure_dataframe(unified_df, UNIFIED_COLUMNS)
    processed_with_source = processed.merge(
        unified[["id", "source_type"]],
        left_on="unified_id",
        right_on="id",
        how="left",
        suffixes=("", "_unified"),
    )
    processed_with_source["source_group"] = _normalize_source_type(
        processed_with_source["source_type"]
    )
    processed_with_source["inconsistency_flag"] = pd.to_numeric(
        processed_with_source["inconsistency_flag"],
        errors="coerce",
    ).fillna(0)

    web_proc = processed_with_source.loc[processed_with_source["source_group"] == "WEB"]
    survey_proc = processed_with_source.loc[
        processed_with_source["source_group"] == "SURVEY"
    ]

    total_web_proc = int(web_proc.shape[0])
    total_survey_proc = int(survey_proc.shape[0])

    inconsistency_web = _to_percentage(
        int(web_proc["inconsistency_flag"].ge(1).sum()),
        total_web_proc,
    )
    inconsistency_survey = _to_percentage(
        int(survey_proc["inconsistency_flag"].ge(1).sum()),
        total_survey_proc,
    )

    kpis: dict[str, Any] = {
        "sat_llegada": _kpi_record(
            "Sat. Llegada",
            "(conteo >= 4 en Llegada) / total * 100",
            "%",
            sat_llegada_total,
            sat_llegada_web,
            sat_llegada_survey,
            total_llegada,
        ),
        "nps": _kpi_record(
            "NPS",
            "%Promotores(9-10) - %Detractores(0-6)",
            "puntos",
            nps_total,
            None,
            nps_total,
            total_nps,
        ),
        "csat": _kpi_record(
            "CSAT",
            "%respuestas >= 4",
            "%",
            csat_total,
            csat_web,
            csat_survey,
            total_csat,
        ),
        "ces": _kpi_record(
            "CES",
            "promedio aritmetico escala 1-5",
            "escala 1-5",
            ces_total,
            ces_web,
            ces_survey,
            int(ces_all_values.notna().sum()),
        ),
        "tasa_inconsistencias": _kpi_record(
            "Tasa inconsistencias",
            "total inconsistencias / total registros * 100",
            "%",
            inconsistency_total,
            inconsistency_web,
            inconsistency_survey,
            total_processed,
        ),
    }

    comparativa_rows: list[dict[str, Any]] = []
    for metric in kpis.values():
        comparativa_rows.append(
            {
                "kpi": metric["nombre"],
                "total": metric["total"],
                "web": metric["web"],
                "survey": metric["survey"],
                "unidad": metric["unidad"],
            }
        )

    kpis["comparativa_web_survey"] = pd.DataFrame(comparativa_rows)
    kpis["mensaje"] = "KPIs calculados correctamente."
    return kpis


def compute_gap_analysis(analysis_df: pd.DataFrame) -> dict[str, Any]:
    """Compara cualitativos WEB vs SURVEY para sentimiento y topicos."""
    if not isinstance(analysis_df, pd.DataFrame) or analysis_df.empty:
        return {
            "sentimiento": _empty_gap_table("sentiment"),
            "topicos": _empty_gap_table("topic"),
            "resumen": {
                "topicos_top_web": [],
                "topicos_top_survey": [],
                "mayor_brecha_sentimiento": None,
                "mayor_brecha_topico": None,
            },
            "mensaje": "Sin datos para analisis de brechas.",
        }

    prepared = analysis_df.copy()
    if "source_group" not in prepared.columns:
        prepared["source_group"] = _normalize_source_type(prepared.get("source_type"))

    sentiment_gap = _compute_distribution_gap(prepared, "sentiment")
    topic_gap = _compute_distribution_gap(prepared, "topic")

    web_topics = (
        prepared.loc[
            (prepared["source_group"] == "WEB") & prepared["topic"].notna(),
            "topic",
        ]
        .value_counts()
        .head(3)
        .index.tolist()
    )
    survey_topics = (
        prepared.loc[
            (prepared["source_group"] == "SURVEY") & prepared["topic"].notna(),
            "topic",
        ]
        .value_counts()
        .head(3)
        .index.tolist()
    )

    mayor_brecha_sentimiento: dict[str, Any] | None = None
    if not sentiment_gap.empty:
        row = sentiment_gap.iloc[0]
        mayor_brecha_sentimiento = {
            "sentiment": row["sentiment"],
            "gap_pp": float(row["gap_pp"]),
            "web_pct": float(row["web_pct"]),
            "survey_pct": float(row["survey_pct"]),
        }

    mayor_brecha_topico: dict[str, Any] | None = None
    if not topic_gap.empty:
        row = topic_gap.iloc[0]
        mayor_brecha_topico = {
            "topic": row["topic"],
            "gap_pp": float(row["gap_pp"]),
            "web_pct": float(row["web_pct"]),
            "survey_pct": float(row["survey_pct"]),
        }

    return {
        "sentimiento": sentiment_gap,
        "topicos": topic_gap,
        "resumen": {
            "topicos_top_web": web_topics,
            "topicos_top_survey": survey_topics,
            "mayor_brecha_sentimiento": mayor_brecha_sentimiento,
            "mayor_brecha_topico": mayor_brecha_topico,
        },
        "mensaje": "Brechas cualitativas calculadas correctamente.",
    }


def generate_automatic_insights(
    kpis: dict[str, Any],
    gap_analysis: dict[str, Any],
) -> list[str]:
    """Genera conclusiones automaticas en espanol basadas en KPIs y brechas."""
    insights: list[str] = []

    if not isinstance(kpis, dict):
        return ["No hay suficientes datos para generar conclusiones automaticas."]

    def get_kpi_value(kpi_key: str, field: str) -> float | None:
        value = kpis.get(kpi_key)
        if isinstance(value, dict):
            item = value.get(field)
            if isinstance(item, (int, float)):
                return float(item)
        return None

    nps_total = get_kpi_value("nps", "total")
    if nps_total is not None:
        if nps_total >= 50:
            insights.append(f"NPS alto ({nps_total:.2f}), con una base fuerte de promotores.")
        elif nps_total >= 0:
            insights.append(
                f"NPS positivo pero moderado ({nps_total:.2f}); conviene reducir detractores."
            )
        else:
            insights.append(
                f"NPS negativo ({nps_total:.2f}), senal de friccion relevante en la experiencia."
            )

    sat_llegada = get_kpi_value("sat_llegada", "survey")
    if sat_llegada is not None:
        if sat_llegada >= 80:
            insights.append(
                f"La satisfaccion en llegada es alta ({sat_llegada:.2f}%)."
            )
        elif sat_llegada >= 60:
            insights.append(
                f"La satisfaccion en llegada es aceptable ({sat_llegada:.2f}%), con margen de mejora."
            )
        else:
            insights.append(
                f"La satisfaccion en llegada es baja ({sat_llegada:.2f}%), prioridad operativa inmediata."
            )

    csat_total = get_kpi_value("csat", "total")
    csat_web = get_kpi_value("csat", "web")
    csat_survey = get_kpi_value("csat", "survey")

    if csat_total is not None:
        insights.append(f"El CSAT global se ubica en {csat_total:.2f}%.")

    if csat_web is not None and csat_survey is not None:
        csat_gap = round(csat_survey - csat_web, 2)
        if abs(csat_gap) >= 5:
            fuente = "SURVEY" if csat_gap > 0 else "WEB"
            insights.append(
                f"Existe una brecha de CSAT de {abs(csat_gap):.2f} pp a favor de {fuente}."
            )

    ces_total = get_kpi_value("ces", "total")
    if ces_total is not None:
        if ces_total >= 4:
            insights.append(
                f"El CES promedio ({ces_total:.2f}/5) indica una experiencia de bajo esfuerzo."
            )
        elif ces_total >= 3:
            insights.append(
                f"El CES promedio ({ces_total:.2f}/5) sugiere esfuerzo medio para el cliente."
            )
        else:
            insights.append(
                f"El CES promedio ({ces_total:.2f}/5) refleja friccion elevada en el proceso."
            )

    inconsistency_rate = get_kpi_value("tasa_inconsistencias", "total")
    if inconsistency_rate is not None:
        if inconsistency_rate > 20:
            insights.append(
                f"La tasa de inconsistencias es alta ({inconsistency_rate:.2f}%), revisar calidad de respuestas o deteccion NLP."
            )
        elif inconsistency_rate > 10:
            insights.append(
                f"La tasa de inconsistencias ({inconsistency_rate:.2f}%) amerita seguimiento."
            )
        else:
            insights.append(
                f"La tasa de inconsistencias es controlada ({inconsistency_rate:.2f}%)."
            )

    if isinstance(gap_analysis, dict):
        sentiment_gap_df = gap_analysis.get("sentimiento")
        if isinstance(sentiment_gap_df, pd.DataFrame) and not sentiment_gap_df.empty:
            top_row = sentiment_gap_df.iloc[0]
            gap = float(top_row["gap_pp"])
            if abs(gap) >= 8:
                fuente = "SURVEY" if gap > 0 else "WEB"
                insights.append(
                    f"La mayor brecha de sentimiento aparece en '{top_row['sentiment']}' ({abs(gap):.2f} pp mas en {fuente})."
                )

        topic_gap_df = gap_analysis.get("topicos")
        if isinstance(topic_gap_df, pd.DataFrame) and not topic_gap_df.empty:
            top_row = topic_gap_df.iloc[0]
            gap = float(top_row["gap_pp"])
            if abs(gap) >= 8:
                fuente = "SURVEY" if gap > 0 else "WEB"
                insights.append(
                    f"La mayor brecha tematica se observa en '{top_row['topic']}' ({abs(gap):.2f} pp mas en {fuente})."
                )

    if not insights:
        insights.append("No hay suficientes datos para generar conclusiones automaticas accionables.")

    return insights


def build_sentiment_chart(analysis_df: pd.DataFrame) -> go.Figure:
    """Construye grafica de sentimiento WEB vs SURVEY con plantilla blanca."""
    title = "Distribucion de Sentimiento"
    if not isinstance(analysis_df, pd.DataFrame) or analysis_df.empty:
        return _empty_figure(title, "Sin datos para graficar sentimiento.")

    prepared = analysis_df.copy()
    if "source_group" not in prepared.columns:
        prepared["source_group"] = _normalize_source_type(prepared.get("source_type"))

    if "sentiment" not in prepared.columns:
        return _empty_figure(title, "No existe la columna de sentimiento.")

    chart_df = prepared.loc[
        prepared["source_group"].isin(["WEB", "SURVEY"]) & prepared["sentiment"].notna(),
        ["source_group", "sentiment"],
    ].copy()

    if chart_df.empty:
        return _empty_figure(title, "Sin registros con sentimiento clasificado.")

    grouped = chart_df.groupby(["sentiment", "source_group"], as_index=False).size()

    figure = px.bar(
        grouped,
        x="sentiment",
        y="size",
        color="source_group",
        barmode="group",
        template="plotly_white",
        labels={
            "sentiment": "Sentimiento",
            "size": "Cantidad",
            "source_group": "Fuente",
        },
        category_orders={"sentiment": ["Positivo", "Neutral", "Negativo"]},
        color_discrete_map={"WEB": "#1f77b4", "SURVEY": "#ff7f0e"},
    )
    figure.update_layout(title=title)
    return figure


def build_topic_chart(analysis_df: pd.DataFrame) -> go.Figure:
    """Construye grafica de topicos WEB vs SURVEY con plantilla blanca."""
    title = "Distribucion de Topicos"
    if not isinstance(analysis_df, pd.DataFrame) or analysis_df.empty:
        return _empty_figure(title, "Sin datos para graficar topicos.")

    prepared = analysis_df.copy()
    if "source_group" not in prepared.columns:
        prepared["source_group"] = _normalize_source_type(prepared.get("source_type"))

    if "topic" not in prepared.columns:
        return _empty_figure(title, "No existe la columna de topicos.")

    chart_df = prepared.loc[
        prepared["source_group"].isin(["WEB", "SURVEY"]) & prepared["topic"].notna(),
        ["source_group", "topic"],
    ].copy()

    if chart_df.empty:
        return _empty_figure(title, "Sin registros con topicos clasificados.")

    grouped = chart_df.groupby(["topic", "source_group"], as_index=False).size()
    grouped = grouped.sort_values(["topic", "source_group"], ascending=[True, True])

    figure = px.bar(
        grouped,
        x="topic",
        y="size",
        color="source_group",
        barmode="group",
        template="plotly_white",
        labels={"topic": "Topico", "size": "Cantidad", "source_group": "Fuente"},
        color_discrete_map={"WEB": "#1f77b4", "SURVEY": "#ff7f0e"},
    )
    figure.update_layout(title=title, xaxis_tickangle=-20)
    return figure


def build_volume_timeline_chart(analysis_df: pd.DataFrame) -> go.Figure:
    """Construye serie temporal de volumen de feedback ordenada por fecha ascendente."""
    title = "Volumen Temporal de Feedback"
    if not isinstance(analysis_df, pd.DataFrame) or analysis_df.empty:
        return _empty_figure(title, "Sin datos para graficar volumen temporal.")

    prepared = analysis_df.copy()
    if "source_group" not in prepared.columns:
        prepared["source_group"] = _normalize_source_type(prepared.get("source_type"))

    if "fecha" not in prepared.columns:
        prepared["fecha"] = pd.to_datetime(prepared.get("date"), errors="coerce")

    timeline_base = prepared.loc[
        prepared["fecha"].notna(),
        ["fecha", "source_group"],
    ].copy()
    if timeline_base.empty:
        return _empty_figure(title, "No hay fechas validas para construir la linea temporal.")

    timeline_base = timeline_base.sort_values("fecha", ascending=True)

    preferred = timeline_base.loc[timeline_base["source_group"].isin(["WEB", "SURVEY"])]
    if not preferred.empty:
        timeline_base = preferred

    grouped = (
        timeline_base.groupby(
            [pd.Grouper(key="fecha", freq="D"), "source_group"],
            as_index=False,
        )
        .size()
        .sort_values("fecha", ascending=True)
    )

    if grouped.empty:
        return _empty_figure(title, "Sin volumen suficiente para el periodo seleccionado.")

    figure = px.line(
        grouped,
        x="fecha",
        y="size",
        color="source_group",
        markers=True,
        template="plotly_white",
        labels={"fecha": "Fecha", "size": "Volumen", "source_group": "Fuente"},
        color_discrete_map={"WEB": "#1f77b4", "SURVEY": "#ff7f0e", "OTRO": "#7f7f7f"},
    )
    figure.update_layout(title=title)
    return figure


__all__ = [
    "build_analysis_dataframe",
    "calculate_kpis",
    "compute_gap_analysis",
    "generate_automatic_insights",
    "build_sentiment_chart",
    "build_topic_chart",
    "build_volume_timeline_chart",
]
