"""Capa analítica para dashboard: KPIs, brechas, insights y figuras Plotly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import DATA_DIR, SENTIMENT_OPTIONS, TOPIC_OPTIONS
from .database import create_tables, get_connection

SURVEY_METRICS_STORE_PATH = DATA_DIR / "survey_metrics_store.csv"
SOURCE_ORDER = ("WEB", "SURVEY")
SENTIMENT_ORDER = tuple(SENTIMENT_OPTIONS)
TOPIC_ORDER = tuple(TOPIC_OPTIONS)


def load_unified_dashboard_data(db_path: str | Path | None = None) -> pd.DataFrame:
    """Carga el dataset unificado para dashboard desde SQLite."""
    query = """
        SELECT
            uf.id AS unified_id,
            uf.text,
            uf.rating,
            uf.date,
            uf.source_name,
            uf.source_type,
            uf.hash,
            pa.sentiment,
            pa.topic,
            pa.confidence,
            pa.inconsistency_flag,
            pa.status
        FROM unified_feedback AS uf
        LEFT JOIN processed_analysis AS pa
            ON pa.unified_id = uf.id
        ORDER BY uf.date ASC, uf.id ASC
    """
    with get_connection(db_path) as connection:
        create_tables(connection)
        rows = connection.execute(query).fetchall()

    columns = [
        "unified_id",
        "text",
        "rating",
        "date",
        "source_name",
        "source_type",
        "hash",
        "sentiment",
        "topic",
        "confidence",
        "inconsistency_flag",
        "status",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame([dict(row) for row in rows], columns=columns)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["inconsistency_flag"] = pd.to_numeric(df["inconsistency_flag"], errors="coerce")
    df["status"] = df["status"].fillna("PENDIENTE")
    return df.sort_values(["date", "unified_id"], ascending=True, kind="mergesort").reset_index(drop=True)


def load_survey_metrics_store(metrics_store_path: str | Path = SURVEY_METRICS_STORE_PATH) -> pd.DataFrame:
    """Carga métricas de encuesta desde CSV con coerción segura de tipos."""
    expected_columns = ["hash", "date", "source_name", "nps", "csat", "llegada", "rating"]
    path = Path(metrics_store_path)
    if not path.exists():
        return pd.DataFrame(columns=expected_columns)

    df = pd.read_csv(path)
    for column in expected_columns:
        if column not in df.columns:
            df[column] = np.nan

    df = df[expected_columns].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for numeric_col in ("nps", "csat", "llegada", "rating"):
        df[numeric_col] = pd.to_numeric(df[numeric_col], errors="coerce")
    return df.sort_values("date", ascending=True, kind="mergesort").reset_index(drop=True)


def calculate_kpis_by_source(
    unified_df: pd.DataFrame,
    survey_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calcula KPIs por fuente usando exclusivamente operaciones pandas."""
    if unified_df.empty:
        return pd.DataFrame(
            {
                "sat_llegada": [np.nan, np.nan],
                "nps": [np.nan, np.nan],
                "csat": [np.nan, np.nan],
                "ces": [np.nan, np.nan],
                "tasa_inconsistencias": [np.nan, np.nan],
            },
            index=list(SOURCE_ORDER),
        )

    web_df = unified_df[unified_df["source_type"] == "WEB"].copy()
    survey_df = unified_df[unified_df["source_type"] == "SURVEY"].copy()

    web_rating = pd.to_numeric(web_df.get("rating"), errors="coerce")
    survey_flags = pd.to_numeric(survey_df.get("inconsistency_flag"), errors="coerce").fillna(0)
    web_flags = pd.to_numeric(web_df.get("inconsistency_flag"), errors="coerce").fillna(0)

    survey_nps = pd.to_numeric(survey_metrics_df.get("nps"), errors="coerce")
    survey_csat = pd.to_numeric(survey_metrics_df.get("csat"), errors="coerce")
    survey_llegada = pd.to_numeric(survey_metrics_df.get("llegada"), errors="coerce")

    web_nps_proxy = ((web_rating - 1) / 4 * 10).clip(lower=0, upper=10)

    kpi_data = {
        "WEB": {
            "sat_llegada": _percentage(web_rating.ge(4), web_rating.notna()),
            "nps": _nps_from_series(web_nps_proxy),
            "csat": _percentage(web_rating.ge(4), web_rating.notna()),
            "ces": _mean_or_nan(web_rating),
            "tasa_inconsistencias": _rate_from_flags(web_flags, len(web_df)),
        },
        "SURVEY": {
            "sat_llegada": _percentage(survey_llegada.ge(4), survey_llegada.notna()),
            "nps": _nps_from_series(survey_nps),
            "csat": _percentage(survey_csat.ge(4), survey_csat.notna()),
            "ces": _mean_or_nan(survey_llegada),
            "tasa_inconsistencias": _rate_from_flags(survey_flags, len(survey_df)),
        },
    }

    return pd.DataFrame.from_dict(kpi_data, orient="index").reindex(list(SOURCE_ORDER))


def build_kpi_comparative_table(kpis_by_source: pd.DataFrame) -> pd.DataFrame:
    """Devuelve tabla comparativa WEB vs SURVEY para el resumen ejecutivo."""
    if kpis_by_source.empty:
        return pd.DataFrame(columns=["WEB", "SURVEY"])

    rows_map = {
        "Sat. Llegada (%)": "sat_llegada",
        "NPS": "nps",
        "CSAT (%)": "csat",
        "CES (1-5)": "ces",
        "Tasa inconsistencias (%)": "tasa_inconsistencias",
    }
    table = pd.DataFrame(
        {
            "KPI": list(rows_map.keys()),
            "WEB": [kpis_by_source.at["WEB", metric] if metric in kpis_by_source.columns else np.nan for metric in rows_map.values()],
            "SURVEY": [
                kpis_by_source.at["SURVEY", metric] if metric in kpis_by_source.columns else np.nan for metric in rows_map.values()
            ],
        }
    )
    return table.set_index("KPI")


def build_gap_analysis(unified_df: pd.DataFrame) -> dict[str, Any]:
    """Construye análisis de brechas cualitativas entre WEB y SURVEY."""
    clean_df = unified_df.copy()
    if clean_df.empty:
        empty_sent = _empty_share_df(SENTIMENT_ORDER)
        empty_topic = _empty_share_df(TOPIC_ORDER)
        return {
            "sentiment_share": empty_sent,
            "topic_share": empty_topic,
            "resumen": ["No hay datos procesados para calcular brechas cualitativas."],
        }

    clean_df = clean_df[clean_df["status"] == "SUCCESS"].copy()
    if clean_df.empty:
        empty_sent = _empty_share_df(SENTIMENT_ORDER)
        empty_topic = _empty_share_df(TOPIC_ORDER)
        return {
            "sentiment_share": empty_sent,
            "topic_share": empty_topic,
            "resumen": ["No hay registros NLP exitosos para análisis de brechas."],
        }

    sentiment_share = _build_share_table(clean_df, "sentiment", SENTIMENT_ORDER)
    topic_share = _build_share_table(clean_df, "topic", TOPIC_ORDER)
    resumen = _build_gap_summary(sentiment_share, topic_share)
    return {
        "sentiment_share": sentiment_share,
        "topic_share": topic_share,
        "resumen": resumen,
    }


def generate_automatic_insights(
    kpi_table: pd.DataFrame,
    gap_analysis: dict[str, Any],
    unified_df: pd.DataFrame,
) -> list[str]:
    """Redacta insights automáticos en español a partir de comparativas."""
    insights: list[str] = []

    total_web = int((unified_df["source_type"] == "WEB").sum()) if not unified_df.empty else 0
    total_survey = int((unified_df["source_type"] == "SURVEY").sum()) if not unified_df.empty else 0
    insights.append(
        f"Se analizaron {total_web} comentarios WEB y {total_survey} comentarios de encuestas internas."
    )

    negative_gap = _gap_value(gap_analysis.get("sentiment_share"), "Negativo")
    if not np.isnan(negative_gap):
        if negative_gap > 2:
            insights.append(
                f"Las encuestas muestran mayor carga negativa que la web (+{negative_gap:.1f} pp), señal de fricción operativa interna."
            )
        elif negative_gap < -2:
            insights.append(
                f"La reputación pública concentra más negatividad que la encuesta interna ({negative_gap:.1f} pp frente a SURVEY)."
            )
        else:
            insights.append("La negatividad entre WEB y SURVEY se mantiene equilibrada, sin brechas críticas.")

    inconsistency_web = _safe_lookup(kpi_table, "Tasa inconsistencias (%)", "WEB")
    inconsistency_survey = _safe_lookup(kpi_table, "Tasa inconsistencias (%)", "SURVEY")
    if not np.isnan(inconsistency_web) and not np.isnan(inconsistency_survey):
        delta_inc = inconsistency_survey - inconsistency_web
        if delta_inc > 0:
            insights.append(
                f"La tasa de inconsistencias es mayor en SURVEY (+{delta_inc:.1f} pp), lo que sugiere desalineación entre calificación y texto."
            )
        elif delta_inc < 0:
            insights.append(
                f"WEB presenta mayor inconsistencia que SURVEY ({delta_inc:.1f} pp), conviene auditar reseñas públicas atípicas."
            )
        else:
            insights.append("La tasa de inconsistencias es equivalente entre ambas fuentes.")

    top_web_topic = _top_category(gap_analysis.get("topic_share"), source="WEB")
    top_survey_topic = _top_category(gap_analysis.get("topic_share"), source="SURVEY")
    if top_web_topic and top_survey_topic:
        insights.append(
            f"El tópico dominante en WEB es '{top_web_topic}', mientras que en SURVEY lidera '{top_survey_topic}'."
        )

    survey_nps = _safe_lookup(kpi_table, "NPS", "SURVEY")
    survey_csat = _safe_lookup(kpi_table, "CSAT (%)", "SURVEY")
    if not np.isnan(survey_nps) and not np.isnan(survey_csat):
        insights.append(
            f"Indicadores internos: NPS={survey_nps:.1f} y CSAT={survey_csat:.1f}%, útiles para priorizar mejoras operativas."
        )

    return insights[:6]


def build_plotly_figures(unified_df: pd.DataFrame) -> dict[str, go.Figure]:
    """Construye figuras Plotly (template white) para dashboard."""
    return {
        "sentimientos_por_fuente": build_sentiment_figure(unified_df),
        "topicos_por_fuente": build_topic_figure(unified_df),
        "volumen_temporal": build_volume_timeline_figure(unified_df),
    }


def build_sentiment_figure(unified_df: pd.DataFrame) -> go.Figure:
    """Figura de sentimientos por fuente."""
    data = unified_df.copy()
    data = data[data["status"] == "SUCCESS"] if not data.empty else data
    if data.empty or data["sentiment"].dropna().empty:
        return _empty_figure("Sentimientos por fuente", "Sin datos de sentimiento procesados.")

    grouped = (
        data.groupby(["source_type", "sentiment"], observed=False)
        .size()
        .rename("conteo")
        .reset_index()
    )
    grouped["source_type"] = pd.Categorical(grouped["source_type"], categories=list(SOURCE_ORDER), ordered=True)
    grouped["sentiment"] = pd.Categorical(grouped["sentiment"], categories=list(SENTIMENT_ORDER), ordered=True)
    grouped = grouped.sort_values(["sentiment", "source_type"], ascending=True, kind="mergesort")

    fig = px.bar(
        grouped,
        x="sentiment",
        y="conteo",
        color="source_type",
        barmode="group",
        text="conteo",
        category_orders={"sentiment": list(SENTIMENT_ORDER), "source_type": list(SOURCE_ORDER)},
        template="plotly_white",
        labels={"sentiment": "Sentimiento", "conteo": "Volumen", "source_type": "Fuente"},
        title="Distribución de sentimientos por fuente",
    )
    fig.update_layout(legend_title_text="Fuente")
    return fig


def build_topic_figure(unified_df: pd.DataFrame) -> go.Figure:
    """Figura de tópicos por fuente."""
    data = unified_df.copy()
    data = data[data["status"] == "SUCCESS"] if not data.empty else data
    if data.empty or data["topic"].dropna().empty:
        return _empty_figure("Tópicos por fuente", "Sin datos de tópicos procesados.")

    grouped = (
        data.groupby(["source_type", "topic"], observed=False)
        .size()
        .rename("conteo")
        .reset_index()
    )
    grouped["source_type"] = pd.Categorical(grouped["source_type"], categories=list(SOURCE_ORDER), ordered=True)
    grouped["topic"] = pd.Categorical(grouped["topic"], categories=list(TOPIC_ORDER), ordered=True)
    grouped = grouped.sort_values(["topic", "source_type"], ascending=True, kind="mergesort")

    fig = px.bar(
        grouped,
        x="topic",
        y="conteo",
        color="source_type",
        barmode="group",
        text="conteo",
        category_orders={"topic": list(TOPIC_ORDER), "source_type": list(SOURCE_ORDER)},
        template="plotly_white",
        labels={"topic": "Tópico", "conteo": "Volumen", "source_type": "Fuente"},
        title="Distribución de tópicos por fuente",
    )
    fig.update_xaxes(tickangle=20)
    fig.update_layout(legend_title_text="Fuente")
    return fig


def build_volume_timeline_figure(unified_df: pd.DataFrame) -> go.Figure:
    """Figura de evolución temporal del volumen por fuente."""
    if unified_df.empty or unified_df["date"].dropna().empty:
        return _empty_figure("Evolución temporal", "Sin fechas disponibles para construir la serie.")

    data = unified_df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"])
    if data.empty:
        return _empty_figure("Evolución temporal", "Sin fechas válidas para construir la serie.")

    data["fecha"] = data["date"].dt.date
    grouped = (
        data.groupby(["fecha", "source_type"], observed=False)
        .size()
        .rename("volumen")
        .reset_index()
        .sort_values(["fecha", "source_type"], ascending=True, kind="mergesort")
    )

    fig = px.line(
        grouped,
        x="fecha",
        y="volumen",
        color="source_type",
        markers=True,
        template="plotly_white",
        labels={"fecha": "Fecha", "volumen": "Volumen", "source_type": "Fuente"},
        title="Evolución temporal del volumen de comentarios",
    )
    fig.update_layout(legend_title_text="Fuente")
    return fig


def build_analytics_bundle(
    db_path: str | Path | None = None,
    metrics_store_path: str | Path = SURVEY_METRICS_STORE_PATH,
) -> dict[str, Any]:
    """Construye un paquete analítico completo para dashboard y reporte."""
    unified_df = load_unified_dashboard_data(db_path=db_path)
    survey_metrics_df = load_survey_metrics_store(metrics_store_path=metrics_store_path)
    kpis_by_source = calculate_kpis_by_source(unified_df=unified_df, survey_metrics_df=survey_metrics_df)
    kpi_table = build_kpi_comparative_table(kpis_by_source=kpis_by_source)
    gap_analysis = build_gap_analysis(unified_df=unified_df)
    insights = generate_automatic_insights(kpi_table=kpi_table, gap_analysis=gap_analysis, unified_df=unified_df)
    figures = build_plotly_figures(unified_df=unified_df)
    return {
        "unified_df": unified_df,
        "survey_metrics_df": survey_metrics_df,
        "kpis_by_source": kpis_by_source,
        "kpi_table": kpi_table,
        "gap_analysis": gap_analysis,
        "insights": insights,
        "figures": figures,
    }


def _empty_share_df(categories: tuple[str, ...]) -> pd.DataFrame:
    """Crea una tabla de participaciones vacía para WEB y SURVEY."""
    return pd.DataFrame(
        {
            "categoria": list(categories),
            "WEB": [0.0 for _ in categories],
            "SURVEY": [0.0 for _ in categories],
            "brecha_survey_menos_web": [0.0 for _ in categories],
        }
    )


def _build_share_table(df: pd.DataFrame, column: str, categories: tuple[str, ...]) -> pd.DataFrame:
    """Construye una tabla de participación porcentual por fuente."""
    filtered = df[df[column].notna() & df["source_type"].isin(SOURCE_ORDER)].copy()
    if filtered.empty:
        return _empty_share_df(categories)

    counts = (
        filtered.groupby([column, "source_type"], observed=False)
        .size()
        .rename("conteo")
        .reset_index()
    )
    pivot = (
        counts.pivot(index=column, columns="source_type", values="conteo")
        .reindex(index=list(categories), columns=list(SOURCE_ORDER), fill_value=0)
        .astype(float)
    )
    totals = pivot.sum(axis=0).replace(0, np.nan)
    share = pivot.divide(totals, axis=1).multiply(100).fillna(0.0)
    share["brecha_survey_menos_web"] = share["SURVEY"] - share["WEB"]
    share = share.reset_index().rename(columns={column: "categoria"})
    return share


def _build_gap_summary(sentiment_share: pd.DataFrame, topic_share: pd.DataFrame) -> list[str]:
    """Redacta resumen de brechas con mayor diferencia absoluta."""
    summary: list[str] = []
    sent_row = _max_gap_row(sentiment_share)
    topic_row = _max_gap_row(topic_share)

    if sent_row is not None:
        diff = float(sent_row["brecha_survey_menos_web"])
        sign = "más" if diff > 0 else "menos"
        summary.append(
            f"Mayor brecha de sentimiento: '{sent_row['categoria']}' aparece {abs(diff):.1f} pp {sign} en SURVEY frente a WEB."
        )

    if topic_row is not None:
        diff = float(topic_row["brecha_survey_menos_web"])
        sign = "más" if diff > 0 else "menos"
        summary.append(
            f"Mayor brecha de tópico: '{topic_row['categoria']}' se observa {abs(diff):.1f} pp {sign} en SURVEY frente a WEB."
        )

    if not summary:
        summary.append("No hay diferencias significativas para reportar en la brecha cualitativa.")
    return summary


def _max_gap_row(share_df: pd.DataFrame) -> pd.Series | None:
    """Obtiene la fila con mayor brecha absoluta SURVEY-WEB."""
    if share_df is None or share_df.empty:
        return None
    if "brecha_survey_menos_web" not in share_df.columns:
        return None
    idx = share_df["brecha_survey_menos_web"].abs().idxmax()
    if pd.isna(idx):
        return None
    return share_df.loc[idx]


def _percentage(condition: pd.Series, valid_mask: pd.Series) -> float:
    """Calcula porcentaje con máscara de válidos."""
    total = int(valid_mask.sum())
    if total == 0:
        return np.nan
    value = float(condition[valid_mask].mean() * 100)
    return round(value, 2)


def _nps_from_series(values: pd.Series) -> float:
    """Calcula NPS como % promotores menos % detractores."""
    valid = values.dropna()
    if valid.empty:
        return np.nan
    promoters = valid.between(9, 10, inclusive="both").mean() * 100
    detractors = valid.between(0, 6, inclusive="both").mean() * 100
    return round(float(promoters - detractors), 2)


def _mean_or_nan(values: pd.Series) -> float:
    """Calcula promedio con redondeo cuando hay datos."""
    valid = values.dropna()
    if valid.empty:
        return np.nan
    return round(float(valid.mean()), 2)


def _rate_from_flags(flags: pd.Series, total_records: int) -> float:
    """Calcula tasa porcentual de inconsistencias."""
    if total_records == 0:
        return np.nan
    rate = float(flags.sum() / total_records * 100)
    return round(rate, 2)


def _gap_value(share_df: Any, category: str) -> float:
    """Extrae brecha SURVEY-WEB para una categoría."""
    if not isinstance(share_df, pd.DataFrame) or share_df.empty:
        return np.nan
    row = share_df.loc[share_df["categoria"] == category]
    if row.empty:
        return np.nan
    return float(row["brecha_survey_menos_web"].iloc[0])


def _safe_lookup(table: pd.DataFrame, row: str, col: str) -> float:
    """Lee un valor de la tabla comparativa y retorna NaN ante ausencia."""
    if table is None or table.empty:
        return np.nan
    if row not in table.index or col not in table.columns:
        return np.nan
    value = pd.to_numeric(pd.Series([table.at[row, col]]), errors="coerce").iloc[0]
    return float(value) if not pd.isna(value) else np.nan


def _top_category(share_df: Any, source: str) -> str:
    """Retorna categoría dominante por fuente en tabla share."""
    if not isinstance(share_df, pd.DataFrame) or share_df.empty:
        return ""
    if source not in share_df.columns or "categoria" not in share_df.columns:
        return ""
    idx = pd.to_numeric(share_df[source], errors="coerce").idxmax()
    if pd.isna(idx):
        return ""
    return str(share_df.loc[idx, "categoria"])


def _empty_figure(title: str, message: str) -> go.Figure:
    """Genera figura vacía con mensaje de contexto."""
    fig = go.Figure()
    fig.update_layout(template="plotly_white", title=title)
    fig.add_annotation(
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        text=message,
        showarrow=False,
        font={"size": 13},
    )
    return fig


__all__ = [
    "SENTIMENT_ORDER",
    "SOURCE_ORDER",
    "SURVEY_METRICS_STORE_PATH",
    "TOPIC_ORDER",
    "build_analytics_bundle",
    "build_gap_analysis",
    "build_kpi_comparative_table",
    "build_plotly_figures",
    "build_sentiment_figure",
    "build_topic_figure",
    "build_volume_timeline_figure",
    "calculate_kpis_by_source",
    "generate_automatic_insights",
    "load_survey_metrics_store",
    "load_unified_dashboard_data",
]
