"""Generador de reporte PDF profesional en espanol usando ReportLab."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.charts.linecharts import HorizontalLineChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_SOURCE_ORDER = ("WEB", "SURVEY")
_SENTIMENT_ORDER = ("Negativo", "Neutral", "Positivo")
_DEFAULT_ANALYSIS_COLUMNS = [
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
_DEFAULT_KPI_BY_SOURCE_COLUMNS = [
    "source_type",
    "total",
    "sat_llegada_pct",
    "nps_score",
    "csat_pct",
    "ces_promedio",
    "tasa_inconsistencias_pct",
]

_COLOR_PRIMARY = colors.HexColor("#17324D")
_COLOR_SECONDARY = colors.HexColor("#3A6A8E")
_COLOR_ACCENT = colors.HexColor("#6E8CA8")
_COLOR_LIGHT = colors.HexColor("#E8EEF3")
_COLOR_TABLE_ALT = colors.HexColor("#F5F8FB")
_COLOR_TEXT = colors.HexColor("#1F2937")
_COLOR_SUBTEXT = colors.HexColor("#4B5563")

_MONTH_NAMES_ES = {
    1: "enero",
    2: "febrero",
    3: "marzo",
    4: "abril",
    5: "mayo",
    6: "junio",
    7: "julio",
    8: "agosto",
    9: "septiembre",
    10: "octubre",
    11: "noviembre",
    12: "diciembre",
}


def generate_pdf_report(
    output_path: str,
    hotel_name: str,
    global_kpis: dict,
    kpis_by_source_df: Any,
    gap_data: dict,
    insights: list[str],
    analysis_df: Any,
) -> str:
    """Genera un reporte PDF con resumen ejecutivo, analisis granular y recomendaciones."""
    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    safe_hotel_name = _normalize_text(hotel_name, default="Hotel sin nombre")
    safe_global_kpis = global_kpis if isinstance(global_kpis, dict) else {}
    safe_kpis_by_source = _prepare_kpis_by_source_df(kpis_by_source_df)
    safe_analysis_df = _prepare_analysis_df(analysis_df)
    safe_gap_data = gap_data if isinstance(gap_data, dict) else {}
    safe_insights = _prepare_insights(insights)

    styles = _build_styles()
    generated_at = datetime.now()

    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.9 * cm,
        bottomMargin=1.8 * cm,
        title=f"Reporte Hotelero - {safe_hotel_name}",
        author="Hotel Analytics",
    )

    recommendations = _build_recommendations(
        global_kpis=safe_global_kpis,
        kpis_by_source_df=safe_kpis_by_source,
        gap_data=safe_gap_data,
        analysis_df=safe_analysis_df,
    )

    story: list[Any] = []
    story.extend(_build_cover_block(safe_hotel_name, generated_at, styles))
    story.append(PageBreak())
    story.extend(
        _build_executive_summary_block(
            global_kpis=safe_global_kpis,
            kpis_by_source_df=safe_kpis_by_source,
            insights=safe_insights,
            analysis_df=safe_analysis_df,
            styles=styles,
            page_width=doc.width,
        )
    )
    story.append(PageBreak())
    story.extend(
        _build_web_granular_block(
            analysis_df=safe_analysis_df,
            styles=styles,
            page_width=doc.width,
        )
    )
    story.append(PageBreak())
    story.extend(
        _build_internal_granular_block(
            analysis_df=safe_analysis_df,
            styles=styles,
            page_width=doc.width,
        )
    )
    story.append(PageBreak())
    story.extend(
        _build_gap_and_recommendations_block(
            gap_data=safe_gap_data,
            recommendations=recommendations,
            styles=styles,
        )
    )

    doc.build(
        story,
        onFirstPage=_draw_cover_canvas,
        onLaterPages=_draw_standard_canvas,
    )

    return str(output)


def _build_cover_block(hotel_name: str, generated_at: datetime, styles: StyleSheet1) -> list[Any]:
    date_es = _format_date_es(generated_at)
    return [
        Spacer(1, 2.6 * cm),
        Paragraph("Reporte Integral de Reputacion y Operacion", styles["CoverTitle"]),
        Spacer(1, 0.5 * cm),
        Paragraph(f"Hotel: <b>{hotel_name}</b>", styles["CoverSubtitle"]),
        Spacer(1, 0.25 * cm),
        Paragraph(f"Fecha de emision: {date_es}", styles["CoverMeta"]),
        Spacer(1, 0.25 * cm),
        Paragraph("Idioma del informe: Espanol", styles["CoverMeta"]),
        Spacer(1, 1.0 * cm),
        Paragraph(
            "Documento ejecutivo para direccion general, operaciones y reputacion digital.",
            styles["Body"],
        ),
        Spacer(1, 0.35 * cm),
        Paragraph(
            "Incluye KPIs comparativos WEB vs Encuestas, diagnostico de brechas y "
            "recomendaciones estrategicas deterministas.",
            styles["Body"],
        ),
    ]


def _build_executive_summary_block(
    global_kpis: dict,
    kpis_by_source_df: pd.DataFrame,
    insights: list[str],
    analysis_df: pd.DataFrame,
    styles: StyleSheet1,
    page_width: float,
) -> list[Any]:
    content: list[Any] = [
        Paragraph("2) Resumen Ejecutivo General", styles["SectionTitle"]),
        Spacer(1, 0.25 * cm),
        Paragraph(
            "Vista consolidada de desempeno con comparativa de KPIs entre fuentes "
            "publicas (WEB) y privadas (Encuestas internas).",
            styles["Body"],
        ),
        Spacer(1, 0.35 * cm),
        Paragraph("Tabla comparativa de KPIs (WEB vs Encuestas)", styles["SubsectionTitle"]),
        Spacer(1, 0.15 * cm),
    ]

    content.append(_build_kpi_comparison_table(global_kpis, kpis_by_source_df, page_width))
    content.append(Spacer(1, 0.35 * cm))
    content.append(Paragraph("Insights clave", styles["SubsectionTitle"]))
    content.append(Spacer(1, 0.12 * cm))

    if insights:
        for insight in insights[:6]:
            content.append(Paragraph(f"- {insight}", styles["BulletBody"]))
    else:
        content.append(Paragraph("Sin datos para generar insights automaticos.", styles["Muted"]))

    content.append(Spacer(1, 0.35 * cm))
    content.append(Paragraph("Grafica: Sentimiento por fuente", styles["SubsectionTitle"]))
    content.append(Spacer(1, 0.12 * cm))

    sentiment_chart = _build_sentiment_by_source_chart(analysis_df, page_width=page_width)
    if sentiment_chart is None:
        content.append(Paragraph("Sin datos de sentimiento por fuente.", styles["Muted"]))
    else:
        content.append(sentiment_chart)

    return content


def _build_web_granular_block(
    analysis_df: pd.DataFrame,
    styles: StyleSheet1,
    page_width: float,
) -> list[Any]:
    web_df = analysis_df[analysis_df["source_type"] == "WEB"].copy()
    content: list[Any] = [
        Paragraph("3) Bloque Granular Reputacion Web", styles["SectionTitle"]),
        Spacer(1, 0.25 * cm),
        Paragraph(
            "Analisis de topicos y sentimiento en canales publicos para detectar "
            "riesgos reputacionales visibles.",
            styles["Body"],
        ),
        Spacer(1, 0.3 * cm),
    ]

    if web_df.empty:
        content.append(Paragraph("Sin datos de reputacion web.", styles["Muted"]))
        return content

    content.append(_build_source_overview_table(web_df, source_label="WEB", page_width=page_width))
    content.append(Spacer(1, 0.25 * cm))
    content.append(Paragraph("Distribucion de sentimiento publico", styles["SubsectionTitle"]))
    content.append(Spacer(1, 0.12 * cm))
    content.append(_build_sentiment_distribution_table(web_df, page_width=page_width))
    content.append(Spacer(1, 0.25 * cm))
    content.append(Paragraph("Topicos mas mencionados en WEB", styles["SubsectionTitle"]))
    content.append(Spacer(1, 0.12 * cm))
    content.append(_build_topic_distribution_table(web_df, page_width=page_width))
    content.append(Spacer(1, 0.25 * cm))

    topic_chart = _build_topic_by_source_chart(analysis_df, page_width=page_width)
    if topic_chart is None:
        content.append(Paragraph("Sin datos para grafica tematica.", styles["Muted"]))
    else:
        content.append(Paragraph("Grafica tematica comparativa (WEB vs Encuestas)", styles["SubsectionTitle"]))
        content.append(Spacer(1, 0.12 * cm))
        content.append(topic_chart)

    return content


def _build_internal_granular_block(
    analysis_df: pd.DataFrame,
    styles: StyleSheet1,
    page_width: float,
) -> list[Any]:
    survey_df = analysis_df[analysis_df["source_type"] == "SURVEY"].copy()
    content: list[Any] = [
        Paragraph("4) Bloque Granular Operacion Interna", styles["SectionTitle"]),
        Spacer(1, 0.25 * cm),
        Paragraph(
            "Analisis de encuestas privadas para revisar fricciones operativas no "
            "siempre visibles en la reputacion publica.",
            styles["Body"],
        ),
        Spacer(1, 0.3 * cm),
    ]

    if survey_df.empty:
        content.append(Paragraph("Sin datos de encuestas internas.", styles["Muted"]))
    else:
        content.append(
            _build_source_overview_table(
                survey_df,
                source_label="ENCUESTAS",
                page_width=page_width,
            )
        )
        content.append(Spacer(1, 0.25 * cm))
        content.append(Paragraph("Distribucion de sentimiento interno", styles["SubsectionTitle"]))
        content.append(Spacer(1, 0.12 * cm))
        content.append(_build_sentiment_distribution_table(survey_df, page_width=page_width))
        content.append(Spacer(1, 0.25 * cm))
        content.append(Paragraph("Topicos internos mas reportados", styles["SubsectionTitle"]))
        content.append(Spacer(1, 0.12 * cm))
        content.append(_build_topic_distribution_table(survey_df, page_width=page_width))

    content.append(Spacer(1, 0.3 * cm))
    content.append(Paragraph("Grafica de evolucion temporal por fuente", styles["SubsectionTitle"]))
    content.append(Spacer(1, 0.12 * cm))

    timeline_chart = _build_volume_timeline_chart(analysis_df, page_width=page_width)
    if timeline_chart is None:
        content.append(Paragraph("Sin datos para evolucion temporal.", styles["Muted"]))
    else:
        content.append(timeline_chart)

    return content


def _build_gap_and_recommendations_block(
    gap_data: dict,
    recommendations: list[dict[str, str]],
    styles: StyleSheet1,
) -> list[Any]:
    sentiment_gap_df = _as_dataframe(gap_data.get("sentiment_gap"))
    topic_gap_df = _as_dataframe(gap_data.get("topic_gap"))
    negative_topic_gap_df = _as_dataframe(gap_data.get("negative_topic_gap"))

    content: list[Any] = [
        Paragraph("5) Diagnostico de Brechas y Recomendaciones", styles["SectionTitle"]),
        Spacer(1, 0.25 * cm),
        Paragraph(
            "Gap analysis entre fuentes para identificar donde la percepcion interna "
            "y la reputacion web divergen de forma material.",
            styles["Body"],
        ),
        Spacer(1, 0.3 * cm),
        Paragraph("Brecha de sentimiento (SURVEY - WEB, en puntos porcentuales)", styles["SubsectionTitle"]),
        Spacer(1, 0.12 * cm),
    ]

    if sentiment_gap_df.empty:
        content.append(Paragraph("Sin datos de brecha de sentimiento.", styles["Muted"]))
    else:
        content.append(_build_gap_table(sentiment_gap_df.head(6)))

    content.append(Spacer(1, 0.25 * cm))
    content.append(Paragraph("Brecha tematica general", styles["SubsectionTitle"]))
    content.append(Spacer(1, 0.12 * cm))

    if topic_gap_df.empty:
        content.append(Paragraph("Sin datos de brecha tematica.", styles["Muted"]))
    else:
        content.append(_build_gap_table(topic_gap_df.head(8)))

    content.append(Spacer(1, 0.25 * cm))
    content.append(Paragraph("Topicos negativos con mayor brecha interna", styles["SubsectionTitle"]))
    content.append(Spacer(1, 0.12 * cm))

    if negative_topic_gap_df.empty:
        content.append(Paragraph("Sin datos de brechas negativas por topico.", styles["Muted"]))
    else:
        content.append(_build_gap_table(negative_topic_gap_df.head(6)))

    content.append(Spacer(1, 0.35 * cm))
    content.append(Paragraph("4 recomendaciones estrategicas deterministas", styles["SubsectionTitle"]))
    content.append(Spacer(1, 0.12 * cm))
    content.append(_build_recommendations_table(recommendations))
    return content


def _build_kpi_comparison_table(
    global_kpis: dict,
    kpis_by_source_df: pd.DataFrame,
    page_width: float,
) -> Table:
    web_row = _extract_source_row(kpis_by_source_df, "WEB")
    survey_row = _extract_source_row(kpis_by_source_df, "SURVEY")

    table_data = [
        ["KPI", "WEB", "Encuestas", "Global"],
        ["Volumen", _fmt_total(web_row.get("total")), _fmt_total(survey_row.get("total")), _fmt_total(global_kpis.get("total"))],
        [
            "Sat. llegada",
            _fmt_pct(web_row.get("sat_llegada_pct")),
            _fmt_pct(survey_row.get("sat_llegada_pct")),
            _fmt_pct(global_kpis.get("sat_llegada_pct")),
        ],
        ["NPS", _fmt_number(web_row.get("nps_score")), _fmt_number(survey_row.get("nps_score")), _fmt_number(global_kpis.get("nps_score"))],
        ["CSAT", _fmt_pct(web_row.get("csat_pct")), _fmt_pct(survey_row.get("csat_pct")), _fmt_pct(global_kpis.get("csat_pct"))],
        [
            "CES promedio",
            _fmt_number(web_row.get("ces_promedio")),
            _fmt_number(survey_row.get("ces_promedio")),
            _fmt_number(global_kpis.get("ces_promedio")),
        ],
        [
            "Inconsistencias",
            _fmt_pct(web_row.get("tasa_inconsistencias_pct")),
            _fmt_pct(survey_row.get("tasa_inconsistencias_pct")),
            _fmt_pct(global_kpis.get("tasa_inconsistencias_pct")),
        ],
    ]

    col_widths = [
        page_width * 0.30,
        page_width * 0.23,
        page_width * 0.23,
        page_width * 0.24,
    ]
    table = Table(table_data, colWidths=col_widths, repeatRows=1)
    table.setStyle(_default_table_style())
    return table


def _build_source_overview_table(df: pd.DataFrame, source_label: str, page_width: float) -> Table:
    total = len(df)
    rating_avg = _safe_mean(df["rating"])
    nps_avg = _safe_mean(df["nps"])
    csat_avg = _safe_mean(df["csat"])
    ces_avg = _safe_mean(df["ces"])

    table_data = [
        [f"Indicador clave ({source_label})", "Valor"],
        ["Registros analizados", _fmt_total(total)],
        ["Rating promedio", _fmt_number(rating_avg)],
        ["NPS promedio", _fmt_number(nps_avg)],
        ["CSAT promedio", _fmt_number(csat_avg)],
        ["CES promedio", _fmt_number(ces_avg)],
    ]

    table = Table(
        table_data,
        colWidths=[page_width * 0.62, page_width * 0.38],
        repeatRows=1,
    )
    table.setStyle(_default_table_style())
    return table


def _build_sentiment_distribution_table(df: pd.DataFrame, page_width: float) -> Table:
    counts = _distribution_counts(df, "sentiment", preferred_order=list(_SENTIMENT_ORDER))
    total = sum(counts.values())
    rows = [["Sentimiento", "Volumen", "Participacion"]]

    if total == 0:
        rows.append(["Sin datos", "Sin datos", "Sin datos"])
    else:
        for sentiment in _SENTIMENT_ORDER:
            value = counts.get(sentiment, 0)
            pct = (value / total * 100.0) if total else 0.0
            rows.append([sentiment, str(int(value)), f"{pct:.1f}%"])

    table = Table(
        rows,
        colWidths=[page_width * 0.45, page_width * 0.25, page_width * 0.30],
        repeatRows=1,
    )
    table.setStyle(_default_table_style())
    return table


def _build_topic_distribution_table(df: pd.DataFrame, page_width: float) -> Table:
    topic_series = df["topic"].dropna().astype(str).str.strip()
    topic_series = topic_series[topic_series.ne("")]
    rows = [["Topico", "Volumen", "Participacion"]]

    if topic_series.empty:
        rows.append(["Sin datos", "Sin datos", "Sin datos"])
    else:
        counts = topic_series.value_counts().head(8)
        total = int(counts.sum())
        for topic, value in counts.items():
            pct = (int(value) / total * 100.0) if total else 0.0
            rows.append([topic, str(int(value)), f"{pct:.1f}%"])

    table = Table(
        rows,
        colWidths=[page_width * 0.50, page_width * 0.20, page_width * 0.30],
        repeatRows=1,
    )
    table.setStyle(_default_table_style())
    return table


def _build_gap_table(df: pd.DataFrame) -> Table:
    safe_df = df.copy()
    for col in ("web_pct", "survey_pct", "gap_survey_minus_web"):
        if col not in safe_df.columns:
            safe_df[col] = pd.NA

    rows = [["Dimension", "WEB %", "Encuestas %", "Gap pp"]]
    for _, row in safe_df.iterrows():
        rows.append(
            [
                _normalize_text(row.get("dimension"), default="Sin datos"),
                _fmt_pct(row.get("web_pct")),
                _fmt_pct(row.get("survey_pct")),
                _fmt_signed_pp(row.get("gap_survey_minus_web")),
            ]
        )

    table = Table(rows, colWidths=[6.0 * cm, 3.3 * cm, 3.3 * cm, 3.3 * cm], repeatRows=1)
    table.setStyle(_default_table_style())
    return table


def _build_recommendations_table(recommendations: list[dict[str, str]]) -> Table:
    rows = [["#", "Recomendacion", "Accion estrategica sugerida"]]
    for idx, recommendation in enumerate(recommendations, start=1):
        rows.append(
            [
                str(idx),
                _normalize_text(recommendation.get("title"), default="Sin datos"),
                _normalize_text(recommendation.get("detail"), default="Sin datos"),
            ]
        )

    table = Table(rows, colWidths=[1.0 * cm, 5.6 * cm, 9.3 * cm], repeatRows=1)
    table.setStyle(_default_table_style())
    return table


def _build_sentiment_by_source_chart(analysis_df: pd.DataFrame, page_width: float) -> Drawing | None:
    plot_df = analysis_df.copy()
    plot_df = plot_df[plot_df["source_type"].isin(_SOURCE_ORDER)]
    plot_df = plot_df[plot_df["sentiment"].isin(_SENTIMENT_ORDER)]

    if plot_df.empty:
        return None

    grouped = (
        plot_df.groupby(["source_type", "sentiment"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=list(_SOURCE_ORDER), columns=list(_SENTIMENT_ORDER), fill_value=0)
    )
    web_values = grouped.loc["WEB"].astype(int).tolist()
    survey_values = grouped.loc["SURVEY"].astype(int).tolist()
    if sum(web_values) + sum(survey_values) == 0:
        return None

    chart_width = min(page_width, 16.0 * cm)
    chart_height = 6.6 * cm
    drawing = Drawing(chart_width, chart_height)
    chart = VerticalBarChart()
    chart.x = 1.2 * cm
    chart.y = 0.9 * cm
    chart.width = chart_width - 4.1 * cm
    chart.height = chart_height - 2.1 * cm
    chart.data = [tuple(web_values), tuple(survey_values)]
    chart.strokeColor = colors.transparent
    chart.groupSpacing = 12
    chart.barSpacing = 2
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = _axis_top(max(max(web_values), max(survey_values), 1))
    chart.valueAxis.valueStep = max(1, int(chart.valueAxis.valueMax / 5))
    chart.categoryAxis.categoryNames = list(_SENTIMENT_ORDER)
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 8
    chart.bars[0].fillColor = _COLOR_SECONDARY
    chart.bars[1].fillColor = _COLOR_ACCENT
    drawing.add(chart)

    legend = Legend()
    legend.alignment = "right"
    legend.x = chart_width - 2.6 * cm
    legend.y = chart_height - 1.4 * cm
    legend.fontName = "Helvetica"
    legend.fontSize = 8
    legend.colorNamePairs = [(_COLOR_SECONDARY, "WEB"), (_COLOR_ACCENT, "Encuestas")]
    drawing.add(legend)
    drawing.add(String(2, chart_height - 10, "Volumen de sentimiento por fuente", fontName="Helvetica-Bold", fontSize=9, fillColor=_COLOR_TEXT))
    return drawing


def _build_topic_by_source_chart(analysis_df: pd.DataFrame, page_width: float) -> Drawing | None:
    plot_df = analysis_df.dropna(subset=["topic"]).copy()
    plot_df["topic"] = plot_df["topic"].astype(str).str.strip()
    plot_df = plot_df[plot_df["topic"].ne("")]
    plot_df = plot_df[plot_df["source_type"].isin(_SOURCE_ORDER)]

    if plot_df.empty:
        return None

    counts = (
        plot_df.groupby(["topic", "source_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(_SOURCE_ORDER), fill_value=0)
    )
    top_topics = counts.sum(axis=1).sort_values(ascending=False).head(6).index.tolist()
    if not top_topics:
        return None

    counts = counts.loc[top_topics]
    web_values = counts["WEB"].astype(int).tolist()
    survey_values = counts["SURVEY"].astype(int).tolist()

    chart_width = min(page_width, 16.0 * cm)
    chart_height = 6.8 * cm
    drawing = Drawing(chart_width, chart_height)
    chart = VerticalBarChart()
    chart.x = 1.2 * cm
    chart.y = 1.1 * cm
    chart.width = chart_width - 4.1 * cm
    chart.height = chart_height - 2.4 * cm
    chart.data = [tuple(web_values), tuple(survey_values)]
    chart.strokeColor = colors.transparent
    chart.groupSpacing = 8
    chart.barSpacing = 2
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = _axis_top(max(max(web_values), max(survey_values), 1))
    chart.valueAxis.valueStep = max(1, int(chart.valueAxis.valueMax / 5))
    chart.categoryAxis.categoryNames = [str(topic)[:14] for topic in top_topics]
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 20
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 8
    chart.bars[0].fillColor = _COLOR_SECONDARY
    chart.bars[1].fillColor = _COLOR_ACCENT
    drawing.add(chart)

    legend = Legend()
    legend.alignment = "right"
    legend.x = chart_width - 2.6 * cm
    legend.y = chart_height - 1.4 * cm
    legend.fontName = "Helvetica"
    legend.fontSize = 8
    legend.colorNamePairs = [(_COLOR_SECONDARY, "WEB"), (_COLOR_ACCENT, "Encuestas")]
    drawing.add(legend)
    drawing.add(String(2, chart_height - 10, "Topicos con mayor volumen", fontName="Helvetica-Bold", fontSize=9, fillColor=_COLOR_TEXT))
    return drawing


def _build_volume_timeline_chart(analysis_df: pd.DataFrame, page_width: float) -> Drawing | None:
    plot_df = analysis_df.dropna(subset=["date"]).copy()
    plot_df = plot_df[plot_df["source_type"].isin(_SOURCE_ORDER)]
    if plot_df.empty:
        return None

    plot_df["period"] = plot_df["date"].dt.to_period("M").astype(str)
    counts = (
        plot_df.groupby(["period", "source_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(_SOURCE_ORDER), fill_value=0)
        .sort_index()
    )
    if counts.empty:
        return None

    periods = counts.index.tolist()
    web_values = counts["WEB"].astype(int).tolist()
    survey_values = counts["SURVEY"].astype(int).tolist()
    if sum(web_values) + sum(survey_values) == 0:
        return None

    chart_width = min(page_width, 16.0 * cm)
    chart_height = 6.8 * cm
    drawing = Drawing(chart_width, chart_height)

    chart = HorizontalLineChart()
    chart.x = 1.2 * cm
    chart.y = 1.0 * cm
    chart.width = chart_width - 4.1 * cm
    chart.height = chart_height - 2.3 * cm
    chart.data = [tuple(web_values), tuple(survey_values)]
    chart.joinedLines = 1
    chart.lines[0].strokeColor = _COLOR_SECONDARY
    chart.lines[0].strokeWidth = 1.8
    chart.lines[0].symbol = makeMarker("FilledCircle")
    chart.lines[0].symbol.fillColor = _COLOR_SECONDARY
    chart.lines[0].symbol.size = 3
    chart.lines[1].strokeColor = _COLOR_ACCENT
    chart.lines[1].strokeWidth = 1.8
    chart.lines[1].symbol = makeMarker("FilledCircle")
    chart.lines[1].symbol.fillColor = _COLOR_ACCENT
    chart.lines[1].symbol.size = 3
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = _axis_top(max(max(web_values), max(survey_values), 1))
    chart.valueAxis.valueStep = max(1, int(chart.valueAxis.valueMax / 5))
    chart.categoryAxis.categoryNames = [_format_period_label(period) for period in periods]
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 20
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 8
    chart.strokeColor = colors.transparent
    drawing.add(chart)

    legend = Legend()
    legend.alignment = "right"
    legend.x = chart_width - 2.6 * cm
    legend.y = chart_height - 1.4 * cm
    legend.fontName = "Helvetica"
    legend.fontSize = 8
    legend.colorNamePairs = [(_COLOR_SECONDARY, "WEB"), (_COLOR_ACCENT, "Encuestas")]
    drawing.add(legend)
    drawing.add(
        String(
            2,
            chart_height - 10,
            "Evolucion temporal del volumen por fuente",
            fontName="Helvetica-Bold",
            fontSize=9,
            fillColor=_COLOR_TEXT,
        )
    )
    return drawing


def _build_recommendations(
    global_kpis: dict,
    kpis_by_source_df: pd.DataFrame,
    gap_data: dict,
    analysis_df: pd.DataFrame,
) -> list[dict[str, str]]:
    web_row = _extract_source_row(kpis_by_source_df, "WEB")
    survey_row = _extract_source_row(kpis_by_source_df, "SURVEY")

    sat_global = _safe_float(global_kpis.get("sat_llegada_pct"))
    nps_global = _safe_float(global_kpis.get("nps_score"))
    csat_global = _safe_float(global_kpis.get("csat_pct"))
    incons_global = _safe_float(global_kpis.get("tasa_inconsistencias_pct"))

    sentiment_gap_df = _as_dataframe(gap_data.get("sentiment_gap"))
    negative_gap_value = _extract_dimension_gap(sentiment_gap_df, "Negativo")

    top_negative_topics = gap_data.get("top_negative_topics", [])
    top_negative_topic = None
    if isinstance(top_negative_topics, list) and top_negative_topics:
        first = top_negative_topics[0]
        if isinstance(first, dict):
            top_negative_topic = _normalize_text(first.get("dimension"), default=None)

    web_negative_share = _sentiment_share(analysis_df, source_type="WEB", sentiment="Negativo")

    rec_1_detail = (
        "Implementar un plan de 90 dias para llegada/check-in con estandares por turno, "
        "SLA de recepcion y control semanal de desvio. "
        f"Sat. llegada global actual: {_fmt_pct(sat_global)}."
    )
    if sat_global is not None and sat_global >= 80:
        rec_1_detail = (
            "Mantener desempeno de llegada con auditorias quincenales y foco en consistencia "
            f"multicanal. Sat. llegada global actual: {_fmt_pct(sat_global)}."
        )

    rec_2_detail = (
        "Ejecutar programa de recuperacion de servicio sobre NPS/CSAT con protocolos de cierre "
        "de quejas en 48 horas y seguimiento de reincidencias. "
        f"NPS global: {_fmt_number(nps_global)}, CSAT global: {_fmt_pct(csat_global)}."
    )
    if (nps_global is not None and nps_global >= 20) and (csat_global is not None and csat_global >= 80):
        rec_2_detail = (
            "Consolidar lealtad y satisfaccion con segmentacion de promotores y acciones "
            "preventivas en detractores para sostener la tendencia favorable. "
            f"NPS global: {_fmt_number(nps_global)}, CSAT global: {_fmt_pct(csat_global)}."
        )

    topic_ref = top_negative_topic if top_negative_topic else "el principal topico critico"
    gap_ref = _fmt_signed_pp(negative_gap_value)
    rec_3_detail = (
        "Priorizar un sprint operativo por topico para atacar causas raiz y validar impacto "
        f"mensual. Referencia: {topic_ref}; brecha negativa SURVEY-WEB: {gap_ref}."
    )
    if negative_gap_value is not None and negative_gap_value <= 0:
        rec_3_detail = (
            "Alinear comunicacion interna y experiencia publicada para evitar reversiones "
            f"de reputacion. Referencia: {topic_ref}; brecha negativa SURVEY-WEB: {gap_ref}."
        )

    web_vs_survey_nps = _safe_float(survey_row.get("nps_score"))
    web_nps = _safe_float(web_row.get("nps_score"))
    nps_gap_text = "Sin datos"
    if web_vs_survey_nps is not None and web_nps is not None:
        nps_gap_text = f"{(web_vs_survey_nps - web_nps):+.1f} pp"

    rec_4_detail = (
        "Fortalecer gobierno de datos y comite mensual de experiencia para cerrar el ciclo "
        "de medicion->accion->resultado con responsables por area. "
        f"Inconsistencias: {_fmt_pct(incons_global)}, brecha NPS SURVEY-WEB: {nps_gap_text}, "
        f"negativo WEB: {_fmt_pct(web_negative_share)}."
    )

    recommendations = [
        {
            "title": "Excelencia de llegada y check-in",
            "detail": rec_1_detail,
        },
        {
            "title": "Recuperacion de servicio orientada a NPS/CSAT",
            "detail": rec_2_detail,
        },
        {
            "title": "Correccion de brechas tematicas prioritarias",
            "detail": rec_3_detail,
        },
        {
            "title": "Gobernanza operativa y disciplina de datos",
            "detail": rec_4_detail,
        },
    ]
    return recommendations


def _build_styles() -> StyleSheet1:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=27,
            leading=33,
            textColor=_COLOR_PRIMARY,
            alignment=1,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CoverSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=_COLOR_TEXT,
            alignment=1,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CoverMeta",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=_COLOR_SUBTEXT,
            alignment=1,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionTitle",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=_COLOR_PRIMARY,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubsectionTitle",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=_COLOR_SECONDARY,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.7,
            leading=13.2,
            textColor=_COLOR_TEXT,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=12.8,
            leftIndent=8,
            textColor=_COLOR_TEXT,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Muted",
            parent=styles["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=9.3,
            leading=12.2,
            textColor=_COLOR_SUBTEXT,
        )
    )
    return styles


def _default_table_style() -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), _COLOR_PRIMARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 9),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
            ("TOPPADDING", (0, 0), (-1, 0), 6),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 8.6),
            ("TEXTCOLOR", (0, 1), (-1, -1), _COLOR_TEXT),
            ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C8D3DD")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _COLOR_TABLE_ALT]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
    )


def _draw_cover_canvas(canvas, doc) -> None:
    canvas.saveState()
    width, height = A4
    canvas.setFillColor(_COLOR_LIGHT)
    canvas.rect(0, 0, width, height, fill=1, stroke=0)
    canvas.setFillColor(_COLOR_PRIMARY)
    canvas.rect(0, height - 3.2 * cm, width, 3.2 * cm, fill=1, stroke=0)
    canvas.setStrokeColor(_COLOR_ACCENT)
    canvas.setLineWidth(1.0)
    canvas.line(doc.leftMargin, height - 3.35 * cm, width - doc.rightMargin, height - 3.35 * cm)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 12)
    canvas.drawString(doc.leftMargin, height - 1.55 * cm, "Hotel Analytics")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(width - doc.rightMargin, 0.9 * cm, "Documento confidencial")
    canvas.restoreState()


def _draw_standard_canvas(canvas, doc) -> None:
    canvas.saveState()
    width, _height = A4
    canvas.setStrokeColor(colors.HexColor("#D7DEE5"))
    canvas.setLineWidth(0.8)
    canvas.line(doc.leftMargin, A4[1] - 1.55 * cm, width - doc.rightMargin, A4[1] - 1.55 * cm)
    canvas.setFillColor(_COLOR_SUBTEXT)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(doc.leftMargin, 0.9 * cm, "Hotel Analytics - Reporte ejecutivo")
    canvas.drawRightString(width - doc.rightMargin, 0.9 * cm, f"Pagina {canvas.getPageNumber()}")
    canvas.restoreState()


def _prepare_analysis_df(data: Any) -> pd.DataFrame:
    df = _as_dataframe(data)
    for col in _DEFAULT_ANALYSIS_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[_DEFAULT_ANALYSIS_COLUMNS].copy()
    df["source_type"] = df["source_type"].astype("string").str.upper().fillna("UNKNOWN")
    df["sentiment"] = df["sentiment"].astype("string")
    df["topic"] = df["topic"].astype("string")
    df["status"] = df["status"].astype("string").str.upper().fillna("PENDING")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = ["rating", "nps", "csat", "llegada", "ces", "inconsistency_flag"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["status"].ne("FAILED")].copy()
    df = df.sort_values(["date"], kind="stable").reset_index(drop=True)
    return df


def _prepare_kpis_by_source_df(data: Any) -> pd.DataFrame:
    df = _as_dataframe(data)
    for col in _DEFAULT_KPI_BY_SOURCE_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[_DEFAULT_KPI_BY_SOURCE_COLUMNS].copy()
    df["source_type"] = df["source_type"].astype("string").str.upper().fillna("UNKNOWN")
    for col in _DEFAULT_KPI_BY_SOURCE_COLUMNS:
        if col == "source_type":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.reset_index(drop=True)


def _prepare_insights(insights: Any) -> list[str]:
    if not isinstance(insights, list):
        return []

    clean: list[str] = []
    for item in insights:
        text = _normalize_text(item, default=None)
        if text:
            clean.append(text)

    # Deduplicacion estable para mantener salida determinista.
    return list(dict.fromkeys(clean))


def _distribution_counts(
    df: pd.DataFrame,
    col: str,
    preferred_order: list[str] | None = None,
) -> dict[str, int]:
    if col not in df.columns:
        return {}

    series = df[col].dropna().astype(str).str.strip()
    series = series[series.ne("")]
    if series.empty:
        return {}

    counts = series.value_counts().to_dict()
    if not preferred_order:
        return {key: int(value) for key, value in counts.items()}

    ordered: dict[str, int] = {}
    for key in preferred_order:
        ordered[key] = int(counts.get(key, 0))

    for key, value in counts.items():
        if key not in ordered:
            ordered[key] = int(value)
    return ordered


def _extract_source_row(df: pd.DataFrame, source: str) -> dict[str, Any]:
    if df.empty or "source_type" not in df.columns:
        return {}
    source_df = df[df["source_type"] == source]
    if source_df.empty:
        return {}
    return source_df.iloc[0].to_dict()


def _extract_dimension_gap(gap_df: pd.DataFrame, dimension: str) -> float | None:
    if gap_df.empty:
        return None
    if "dimension" not in gap_df.columns or "gap_survey_minus_web" not in gap_df.columns:
        return None
    rows = gap_df[gap_df["dimension"].astype(str) == dimension]
    if rows.empty:
        return None
    return _safe_float(rows.iloc[0]["gap_survey_minus_web"])


def _sentiment_share(analysis_df: pd.DataFrame, source_type: str, sentiment: str) -> float | None:
    subset = analysis_df[analysis_df["source_type"] == source_type]
    subset = subset.dropna(subset=["sentiment"])
    if subset.empty:
        return None
    denominator = len(subset)
    numerator = int((subset["sentiment"].astype(str) == sentiment).sum())
    if denominator == 0:
        return None
    return (numerator / denominator) * 100.0


def _safe_mean(series: pd.Series) -> float | None:
    if series.empty:
        return None
    mean_value = pd.to_numeric(series, errors="coerce").mean()
    if pd.isna(mean_value):
        return None
    return float(mean_value)


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(converted):
        return None
    return converted


def _fmt_total(value: Any) -> str:
    numeric = _safe_float(value)
    if numeric is None:
        return "Sin datos"
    return str(int(round(numeric)))


def _fmt_pct(value: Any) -> str:
    numeric = _safe_float(value)
    if numeric is None:
        return "Sin datos"
    return f"{numeric:.1f}%"


def _fmt_signed_pp(value: Any) -> str:
    numeric = _safe_float(value)
    if numeric is None:
        return "Sin datos"
    return f"{numeric:+.1f} pp"


def _fmt_number(value: Any) -> str:
    numeric = _safe_float(value)
    if numeric is None:
        return "Sin datos"
    return f"{numeric:.2f}"


def _axis_top(value: float) -> float:
    if value <= 5:
        return 5
    if value <= 10:
        return 10
    if value <= 20:
        return 20
    if value <= 50:
        return 50
    if value <= 100:
        return 100
    rounded = int(value / 25.0 + 0.9999) * 25
    return float(rounded)


def _format_date_es(value: datetime) -> str:
    return f"{value.day:02d} de {_MONTH_NAMES_ES[value.month]} de {value.year}"


def _format_period_label(period: str) -> str:
    try:
        year_str, month_str = period.split("-")
        month_int = int(month_str)
        month_short = _MONTH_NAMES_ES.get(month_int, month_str)[:3]
        return f"{month_short}-{year_str[2:]}"
    except Exception:
        return period


def _normalize_text(value: Any, default: str | None) -> str | None:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    return text


def _as_dataframe(data: Any) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if data is None:
        return pd.DataFrame()
    try:
        return pd.DataFrame(data)
    except Exception:
        return pd.DataFrame()
