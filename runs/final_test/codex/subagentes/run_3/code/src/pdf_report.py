"""Professional PDF report generator for hotel analytics."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .analytics import (
    build_automatic_insights,
    build_gap_analysis,
    compute_overall_kpis,
    compute_source_comparison,
    sentiment_distribution,
    topic_distribution,
)
from .config import REPORTS_DIR, ensure_base_dirs


def generate_pdf_report(hotel_name: str, analysis_df: pd.DataFrame) -> Path:
    """Generate a professional PDF report in REPORTS_DIR and return its path."""
    if analysis_df is None:
        analysis_df = pd.DataFrame()

    ensure_base_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"reporte_hotelero_{timestamp}.pdf"

    kpis = compute_overall_kpis(analysis_df)
    source_comparison = compute_source_comparison(analysis_df)
    sentiment_dist = sentiment_distribution(analysis_df)
    topic_dist = topic_distribution(analysis_df)
    gap_analysis = build_gap_analysis(analysis_df)
    automatic_insights = build_automatic_insights(analysis_df)

    styles = _build_styles()
    story: list[Any] = []

    _build_cover_page(story, styles, hotel_name, timestamp, analysis_df)
    _build_executive_summary(
        story=story,
        styles=styles,
        kpis=kpis,
        source_comparison=source_comparison,
        automatic_insights=automatic_insights,
    )
    _build_web_reputation_block(
        story=story,
        styles=styles,
        analysis_df=analysis_df,
        sentiment_dist=sentiment_dist,
        topic_dist=topic_dist,
    )
    _build_internal_operation_block(
        story=story,
        styles=styles,
        analysis_df=analysis_df,
        sentiment_dist=sentiment_dist,
        topic_dist=topic_dist,
    )
    _build_gap_and_recommendations_block(
        story=story,
        styles=styles,
        gap_analysis=gap_analysis,
    )

    doc = SimpleDocTemplate(
        str(report_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Reporte Hotelero",
        author="Sistema de Analitica Hotelera",
    )
    doc.build(story)
    return report_path


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleCustom",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=28,
            leading=34,
            textColor=colors.HexColor("#0B1F3A"),
            alignment=1,
            spaceAfter=12,
        ),
        "subtitle": ParagraphStyle(
            "SubtitleCustom",
            parent=base["Heading2"],
            fontName="Helvetica",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#2A4365"),
            alignment=1,
            spaceAfter=8,
        ),
        "section": ParagraphStyle(
            "SectionCustom",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#12355B"),
            spaceBefore=10,
            spaceAfter=8,
        ),
        "subsection": ParagraphStyle(
            "SubsectionCustom",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#1E3A5F"),
            spaceBefore=6,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#1A202C"),
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            leftIndent=10,
            textColor=colors.HexColor("#1A202C"),
            spaceAfter=4,
        ),
    }


def _build_cover_page(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    hotel_name: str,
    timestamp: str,
    analysis_df: pd.DataFrame,
) -> None:
    generated_at = datetime.strptime(timestamp, "%Y%m%d_%H%M%S").strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    total_records = len(analysis_df)

    banner = Drawing(520, 110)
    banner.add(
        Rect(
            0,
            0,
            520,
            110,
            fillColor=colors.HexColor("#E8EEF8"),
            strokeColor=colors.HexColor("#A0B3CF"),
        )
    )
    banner.add(
        Rect(
            0,
            80,
            520,
            30,
            fillColor=colors.HexColor("#12355B"),
            strokeColor=colors.HexColor("#12355B"),
        )
    )
    banner.add(
        String(
            16,
            89,
            "Reporte Profesional de Analitica Hotelera",
            fontName="Helvetica-Bold",
            fontSize=12,
            fillColor=colors.white,
        )
    )
    banner.add(
        String(
            16,
            54,
            f"Hotel: {hotel_name}",
            fontName="Helvetica-Bold",
            fontSize=14,
            fillColor=colors.HexColor("#12355B"),
        )
    )
    banner.add(
        String(
            16,
            33,
            f"Fecha de generacion: {generated_at}",
            fontName="Helvetica",
            fontSize=10,
            fillColor=colors.HexColor("#1A202C"),
        )
    )
    banner.add(
        String(
            16,
            15,
            f"Registros analizados: {total_records}",
            fontName="Helvetica",
            fontSize=10,
            fillColor=colors.HexColor("#1A202C"),
        )
    )

    story.append(Spacer(1, 2.3 * cm))
    story.append(Paragraph("1) Portada Profesional", styles["subtitle"]))
    story.append(Paragraph("Reporte de Reputacion y Operacion", styles["title"]))
    story.append(Paragraph("Analisis WEB y SURVEY para toma de decisiones", styles["subtitle"]))
    story.append(Spacer(1, 0.6 * cm))
    story.append(banner)
    story.append(Spacer(1, 0.6 * cm))
    story.append(
        Paragraph(
            "Este documento integra percepcion publica y operacion interna, "
            "con enfoque ejecutivo y recomendaciones accionables.",
            styles["body"],
        )
    )
    story.append(PageBreak())


def _build_executive_summary(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    kpis: dict[str, float],
    source_comparison: pd.DataFrame,
    automatic_insights: list[str],
) -> None:
    story.append(
        Paragraph("2) Resumen Ejecutivo General", styles["section"])
    )
    story.append(
        Paragraph(
            "Comparativa principal de KPIs entre WEB y SURVEY.",
            styles["body"],
        )
    )

    comparison_table = _build_source_comparison_table(source_comparison)
    story.append(comparison_table)
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Resumen KPIs de encuesta", styles["subsection"]))
    survey_kpi_rows = [
        ["Sat Llegada", f"{kpis['sat_llegada_pct']:.2f}%"],
        ["NPS", f"{kpis['nps']:.2f}"],
        ["CSAT", f"{kpis['csat_pct']:.2f}%"],
        ["CES", f"{kpis['ces']:.2f}"],
        ["Inconsistencias", f"{kpis['inconsistency_rate_pct']:.2f}%"],
    ]
    survey_kpi_table = Table([["KPI", "Valor"]] + survey_kpi_rows, colWidths=[7 * cm, 6 * cm])
    survey_kpi_table.setStyle(_default_table_style())
    story.append(survey_kpi_table)
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Visual de comparativa de sentimiento", styles["subsection"]))
    story.append(_build_source_sentiment_chart(source_comparison))
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Insights automaticos", styles["subsection"]))
    for insight in automatic_insights[:6]:
        story.append(Paragraph(f"- {insight}", styles["bullet"]))
    story.append(PageBreak())


def _build_web_reputation_block(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    analysis_df: pd.DataFrame,
    sentiment_dist: pd.DataFrame,
    topic_dist: pd.DataFrame,
) -> None:
    story.append(
        Paragraph("3) Bloque Granular - Reputacion Web", styles["section"])
    )
    web_df = _filter_source(analysis_df, "WEB")
    story.append(
        Paragraph(
            f"Registros WEB evaluados: {len(web_df)}. "
            "Este bloque resume percepciones publicas por sentimiento y topico.",
            styles["body"],
        )
    )

    web_sentiment = sentiment_dist[sentiment_dist["source_type"] == "WEB"].copy()
    if web_sentiment.empty:
        story.append(Paragraph("No hay datos de sentimiento WEB disponibles.", styles["body"]))
    else:
        sentiment_rows = [["Sentimiento", "Menciones", "% sobre WEB"]]
        for _, row in web_sentiment.iterrows():
            sentiment_rows.append(
                [str(row["sentiment"]), f"{int(row['count'])}", f"{float(row['pct_by_source']):.2f}%"]
            )
        sentiment_table = Table(sentiment_rows, colWidths=[6 * cm, 3.5 * cm, 4 * cm])
        sentiment_table.setStyle(_default_table_style())
        story.append(sentiment_table)
    story.append(Spacer(1, 0.3 * cm))

    web_topics = topic_dist[topic_dist["source_type"] == "WEB"].copy().head(6)
    if web_topics.empty:
        story.append(Paragraph("No hay topicos WEB disponibles.", styles["body"]))
    else:
        topic_rows = [["Topico", "Menciones", "% sobre WEB"]]
        for _, row in web_topics.iterrows():
            topic_rows.append(
                [str(row["topic"]), f"{int(row['count'])}", f"{float(row['pct_by_source']):.2f}%"]
            )
        topic_table = Table(topic_rows, colWidths=[6 * cm, 3.5 * cm, 4 * cm])
        topic_table.setStyle(_default_table_style())
        story.append(topic_table)
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Distribucion de topicos WEB", styles["subsection"]))
    story.append(_build_topic_pie_chart(web_topics, "WEB"))

    story.append(PageBreak())


def _build_internal_operation_block(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    analysis_df: pd.DataFrame,
    sentiment_dist: pd.DataFrame,
    topic_dist: pd.DataFrame,
) -> None:
    story.append(
        Paragraph("4) Bloque Granular - Operacion Interna", styles["section"])
    )
    survey_df = _filter_source(analysis_df, "SURVEY")
    story.append(
        Paragraph(
            f"Registros SURVEY evaluados: {len(survey_df)}. "
            "Este bloque concentra senales privadas de experiencia operativa.",
            styles["body"],
        )
    )
    story.append(Paragraph("KPIs privados de encuestas", styles["subsection"]))
    survey_metrics_table = _build_survey_private_metrics_table(survey_df)
    story.append(survey_metrics_table)
    story.append(Spacer(1, 0.3 * cm))

    survey_sentiment = sentiment_dist[sentiment_dist["source_type"] == "SURVEY"].copy()
    if survey_sentiment.empty:
        story.append(Paragraph("No hay datos de sentimiento SURVEY disponibles.", styles["body"]))
    else:
        sentiment_rows = [["Sentimiento", "Menciones", "% sobre SURVEY"]]
        for _, row in survey_sentiment.iterrows():
            sentiment_rows.append(
                [str(row["sentiment"]), f"{int(row['count'])}", f"{float(row['pct_by_source']):.2f}%"]
            )
        sentiment_table = Table(sentiment_rows, colWidths=[6 * cm, 3.5 * cm, 4 * cm])
        sentiment_table.setStyle(_default_table_style())
        story.append(sentiment_table)
    story.append(Spacer(1, 0.3 * cm))

    survey_topics = topic_dist[topic_dist["source_type"] == "SURVEY"].copy().head(6)
    if survey_topics.empty:
        story.append(Paragraph("No hay topicos SURVEY disponibles.", styles["body"]))
    else:
        topic_rows = [["Topico", "Menciones", "% sobre SURVEY"]]
        for _, row in survey_topics.iterrows():
            topic_rows.append(
                [str(row["topic"]), f"{int(row['count'])}", f"{float(row['pct_by_source']):.2f}%"]
            )
        topic_table = Table(topic_rows, colWidths=[6 * cm, 3.5 * cm, 4 * cm])
        topic_table.setStyle(_default_table_style())
        story.append(topic_table)
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Distribucion de topicos SURVEY", styles["subsection"]))
    story.append(_build_topic_pie_chart(survey_topics, "SURVEY"))

    story.append(PageBreak())


def _build_gap_and_recommendations_block(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    gap_analysis: dict[str, Any],
) -> None:
    story.append(
        Paragraph("5) Diagnostico de Brechas y Recomendaciones", styles["section"])
    )
    summary = str(gap_analysis.get("summary", "Sin resumen de brechas."))
    story.append(Paragraph(summary, styles["body"]))

    gaps = gap_analysis.get("gaps", {})
    gap_rows = [
        ["Metrica", "Brecha WEB - SURVEY"],
        ["Volumen de registros", f"{int(gaps.get('total_records_web_minus_survey', 0))}"],
        [
            "% Positivo",
            f"{float(gaps.get('positive_pct_web_minus_survey', 0.0)):.2f} pp",
        ],
        [
            "% Negativo",
            f"{float(gaps.get('negative_pct_web_minus_survey', 0.0)):.2f} pp",
        ],
        [
            "% Inconsistencias",
            f"{float(gaps.get('inconsistency_rate_web_minus_survey', 0.0)):.2f} pp",
        ],
        [
            "Rating promedio",
            f"{float(gaps.get('average_rating_web_minus_survey', 0.0)):.2f}",
        ],
    ]
    gap_table = Table(gap_rows, colWidths=[8 * cm, 5.5 * cm])
    gap_table.setStyle(_default_table_style())
    story.append(gap_table)
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("4 recomendaciones estrategicas", styles["subsection"]))
    recommendations = _build_recommendations(gap_analysis)
    for idx, recommendation in enumerate(recommendations, start=1):
        story.append(Paragraph(f"{idx}. {recommendation}", styles["bullet"]))


def _build_source_comparison_table(source_comparison: pd.DataFrame) -> Table:
    rows: list[list[str]] = [
        [
            "Fuente",
            "Total",
            "% Positivo",
            "% Negativo",
            "% Inconsistencias",
            "Rating Promedio",
        ]
    ]

    if source_comparison.empty:
        for source in ("WEB", "SURVEY"):
            rows.append([source, "0", "0.00%", "0.00%", "0.00%", "0.00"])
    else:
        for source in ("WEB", "SURVEY"):
            source_row = source_comparison[
                source_comparison["source_type"].fillna("").eq(source)
            ]
            if source_row.empty:
                rows.append([source, "0", "0.00%", "0.00%", "0.00%", "0.00"])
                continue
            values = source_row.iloc[0]
            rows.append(
                [
                    source,
                    f"{int(values['total_records'])}",
                    f"{float(values['positive_pct']):.2f}%",
                    f"{float(values['negative_pct']):.2f}%",
                    f"{float(values['inconsistency_rate_pct']):.2f}%",
                    f"{float(values['average_rating']):.2f}",
                ]
            )

    table = Table(rows, colWidths=[3 * cm, 2 * cm, 2.5 * cm, 2.5 * cm, 3 * cm, 3 * cm])
    table.setStyle(_default_table_style())
    return table


def _build_source_sentiment_chart(source_comparison: pd.DataFrame) -> Drawing:
    web = _extract_source_metrics(source_comparison, "WEB")
    survey = _extract_source_metrics(source_comparison, "SURVEY")

    drawing = Drawing(480, 210)
    chart = VerticalBarChart()
    chart.x = 55
    chart.y = 45
    chart.height = 130
    chart.width = 360
    chart.data = [
        [web["positive_pct"], web["negative_pct"]],
        [survey["positive_pct"], survey["negative_pct"]],
    ]
    chart.categoryAxis.categoryNames = ["% Positivo", "% Negativo"]
    chart.categoryAxis.labels.boxAnchor = "n"
    chart.categoryAxis.labels.dy = -8
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 20
    chart.bars[0].fillColor = colors.HexColor("#2B6CB0")
    chart.bars[1].fillColor = colors.HexColor("#C53030")
    chart.groupSpacing = 18
    chart.barSpacing = 4
    drawing.add(chart)
    drawing.add(
        String(
            56,
            185,
            "WEB (azul) vs SURVEY (rojo)",
            fontName="Helvetica",
            fontSize=9,
            fillColor=colors.HexColor("#2D3748"),
        )
    )
    return drawing


def _build_topic_pie_chart(topic_df: pd.DataFrame, source_name: str) -> Drawing:
    rows = topic_df.head(5).copy()
    if rows.empty:
        values = [1]
        labels = ["Sin datos"]
    else:
        values = [max(int(v), 0) for v in rows["count"].tolist()]
        if not any(values):
            values = [1]
            labels = ["Sin datos"]
        else:
            labels = [str(v)[:26] for v in rows["topic"].tolist()]

    drawing = Drawing(460, 230)
    pie = Pie()
    pie.x = 120
    pie.y = 35
    pie.width = 210
    pie.height = 150
    pie.data = values
    pie.labels = labels
    pie.slices.strokeWidth = 0.5
    palette = [
        colors.HexColor("#1F77B4"),
        colors.HexColor("#2CA02C"),
        colors.HexColor("#FF7F0E"),
        colors.HexColor("#D62728"),
        colors.HexColor("#9467BD"),
    ]
    for idx in range(min(len(values), len(palette))):
        pie.slices[idx].fillColor = palette[idx]

    drawing.add(pie)
    drawing.add(
        String(
            120,
            200,
            f"Topicos principales {source_name}",
            fontName="Helvetica",
            fontSize=10,
            fillColor=colors.HexColor("#2D3748"),
        )
    )
    return drawing


def _extract_source_metrics(source_comparison: pd.DataFrame, source: str) -> dict[str, float]:
    if source_comparison.empty:
        return {"positive_pct": 0.0, "negative_pct": 0.0}
    source_row = source_comparison[source_comparison["source_type"].fillna("").eq(source)]
    if source_row.empty:
        return {"positive_pct": 0.0, "negative_pct": 0.0}
    values = source_row.iloc[0]
    return {
        "positive_pct": float(values["positive_pct"]),
        "negative_pct": float(values["negative_pct"]),
    }


def _filter_source(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if "source_type" not in df.columns:
        return df.iloc[0:0].copy()
    source_mask = df["source_type"].fillna("").astype(str).str.upper().eq(source)
    return df[source_mask].copy()


def _build_survey_private_metrics_table(survey_df: pd.DataFrame) -> Table:
    nps_avg = _safe_numeric_mean(survey_df, "nps")
    csat_avg = _safe_numeric_mean(survey_df, "csat")
    llegada_avg = _safe_numeric_mean(survey_df, "llegada")
    total_encuestas = len(survey_df)
    inconsistencia_pct = _safe_pct(
        float(survey_df.get("inconsistency_flag", pd.Series(dtype=float)).fillna(0).eq(1).sum()),
        float(total_encuestas),
    )

    rows = [
        ["Metrica privada", "Valor"],
        ["Total encuestas", f"{total_encuestas}"],
        ["NPS promedio", f"{nps_avg:.2f}"],
        ["CSAT promedio", f"{csat_avg:.2f}"],
        ["Llegada promedio", f"{llegada_avg:.2f}"],
        ["% Inconsistencias", f"{inconsistencia_pct:.2f}%"],
    ]
    table = Table(rows, colWidths=[8 * cm, 5.5 * cm])
    table.setStyle(_default_table_style())
    return table


def _safe_numeric_mean(df: pd.DataFrame, column: str) -> float:
    if column not in df.columns or df.empty:
        return 0.0
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        return 0.0
    return float(series.mean())


def _safe_pct(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return (numerator / denominator) * 100.0


def _default_table_style() -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12355B")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
            ("TOPPADDING", (0, 0), (-1, 0), 7),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#A0AEC0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ]
    )


def _build_recommendations(gap_analysis: dict[str, Any]) -> list[str]:
    gaps = gap_analysis.get("gaps", {})
    positive_gap = float(gaps.get("positive_pct_web_minus_survey", 0.0))
    negative_gap = float(gaps.get("negative_pct_web_minus_survey", 0.0))
    inconsistency_gap = float(gaps.get("inconsistency_rate_web_minus_survey", 0.0))
    rating_gap = float(gaps.get("average_rating_web_minus_survey", 0.0))

    if positive_gap < 0:
        rec_1 = (
            "Lanzar un plan de recuperacion de reputacion digital con respuesta publica en menos de 24 horas, "
            "priorizando casos negativos de mayor impacto."
        )
    else:
        rec_1 = (
            "Escalar las practicas que sostienen sentimiento positivo en WEB y documentarlas como protocolo para "
            "equipo de front desk y experiencia."
        )

    if negative_gap > 0:
        rec_2 = (
            "Crear una celda semanal de causa raiz para quejas WEB y cerrar cada hallazgo con responsable y fecha, "
            "reduciendo el diferencial negativo frente a SURVEY."
        )
    else:
        rec_2 = (
            "Transferir buenas practicas de manejo de quejas observadas en WEB hacia SURVEY para homogenizar la "
            "experiencia en canales privados."
        )

    if inconsistency_gap > 0:
        rec_3 = (
            "Implementar auditoria quincenal de consistencia rating vs sentimiento y entrenamiento puntual de "
            "analistas para disminuir inconsistencias detectadas."
        )
    else:
        rec_3 = (
            "Mantener control de calidad actual e incluir alerta temprana cuando aparezcan inconsistencias de "
            "sentimiento en nuevos lotes."
        )

    if rating_gap < 0:
        rec_4 = (
            "Activar un programa de mejora operativa en puntos criticos de servicio para subir rating WEB al nivel "
            "de percepcion interna reportada en SURVEY."
        )
    else:
        rec_4 = (
            "Usar el mejor desempeno de rating WEB como estandar y replicar ese nivel en procesos internos medidos "
            "por SURVEY mediante metas mensuales."
        )

    return [rec_1, rec_2, rec_3, rec_4]
