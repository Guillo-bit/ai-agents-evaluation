from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String

from kpis import (
    build_automatic_insights,
    build_gap_analysis,
    compute_kpi_summary,
    sentiment_distribution,
    strategic_recommendations,
    topic_distribution,
)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontSize=24,
            textColor=colors.HexColor("#0B3954"),
            spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            fontSize=16,
            textColor=colors.HexColor("#0B3954"),
            spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontSize=12,
            textColor=colors.HexColor("#0B3954"),
            spaceAfter=8,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontSize=10,
            leading=14,
        ),
    }


def _footer(canvas: Canvas, doc: SimpleDocTemplate) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(1.5 * cm, 1 * cm, f"Página {doc.page}")
    canvas.restoreState()


def _styled_table(data: list[list[object]], col_widths: list[float] | None = None) -> Table:
    table = Table(data, colWidths=col_widths)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3954")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6F9")]),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
            ]
        )
    )
    return table


def _bar_chart_from_counts(title: str, labels: list[str], values: list[float]) -> Drawing:
    drawing = Drawing(460, 220)
    drawing.add(String(10, 200, title, fontName="Helvetica-Bold", fontSize=10))

    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 25
    chart.height = 150
    chart.width = 390
    chart.data = [values or [0]]
    chart.strokeColor = colors.black
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max([1, *values]) * 1.2 if values else 1
    chart.valueAxis.valueStep = max(1, int(chart.valueAxis.valueMax / 5))
    chart.categoryAxis.categoryNames = labels or ["N/D"]
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.angle = 30
    chart.categoryAxis.labels.dy = -5
    chart.categoryAxis.labels.fontSize = 8
    chart.bars[0].fillColor = colors.HexColor("#1F77B4")
    drawing.add(chart)
    return drawing


def generate_pdf_report(
    output_path: str | Path,
    hotel_name: str,
    unified_df: pd.DataFrame,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    styles = _styles()

    summary_df, _ = compute_kpi_summary(unified_df)
    gap = build_gap_analysis(unified_df)
    insights = build_automatic_insights(unified_df)
    recommendations = strategic_recommendations(unified_df)
    sent_df = sentiment_distribution(unified_df)
    topic_df = topic_distribution(unified_df)

    story = []

    # 1) Portada Profesional
    story.append(Spacer(1, 4 * cm))
    story.append(Paragraph("Informe Integral de Experiencia Hotelera", styles["title"]))
    story.append(Paragraph(f"Hotel: <b>{hotel_name}</b>", styles["h1"]))
    story.append(Paragraph(f"Fecha de emisión: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["body"]))
    story.append(Spacer(1, 1 * cm))
    story.append(
        Paragraph(
            "Reporte consolidado de reseñas públicas y encuestas internas con análisis NLP, KPIs operativos y diagnóstico de brechas.",
            styles["body"],
        )
    )
    story.append(PageBreak())

    # 2) Resumen Ejecutivo General
    story.append(Paragraph("Resumen Ejecutivo General", styles["h1"]))
    story.append(
        Paragraph(
            "Tabla comparativa de KPIs entre la reputación pública (WEB) y operación interna (SURVEY).",
            styles["body"],
        )
    )
    table_data = [summary_df.columns.tolist()] + summary_df.values.tolist()
    story.append(_styled_table(table_data, col_widths=[7.0 * cm, 4.0 * cm, 4.0 * cm]))
    story.append(Spacer(1, 0.5 * cm))
    for text in insights:
        story.append(Paragraph(f"• {text}", styles["body"]))
    story.append(PageBreak())

    # 3) Bloque Granular - Reputación Web
    story.append(Paragraph("Bloque Granular - Reputación Web", styles["h1"]))
    web_sent = sent_df[sent_df["source_type"] == "WEB"]
    web_topic = topic_df[topic_df["source_type"] == "WEB"]
    story.append(
        _bar_chart_from_counts(
            "Distribución de sentimiento (WEB)",
            web_sent["sentiment"].astype(str).tolist(),
            web_sent["total"].astype(float).tolist(),
        )
    )
    story.append(Spacer(1, 0.4 * cm))
    story.append(
        _bar_chart_from_counts(
            "Tópicos predominantes (WEB)",
            web_topic["topic"].astype(str).tolist(),
            web_topic["total"].astype(float).tolist(),
        )
    )
    story.append(PageBreak())

    # 4) Bloque Granular - Operación Interna
    story.append(Paragraph("Bloque Granular - Operación Interna", styles["h1"]))
    survey_sent = sent_df[sent_df["source_type"] == "SURVEY"]
    survey_topic = topic_df[topic_df["source_type"] == "SURVEY"]
    story.append(
        _bar_chart_from_counts(
            "Distribución de sentimiento (SURVEY)",
            survey_sent["sentiment"].astype(str).tolist(),
            survey_sent["total"].astype(float).tolist(),
        )
    )
    story.append(Spacer(1, 0.4 * cm))
    story.append(
        _bar_chart_from_counts(
            "Tópicos predominantes (SURVEY)",
            survey_topic["topic"].astype(str).tolist(),
            survey_topic["total"].astype(float).tolist(),
        )
    )
    story.append(PageBreak())

    # 5) Diagnóstico de Brechas y Recomendaciones
    story.append(Paragraph("Diagnóstico de Brechas y Recomendaciones", styles["h1"]))
    story.append(
        Paragraph(
            (
                f"Brecha de sentimiento negativo (SURVEY - WEB): <b>{gap['gap_sentimiento_negativo']:.2f}</b> puntos. "
                f"Brecha de inconsistencias: <b>{gap['gap_inconsistencias']:.2f}</b> puntos."
            ),
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            (
                f"Tópico principal en WEB: <b>{gap['topico_web']}</b>. "
                f"Tópico principal en SURVEY: <b>{gap['topico_survey']}</b>."
            ),
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Recomendaciones estratégicas", styles["h2"]))
    for idx, rec in enumerate(recommendations, start=1):
        story.append(Paragraph(f"{idx}. {rec}", styles["body"]))

    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return output
