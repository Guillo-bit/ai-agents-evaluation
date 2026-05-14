"""Construcción de reporte PDF profesional con ReportLab."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from analytics import comparative_kpi_table, gap_analysis


def _style_palette() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=28,
            textColor=colors.HexColor("#0B3954"),
            spaceAfter=14,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#0B3954"),
            spaceBefore=10,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "body",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#1F2937"),
        ),
    }


def _table_from_dataframe(df: pd.DataFrame) -> Table:
    data = [df.columns.tolist()] + df.astype(str).values.tolist()
    table = Table(data, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3954")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return table


def _bar_chart(title: str, series: pd.Series, color: colors.Color) -> Drawing:
    drawing = Drawing(520, 220)
    clean_series = series.copy()
    if clean_series.empty:
        clean_series = pd.Series([0], index=["Sin datos"])

    values = [float(v) for v in clean_series.values]
    labels = [str(idx) for idx in clean_series.index]

    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 35
    chart.height = 140
    chart.width = 440
    chart.data = [values]
    chart.strokeColor = colors.HexColor("#64748B")
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(values) + 1
    chart.valueAxis.valueStep = max(1, int((max(values) + 1) // 5) or 1)
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.angle = 20
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.fontSize = 8
    chart.bars[0].fillColor = color

    drawing.add(String(45, 190, title, fontName="Helvetica-Bold", fontSize=11))
    drawing.add(chart)
    return drawing


def generate_pdf_report(hotel_name: str, merged: pd.DataFrame, output_path: Path | str) -> Path:
    """Genera reporte PDF con estructura obligatoria del SPEC."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    styles = _style_palette()
    report = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title=f"Reporte Hotelero - {hotel_name}",
    )

    elements = []

    # 1) Portada profesional
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    elements.append(Spacer(1, 2 * cm))
    elements.append(Paragraph("Informe Inteligente de Experiencia Hotelera", styles["title"]))
    elements.append(Paragraph(f"Hotel: <b>{hotel_name}</b>", styles["body"]))
    elements.append(Paragraph(f"Fecha de generación: {fecha}", styles["body"]))
    elements.append(Spacer(1, 0.8 * cm))
    elements.append(
        Paragraph(
            "Documento ejecutivo con análisis cuantitativo y cualitativo de reseñas web "
            "y encuestas internas, incluyendo diagnóstico de brechas operativas.",
            styles["body"],
        )
    )
    elements.append(Spacer(1, 1.2 * cm))

    # 2) Resumen Ejecutivo General
    elements.append(Paragraph("2. Resumen Ejecutivo General", styles["subtitle"]))
    comp_df = comparative_kpi_table(merged)
    elements.append(_table_from_dataframe(comp_df))
    elements.append(Spacer(1, 0.6 * cm))

    # 3) Bloque Granular - Reputación Web
    elements.append(Paragraph("3. Bloque Granular - Reputación Web", styles["subtitle"]))
    web = merged[(merged["source_type"] == "WEB") & merged["status"].notna()].copy()
    web_sent = web["sentiment"].value_counts()
    web_topic = web["topic"].value_counts()
    elements.append(
        Paragraph(
            "Este bloque resume cómo perciben los huéspedes la experiencia pública del hotel "
            "en plataformas digitales.",
            styles["body"],
        )
    )
    elements.append(_bar_chart("Sentimientos en Reseñas Web", web_sent, colors.HexColor("#2563EB")))
    elements.append(_bar_chart("Tópicos en Reseñas Web", web_topic, colors.HexColor("#0EA5A4")))

    # 4) Bloque Granular - Operación Interna
    elements.append(Paragraph("4. Bloque Granular - Operación Interna", styles["subtitle"]))
    survey = merged[(merged["source_type"] == "SURVEY") & merged["status"].notna()].copy()
    survey_sent = survey["sentiment"].value_counts()
    survey_topic = survey["topic"].value_counts()
    elements.append(
        Paragraph(
            "Este bloque refleja señales internas levantadas en encuestas privadas y su "
            "impacto en satisfacción y esfuerzo percibido.",
            styles["body"],
        )
    )
    elements.append(_bar_chart("Sentimientos en Encuestas", survey_sent, colors.HexColor("#F59E0B")))
    elements.append(_bar_chart("Tópicos en Encuestas", survey_topic, colors.HexColor("#7C3AED")))

    # 5) Diagnóstico de Brechas + recomendaciones
    elements.append(Paragraph("5. Diagnóstico de Brechas y Recomendaciones", styles["subtitle"]))
    gap = gap_analysis(merged)
    for idx, line in enumerate(gap["brechas"], start=1):
        elements.append(Paragraph(f"<b>Brecha {idx}:</b> {line}", styles["body"]))
        elements.append(Spacer(1, 0.12 * cm))

    elements.append(Spacer(1, 0.2 * cm))
    elements.append(Paragraph("Recomendaciones estratégicas:", styles["body"]))
    for i, rec in enumerate(gap["recomendaciones"][:4], start=1):
        elements.append(Paragraph(f"{i}. {rec}", styles["body"]))

    report.build(elements)
    return output
