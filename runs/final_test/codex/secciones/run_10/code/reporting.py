"""Generación de reporte PDF profesional."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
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
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String


def _styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            textColor=colors.HexColor("#0B2545"),
            spaceAfter=16,
            alignment=1,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#1F4068"),
            alignment=1,
        ),
        "heading": ParagraphStyle(
            "heading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            textColor=colors.HexColor("#0B2545"),
            spaceBefore=10,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "body",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leftIndent=14,
            bulletIndent=4,
            leading=14,
        ),
    }


def _table_from_dataframe(df: pd.DataFrame) -> Table:
    table_df = df.copy()
    table_df = table_df.replace({np.nan: "-"})
    data = [list(table_df.columns)] + table_df.values.tolist()

    table = Table(data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B2545")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F8FA")]),
            ]
        )
    )
    return table


def _build_sentiment_chart(feedback_df: pd.DataFrame) -> Drawing:
    success = feedback_df[feedback_df["status"] == "SUCCESS"].copy()
    summary = (
        success.groupby(["source_type", "sentiment"]).size().unstack(fill_value=0)
        if not success.empty
        else pd.DataFrame(index=["WEB", "SURVEY"])
    )

    for source in ["WEB", "SURVEY"]:
        if source not in summary.index:
            summary.loc[source] = 0
    for sentiment in ["Positivo", "Neutral", "Negativo"]:
        if sentiment not in summary.columns:
            summary[sentiment] = 0

    summary = summary.loc[["WEB", "SURVEY"], ["Positivo", "Neutral", "Negativo"]]

    drawing = Drawing(500, 230)
    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 50
    chart.height = 140
    chart.width = 360
    chart.data = [summary.loc["WEB"].tolist(), summary.loc["SURVEY"].tolist()]
    chart.categoryAxis.categoryNames = ["Positivo", "Neutral", "Negativo"]
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(5, int(summary.values.max()) + 2)
    chart.valueAxis.valueStep = 1

    chart.bars[0].fillColor = colors.HexColor("#2A9D8F")
    chart.bars[1].fillColor = colors.HexColor("#E76F51")

    drawing.add(chart)
    drawing.add(String(45, 200, "WEB", fontName="Helvetica-Bold", fontSize=9, fillColor=colors.HexColor("#2A9D8F")))
    drawing.add(String(90, 200, "SURVEY", fontName="Helvetica-Bold", fontSize=9, fillColor=colors.HexColor("#E76F51")))
    drawing.add(String(45, 214, "Distribución de sentimientos por fuente", fontName="Helvetica-Bold", fontSize=11))
    return drawing


def _build_topic_chart(feedback_df: pd.DataFrame, source_type: str, title: str) -> Drawing:
    success = feedback_df[(feedback_df["status"] == "SUCCESS") & (feedback_df["source_type"] == source_type)].copy()
    grouped = success.groupby("topic").size().sort_values(ascending=False).head(6)

    if grouped.empty:
        grouped = pd.Series({"Sin datos": 0})

    drawing = Drawing(500, 220)
    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 50
    chart.height = 130
    chart.width = 380
    chart.data = [grouped.tolist()]
    chart.categoryAxis.categoryNames = grouped.index.tolist()
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(5, int(grouped.max()) + 2)
    chart.valueAxis.valueStep = 1
    chart.bars[0].fillColor = colors.HexColor("#4C78A8")

    drawing.add(chart)
    drawing.add(String(45, 195, title, fontName="Helvetica-Bold", fontSize=11))
    return drawing


def build_pdf_report(
    output_path: str,
    hotel_name: str,
    feedback_df: pd.DataFrame,
    comparative_table: pd.DataFrame,
    survey_kpis: dict[str, float],
    insights: list[str],
    gap_analysis: dict[str, object],
) -> str:
    """Construye el reporte PDF final en disco."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    styles = _styles()
    story = []

    # 1) Portada Profesional
    story.append(Spacer(1, 3 * cm))
    story.append(Paragraph("Informe Integral de Experiencia Hotelera", styles["title"]))
    story.append(Paragraph(hotel_name or "Hotel sin nombre", styles["subtitle"]))
    story.append(Spacer(1, 1 * cm))
    story.append(Paragraph(f"Fecha de emisión: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["subtitle"]))
    story.append(Paragraph("Analítica unificada de reseñas web y encuestas internas", styles["subtitle"]))
    story.append(PageBreak())

    # 2) Resumen Ejecutivo General
    story.append(Paragraph("2. Resumen Ejecutivo General", styles["heading"]))
    story.append(
        Paragraph(
            "Comparativa de indicadores clave entre fuentes públicas y privadas.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 8))
    story.append(_table_from_dataframe(comparative_table))
    story.append(Spacer(1, 12))

    story.append(Paragraph("KPIs Cuantitativos de Encuestas", styles["heading"]))
    kpi_df = pd.DataFrame(
        {
            "Indicador": ["Sat. Llegada", "NPS", "CSAT", "CES"],
            "Valor": [
                f"{survey_kpis.get('sat_llegada', 0):.2f}%",
                f"{survey_kpis.get('nps', 0):.2f}",
                f"{survey_kpis.get('csat', 0):.2f}%",
                f"{survey_kpis.get('ces', 0):.2f}",
            ],
        }
    )
    story.append(_table_from_dataframe(kpi_df))
    story.append(Spacer(1, 12))
    story.append(_build_sentiment_chart(feedback_df))
    story.append(PageBreak())

    # 3) Bloque Granular - Reputación Web
    story.append(Paragraph("3. Bloque Granular - Reputación Web", styles["heading"]))
    story.append(
        Paragraph(
            "Análisis cualitativo de la conversación pública: temas dominantes y polaridad de sentimiento.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 8))
    story.append(_build_topic_chart(feedback_df, "WEB", "Top tópicos en reseñas web"))
    story.append(PageBreak())

    # 4) Bloque Granular - Operación Interna
    story.append(Paragraph("4. Bloque Granular - Operación Interna", styles["heading"]))
    story.append(
        Paragraph(
            "Diagnóstico de encuestas privadas para validar fricciones operativas internas.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 8))
    story.append(_build_topic_chart(feedback_df, "SURVEY", "Top tópicos en encuestas internas"))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Insights Automáticos", styles["heading"]))
    for insight in insights:
        story.append(Paragraph(insight, styles["bullet"], bulletText="•"))
    story.append(PageBreak())

    # 5) Diagnóstico de Brechas y Recomendaciones
    story.append(Paragraph("5. Diagnóstico de Brechas y Recomendaciones", styles["heading"]))
    story.append(Paragraph(str(gap_analysis.get("diagnosis", "Sin diagnóstico disponible.")), styles["body"]))
    story.append(Spacer(1, 8))

    gap_table = gap_analysis.get("gap_table", pd.DataFrame())
    if isinstance(gap_table, pd.DataFrame) and not gap_table.empty:
        printable = gap_table.copy()
        printable["WEB"] = printable["WEB"].round(2)
        printable["SURVEY"] = printable["SURVEY"].round(2)
        printable["gap_web_minus_survey"] = printable["gap_web_minus_survey"].round(2)
        story.append(_table_from_dataframe(printable))
        story.append(Spacer(1, 12))

    story.append(Paragraph("Recomendaciones Estratégicas", styles["heading"]))
    recommendations = gap_analysis.get("recommendations", [])
    for recommendation in recommendations:
        story.append(Paragraph(str(recommendation), styles["bullet"], bulletText="•"))

    doc = SimpleDocTemplate(
        str(destination),
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="Informe Hotelero",
        author="Sistema de Analítica Hotelera",
    )
    doc.build(story)

    return str(destination)
