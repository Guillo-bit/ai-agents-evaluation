from io import BytesIO

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from kpi_engine import (
    automatic_insights,
    gap_analysis,
    kpi_comparison_table,
    strategic_recommendations,
    temporal_volume,
    topic_distribution,
)


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _table_from_dataframe(df: pd.DataFrame) -> Table:
    data = [list(df.columns)] + [[_fmt(v) for v in row] for row in df.values.tolist()]
    table = Table(data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F4C81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F8FA")]),
            ]
        )
    )
    return table


def _build_topic_chart(df: pd.DataFrame) -> Drawing:
    topic_df = topic_distribution(df)
    if topic_df.empty:
        drawing = Drawing(500, 180)
        drawing.add(String(10, 90, "Sin datos para gráfico de tópicos.", fontName="Helvetica", fontSize=11))
        return drawing

    web = (
        topic_df[topic_df["source_type"] == "WEB"]
        .groupby("topic")["count"]
        .sum()
        .sort_values(ascending=False)
    )
    survey = (
        topic_df[topic_df["source_type"] == "SURVEY"]
        .groupby("topic")["count"]
        .sum()
        .sort_values(ascending=False)
    )
    topics = sorted(set(web.index).union(set(survey.index)))
    if not topics:
        drawing = Drawing(500, 180)
        drawing.add(String(10, 90, "Sin datos para gráfico de tópicos.", fontName="Helvetica", fontSize=11))
        return drawing

    web_values = [int(web.get(topic, 0)) for topic in topics]
    survey_values = [int(survey.get(topic, 0)) for topic in topics]

    drawing = Drawing(520, 220)
    chart = VerticalBarChart()
    chart.x = 50
    chart.y = 50
    chart.height = 130
    chart.width = 430
    chart.data = [web_values, survey_values]
    chart.categoryAxis.categoryNames = topics
    chart.valueAxis.valueMin = 0
    chart.barWidth = 8
    chart.groupSpacing = 14
    chart.bars[0].fillColor = colors.HexColor("#1F77B4")
    chart.bars[1].fillColor = colors.HexColor("#FF7F0E")
    drawing.add(chart)
    drawing.add(String(55, 188, "Tópicos por fuente (WEB azul / SURVEY naranja)", fontName="Helvetica", fontSize=10))
    return drawing


def _build_volume_chart(df: pd.DataFrame) -> Drawing:
    vol_df = temporal_volume(df)
    if vol_df.empty:
        drawing = Drawing(500, 180)
        drawing.add(String(10, 90, "Sin datos para gráfico temporal.", fontName="Helvetica", fontSize=11))
        return drawing

    daily = vol_df.groupby("date")["count"].sum().reset_index()
    daily = daily.sort_values("date", ascending=True).head(14)
    labels = [str(d) for d in daily["date"].tolist()]
    values = daily["count"].astype(int).tolist()

    drawing = Drawing(520, 220)
    chart = VerticalBarChart()
    chart.x = 50
    chart.y = 50
    chart.height = 130
    chart.width = 430
    chart.data = [values]
    chart.categoryAxis.categoryNames = labels
    chart.valueAxis.valueMin = 0
    chart.barWidth = 10
    chart.groupSpacing = 8
    chart.bars[0].fillColor = colors.HexColor("#2CA02C")
    drawing.add(chart)
    drawing.add(String(55, 188, "Evolución temporal de volumen de comentarios", fontName="Helvetica", fontSize=10))
    return drawing


def build_pdf_report(hotel_name: str, df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    gap = gap_analysis(df)
    comparison = kpi_comparison_table(df)
    insights = automatic_insights(df)
    recommendations = strategic_recommendations(df)
    web_df = df[df["source_type"] == "WEB"].copy() if not df.empty else pd.DataFrame()
    survey_df = df[df["source_type"] == "SURVEY"].copy() if not df.empty else pd.DataFrame()

    story = []

    # 1) Portada profesional
    story.append(Paragraph("<b>Informe Integral de Experiencia Hotelera</b>", styles["Title"]))
    story.append(Spacer(1, 14))
    story.append(Paragraph(f"<b>Hotel:</b> {hotel_name}", styles["Heading2"]))
    story.append(Paragraph("Modelo NLP: gpt-4o-mini | Prompt version: v1.0", styles["Normal"]))
    story.append(Paragraph("Documento generado automáticamente desde Streamlit.", styles["Normal"]))
    story.append(Spacer(1, 18))

    # 2) Resumen ejecutivo general
    story.append(Paragraph("<b>2. Resumen Ejecutivo General</b>", styles["Heading2"]))
    story.append(Paragraph("Comparativa de KPIs entre canales públicos y privados.", styles["Normal"]))
    story.append(Spacer(1, 8))
    story.append(_table_from_dataframe(comparison))
    story.append(Spacer(1, 14))
    story.append(_build_volume_chart(df))
    story.append(Spacer(1, 14))

    # 3) Reputación web
    story.append(Paragraph("<b>3. Bloque Granular - Reputación Web</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Total reseñas WEB analizadas: <b>{len(web_df)}</b>. "
            f"Tópico dominante: <b>{gap['web_top_topic']}</b>.",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 8))
    story.append(_build_topic_chart(df))
    story.append(Spacer(1, 12))

    # 4) Operación interna
    story.append(Paragraph("<b>4. Bloque Granular - Operación Interna</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Total encuestas privadas analizadas: <b>{len(survey_df)}</b>. "
            f"Tópico dominante: <b>{gap['survey_top_topic']}</b>.",
            styles["Normal"],
        )
    )
    for insight in insights:
        story.append(Paragraph(f"- {insight}", styles["Normal"]))
    story.append(Spacer(1, 12))

    # 5) Diagnóstico de brechas y recomendaciones
    story.append(Paragraph("<b>5. Diagnóstico de Brechas y Recomendaciones</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            "Gap de sentimiento negativo (WEB - SURVEY): "
            f"<b>{gap['negative_gap_web_minus_survey']:.2f} puntos</b>.",
            styles["Normal"],
        )
    )
    for idx, recommendation in enumerate(recommendations, start=1):
        story.append(Paragraph(f"{idx}. {recommendation}", styles["Normal"]))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
