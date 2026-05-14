from datetime import datetime
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String

from kpi_engine import auto_insights, gap_analysis, web_survey_kpi_table


def _table_from_df(df: pd.DataFrame) -> Table:
    data = [list(df.columns)] + df.values.tolist()
    table = Table(data, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#F7FAFC")]),
            ]
        )
    )
    return table


def _bar_chart(title: str, labels: list[str], values: list[float]) -> Drawing:
    if not labels:
        labels = ["Sin datos"]
        values = [0]

    drawing = Drawing(460, 230)
    drawing.add(String(10, 208, title, fontName="Helvetica-Bold", fontSize=12))

    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 25
    chart.height = 165
    chart.width = 390
    chart.data = [values]
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(max(values) * 1.2, 1)
    chart.valueAxis.valueStep = max(chart.valueAxis.valueMax / 5, 1)
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.angle = 25
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.bars[0].fillColor = colors.HexColor("#2E86AB")
    chart.bars[0].strokeColor = colors.HexColor("#1C5775")
    drawing.add(chart)
    return drawing


def generate_pdf_report(
    hotel_name: str,
    analysis_df: pd.DataFrame,
    survey_df: pd.DataFrame,
    output_path: str = "data/reporte_hotelero.pdf",
) -> str:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TituloPortada",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=26,
        textColor=colors.HexColor("#1F3A5F"),
        leading=30,
    )
    subtitle_style = ParagraphStyle(
        "Subtitulo",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        textColor=colors.HexColor("#2C3E50"),
    )
    body_style = ParagraphStyle(
        "Cuerpo",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
    )

    story = []

    # 1) Portada profesional
    story.append(Spacer(1, 140))
    story.append(Paragraph("Informe Integral de Experiencia Hotelera", title_style))
    story.append(Spacer(1, 28))
    story.append(Paragraph(f"Hotel: <b>{hotel_name}</b>", styles["Heading2"]))
    story.append(Paragraph(f"Fecha de emision: {datetime.now().strftime('%Y-%m-%d %H:%M')}", body_style))
    story.append(Spacer(1, 20))
    story.append(
        Paragraph(
            "Fuentes analizadas: Reseñas Web publicas + Encuestas internas. "
            "Procesamiento NLP con clasificacion de sentimiento y topicos.",
            body_style,
        )
    )
    story.append(PageBreak())

    # 2) Resumen ejecutivo general (tabla KPI web vs encuestas)
    story.append(Paragraph("Resumen Ejecutivo General", subtitle_style))
    story.append(Spacer(1, 8))
    kpi_table = web_survey_kpi_table(analysis_df, survey_df).copy()
    for col in ["Web", "Encuestas"]:
        kpi_table[col] = kpi_table[col].map(lambda x: f"{float(x):.2f}")
    story.append(_table_from_df(kpi_table))
    story.append(Spacer(1, 14))
    for insight in auto_insights(analysis_df, survey_df):
        story.append(Paragraph(f"- {insight}", body_style))
    story.append(PageBreak())

    # 3) Bloque granular - reputacion web
    story.append(Paragraph("Bloque Granular - Reputacion Web", subtitle_style))
    story.append(Spacer(1, 8))
    web_data = analysis_df[(analysis_df["source_type"] == "WEB") & (analysis_df["status"] == "SUCCESS")].copy()
    web_sent = (
        web_data.groupby("sentiment").size().reset_index(name="count").sort_values("count", ascending=False)
        if not web_data.empty
        else pd.DataFrame(columns=["sentiment", "count"])
    )
    story.append(Paragraph("Distribucion de sentimiento en reseñas publicas.", body_style))
    story.append(_bar_chart("Sentimiento WEB", web_sent["sentiment"].tolist(), web_sent["count"].tolist()))
    web_topics = (
        web_data.groupby("topic").size().reset_index(name="count").sort_values("count", ascending=False)
        if not web_data.empty
        else pd.DataFrame(columns=["topic", "count"])
    )
    story.append(_bar_chart("Topicos WEB", web_topics["topic"].tolist(), web_topics["count"].tolist()))
    story.append(PageBreak())

    # 4) Bloque granular - operacion interna
    story.append(Paragraph("Bloque Granular - Operacion Interna", subtitle_style))
    story.append(Spacer(1, 8))
    survey_data = analysis_df[(analysis_df["source_type"] == "SURVEY") & (analysis_df["status"] == "SUCCESS")].copy()
    survey_sent = (
        survey_data.groupby("sentiment").size().reset_index(name="count").sort_values("count", ascending=False)
        if not survey_data.empty
        else pd.DataFrame(columns=["sentiment", "count"])
    )
    story.append(Paragraph("Percepcion cualitativa en encuestas privadas.", body_style))
    story.append(_bar_chart("Sentimiento SURVEY", survey_sent["sentiment"].tolist(), survey_sent["count"].tolist()))
    survey_topics = (
        survey_data.groupby("topic").size().reset_index(name="count").sort_values("count", ascending=False)
        if not survey_data.empty
        else pd.DataFrame(columns=["topic", "count"])
    )
    story.append(_bar_chart("Topicos SURVEY", survey_topics["topic"].tolist(), survey_topics["count"].tolist()))
    story.append(PageBreak())

    # 5) Diagnostico de brechas + recomendaciones
    gaps = gap_analysis(analysis_df)
    story.append(Paragraph("Diagnostico de Brechas y Recomendaciones", subtitle_style))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            f"Brecha de sentimiento positivo WEB vs SURVEY: <b>{gaps['gap_sentimiento_pp']:.2f} pp</b>.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"Topico dominante WEB: <b>{gaps['topico_web']}</b> | "
            f"Topico dominante SURVEY: <b>{gaps['topico_encuestas']}</b>.",
            body_style,
        )
    )
    story.append(Spacer(1, 10))
    recomendaciones = [
        "Estandarizar protocolos de check-in/out para reducir friccion operativa.",
        "Implementar plan quincenal de calidad de limpieza con auditorias cruzadas.",
        "Reentrenar al staff en respuesta de servicio para casos de alta friccion.",
        "Ajustar estrategia precio-valor y comunicar mejoras visibles en canales web.",
    ]
    story.append(Paragraph("<b>Recomendaciones estrategicas:</b>", body_style))
    for idx, rec in enumerate(recomendaciones, start=1):
        story.append(Paragraph(f"{idx}. {rec}", body_style))

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    doc.build(story)
    return output_path
