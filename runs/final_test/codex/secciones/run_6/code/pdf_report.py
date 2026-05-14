from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from kpi_engine import (
    build_gap_analysis,
    build_recommendations,
    compute_kpis_by_source,
    generate_automatic_insights,
    prepare_analysis_dataframe,
    sentiment_distribution,
    topic_distribution,
)


def _fmt_value(value: float | int | str) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "N/D"
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return "N/D"
    if isinstance(value, (float, np.floating)):
        return f"{value:.2f}"
    return str(value)


def _build_bar_chart(series: pd.Series, title: str, width: int = 460, height: int = 220) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(String(10, height - 16, title, fontName="Helvetica-Bold", fontSize=11))

    if series.empty:
        drawing.add(String(10, height - 42, "Sin datos suficientes", fontName="Helvetica", fontSize=10))
        return drawing

    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 30
    chart.height = 140
    chart.width = width - 70
    chart.data = [series.tolist()]
    chart.categoryAxis.categoryNames = [str(x)[:20] for x in series.index.tolist()]
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(series.max() * 1.3, 1)
    chart.valueAxis.valueStep = max(1, int(round(chart.valueAxis.valueMax / 5, 0)))
    chart.bars[0].fillColor = colors.HexColor("#1f77b4")
    chart.bars[0].strokeColor = colors.HexColor("#1f77b4")
    chart.categoryAxis.labels.angle = 20
    chart.categoryAxis.labels.dy = -10
    chart.categoryAxis.labels.fontSize = 8

    drawing.add(chart)
    return drawing


def _build_kpi_table(kpi_df: pd.DataFrame) -> Table:
    expected_order = [
        "Fuente",
        "Registros",
        "Sat. Llegada (%)",
        "NPS",
        "CSAT (%)",
        "CES (1-5)",
        "Inconsistencias (%)",
    ]

    if kpi_df.empty:
        data = [expected_order, ["Sin datos", "0", "N/D", "N/D", "N/D", "N/D", "N/D"]]
    else:
        data = [expected_order]
        for _, row in kpi_df.iterrows():
            data.append([_fmt_value(row.get(col)) for col in expected_order])

    table = Table(data, colWidths=[2.2 * cm, 2.2 * cm, 2.8 * cm, 2.2 * cm, 2.6 * cm, 2.3 * cm, 3.0 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#003049")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8f9fa")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#ced4da")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return table


def _section_title(text: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    return Paragraph(text, styles["Heading2"])


def generate_pdf_report(hotel_name: str, analysis_df: pd.DataFrame, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prepared = prepare_analysis_dataframe(analysis_df)
    kpi_df = compute_kpis_by_source(prepared)
    gap = build_gap_analysis(prepared)
    recommendations = build_recommendations(prepared)
    insights = generate_automatic_insights(prepared)

    sentiments = sentiment_distribution(prepared)
    topics = topic_distribution(prepared)

    web_sent_series = (
        sentiments[sentiments["source_type"] == "WEB"].set_index("sentiment")["count"]
        if not sentiments.empty
        else pd.Series(dtype=float)
    )
    survey_sent_series = (
        sentiments[sentiments["source_type"] == "SURVEY"].set_index("sentiment")["count"]
        if not sentiments.empty
        else pd.Series(dtype=float)
    )

    web_topic_series = (
        topics[topics["source_type"] == "WEB"].set_index("topic")["count"].head(6)
        if not topics.empty
        else pd.Series(dtype=float)
    )
    survey_topic_series = (
        topics[topics["source_type"] == "SURVEY"].set_index("topic")["count"].head(6)
        if not topics.empty
        else pd.Series(dtype=float)
    )

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=26,
            leading=30,
            textColor=colors.HexColor("#003049"),
            spaceAfter=16,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NormalSmall",
            parent=styles["BodyText"],
            fontSize=10,
            leading=14,
        )
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.5 * cm,
        title=f"Informe Hotelero - {hotel_name}",
    )

    story = []

    # 1) Portada profesional
    story.append(Spacer(1, 4 * cm))
    story.append(Paragraph("Informe Integral de Experiencia Hotelera", styles["CoverTitle"]))
    story.append(Paragraph(f"Hotel: <b>{hotel_name}</b>", styles["Heading3"]))
    story.append(Spacer(1, 0.7 * cm))
    story.append(
        Paragraph(
            "Análisis unificado de reseñas web y encuestas internas con procesamiento NLP y KPIs operativos.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 3.5 * cm))
    story.append(
        Paragraph(
            f"Fecha de generación: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["NormalSmall"],
        )
    )
    story.append(Paragraph("Versión de prompt: v1.0", styles["NormalSmall"]))
    story.append(PageBreak())

    # 2) Resumen Ejecutivo General
    story.append(_section_title("2. Resumen Ejecutivo General", styles))
    story.append(
        Paragraph(
            "Comparativa de KPIs clave entre reputación pública (WEB) y operación interna (SURVEY).",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(_build_kpi_table(kpi_df))
    story.append(Spacer(1, 0.5 * cm))

    for insight in insights[:3]:
        story.append(Paragraph(f"• {insight}", styles["NormalSmall"]))

    story.append(Spacer(1, 0.5 * cm))
    story.append(_build_bar_chart(web_sent_series, "Sentimiento WEB"))
    story.append(Spacer(1, 0.2 * cm))
    story.append(_build_bar_chart(survey_sent_series, "Sentimiento SURVEY"))
    story.append(PageBreak())

    # 3) Bloque Granular - Reputación Web
    story.append(_section_title("3. Bloque Granular - Reputación Web", styles))
    story.append(
        Paragraph(
            "Lectura detallada de la percepción pública en canales digitales y plataformas de reseñas.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(_build_bar_chart(web_topic_series, "Tópicos más mencionados en WEB"))

    web_subset = prepared[prepared["source_type"] == "WEB"].copy()
    web_total = len(web_subset)
    web_neg = int((web_subset.get("sentiment") == "Negativo").sum()) if web_total else 0
    web_pos = int((web_subset.get("sentiment") == "Positivo").sum()) if web_total else 0
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            f"Registros WEB analizados: <b>{web_total}</b>. Positivos: <b>{web_pos}</b>. Negativos: <b>{web_neg}</b>.",
            styles["NormalSmall"],
        )
    )
    story.append(PageBreak())

    # 4) Bloque Granular - Operación Interna
    story.append(_section_title("4. Bloque Granular - Operación Interna", styles))
    story.append(
        Paragraph(
            "Análisis cualitativo de encuestas privadas para identificar fricciones del servicio en operación.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(_build_bar_chart(survey_topic_series, "Tópicos más mencionados en SURVEY"))

    survey_subset = prepared[prepared["source_type"] == "SURVEY"].copy()
    survey_total = len(survey_subset)
    survey_neg = int((survey_subset.get("sentiment") == "Negativo").sum()) if survey_total else 0
    survey_pos = int((survey_subset.get("sentiment") == "Positivo").sum()) if survey_total else 0
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            f"Registros SURVEY analizados: <b>{survey_total}</b>. Positivos: <b>{survey_pos}</b>. Negativos: <b>{survey_neg}</b>.",
            styles["NormalSmall"],
        )
    )
    story.append(PageBreak())

    # 5) Diagnóstico de Brechas y Recomendaciones
    story.append(_section_title("5. Diagnóstico de Brechas y Recomendaciones", styles))
    story.append(Paragraph(f"<b>Gap Analysis:</b> {gap['resumen']}", styles["BodyText"]))
    story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph(f"<b>Brecha principal:</b> {gap['brecha_principal']}", styles["BodyText"]))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("<b>Recomendaciones estratégicas:</b>", styles["BodyText"]))
    for idx, recommendation in enumerate(recommendations[:4], start=1):
        story.append(Paragraph(f"{idx}. {recommendation}", styles["NormalSmall"]))

    doc.build(story)
    return output_path
