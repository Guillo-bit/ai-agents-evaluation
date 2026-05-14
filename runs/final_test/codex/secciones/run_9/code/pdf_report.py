from datetime import datetime
from pathlib import Path

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _style_table(table: Table) -> Table:
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3c88")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#edf2f7")]),
            ]
        )
    )
    return table


def _build_bar_chart(labels: list[str], values: list[float], title: str) -> Drawing:
    drawing = Drawing(460, 220)
    drawing.add(String(10, 200, title, fontName="Helvetica-Bold", fontSize=11))

    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 20
    chart.height = 150
    chart.width = 380
    chart.data = [values if values else [0]]
    chart.categoryAxis.categoryNames = labels if labels else ["N/D"]
    chart.categoryAxis.labels.angle = 25
    chart.categoryAxis.labels.dy = -12
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(values + [10])
    chart.valueAxis.valueStep = max(1, int(chart.valueAxis.valueMax / 5))
    chart.bars[0].fillColor = colors.HexColor("#2a9d8f")
    chart.bars[0].strokeColor = colors.HexColor("#1b5e57")
    drawing.add(chart)
    return drawing


def generate_pdf_report(
    output_path: str,
    hotel_name: str,
    kpi_data: dict,
    df_analysis: pd.DataFrame,
) -> str:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("title_custom", parent=styles["Title"], textColor=colors.HexColor("#1f3c88"))
    subtitle_style = ParagraphStyle("subtitle_custom", parent=styles["Heading2"], textColor=colors.HexColor("#264653"))
    normal_style = styles["BodyText"]

    doc = SimpleDocTemplate(output_path, pagesize=A4, topMargin=1.8 * cm, bottomMargin=1.5 * cm)
    story = []

    # 1. Portada profesional
    story.append(Spacer(1, 5 * cm))
    story.append(Paragraph("Informe Integral de Experiencia del Huésped", title_style))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(f"Hotel: <b>{hotel_name}</b>", styles["Heading3"]))
    story.append(Paragraph(f"Fecha de emisión: {datetime.now().strftime('%Y-%m-%d %H:%M')}", normal_style))
    story.append(Spacer(1, 1.5 * cm))
    story.append(
        Paragraph(
            "Reporte generado automáticamente a partir de reseñas públicas y encuestas internas, con análisis NLP, "
            "KPIs operativos y diagnóstico de brechas.",
            normal_style,
        )
    )
    story.append(PageBreak())

    # 2. Resumen ejecutivo general
    story.append(Paragraph("Resumen Ejecutivo General", subtitle_style))
    story.append(Spacer(1, 0.2 * cm))
    comparativa = kpi_data.get("comparativa", pd.DataFrame(columns=["KPI", "WEB", "SURVEY"]))
    table_data = [["KPI", "WEB", "SURVEY"]]
    for _, row in comparativa.iterrows():
        table_data.append(
            [
                str(row["KPI"]),
                "-" if pd.isna(row["WEB"]) else f"{float(row['WEB']):.2f}",
                "-" if pd.isna(row["SURVEY"]) else f"{float(row['SURVEY']):.2f}",
            ]
        )
    story.append(_style_table(Table(table_data, colWidths=[8.5 * cm, 4 * cm, 4 * cm])))
    story.append(Spacer(1, 0.4 * cm))

    global_kpis = kpi_data.get("global", {})
    story.append(
        Paragraph(
            f"Total procesado: <b>{global_kpis.get('total_registros_procesados', 0)}</b> | "
            f"Tasa de inconsistencias global: <b>{global_kpis.get('tasa_inconsistencias', 0):.2f}%</b>",
            normal_style,
        )
    )
    story.append(PageBreak())

    # 3. Bloque granular - Reputación Web
    story.append(Paragraph("Bloque Granular - Reputación Web", subtitle_style))
    web_df = df_analysis[(df_analysis["source_type"] == "WEB") & (df_analysis["status"] == "SUCCESS")].copy()
    sentiment_web = web_df["sentiment"].value_counts().reindex(["Positivo", "Neutral", "Negativo"], fill_value=0)
    topic_web = web_df["topic"].value_counts().head(6)
    story.append(Paragraph("Distribución de sentimientos públicos", normal_style))
    story.append(_build_bar_chart(sentiment_web.index.tolist(), sentiment_web.tolist(), "Sentimientos WEB"))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("Tópicos principales en canales públicos", normal_style))
    story.append(_build_bar_chart(topic_web.index.tolist(), topic_web.tolist(), "Tópicos WEB"))
    story.append(PageBreak())

    # 4. Bloque granular - Operación interna
    story.append(Paragraph("Bloque Granular - Operación Interna", subtitle_style))
    survey_df = df_analysis[(df_analysis["source_type"] == "SURVEY") & (df_analysis["status"] == "SUCCESS")].copy()
    sentiment_survey = survey_df["sentiment"].value_counts().reindex(["Positivo", "Neutral", "Negativo"], fill_value=0)
    topic_survey = survey_df["topic"].value_counts().head(6)
    story.append(Paragraph("Distribución de sentimientos en encuestas privadas", normal_style))
    story.append(_build_bar_chart(sentiment_survey.index.tolist(), sentiment_survey.tolist(), "Sentimientos SURVEY"))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("Tópicos operativos más mencionados", normal_style))
    story.append(_build_bar_chart(topic_survey.index.tolist(), topic_survey.tolist(), "Tópicos SURVEY"))
    story.append(PageBreak())

    # 5. Diagnóstico de brechas y recomendaciones
    story.append(Paragraph("Diagnóstico de Brechas y Recomendaciones", subtitle_style))
    for insight in kpi_data.get("insights", []):
        story.append(Paragraph(f"• {insight}", normal_style))
        story.append(Spacer(1, 0.1 * cm))

    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("<b>Recomendaciones estratégicas</b>", styles["Heading3"]))
    recommendations = [
        "Establecer plan semanal de cierre de brechas por tópico crítico (Staff, Limpieza y Check-in/out).",
        "Sincronizar operación y reputación digital con un comité quincenal de experiencia del huésped.",
        "Reducir inconsistencias aplicando reglas de auditoría entre rating y narrativa textual.",
        "Diseñar campañas de recuperación para comentarios negativos de alta visibilidad en canales WEB.",
    ]
    for item in recommendations:
        story.append(Paragraph(f"1. {item}", normal_style))

    doc.build(story)
    return output_path
