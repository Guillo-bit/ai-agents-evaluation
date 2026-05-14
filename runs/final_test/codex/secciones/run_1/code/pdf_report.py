from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from analytics import build_gap_analysis, comparative_kpi_table, compute_sentiment_distribution, compute_topic_distribution

PDF_OUTPUT_PATH = Path("data/reporte_hotelero.pdf")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleHotel",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=26,
            textColor=colors.HexColor("#0B3954"),
            alignment=1,
            spaceAfter=14,
        ),
        "h1": ParagraphStyle(
            "Heading1Hotel",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            textColor=colors.HexColor("#0B3954"),
            spaceBefore=12,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "Heading2Hotel",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            textColor=colors.HexColor("#1F4E79"),
            spaceBefore=8,
            spaceAfter=6,
        ),
        "normal": ParagraphStyle(
            "BodyHotel",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
        ),
        "bullet": ParagraphStyle(
            "BulletHotel",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            leftIndent=14,
        ),
    }


def _build_sentiment_chart(analysis_df: pd.DataFrame) -> Drawing:
    dist = compute_sentiment_distribution(analysis_df)

    sentiments = ["Positivo", "Neutral", "Negativo"]
    web = [0, 0, 0]
    survey = [0, 0, 0]

    for idx, sentiment in enumerate(sentiments):
        web_value = dist[(dist["source_type"] == "WEB") & (dist["sentiment"] == sentiment)]
        survey_value = dist[(dist["source_type"] == "SURVEY") & (dist["sentiment"] == sentiment)]
        web[idx] = int(web_value["conteo"].iloc[0]) if not web_value.empty else 0
        survey[idx] = int(survey_value["conteo"].iloc[0]) if not survey_value.empty else 0

    drawing = Drawing(460, 230)
    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 40
    chart.height = 150
    chart.width = 360
    chart.data = [web, survey]
    chart.categoryAxis.categoryNames = sentiments
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(max(web), max(survey), 1) + 1
    chart.valueAxis.valueStep = 1
    chart.bars[0].fillColor = colors.HexColor("#1F77B4")
    chart.bars[1].fillColor = colors.HexColor("#FF7F0E")
    chart.barLabels.nudge = 7
    chart.barLabelFormat = "%0.0f"
    chart.barLabels.fontName = "Helvetica"
    chart.barLabels.fontSize = 8

    drawing.add(chart)
    drawing.add(String(40, 200, "WEB", fontName="Helvetica-Bold", fontSize=9, fillColor=colors.HexColor("#1F77B4")))
    drawing.add(String(80, 200, "SURVEY", fontName="Helvetica-Bold", fontSize=9, fillColor=colors.HexColor("#FF7F0E")))
    return drawing


def _build_topic_chart(analysis_df: pd.DataFrame) -> Drawing:
    dist = compute_topic_distribution(analysis_df)
    if dist.empty:
        dist = pd.DataFrame(
            {
                "source_type": ["WEB"],
                "topic": ["Sin datos"],
                "conteo": [0],
            }
        )

    topic_totals = (
        dist.groupby("topic", as_index=False)["conteo"]
        .sum()
        .sort_values("conteo", ascending=False)
        .head(6)
    )

    topics = topic_totals["topic"].tolist()
    values = topic_totals["conteo"].astype(int).tolist()

    drawing = Drawing(460, 240)
    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 40
    chart.height = 150
    chart.width = 360
    chart.data = [values]
    chart.categoryAxis.categoryNames = topics
    chart.categoryAxis.labels.angle = 30
    chart.categoryAxis.labels.dy = -12
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(values + [1]) + 1
    chart.valueAxis.valueStep = 1
    chart.bars[0].fillColor = colors.HexColor("#2CA02C")
    chart.barLabelFormat = "%0.0f"
    chart.barLabels.fontName = "Helvetica"
    chart.barLabels.fontSize = 8

    drawing.add(chart)
    return drawing


def _fmt_value(value: object) -> str:
    if pd.isna(value):
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.2f}"
    return str(value)


def _recommendations(gap: dict[str, float | str]) -> list[str]:
    top_web = str(gap.get("topico_web", "operación"))
    top_survey = str(gap.get("topico_survey", "servicio"))

    return [
        f"Diseñar un sprint operativo de 30 días enfocado en '{top_web}', con responsables por turno y métricas semanales.",
        f"Estandarizar protocolos de '{top_survey}' mediante checklist digital y auditoría interna quincenal.",
        "Implementar circuito de recuperación de detractores (contacto <24h, compensación guiada y cierre de caso documentado).",
        "Crear tablero de brechas WEB vs SURVEY con revisión ejecutiva semanal y acciones correctivas priorizadas por impacto.",
    ]


def generate_pdf_report(
    hotel_name: str,
    analysis_df: pd.DataFrame,
    survey_df: pd.DataFrame,
    insights: list[str],
    output_path: Path = PDF_OUTPUT_PATH,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = _styles()
    story = []

    kpi_table = comparative_kpi_table(analysis_df, survey_df)
    gap = build_gap_analysis(analysis_df)

    web_rows = analysis_df[(analysis_df["source_type"] == "WEB") & (analysis_df["status"] == "SUCCESS")]
    survey_rows = analysis_df[(analysis_df["source_type"] == "SURVEY") & (analysis_df["status"] == "SUCCESS")]

    story.append(Spacer(1, 2.5 * cm))
    story.append(Paragraph("Informe Analítico Hotelero", styles["title"]))
    story.append(Paragraph(hotel_name or "Hotel sin nombre", styles["h1"]))
    story.append(Paragraph("Reputación Web + Operación Interna + Análisis de Brechas", styles["normal"]))
    story.append(Spacer(1, 1 * cm))
    story.append(Paragraph("Documento generado automáticamente por el sistema de analítica NLP.", styles["normal"]))
    story.append(PageBreak())

    story.append(Paragraph("1. Resumen Ejecutivo General", styles["h1"]))
    story.append(Paragraph("Tabla comparativa de KPIs entre fuentes WEB y SURVEY.", styles["normal"]))

    table_data = [["KPI", "Web", "Encuestas"]]
    for row in kpi_table.to_dict(orient="records"):
        table_data.append([row["KPI"], _fmt_value(row["Web"]), _fmt_value(row["Encuestas"])])

    summary_table = Table(table_data, colWidths=[8 * cm, 3.8 * cm, 3.8 * cm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3954")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D7E1EA")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    )

    story.append(Spacer(1, 0.3 * cm))
    story.append(summary_table)
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Comparativa de sentimientos por fuente:", styles["h2"]))
    story.append(_build_sentiment_chart(analysis_df))
    story.append(PageBreak())

    story.append(Paragraph("2. Bloque Granular - Reputación Web", styles["h1"]))
    story.append(
        Paragraph(
            f"Registros WEB analizados con éxito: <b>{len(web_rows)}</b>. "
            "Este bloque refleja la conversación pública sobre el hotel.",
            styles["normal"],
        )
    )
    web_topics = (
        web_rows["topic"].value_counts().head(3).index.tolist() if not web_rows.empty else ["Sin datos"]
    )
    web_sentiments = (
        web_rows["sentiment"].value_counts(normalize=True).mul(100).round(2).to_dict() if not web_rows.empty else {}
    )
    story.append(
        Paragraph(
            "Tópicos dominantes en web: " + ", ".join(web_topics),
            styles["normal"],
        )
    )
    story.append(
        Paragraph(
            "Distribución de sentimiento web: "
            + ", ".join([f"{k}: {v:.2f}%" for k, v in web_sentiments.items()])
            if web_sentiments
            else "Distribución de sentimiento web: Sin datos",
            styles["normal"],
        )
    )
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Tópicos más frecuentes (total consolidado):", styles["h2"]))
    story.append(_build_topic_chart(analysis_df))
    story.append(PageBreak())

    story.append(Paragraph("3. Bloque Granular - Operación Interna", styles["h1"]))
    story.append(
        Paragraph(
            f"Registros SURVEY analizados con éxito: <b>{len(survey_rows)}</b>. "
            "Este bloque resume fricciones y fortalezas internas.",
            styles["normal"],
        )
    )
    survey_topics = (
        survey_rows["topic"].value_counts().head(3).index.tolist() if not survey_rows.empty else ["Sin datos"]
    )
    survey_sentiments = (
        survey_rows["sentiment"].value_counts(normalize=True).mul(100).round(2).to_dict()
        if not survey_rows.empty
        else {}
    )
    story.append(Paragraph("Tópicos dominantes en encuestas: " + ", ".join(survey_topics), styles["normal"]))
    story.append(
        Paragraph(
            "Distribución de sentimiento en encuestas: "
            + ", ".join([f"{k}: {v:.2f}%" for k, v in survey_sentiments.items()])
            if survey_sentiments
            else "Distribución de sentimiento en encuestas: Sin datos",
            styles["normal"],
        )
    )

    if insights:
        story.append(Spacer(1, 0.3 * cm))
        story.append(Paragraph("Insights automáticos:", styles["h2"]))
        for line in insights:
            story.append(Paragraph(f"• {line}", styles["bullet"]))

    story.append(PageBreak())

    story.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["h1"]))
    story.append(
        Paragraph(
            (
                f"Negatividad WEB: <b>{gap['neg_web']:.2f}%</b> | "
                f"Negatividad SURVEY: <b>{gap['neg_survey']:.2f}%</b> | "
                f"Gap (WEB - SURVEY): <b>{gap['gap_negativo']:.2f} pp</b>."
            ),
            styles["normal"],
        )
    )
    story.append(
        Paragraph(
            f"Top tópico en WEB: <b>{gap['topico_web']}</b> | Top tópico en SURVEY: <b>{gap['topico_survey']}</b>.",
            styles["normal"],
        )
    )

    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("Recomendaciones estratégicas (priorizadas):", styles["h2"]))
    for idx, recommendation in enumerate(_recommendations(gap), start=1):
        story.append(Paragraph(f"{idx}. {recommendation}", styles["normal"]))

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Informe Analítico Hotelero",
    )
    doc.build(story)
    return output_path
