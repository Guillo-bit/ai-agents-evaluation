from __future__ import annotations

from datetime import datetime
from io import BytesIO

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_pdf_report(
    hotel_name: str,
    df: pd.DataFrame,
    kpis: dict[str, float],
    comparative_df: pd.DataFrame,
    gap_df: pd.DataFrame,
    insights: list[str],
    recommendations: list[str],
) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TituloPortada",
        parent=styles["Title"],
        textColor=colors.HexColor("#1F3A5F"),
        fontSize=24,
        leading=28,
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "Header2",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#1F3A5F"),
        fontSize=15,
        leading=18,
    )
    body = styles["BodyText"]

    story = []

    # 1) Portada profesional
    story.append(Spacer(1, 2 * cm))
    story.append(Paragraph("Informe Integral de Experiencia Hotelera", title_style))
    story.append(Paragraph(f"<b>Hotel:</b> {hotel_name or 'No especificado'}", body))
    story.append(Paragraph(f"<b>Fecha:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", body))
    story.append(Spacer(1, 0.8 * cm))
    story.append(
        Paragraph(
            "Este documento integra reputación pública (WEB) y operación interna (SURVEY) "
            "con análisis NLP, KPIs cuantitativos y diagnóstico de brechas.",
            body,
        )
    )
    story.append(Spacer(1, 1.2 * cm))

    # 2) Resumen Ejecutivo General
    story.append(Paragraph("2. Resumen Ejecutivo General", h2_style))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("Tabla comparativa de desempeño WEB vs SURVEY.", body))
    story.append(Spacer(1, 0.2 * cm))
    story.append(_build_comparative_table(comparative_df))
    story.append(Spacer(1, 0.5 * cm))
    story.append(
        Paragraph(
            f"<b>Sat. Llegada:</b> {_fmt(kpis.get('sat_llegada'))}% | "
            f"<b>NPS:</b> {_fmt(kpis.get('nps'))} | "
            f"<b>CSAT:</b> {_fmt(kpis.get('csat'))}% | "
            f"<b>CES:</b> {_fmt(kpis.get('ces'))} | "
            f"<b>Tasa de Inconsistencias:</b> {_fmt(kpis.get('inconsistencias'))}%",
            body,
        )
    )
    story.append(Spacer(1, 0.7 * cm))

    # 3) Bloque granular reputación web
    story.append(Paragraph("3. Bloque Granular - Reputación Web", h2_style))
    web_df = df[(df["source_type"] == "WEB") & (df["status"] == "SUCCESS")] if not df.empty else pd.DataFrame()
    story.append(
        Paragraph(
            f"Registros WEB analizados: <b>{len(web_df)}</b>. Se observan tópicos y sentimientos públicos por canal.",
            body,
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(_sentiment_chart(df, "WEB"))
    story.append(Spacer(1, 0.4 * cm))
    story.append(_topic_chart(df, "WEB"))
    story.append(Spacer(1, 0.7 * cm))

    # 4) Bloque granular operación interna
    story.append(Paragraph("4. Bloque Granular - Operación Interna", h2_style))
    survey_df = df[(df["source_type"] == "SURVEY") & (df["status"] == "SUCCESS")] if not df.empty else pd.DataFrame()
    story.append(
        Paragraph(
            f"Registros SURVEY analizados: <b>{len(survey_df)}</b>. Se interpreta la percepción privada y fricciones operativas.",
            body,
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(_sentiment_chart(df, "SURVEY"))
    story.append(Spacer(1, 0.4 * cm))
    story.append(_topic_chart(df, "SURVEY"))
    story.append(Spacer(1, 0.7 * cm))

    # 5) Diagnóstico de brechas + recomendaciones
    story.append(Paragraph("5. Diagnóstico de Brechas y Recomendaciones", h2_style))
    story.append(Paragraph("Gap Analysis cualitativo entre negatividad WEB y SURVEY por tópico.", body))
    story.append(Spacer(1, 0.2 * cm))
    story.append(_build_gap_table(gap_df))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("<b>Insights automáticos:</b>", body))
    for line in insights:
        story.append(Paragraph(f"- {line}", body))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("<b>Recomendaciones estratégicas:</b>", body))
    for idx, recommendation in enumerate(recommendations[:4], start=1):
        story.append(Paragraph(f"{idx}. {recommendation}", body))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def _build_comparative_table(df: pd.DataFrame) -> Table:
    if df.empty:
        data = [["KPI", "WEB", "SURVEY"], ["Sin datos", "-", "-"]]
    else:
        data = [["KPI", "WEB", "SURVEY"]]
        for _, row in df.iterrows():
            data.append([row["KPI"], _fmt(row["WEB"]), _fmt(row["SURVEY"])])

    table = Table(data, colWidths=[6.5 * cm, 4 * cm, 4 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    return table


def _build_gap_table(gap_df: pd.DataFrame) -> Table:
    if gap_df.empty:
        data = [["Tópico", "Neg WEB %", "Neg SURVEY %", "Gap"], ["Sin datos", "-", "-", "-"]]
    else:
        data = [["Tópico", "Neg WEB %", "Neg SURVEY %", "Gap"]]
        for _, row in gap_df.iterrows():
            data.append(
                [
                    row["topic"],
                    _fmt(row["neg_web"]),
                    _fmt(row["neg_survey"]),
                    _fmt(row["gap"]),
                ]
            )

    table = Table(data, colWidths=[5 * cm, 3.3 * cm, 3.3 * cm, 2.8 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#335C67")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    return table


def _sentiment_chart(df: pd.DataFrame, source: str) -> Drawing:
    if df.empty:
        return _empty_chart("Sin datos de sentimiento")
    subset = df[(df["source_type"] == source) & (df["status"] == "SUCCESS")]
    grouped = subset.groupby("sentiment").size().reindex(["Positivo", "Neutral", "Negativo"], fill_value=0)
    return _build_bar_chart(f"Sentimiento {source}", grouped.index.tolist(), grouped.values.tolist())


def _topic_chart(df: pd.DataFrame, source: str) -> Drawing:
    if df.empty:
        return _empty_chart("Sin datos de tópicos")
    subset = df[(df["source_type"] == source) & (df["status"] == "SUCCESS")]
    grouped = subset.groupby("topic").size().sort_values(ascending=False).head(6)
    if grouped.empty:
        return _empty_chart("Sin datos de tópicos")
    return _build_bar_chart(f"Tópicos {source}", grouped.index.tolist(), grouped.values.tolist())


def _build_bar_chart(title: str, labels: list[str], values: list[float]) -> Drawing:
    drawing = Drawing(430, 180)
    drawing.add(String(10, 162, title, fontSize=10, fillColor=colors.HexColor("#1F3A5F")))
    chart = VerticalBarChart()
    chart.x = 30
    chart.y = 25
    chart.height = 120
    chart.width = 360
    chart.data = [values]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.angle = 20
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.fontSize = 7
    chart.valueAxis.labels.fontSize = 7
    chart.bars[0].fillColor = colors.HexColor("#4E79A7")
    drawing.add(chart)
    return drawing


def _empty_chart(title: str) -> Drawing:
    drawing = Drawing(430, 80)
    drawing.add(String(10, 40, title, fontSize=10, fillColor=colors.grey))
    return drawing


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    try:
        numeric = float(value)
        if pd.isna(numeric):
            return "-"
        if abs(numeric) >= 100 or numeric.is_integer():
            return f"{numeric:.0f}"
        return f"{numeric:.2f}"
    except (TypeError, ValueError):
        return str(value)
