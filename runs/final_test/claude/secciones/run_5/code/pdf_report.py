"""Generación de reporte PDF profesional con ReportLab."""

import io
import os
import tempfile
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.io as pio

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, HRFlowable,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

import kpis


def _create_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle",
        fontName="Helvetica-Bold",
        fontSize=28,
        textColor=colors.HexColor("#1a237e"),
        alignment=TA_CENTER,
        spaceAfter=20,
    ))
    styles.add(ParagraphStyle(
        name="CoverSubtitle",
        fontName="Helvetica",
        fontSize=14,
        textColor=colors.HexColor("#455a64"),
        alignment=TA_CENTER,
        spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="SectionTitle",
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=colors.HexColor("#1a237e"),
        spaceBefore=20,
        spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="SubsectionTitle",
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=colors.HexColor("#283593"),
        spaceBefore=12,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="BodyJustified",
        fontName="Helvetica",
        fontSize=10,
        alignment=TA_JUSTIFY,
        spaceBefore=4,
        spaceAfter=4,
        leading=14,
    ))
    return styles


def _make_table(headers: list[str], data: list[list], col_widths=None) -> Table:
    table_data = [headers] + data
    t = Table(table_data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f5f5f5"), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdbdbd")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _plotly_to_image(fig, width=500, height=300) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    pio.write_image(fig, tmp.name, width=width, height=height, scale=2)
    tmp.close()
    return tmp.name


def _build_cover(story, styles, hotel_name: str):
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph("INFORME DE ANÁLISIS", styles["CoverTitle"]))
    story.append(Paragraph("FEEDBACK HOTELERO", styles["CoverTitle"]))
    story.append(Spacer(1, 0.5 * inch))
    story.append(HRFlowable(width="60%", thickness=2, color=colors.HexColor("#1a237e")))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(hotel_name, styles["CoverSubtitle"]))
    story.append(Paragraph(f"Fecha de generación: {datetime.now().strftime('%d/%m/%Y %H:%M')}", styles["CoverSubtitle"]))
    story.append(Paragraph("Generado automáticamente por el Sistema de Análisis de Feedback", styles["CoverSubtitle"]))
    story.append(PageBreak())


def _build_executive_summary(story, styles, all_kpis: dict):
    story.append(Paragraph("1. Resumen Ejecutivo General", styles["SectionTitle"]))
    story.append(Paragraph(
        "Este informe presenta un análisis comparativo del feedback recopilado a través de "
        "reseñas web públicas y encuestas internas de satisfacción.",
        styles["BodyJustified"],
    ))
    story.append(Spacer(1, 0.2 * inch))

    web = all_kpis.get("web", {})
    survey = all_kpis.get("survey", {})
    general = all_kpis.get("general", {})

    headers = ["KPI", "Web", "Encuestas", "Global"]
    data = [
        ["Total registros", str(web.get("total", 0)), str(survey.get("total", 0)), str(general.get("total_registros", 0))],
        ["CSAT (%)", _fmt(web.get("csat")), _fmt(survey.get("csat")), _fmt(general.get("csat_global"))],
        ["CES (1-5)", _fmt(web.get("ces")), _fmt(survey.get("ces")), _fmt(general.get("ces_global"))],
        ["NPS", "N/A", _fmt(survey.get("nps")), "N/A"],
        ["Sat. Llegada (%)", "N/A", _fmt(survey.get("sat_llegada")), "N/A"],
        ["Inconsistencias (%)", _fmt(web.get("tasa_inconsistencias")), _fmt(survey.get("tasa_inconsistencias")), _fmt(general.get("tasa_inconsistencias"))],
    ]

    story.append(_make_table(headers, data, col_widths=[2 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch]))
    story.append(Spacer(1, 0.3 * inch))


def _build_web_block(story, styles, df: pd.DataFrame):
    story.append(Paragraph("2. Bloque Granular — Reputación Web", styles["SectionTitle"]))
    story.append(Paragraph(
        "Análisis de las reseñas publicadas en plataformas web públicas. "
        "Este bloque refleja la imagen del hotel ante potenciales huéspedes.",
        styles["BodyJustified"],
    ))

    web = df[(df["source_type"] == "WEB") & (df["status"] == "SUCCESS")]
    if web.empty:
        story.append(Paragraph("No hay datos web procesados.", styles["BodyJustified"]))
        return

    story.append(Paragraph("2.1 Distribución de Sentimiento (Web)", styles["SubsectionTitle"]))
    sent_counts = web["sentiment"].value_counts()
    fig = px.pie(
        values=sent_counts.values,
        names=sent_counts.index,
        color=sent_counts.index,
        color_discrete_map={"Positivo": "#4caf50", "Neutral": "#ff9800", "Negativo": "#f44336"},
        template="plotly_white",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=30, b=20), font=dict(size=11))
    img_path = _plotly_to_image(fig)
    story.append(Image(img_path, width=4 * inch, height=2.5 * inch))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("2.2 Distribución de Tópicos (Web)", styles["SubsectionTitle"]))
    topic_counts = web["topic"].value_counts()
    fig2 = px.bar(
        x=topic_counts.index, y=topic_counts.values,
        labels={"x": "Tópico", "y": "Cantidad"},
        color=topic_counts.index,
        template="plotly_white",
    )
    fig2.update_layout(margin=dict(l=20, r=20, t=30, b=20), showlegend=False, font=dict(size=11))
    img_path2 = _plotly_to_image(fig2)
    story.append(Image(img_path2, width=4.5 * inch, height=2.5 * inch))
    story.append(Spacer(1, 0.2 * inch))

    neg_web = web[web["sentiment"] == "Negativo"]
    if not neg_web.empty:
        top_neg = neg_web["topic"].value_counts().head(3)
        story.append(Paragraph("Principales áreas de preocupación pública:", styles["SubsectionTitle"]))
        for topic, count in top_neg.items():
            story.append(Paragraph(f"  • {topic}: {count} menciones negativas", styles["BodyJustified"]))

    story.append(PageBreak())


def _build_survey_block(story, styles, df: pd.DataFrame):
    story.append(Paragraph("3. Bloque Granular — Operación Interna", styles["SectionTitle"]))
    story.append(Paragraph(
        "Análisis cualitativo de las encuestas internas de satisfacción. "
        "Refleja la percepción directa de huéspedes que completaron la encuesta.",
        styles["BodyJustified"],
    ))

    survey = df[(df["source_type"] == "SURVEY") & (df["status"] == "SUCCESS")]
    if survey.empty:
        story.append(Paragraph("No hay datos de encuestas procesados.", styles["BodyJustified"]))
        return

    story.append(Paragraph("3.1 Distribución de Sentimiento (Encuestas)", styles["SubsectionTitle"]))
    sent_counts = survey["sentiment"].value_counts()
    fig = px.pie(
        values=sent_counts.values,
        names=sent_counts.index,
        color=sent_counts.index,
        color_discrete_map={"Positivo": "#4caf50", "Neutral": "#ff9800", "Negativo": "#f44336"},
        template="plotly_white",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=30, b=20), font=dict(size=11))
    img_path = _plotly_to_image(fig)
    story.append(Image(img_path, width=4 * inch, height=2.5 * inch))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("3.2 Distribución de Tópicos (Encuestas)", styles["SubsectionTitle"]))
    topic_counts = survey["topic"].value_counts()
    fig2 = px.bar(
        x=topic_counts.index, y=topic_counts.values,
        labels={"x": "Tópico", "y": "Cantidad"},
        color=topic_counts.index,
        template="plotly_white",
    )
    fig2.update_layout(margin=dict(l=20, r=20, t=30, b=20), showlegend=False, font=dict(size=11))
    img_path2 = _plotly_to_image(fig2)
    story.append(Image(img_path2, width=4.5 * inch, height=2.5 * inch))

    story.append(PageBreak())


def _build_gap_and_recommendations(story, styles, all_kpis: dict, df: pd.DataFrame):
    story.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["SectionTitle"]))

    story.append(Paragraph("4.1 Gap Analysis: Web vs. Encuestas", styles["SubsectionTitle"]))
    gaps = kpis.generate_gap_analysis(all_kpis)
    for g in gaps:
        story.append(Paragraph(f"• {g}", styles["BodyJustified"]))
    story.append(Spacer(1, 0.2 * inch))

    # Gráfica comparativa
    processed = df[df["status"] == "SUCCESS"]
    if not processed.empty:
        comparison = processed.groupby(["source_type", "sentiment"]).size().reset_index(name="count")
        if not comparison.empty:
            fig = px.bar(
                comparison, x="sentiment", y="count", color="source_type",
                barmode="group",
                labels={"sentiment": "Sentimiento", "count": "Cantidad", "source_type": "Fuente"},
                template="plotly_white",
                color_discrete_map={"WEB": "#1a237e", "SURVEY": "#4caf50"},
            )
            fig.update_layout(margin=dict(l=20, r=20, t=30, b=20), font=dict(size=11))
            img_path = _plotly_to_image(fig, width=500, height=280)
            story.append(Image(img_path, width=4.5 * inch, height=2.4 * inch))
            story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("4.2 Recomendaciones Estratégicas", styles["SubsectionTitle"]))
    recs = kpis.generate_recommendations(all_kpis, df)
    for r in recs:
        story.append(Paragraph(r, styles["BodyJustified"]))
        story.append(Spacer(1, 0.1 * inch))


def _fmt(val) -> str:
    if val is None:
        return "N/A"
    return str(val)


def generate_pdf(hotel_name: str) -> bytes:
    """Genera el PDF completo y retorna los bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        topMargin=1 * inch,
        bottomMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
    )

    styles = _create_styles()
    story = []

    all_kpis = kpis.compute_all_kpis()
    df = kpis.get_analysis_dataframe()

    _build_cover(story, styles, hotel_name)
    _build_executive_summary(story, styles, all_kpis)
    story.append(PageBreak())
    _build_web_block(story, styles, df)
    _build_survey_block(story, styles, df)
    _build_gap_and_recommendations(story, styles, all_kpis, df)

    doc.build(story)
    buffer.seek(0)
    return buffer.read()
