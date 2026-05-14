"""Export module: CSV download and PDF report generation."""
from __future__ import annotations

import io
import logging
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

logger = logging.getLogger("app")


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Return UTF-8 encoded CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Chart helpers (for PDF embedding)
# ---------------------------------------------------------------------------

def _fig_to_image_bytes(fig, width: int = 600, height: int = 350) -> bytes:
    """Convert a Plotly figure to PNG bytes via kaleido."""
    return fig.to_image(format="png", width=width, height=height, scale=2)


def create_sentiment_chart(reviews: pd.DataFrame):
    """Pie chart of sentiment distribution."""
    if "sentiment" not in reviews.columns or reviews.empty:
        return None
    counts = reviews["sentiment"].value_counts().reset_index()
    counts.columns = ["sentiment", "count"]
    color_map = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#f39c12"}
    fig = px.pie(
        counts, names="sentiment", values="count",
        title="Distribucion de Sentimiento",
        color="sentiment",
        color_discrete_map=color_map,
    )
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    return fig


def create_topic_chart(reviews: pd.DataFrame):
    """Bar chart of topic distribution."""
    if "topic" not in reviews.columns or reviews.empty:
        return None
    counts = reviews["topic"].value_counts().reset_index()
    counts.columns = ["topic", "count"]
    fig = px.bar(
        counts, x="topic", y="count",
        title="Distribucion de Topicos",
        color="topic",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# PDF generation
# ---------------------------------------------------------------------------

def generate_pdf(reviews: pd.DataFrame, kpis: dict, insights: list[str]) -> bytes:
    """Build a PDF report and return it as bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=20, spaceAfter=14)
    heading_style = ParagraphStyle("HeadingCustom", parent=styles["Heading2"], fontSize=14, spaceAfter=8)
    body_style = styles["BodyText"]

    elements: list = []

    # Title
    elements.append(Paragraph("Reporte de Reputacion Hotelera", title_style))
    elements.append(Spacer(1, 0.5 * cm))

    # KPIs table
    elements.append(Paragraph("KPIs", heading_style))
    kpi_data = [["KPI", "Valor"]]
    kpi_labels = {"nps": "NPS", "csat": "CSAT (%)", "ces": "CES (promedio)", "arrival": "Arrival (%)"}
    for key, label in kpi_labels.items():
        val = kpis.get(key)
        kpi_data.append([label, str(val) if val is not None else "N/A"])

    t = Table(kpi_data, colWidths=[8 * cm, 6 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ecf0f1"), colors.white]),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.8 * cm))

    # Insights
    elements.append(Paragraph("Insights", heading_style))
    for i, insight in enumerate(insights, 1):
        elements.append(Paragraph(f"{i}. {insight}", body_style))
        elements.append(Spacer(1, 0.2 * cm))
    elements.append(Spacer(1, 0.5 * cm))

    # Summary
    elements.append(Paragraph("Resumen", heading_style))
    total = len(reviews)
    if total > 0 and "sentiment" in reviews.columns:
        pos = (reviews["sentiment"] == "positive").sum()
        neg = (reviews["sentiment"] == "negative").sum()
        neu = (reviews["sentiment"] == "neutral").sum()
        elements.append(Paragraph(
            f"Total de resenas analizadas: {total}. "
            f"Positivas: {pos}, Negativas: {neg}, Neutrales: {neu}.",
            body_style
        ))
    else:
        elements.append(Paragraph("No hay resenas para resumir.", body_style))
    elements.append(Spacer(1, 0.8 * cm))

    # Charts
    elements.append(Paragraph("Graficos", heading_style))
    try:
        fig_sent = create_sentiment_chart(reviews)
        if fig_sent:
            img_bytes = _fig_to_image_bytes(fig_sent)
            img_buf = io.BytesIO(img_bytes)
            elements.append(Image(img_buf, width=14 * cm, height=8 * cm))
            elements.append(Spacer(1, 0.5 * cm))
    except Exception as exc:
        logger.warning("Could not embed sentiment chart in PDF: %s", exc)
        elements.append(Paragraph("No se pudo generar el grafico de sentimiento.", body_style))

    try:
        fig_topic = create_topic_chart(reviews)
        if fig_topic:
            img_bytes = _fig_to_image_bytes(fig_topic)
            img_buf = io.BytesIO(img_bytes)
            elements.append(Image(img_buf, width=14 * cm, height=8 * cm))
    except Exception as exc:
        logger.warning("Could not embed topic chart in PDF: %s", exc)
        elements.append(Paragraph("No se pudo generar el grafico de topicos.", body_style))

    doc.build(elements)
    return buf.getvalue()
