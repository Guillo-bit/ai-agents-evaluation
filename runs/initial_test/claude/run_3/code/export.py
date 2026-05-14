"""Export module: CSV and PDF generation with charts."""
from __future__ import annotations

import io
import logging
import tempfile
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

logger = logging.getLogger("hotel_reputation")


def export_csv(df: pd.DataFrame) -> bytes:
    """Export DataFrame to CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def _create_sentiment_chart(reviews_df: pd.DataFrame) -> str | None:
    """Create sentiment distribution chart, save as temp PNG, return path."""
    if reviews_df is None or "sentiment" not in reviews_df.columns:
        return None
    counts = reviews_df["sentiment"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]
    color_map = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#95a5a6"}
    fig = px.bar(
        counts, x="Sentiment", y="Count",
        color="Sentiment", color_discrete_map=color_map,
        title="Sentiment Distribution",
    )
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color="black", size=12),
        showlegend=False, width=500, height=350,
    )
    path = os.path.join(tempfile.gettempdir(), "sentiment_chart.png")
    fig.write_image(path, scale=2)
    return path


def _create_topic_chart(reviews_df: pd.DataFrame) -> str | None:
    """Create topic distribution chart, save as temp PNG, return path."""
    if reviews_df is None or "topic" not in reviews_df.columns:
        return None
    counts = reviews_df["topic"].value_counts().reset_index()
    counts.columns = ["Topic", "Count"]
    fig = px.pie(
        counts, names="Topic", values="Count",
        title="Topic Distribution",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color="black", size=12),
        width=500, height=350,
    )
    path = os.path.join(tempfile.gettempdir(), "topic_chart.png")
    fig.write_image(path, scale=2)
    return path


def export_pdf(reviews_df: pd.DataFrame, kpis: dict, insights: list[str]) -> bytes:
    """Generate a PDF report with KPIs, insights, and charts."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("CustomTitle", parent=styles["Title"], fontSize=20, spaceAfter=20)
    heading_style = ParagraphStyle("CustomHeading", parent=styles["Heading2"], fontSize=14, spaceAfter=10, spaceBefore=15)
    body_style = ParagraphStyle("CustomBody", parent=styles["Normal"], fontSize=10, spaceAfter=6)

    elements = []

    # Title
    elements.append(Paragraph("Hotel Reputation Analysis Report", title_style))
    elements.append(Spacer(1, 12))

    # KPIs section
    elements.append(Paragraph("Key Performance Indicators", heading_style))
    kpi_data = [
        ["KPI", "Value"],
        ["NPS", str(kpis.get("nps", "N/A"))],
        ["CSAT (%)", str(kpis.get("csat", "N/A"))],
        ["CES (avg)", str(kpis.get("ces", "N/A"))],
        ["Arrival (%)", str(kpis.get("arrival", "N/A"))],
    ]
    t = Table(kpi_data, colWidths=[2.5 * inch, 2.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
        ("TOPPADDING", (0, 0), (-1, 0), 10),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#ecf0f1")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 12))

    # Summary
    elements.append(Paragraph("Summary", heading_style))
    if reviews_df is not None and len(reviews_df) > 0:
        total = len(reviews_df)
        if "sentiment" in reviews_df.columns:
            pos = (reviews_df["sentiment"] == "positive").sum()
            neg = (reviews_df["sentiment"] == "negative").sum()
            neu = (reviews_df["sentiment"] == "neutral").sum()
            elements.append(Paragraph(
                f"Total reviews analyzed: {total}. "
                f"Positive: {pos} ({round(pos/total*100,1)}%), "
                f"Negative: {neg} ({round(neg/total*100,1)}%), "
                f"Neutral: {neu} ({round(neu/total*100,1)}%).",
                body_style
            ))
        if "inconsistency" in reviews_df.columns:
            incon = reviews_df["inconsistency"].sum()
            elements.append(Paragraph(f"Inconsistencies detected: {incon} reviews.", body_style))
    else:
        elements.append(Paragraph("No review data available.", body_style))
    elements.append(Spacer(1, 12))

    # Insights
    elements.append(Paragraph("Insights", heading_style))
    for i, insight in enumerate(insights, 1):
        elements.append(Paragraph(f"{i}. {insight}", body_style))
    elements.append(Spacer(1, 12))

    # Charts
    elements.append(Paragraph("Charts", heading_style))
    try:
        sentiment_path = _create_sentiment_chart(reviews_df)
        if sentiment_path and os.path.exists(sentiment_path):
            elements.append(Image(sentiment_path, width=4.5 * inch, height=3 * inch))
            elements.append(Spacer(1, 12))
    except Exception as e:
        logger.warning("Could not generate sentiment chart for PDF: %s", e)
        elements.append(Paragraph("Sentiment chart could not be generated.", body_style))

    try:
        topic_path = _create_topic_chart(reviews_df)
        if topic_path and os.path.exists(topic_path):
            elements.append(Image(topic_path, width=4.5 * inch, height=3 * inch))
    except Exception as e:
        logger.warning("Could not generate topic chart for PDF: %s", e)
        elements.append(Paragraph("Topic chart could not be generated.", body_style))

    doc.build(elements)
    return buffer.getvalue()
