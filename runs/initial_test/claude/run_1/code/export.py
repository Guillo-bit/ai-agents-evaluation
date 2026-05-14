"""Export module: CSV download and PDF report generation."""

import io
import tempfile
from typing import Optional, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


def reviews_to_csv(df: pd.DataFrame) -> bytes:
    """Export processed reviews to CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def _make_sentiment_chart(df: pd.DataFrame) -> Optional[bytes]:
    """Create sentiment distribution pie chart, return PNG bytes."""
    if "sentiment" not in df.columns:
        return None
    counts = df["sentiment"].value_counts().reset_index()
    counts.columns = ["sentiment", "count"]
    color_map = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#95a5a6"}
    fig = px.pie(counts, values="count", names="sentiment",
                 title="Sentiment Distribution",
                 color="sentiment", color_discrete_map=color_map)
    fig.update_layout(width=500, height=380, paper_bgcolor="white", plot_bgcolor="white")
    return fig.to_image(format="png", engine="kaleido")


def _make_topic_chart(df: pd.DataFrame) -> Optional[bytes]:
    """Create topic distribution bar chart, return PNG bytes."""
    if "topic" not in df.columns:
        return None
    counts = df["topic"].value_counts().reset_index()
    counts.columns = ["topic", "count"]
    fig = px.bar(counts, x="topic", y="count", title="Topic Distribution",
                 color="topic",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(width=550, height=380, paper_bgcolor="white", plot_bgcolor="white",
                      xaxis_title="Topic", yaxis_title="Count")
    return fig.to_image(format="png", engine="kaleido")


def generate_pdf(reviews_df: pd.DataFrame, kpis: dict, insights: List[str]) -> bytes:
    """Generate a PDF report with KPIs, insights, and charts."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter,
                            topMargin=0.6 * inch, bottomMargin=0.6 * inch,
                            leftMargin=0.7 * inch, rightMargin=0.7 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("ReportTitle", parent=styles["Title"], fontSize=20,
                                 spaceAfter=20, textColor=colors.HexColor("#2c3e50"))
    heading_style = ParagraphStyle("ReportHeading", parent=styles["Heading2"], fontSize=14,
                                   spaceAfter=10, textColor=colors.HexColor("#2c3e50"))
    body_style = styles["BodyText"]

    story = []

    # Title
    story.append(Paragraph("Hotel Reputation Analysis Report", title_style))
    story.append(Spacer(1, 12))

    # KPIs table
    story.append(Paragraph("Key Performance Indicators", heading_style))
    kpi_data = [["KPI", "Value"]]
    for k, v in kpis.items():
        kpi_data.append([k, str(v) if v is not None else "N/A"])
    t = Table(kpi_data, colWidths=[2.5 * inch, 2.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ecf0f1"), colors.white]),
    ]))
    story.append(t)
    story.append(Spacer(1, 16))

    # Insights
    story.append(Paragraph("Insights", heading_style))
    for ins in insights:
        story.append(Paragraph(f"- {ins}", body_style))
    story.append(Spacer(1, 16))

    # Summary
    story.append(Paragraph("Summary", heading_style))
    total = len(reviews_df)
    if "sentiment" in reviews_df.columns:
        pos = (reviews_df["sentiment"] == "positive").sum()
        neg = (reviews_df["sentiment"] == "negative").sum()
        story.append(Paragraph(
            f"Total reviews analyzed: {total}. Positive: {pos}, Negative: {neg}, "
            f"Neutral: {total - pos - neg}.", body_style))
    if "inconsistent" in reviews_df.columns:
        inc = reviews_df["inconsistent"].sum()
        story.append(Paragraph(f"Inconsistencies detected: {inc}.", body_style))
    story.append(Spacer(1, 16))

    # Charts
    story.append(Paragraph("Charts", heading_style))
    sentiment_png = _make_sentiment_chart(reviews_df)
    if sentiment_png:
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.write(sentiment_png)
        tmp.flush()
        story.append(Image(tmp.name, width=4.5 * inch, height=3.4 * inch))
        story.append(Spacer(1, 10))

    topic_png = _make_topic_chart(reviews_df)
    if topic_png:
        tmp2 = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp2.write(topic_png)
        tmp2.flush()
        story.append(Image(tmp2.name, width=5 * inch, height=3.4 * inch))

    doc.build(story)
    return buf.getvalue()
