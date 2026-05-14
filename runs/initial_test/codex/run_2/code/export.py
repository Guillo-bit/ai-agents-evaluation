"""Export utilities for CSV and PDF outputs."""

from __future__ import annotations

import io
import os
import tempfile
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue().encode("utf-8")


def _save_plotly_figure_temp(fig, suffix: str) -> str:
    image_bytes = fig.to_image(format="png", scale=2)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(image_bytes)
        return temp_file.name


def build_pdf_report(
    kpis: dict[str, Any],
    insights: list[str],
    summary_text: str,
    sentiment_fig,
    topic_fig,
) -> bytes:
    pdf_buffer = io.BytesIO()
    document = SimpleDocTemplate(pdf_buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []
    temp_files: list[str] = []

    try:
        elements.append(Paragraph("Reporte de Reputación Hotelera", styles["Title"]))
        elements.append(Spacer(1, 0.2 * inch))
        elements.append(Paragraph(f"Resumen: {summary_text}", styles["BodyText"]))
        elements.append(Spacer(1, 0.2 * inch))

        kpi_rows = [
            ["KPI", "Valor"],
            ["NPS", _format_number(kpis.get("nps"), percentage=False)],
            ["CSAT", _format_number(kpis.get("csat"), percentage=True)],
            ["CES", _format_number(kpis.get("ces"), percentage=False)],
            ["Arrival", _format_number(kpis.get("arrival"), percentage=True)],
        ]
        kpi_table = Table(kpi_rows, colWidths=[2.2 * inch, 2.0 * inch])
        kpi_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("GRID", (0, 0), (-1, -1), 0.8, colors.HexColor("#B6C5D5")),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F5F8FA")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("ALIGN", (1, 1), (1, -1), "RIGHT"),
                ]
            )
        )
        elements.append(kpi_table)
        elements.append(Spacer(1, 0.2 * inch))

        elements.append(Paragraph("Insights", styles["Heading2"]))
        for insight in insights:
            elements.append(Paragraph(f"- {insight}", styles["BodyText"]))
        elements.append(Spacer(1, 0.2 * inch))

        sentiment_file = _save_plotly_figure_temp(sentiment_fig, "_sentiment.png")
        topic_file = _save_plotly_figure_temp(topic_fig, "_topics.png")
        temp_files.extend([sentiment_file, topic_file])

        elements.append(Paragraph("Gráfico de Sentimiento", styles["Heading2"]))
        elements.append(Image(sentiment_file, width=6.4 * inch, height=3.1 * inch))
        elements.append(Spacer(1, 0.15 * inch))
        elements.append(Paragraph("Gráfico de Tópicos", styles["Heading2"]))
        elements.append(Image(topic_file, width=6.4 * inch, height=3.1 * inch))

        document.build(elements)
        return pdf_buffer.getvalue()
    finally:
        for temp_path in temp_files:
            if os.path.exists(temp_path):
                os.remove(temp_path)


def _format_number(value: Any, percentage: bool) -> str:
    if value is None or pd.isna(value):
        return "N/D"
    formatted = f"{float(value):.2f}"
    return f"{formatted}%" if percentage else formatted
