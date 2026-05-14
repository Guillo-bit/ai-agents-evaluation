"""Export utilities for processed dataset and PDF reporting."""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def export_processed_csv(processed_df: pd.DataFrame) -> bytes:
    return processed_df.to_csv(index=False).encode("utf-8")


def _format_kpi_value(kpi_name: str, value: float | None) -> str:
    if value is None:
        return "N/A"
    if kpi_name in ["CSAT", "Arrival"]:
        return f"{value:.2f}%"
    if kpi_name == "CES":
        return f"{value:.2f}"
    return f"{value:.2f}"


def _fig_to_reportlab_image(fig, width_in: float = 6.4, height_in: float = 3.2) -> Image:
    image_bytes = fig.to_image(format="png", scale=2)
    image_buffer = io.BytesIO(image_bytes)
    return Image(image_buffer, width=width_in * inch, height=height_in * inch)


def export_pdf_report(
    kpis: dict[str, float | None],
    insights: list[str],
    summary_text: str,
    sentiment_fig,
    topic_fig,
) -> bytes:
    output = io.BytesIO()
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    story = []
    story.append(Paragraph("Reporte de Reputación Hotelera", styles["Title"]))
    story.append(
        Paragraph(
            f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    story.append(Paragraph("Resumen", styles["Heading2"]))
    story.append(Paragraph(summary_text, styles["BodyText"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("KPIs", styles["Heading2"]))
    kpi_table_data = [["KPI", "Valor"]]
    for kpi_name in ["NPS", "CSAT", "CES", "Arrival"]:
        kpi_table_data.append([kpi_name, _format_kpi_value(kpi_name, kpis.get(kpi_name))])

    kpi_table = Table(kpi_table_data, colWidths=[2.2 * inch, 1.8 * inch])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f7f9fb")),
                ("ALIGN", (1, 1), (1, -1), "CENTER"),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("Insights", styles["Heading2"]))
    if insights:
        for insight in insights:
            story.append(Paragraph(f"- {insight}", styles["BodyText"]))
    else:
        story.append(Paragraph("- No hay insights disponibles.", styles["BodyText"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Gráfico de sentimiento", styles["Heading2"]))
    story.append(_fig_to_reportlab_image(sentiment_fig))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Gráfico de tópicos", styles["Heading2"]))
    story.append(_fig_to_reportlab_image(topic_fig))

    doc.build(story)
    return output.getvalue()
