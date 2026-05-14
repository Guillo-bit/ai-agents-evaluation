from __future__ import annotations

import io

import pandas as pd
import plotly.io as pio
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def export_processed_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def _figure_to_png_bytes(fig) -> bytes:
    try:
        return pio.to_image(fig, format="png", scale=2, engine="kaleido")
    except Exception as exc:  # pragma: no cover - depende de entorno local
        raise RuntimeError(
            "No se pudo renderizar los gráficos para PDF. Verifica que kaleido esté instalado."
        ) from exc


def build_pdf_report(
    kpis: dict[str, float | int | None],
    insights: list[str],
    summary: str,
    sentiment_fig,
    topics_fig,
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "title_style",
        parent=styles["Title"],
        textColor=colors.HexColor("#1F3A5F"),
        fontSize=20,
    )
    heading_style = ParagraphStyle(
        "heading_style",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#0A6C74"),
    )

    def format_kpi(value: float | int | None, as_percent: bool = False) -> str:
        if value is None:
            return "Sin datos"
        if as_percent:
            return f"{value:.2f}%"
        return f"{value:.2f}"

    story = [
        Paragraph("Reporte de Reputación Hotelera", title_style),
        Spacer(1, 0.35 * cm),
        Paragraph("Resumen Ejecutivo", heading_style),
        Paragraph(summary, styles["BodyText"]),
        Spacer(1, 0.35 * cm),
        Paragraph("KPI Principales", heading_style),
    ]

    kpi_table_data = [
        ["KPI", "Valor"],
        ["NPS", format_kpi(kpis.get("nps"), as_percent=True)],
        ["CSAT", format_kpi(kpis.get("csat"), as_percent=True)],
        ["CES", format_kpi(kpis.get("ces"))],
        ["Arrival", format_kpi(kpis.get("arrival"), as_percent=True)],
    ]
    kpi_table = Table(kpi_table_data, colWidths=[7 * cm, 5 * cm])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A6B4C8")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F5F8FC")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
    )
    story.extend([kpi_table, Spacer(1, 0.35 * cm)])

    story.append(Paragraph("Insights", heading_style))
    for idx, insight in enumerate(insights, start=1):
        story.append(Paragraph(f"{idx}. {insight}", styles["BodyText"]))
    story.append(Spacer(1, 0.35 * cm))

    sentiment_img = Image(io.BytesIO(_figure_to_png_bytes(sentiment_fig)), width=17 * cm, height=8 * cm)
    topics_img = Image(io.BytesIO(_figure_to_png_bytes(topics_fig)), width=17 * cm, height=8 * cm)

    story.extend(
        [
            Paragraph("Gráfico de Sentimiento", heading_style),
            sentiment_img,
            Spacer(1, 0.3 * cm),
            Paragraph("Gráfico de Tópicos", heading_style),
            topics_img,
        ]
    )

    doc.build(story)
    buffer.seek(0)
    return buffer.read()
