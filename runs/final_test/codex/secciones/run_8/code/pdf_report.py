"""Generación del reporte PDF profesional con ReportLab."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String


def _build_styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleHotel",
            parent=styles["Title"],
            fontSize=26,
            leading=30,
            textColor=colors.HexColor("#0B3A53"),
            alignment=1,
        ),
        "subtitle": ParagraphStyle(
            "SubtitleHotel",
            parent=styles["Heading2"],
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#1D5D80"),
        ),
        "body": ParagraphStyle(
            "BodyHotel",
            parent=styles["BodyText"],
            fontSize=10.5,
            leading=14,
        ),
    }


def _df_to_table(df: pd.DataFrame) -> Table:
    data = [list(df.columns)] + df.astype(str).values.tolist()
    table = Table(data, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3A53")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#F4F7FB")]),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    return table


def _build_grouped_bar_chart(
    title: str,
    categories: list[str],
    series_names: list[str],
    data: list[list[float]],
) -> Drawing:
    drawing = Drawing(460, 230)
    drawing.add(String(15, 210, title, fontName="Helvetica-Bold", fontSize=11))

    chart = VerticalBarChart()
    chart.x = 30
    chart.y = 45
    chart.height = 140
    chart.width = 370
    chart.data = data
    chart.strokeColor = colors.black
    chart.categoryAxis.categoryNames = categories
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.angle = 15
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueStep = max(1, int(max([max(s) for s in data]) / 5)) if data else 1
    chart.barWidth = 10
    chart.groupSpacing = 14
    chart.barSpacing = 3

    palette = [colors.HexColor("#1D5D80"), colors.HexColor("#78A5C8"), colors.HexColor("#E07A5F")]
    for idx in range(len(data)):
        chart.bars[idx].fillColor = palette[idx % len(palette)]

    drawing.add(chart)

    legend_start_x = 415
    legend_start_y = 185
    for idx, name in enumerate(series_names):
        y = legend_start_y - (idx * 18)
        drawing.add(
            String(
                legend_start_x,
                y,
                f"■ {name}",
                fontSize=8,
                fillColor=palette[idx % len(palette)],
            )
        )

    return drawing


def _recommendations(kpis: dict[str, float], gap: dict[str, str | float]) -> list[str]:
    recs = []

    if kpis.get("tasa_inconsistencias", 0) > 12:
        recs.append(
            "Implementar revisión semanal de casos inconsistentes (rating-alto/sentimiento-negativo) para depurar causas operativas y de captura."
        )
    else:
        recs.append(
            "Mantener un monitoreo quincenal de inconsistencias para sostener la coherencia entre métrica numérica y comentario cualitativo."
        )

    if kpis.get("csat", 0) < 75:
        recs.append(
            "Priorizar un plan de mejora en recepción y tiempos de respuesta, con objetivo de elevar CSAT por encima de 80% en 90 días."
        )
    else:
        recs.append(
            "Escalar buenas prácticas del equipo de atención para consolidar CSAT actual y reducir variabilidad por turno."
        )

    if kpis.get("nps", 0) < 20:
        recs.append(
            "Diseñar campañas de cierre de brecha con detractores (NPS 0-6), incluyendo protocolo de recuperación en menos de 24 horas."
        )
    else:
        recs.append(
            "Activar programa de referidos con promotores (NPS 9-10) para aprovechar tracción reputacional y crecimiento orgánico."
        )

    topico_web = str(gap.get("topico_web", "N/D"))
    topico_survey = str(gap.get("topico_survey", "N/D"))
    recs.append(
        "Alinear la mejora transversal de tópicos críticos "
        f"(WEB: {topico_web} / SURVEY: {topico_survey}) "
        "con responsables, indicadores y seguimiento mensual en comité de calidad."
    )

    return recs[:4]


def generate_pdf_report(
    output_path: Path | str,
    hotel_name: str,
    comparative_table: pd.DataFrame,
    kpis: dict[str, float],
    gap_summary: dict[str, str | float],
    insights: list[str],
    sentiment_df: pd.DataFrame,
    topic_df: pd.DataFrame,
    temporal_df: pd.DataFrame,
) -> Path:
    """Construye un PDF con estructura profesional y análisis de brechas."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = _build_styles()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.2 * cm,
    )

    story = []

    # 1. Portada profesional
    story.append(Spacer(1, 3 * cm))
    story.append(Paragraph("Informe Integral de Experiencia del Cliente", styles["title"]))
    story.append(Spacer(1, 0.7 * cm))
    story.append(Paragraph(f"Hotel: <b>{hotel_name}</b>", styles["subtitle"]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        Paragraph(
            f"Fecha de emisión: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["body"],
        )
    )
    story.append(Spacer(1, 3.2 * cm))
    story.append(
        Paragraph(
            "Documento generado automáticamente a partir de reseñas web y encuestas internas.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 1.7 * cm))

    # 2. Resumen Ejecutivo General
    story.append(Paragraph("2. Resumen Ejecutivo General", styles["subtitle"]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(_df_to_table(comparative_table))
    story.append(Spacer(1, 0.35 * cm))
    story.append(
        Paragraph(
            f"KPIs globales: Sat. Llegada {kpis['sat_llegada']}% | NPS {kpis['nps']} | "
            f"CSAT {kpis['csat']}% | CES {kpis['ces']} | Inconsistencias {kpis['tasa_inconsistencias']}%.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.45 * cm))

    # Gráfica de sentimiento por fuente
    if not sentiment_df.empty:
        pivot_sent = sentiment_df.pivot_table(
            index="sentiment",
            columns="source_type",
            values="count",
            aggfunc="sum",
            fill_value=0,
        )
        categories = ["Positivo", "Neutral", "Negativo"]
        web_series = [float(pivot_sent.get("WEB", pd.Series(index=categories, data=0)).get(cat, 0)) for cat in categories]
        survey_series = [float(pivot_sent.get("SURVEY", pd.Series(index=categories, data=0)).get(cat, 0)) for cat in categories]
        story.append(
            _build_grouped_bar_chart(
                "Distribución de Sentimiento (WEB vs SURVEY)",
                categories=categories,
                series_names=["WEB", "SURVEY"],
                data=[web_series, survey_series],
            )
        )
        story.append(Spacer(1, 0.2 * cm))

    # 3. Bloque Granular - Reputación Web
    story.append(Paragraph("3. Bloque Granular - Reputación Web", styles["subtitle"]))
    web_topics = topic_df[topic_df["source_type"] == "WEB"].copy()
    if web_topics.empty:
        story.append(Paragraph("No hay datos WEB procesados.", styles["body"]))
    else:
        web_topics = web_topics.sort_values("count", ascending=False)
        story.append(
            Paragraph(
                "Los tópicos más frecuentes en la reputación pública permiten identificar puntos visibles para el mercado.",
                styles["body"],
            )
        )
        story.append(Spacer(1, 0.15 * cm))
        story.append(_df_to_table(web_topics[["topic", "count"]].rename(columns={"topic": "Tópico", "count": "Frecuencia"})))
    story.append(Spacer(1, 0.35 * cm))

    # 4. Bloque Granular - Operación Interna
    story.append(Paragraph("4. Bloque Granular - Operación Interna", styles["subtitle"]))
    survey_topics = topic_df[topic_df["source_type"] == "SURVEY"].copy()
    if survey_topics.empty:
        story.append(Paragraph("No hay datos SURVEY procesados.", styles["body"]))
    else:
        survey_topics = survey_topics.sort_values("count", ascending=False)
        story.append(
            Paragraph(
                "Las encuestas internas muestran fricciones operativas no siempre visibles en canales públicos.",
                styles["body"],
            )
        )
        story.append(Spacer(1, 0.15 * cm))
        story.append(
            _df_to_table(
                survey_topics[["topic", "count"]].rename(
                    columns={"topic": "Tópico", "count": "Frecuencia"}
                )
            )
        )
    story.append(Spacer(1, 0.35 * cm))

    # Gráfica de evolución temporal
    if not temporal_df.empty:
        temporal_group = temporal_df.groupby("date", as_index=False)["count"].sum().tail(10)
        categories = [str(d) for d in temporal_group["date"].tolist()]
        series = [float(v) for v in temporal_group["count"].tolist()]
        story.append(
            _build_grouped_bar_chart(
                "Evolución temporal de volumen (últimos 10 puntos)",
                categories=categories,
                series_names=["Volumen"],
                data=[series],
            )
        )

    # 5. Diagnóstico de Brechas y Recomendaciones
    story.append(Paragraph("5. Diagnóstico de Brechas y Recomendaciones", styles["subtitle"]))
    story.append(
        Paragraph(
            f"Brecha de sentimiento positivo WEB-SURVEY: <b>{gap_summary['brecha_sentimiento']} puntos</b>.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            f"Diagnóstico: {gap_summary['diagnostico']}",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.15 * cm))

    story.append(Paragraph("Insights automáticos:", styles["body"]))
    for item in insights:
        story.append(Paragraph(f"• {item}", styles["body"]))

    story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph("Recomendaciones estratégicas:", styles["body"]))
    for idx, rec in enumerate(_recommendations(kpis, gap_summary), start=1):
        story.append(Paragraph(f"{idx}. {rec}", styles["body"]))

    doc.build(story)
    return output_path
