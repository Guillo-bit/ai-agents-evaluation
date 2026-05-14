"""Generacion de informe PDF profesional con estructura obligatoria."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPORT_COLUMNS = ("source_type", "status", "sentiment", "topic", "date")
SOURCE_MAP = {
    "INTERNAL_SURVEY": "SURVEY",
    "ENCUESTA": "SURVEY",
    "REVIEW": "WEB",
    "REVIEWS": "WEB",
}
SUCCESS_STATUS = "SUCCESS"
DEFAULT_RECOMMENDATIONS = [
    (
        "Implementar un comite semanal de experiencia para revisar brechas entre comentarios "
        "publicos y encuestas internas, con responsables y fechas de cierre."
    ),
    (
        "Priorizar planes de accion en los topicos con mayor volumen negativo, definiendo "
        "metas mensuales de reduccion y seguimiento operativo."
    ),
    (
        "Estandarizar criterios de captura cualitativa en WEB y SURVEY para mejorar comparabilidad "
        "y reducir sesgos de medicion."
    ),
    (
        "Establecer auditorias quincenales de clasificacion de sentimiento y topicos para mantener "
        "calidad de datos y mejorar decisiones de servicio."
    ),
]


def build_pdf_report_bytes(
    hotel_name: str,
    df: pd.DataFrame,
    kpi_table: pd.DataFrame,
    gap: dict,
    insights: list[str],
    recommendations: list[str],
) -> bytes:
    """Construye el informe PDF y retorna su contenido en bytes."""
    prepared_df = _prepare_feedback_df(df)
    normalized_gap = _normalize_gap_data(gap, prepared_df)
    safe_insights = _clean_text_list(insights)
    safe_recommendations = _ensure_four_recommendations(recommendations)

    buffer = BytesIO()
    safe_hotel_name = hotel_name.strip() if isinstance(hotel_name, str) else ""
    report_title = safe_hotel_name or "Hotel sin nombre"
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=2.0 * cm,
        bottomMargin=1.6 * cm,
        title=f"Informe Reputacion y Operacion - {report_title}",
        author="Sistema de Analitica Hotelera",
    )
    styles = _build_styles()

    story: list[Any] = []
    _add_cover_block(story, styles, report_title, prepared_df)
    story.append(PageBreak())
    _add_executive_summary_block(story, styles, kpi_table, safe_insights)
    story.append(PageBreak())
    _add_web_block(story, styles, prepared_df)
    story.append(PageBreak())
    _add_internal_block(story, styles, prepared_df)
    story.append(PageBreak())
    _add_gap_block(story, styles, normalized_gap, safe_recommendations)

    document.build(
        story,
        onFirstPage=lambda canvas, doc: _draw_header_footer(canvas, doc, report_title),
        onLaterPages=lambda canvas, doc: _draw_header_footer(canvas, doc, report_title),
    )
    pdf_content = buffer.getvalue()
    buffer.close()
    return pdf_content


def save_pdf_report(path: str, content: bytes) -> None:
    """Guarda bytes de PDF en disco, creando directorios si no existen."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(content)


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "cover_title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=30,
            alignment=1,
            textColor=colors.HexColor("#0B2239"),
            spaceAfter=12,
        ),
        "cover_subtitle": ParagraphStyle(
            "cover_subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            alignment=1,
            textColor=colors.HexColor("#334155"),
            spaceAfter=8,
        ),
        "section_title": ParagraphStyle(
            "section_title",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#102A43"),
            spaceAfter=10,
        ),
        "subsection_title": ParagraphStyle(
            "subsection_title",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#243B53"),
            spaceBefore=6,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#1F2933"),
            spaceAfter=4,
        ),
        "muted": ParagraphStyle(
            "muted",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#627D98"),
            spaceAfter=2,
        ),
    }


def _draw_header_footer(canvas: Any, doc: Any, hotel_name: str) -> None:
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#627D98"))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(doc.leftMargin, A4[1] - 1.1 * cm, f"Informe Hotelero - {hotel_name}")
    canvas.drawRightString(A4[0] - doc.rightMargin, 0.8 * cm, f"Pagina {doc.page}")
    canvas.restoreState()


def _add_cover_block(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    hotel_name: str,
    prepared_df: pd.DataFrame,
) -> None:
    now_text = datetime.now().strftime("%Y-%m-%d %H:%M")
    total_rows = int(len(prepared_df))
    success_rows = int((prepared_df["status"] == SUCCESS_STATUS).sum()) if not prepared_df.empty else 0
    web_rows = int((prepared_df["source_type"] == "WEB").sum()) if not prepared_df.empty else 0
    survey_rows = int((prepared_df["source_type"] == "SURVEY").sum()) if not prepared_df.empty else 0

    story.append(Spacer(1, 2.2 * cm))
    story.append(_paragraph("1. Portada Profesional", styles["muted"]))
    story.append(_paragraph("Informe Integral de Reputacion y Operacion", styles["cover_title"]))
    story.append(_paragraph(f"Hotel analizado: {hotel_name}", styles["cover_subtitle"]))
    story.append(
        _paragraph(
            "Reporte ejecutivo consolidado de feedback publico y encuestas internas.",
            styles["cover_subtitle"],
        )
    )
    story.append(Spacer(1, 1.0 * cm))

    cover_table = Table(
        [
            ["Indicador", "Valor"],
            ["Fecha de generacion", now_text],
            ["Total de registros", str(total_rows)],
            ["Registros con status SUCCESS", str(success_rows)],
            ["Registros de reputacion WEB", str(web_rows)],
            ["Registros de encuestas internas", str(survey_rows)],
        ],
        colWidths=[6.8 * cm, 7.8 * cm],
    )
    cover_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102A43")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 10),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BCCCDC")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(cover_table)


def _add_executive_summary_block(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    kpi_table: pd.DataFrame,
    insights: list[str],
) -> None:
    story.append(_paragraph("2. Resumen Ejecutivo General", styles["section_title"]))
    story.append(
        _paragraph(
            "Comparativo de KPIs de experiencia entre reputacion WEB y encuestas privadas.",
            styles["body"],
        )
    )

    kpi_display = _build_kpi_display_table(kpi_table)
    kpi_render = Table(kpi_display, colWidths=[6.1 * cm, 2.6 * cm, 2.8 * cm, 2.8 * cm])
    kpi_render.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F4C75")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.4),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BCCCDC")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(kpi_render)

    story.append(Spacer(1, 0.2 * cm))
    story.append(_paragraph("Principales insights ejecutivos:", styles["subsection_title"]))
    if insights:
        for idx, insight in enumerate(insights[:5], start=1):
            story.append(_paragraph(f"{idx}. {insight}", styles["body"]))
    else:
        story.append(
            _paragraph(
                "No se recibieron insights automaticos para este periodo de analisis.",
                styles["muted"],
            )
        )


def _add_web_block(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    prepared_df: pd.DataFrame,
) -> None:
    story.append(_paragraph("3. Bloque Granular Reputacion Web", styles["section_title"]))
    story.append(
        _paragraph(
            "Analisis cualitativo de topicos y sentimientos en comentarios publicos de plataformas WEB.",
            styles["body"],
        )
    )
    web_df = _build_qualitative_subset(prepared_df, "WEB")
    sentiment_dist = _build_distribution(web_df, "sentiment", max_items=6)
    topic_dist = _build_distribution(web_df, "topic", max_items=6)
    story.extend(_build_source_narrative(styles, web_df, sentiment_dist, topic_dist, "WEB"))

    story.append(_paragraph("Sentimientos WEB (status SUCCESS)", styles["subsection_title"]))
    story.append(_create_sentiment_pie_chart("Distribucion de sentimientos WEB", sentiment_dist))
    story.append(Spacer(1, 0.15 * cm))
    story.append(_build_distribution_table(sentiment_dist, "Sentimiento"))

    story.append(_paragraph("Topicos WEB (status SUCCESS)", styles["subsection_title"]))
    story.append(_create_topic_bar_chart("Topicos mas frecuentes en WEB", topic_dist))
    story.append(Spacer(1, 0.15 * cm))
    story.append(_build_distribution_table(topic_dist, "Topico"))


def _add_internal_block(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    prepared_df: pd.DataFrame,
) -> None:
    story.append(_paragraph("4. Bloque Granular Operacion Interna", styles["section_title"]))
    story.append(
        _paragraph(
            "Analisis cualitativo de encuestas privadas para identificar senales operativas internas.",
            styles["body"],
        )
    )
    survey_df = _build_qualitative_subset(prepared_df, "SURVEY")
    sentiment_dist = _build_distribution(survey_df, "sentiment", max_items=6)
    topic_dist = _build_distribution(survey_df, "topic", max_items=6)
    story.extend(_build_source_narrative(styles, survey_df, sentiment_dist, topic_dist, "SURVEY"))

    story.append(_paragraph("Sentimientos Encuestas (status SUCCESS)", styles["subsection_title"]))
    story.append(
        _create_sentiment_pie_chart("Distribucion de sentimientos en encuestas", sentiment_dist)
    )
    story.append(Spacer(1, 0.15 * cm))
    story.append(_build_distribution_table(sentiment_dist, "Sentimiento"))

    story.append(_paragraph("Topicos Encuestas (status SUCCESS)", styles["subsection_title"]))
    story.append(_create_topic_bar_chart("Topicos mas frecuentes en encuestas", topic_dist))
    story.append(Spacer(1, 0.15 * cm))
    story.append(_build_distribution_table(topic_dist, "Topico"))


def _add_gap_block(
    story: list[Any],
    styles: dict[str, ParagraphStyle],
    gap_data: dict[str, Any],
    recommendations: list[str],
) -> None:
    story.append(_paragraph("5. Diagnostico de Brechas y Recomendaciones", styles["section_title"]))
    summary_text = str(gap_data.get("summary_text", "")).strip()
    if not summary_text:
        summary_text = "No hay brechas cualitativas suficientes para comparar WEB y SURVEY."
    story.append(_paragraph(summary_text, styles["body"]))

    story.append(_paragraph("Brechas de sentimiento (WEB vs Encuestas)", styles["subsection_title"]))
    story.append(_build_gap_table(gap_data.get("sentiment_gaps", []), "Sentimiento"))
    story.append(Spacer(1, 0.2 * cm))

    story.append(_paragraph("Brechas de topicos (WEB vs Encuestas)", styles["subsection_title"]))
    story.append(_build_gap_table(gap_data.get("topic_gaps", []), "Topico"))
    story.append(Spacer(1, 0.35 * cm))

    story.append(_paragraph("Recomendaciones prioritarias (4)", styles["subsection_title"]))
    for idx, recommendation in enumerate(recommendations, start=1):
        story.append(_paragraph(f"{idx}. {recommendation}", styles["body"]))


def _paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    paragraph_text = escape(str(text)).replace("\n", "<br/>")
    return Paragraph(paragraph_text, style)


def _build_kpi_display_table(kpi_table: pd.DataFrame) -> list[list[str]]:
    headers = ["KPI", "WEB", "ENCUESTAS", "TOTAL"]
    rows: list[list[str]] = [headers]

    if kpi_table is None or kpi_table.empty:
        rows.append(["No disponible", "N/D", "N/D", "N/D"])
        return rows

    table = kpi_table.copy()
    normalized_columns = {str(column).strip().upper(): column for column in table.columns}
    kpi_column = normalized_columns.get("KPI")
    web_column = normalized_columns.get("WEB")
    survey_column = normalized_columns.get("SURVEY") or normalized_columns.get("ENCUESTAS")
    total_column = normalized_columns.get("TOTAL")

    if kpi_column is None:
        rows.append(["No disponible", "N/D", "N/D", "N/D"])
        return rows

    for _, row in table.iterrows():
        kpi_name = _safe_label(row.get(kpi_column), "KPI")
        web_value = _format_metric(row.get(web_column)) if web_column else "N/D"
        survey_value = _format_metric(row.get(survey_column)) if survey_column else "N/D"
        total_value = _format_metric(row.get(total_column)) if total_column else "N/D"
        rows.append([kpi_name, web_value, survey_value, total_value])

    if len(rows) == 1:
        rows.append(["No disponible", "N/D", "N/D", "N/D"])
    return rows


def _build_source_narrative(
    styles: dict[str, ParagraphStyle],
    source_df: pd.DataFrame,
    sentiment_dist: list[dict[str, Any]],
    topic_dist: list[dict[str, Any]],
    source_name: str,
) -> list[Any]:
    blocks: list[Any] = []
    label = "reputacion WEB" if source_name == "WEB" else "encuestas internas"
    if source_df.empty:
        blocks.append(
            _paragraph(
                f"No hay registros cualitativos con status SUCCESS para {label}.",
                styles["muted"],
            )
        )
        return blocks

    top_sentiment = sentiment_dist[0] if sentiment_dist else None
    top_topic = topic_dist[0] if topic_dist else None
    blocks.append(
        _paragraph(
            f"Se analizaron {len(source_df)} registros cualitativos SUCCESS para {label}.",
            styles["body"],
        )
    )
    if top_sentiment:
        blocks.append(
            _paragraph(
                "El sentimiento predominante es "
                f"{top_sentiment['categoria']} ({top_sentiment['pct']:.1f}%, n={top_sentiment['count']}).",
                styles["body"],
            )
        )
    if top_topic:
        blocks.append(
            _paragraph(
                f"El topico con mayor presencia es {top_topic['categoria']} "
                f"({top_topic['pct']:.1f}%, n={top_topic['count']}).",
                styles["body"],
            )
        )
    return blocks


def _build_distribution_table(
    distribution: list[dict[str, Any]],
    dimension_label: str,
) -> Table:
    rows = [[dimension_label, "Casos", "Participacion %"]]
    if distribution:
        for item in distribution:
            rows.append(
                [
                    _safe_label(item.get("categoria"), "Sin categoria"),
                    str(int(item.get("count", 0))),
                    f"{float(item.get('pct', 0.0)):.2f}",
                ]
            )
    else:
        rows.append(["Sin datos", "0", "0.00"])

    table = Table(rows, colWidths=[8.4 * cm, 2.8 * cm, 3.4 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334E68")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#BCCCDC")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _build_gap_table(gaps: Any, dimension_label: str) -> Table:
    rows = [[dimension_label, "WEB %", "Encuestas %", "Gap pp"]]
    normalized = _normalize_gap_list(gaps, dimension_label.lower())

    if normalized:
        for item in normalized[:6]:
            rows.append(
                [
                    _safe_label(item.get("categoria"), "Sin categoria"),
                    f"{float(item.get('web_pct', 0.0)):.2f}",
                    f"{float(item.get('survey_pct', 0.0)):.2f}",
                    f"{float(item.get('gap_pp', 0.0)):.2f}",
                ]
            )
    else:
        rows.append(["Sin datos comparables", "0.00", "0.00", "0.00"])

    table = Table(rows, colWidths=[6.3 * cm, 2.6 * cm, 3.0 * cm, 2.7 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#486581")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#BCCCDC")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _create_sentiment_pie_chart(title: str, distribution: list[dict[str, Any]]) -> Drawing:
    if not distribution:
        return _empty_chart(title, "Sin datos de sentimiento con status SUCCESS.")

    drawing = Drawing(470, 220)
    drawing.add(String(8, 204, title, fontName="Helvetica-Bold", fontSize=11, fillColor=colors.HexColor("#102A43")))

    pie = Pie()
    pie.x = 20
    pie.y = 24
    pie.width = 180
    pie.height = 170
    pie.sideLabels = True
    pie.simpleLabels = False
    pie.data = [float(item["count"]) for item in distribution]
    pie.labels = [_truncate(item["categoria"], 18) for item in distribution]
    pie.strokeColor = colors.white

    for idx, item in enumerate(distribution):
        pie.slices[idx].fillColor = _sentiment_color(str(item["categoria"]), idx)
        pie.slices[idx].strokeColor = colors.white
        pie.slices[idx].strokeWidth = 0.5
    drawing.add(pie)

    y_axis = 184
    for item in distribution:
        label = (
            f"{_truncate(item['categoria'], 24)}: "
            f"{float(item['pct']):.1f}% (n={int(item['count'])})"
        )
        drawing.add(
            String(
                230,
                y_axis,
                label,
                fontName="Helvetica",
                fontSize=9,
                fillColor=colors.HexColor("#334155"),
            )
        )
        y_axis -= 18
    return drawing


def _create_topic_bar_chart(title: str, distribution: list[dict[str, Any]]) -> Drawing:
    if not distribution:
        return _empty_chart(title, "Sin datos de topicos con status SUCCESS.")

    chart_data = [float(item["count"]) for item in distribution]
    category_names = [_truncate(item["categoria"], 16) for item in distribution]
    max_count = max(chart_data) if chart_data else 0.0
    upper_bound = max_count + max(1.0, round(max_count * 0.2, 0))
    step = max(1.0, round(upper_bound / 4.0, 0))

    drawing = Drawing(470, 240)
    drawing.add(String(8, 224, title, fontName="Helvetica-Bold", fontSize=11, fillColor=colors.HexColor("#102A43")))

    chart = VerticalBarChart()
    chart.x = 44
    chart.y = 52
    chart.width = 380
    chart.height = 150
    chart.data = [chart_data]
    chart.barWidth = 20
    chart.barSpacing = 8
    chart.groupSpacing = 14
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = upper_bound
    chart.valueAxis.valueStep = step
    chart.categoryAxis.categoryNames = category_names
    chart.categoryAxis.labels.angle = 22
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.dy = -10
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 8
    chart.bars[0].fillColor = colors.HexColor("#2B6CB0")
    chart.bars[0].strokeColor = colors.HexColor("#1E3A8A")
    drawing.add(chart)

    note_y = 30
    for item in distribution[:4]:
        drawing.add(
            String(
                52,
                note_y,
                f"{_truncate(item['categoria'], 24)}: {float(item['pct']):.1f}% (n={int(item['count'])})",
                fontName="Helvetica",
                fontSize=8.5,
                fillColor=colors.HexColor("#334155"),
            )
        )
        note_y -= 10
    return drawing


def _empty_chart(title: str, message: str) -> Drawing:
    drawing = Drawing(470, 110)
    drawing.add(String(8, 90, title, fontName="Helvetica-Bold", fontSize=11, fillColor=colors.HexColor("#102A43")))
    drawing.add(String(12, 62, message, fontName="Helvetica", fontSize=9.5, fillColor=colors.HexColor("#627D98")))
    return drawing


def _sentiment_color(sentiment: str, index: int) -> colors.Color:
    normalized = sentiment.strip().upper()
    if normalized in {"POSITIVE", "POSITIVO", "MUY_POSITIVO"}:
        return colors.HexColor("#2E8540")
    if normalized in {"NEGATIVE", "NEGATIVO", "MUY_NEGATIVO"}:
        return colors.HexColor("#C81D25")
    if normalized in {"NEUTRAL", "NEUTRO"}:
        return colors.HexColor("#9CA3AF")
    if normalized in {"MIXED", "MIXTO"}:
        return colors.HexColor("#D97706")
    palette = [
        colors.HexColor("#2563EB"),
        colors.HexColor("#0EA5E9"),
        colors.HexColor("#6366F1"),
        colors.HexColor("#14B8A6"),
        colors.HexColor("#F59E0B"),
        colors.HexColor("#EF4444"),
    ]
    return palette[index % len(palette)]


def _prepare_feedback_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=REPORT_COLUMNS)

    prepared_df = df.copy()
    for column in REPORT_COLUMNS:
        if column not in prepared_df.columns:
            prepared_df[column] = pd.NA

    prepared_df["source_type"] = prepared_df["source_type"].map(_normalize_source)
    prepared_df["status"] = (
        prepared_df["status"]
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"NAN": "", "NONE": ""})
    )
    prepared_df["sentiment"] = prepared_df["sentiment"].map(_normalize_text_value)
    prepared_df["topic"] = prepared_df["topic"].map(_normalize_text_value)
    prepared_df["date"] = pd.to_datetime(prepared_df["date"], errors="coerce")
    return prepared_df


def _normalize_source(value: Any) -> str:
    if value is None or pd.isna(value):
        return "UNKNOWN"
    normalized = str(value).strip().upper()
    if normalized in {"", "NAN", "NONE"}:
        return "UNKNOWN"
    return SOURCE_MAP.get(normalized, normalized)


def _normalize_text_value(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    normalized = str(value).strip()
    return "" if normalized.upper() in {"", "NAN", "NONE"} else normalized


def _build_qualitative_subset(prepared_df: pd.DataFrame, source_type: str) -> pd.DataFrame:
    if prepared_df is None or prepared_df.empty:
        return pd.DataFrame(columns=REPORT_COLUMNS)

    subset = prepared_df.loc[
        (prepared_df["source_type"] == source_type)
        & (prepared_df["status"] == SUCCESS_STATUS)
        & (prepared_df["sentiment"] != "")
        & (prepared_df["topic"] != "")
    ].copy()
    return subset


def _build_distribution(
    source_df: pd.DataFrame,
    column: str,
    max_items: int = 6,
) -> list[dict[str, Any]]:
    if source_df is None or source_df.empty or column not in source_df.columns:
        return []

    series = source_df[column].astype(str).str.strip()
    series = series.loc[(series != "") & (~series.str.upper().isin({"NAN", "NONE"}))]
    if series.empty:
        return []

    counts = series.value_counts()
    total = int(counts.sum())
    top_counts = counts.head(max_items)

    distribution: list[dict[str, Any]] = []
    for category, count in top_counts.items():
        pct = (int(count) / total) * 100.0 if total else 0.0
        distribution.append(
            {"categoria": str(category), "count": int(count), "pct": round(pct, 2)}
        )
    return distribution


def _normalize_gap_data(gap: Any, prepared_df: pd.DataFrame) -> dict[str, Any]:
    computed = _compute_gap_from_df(prepared_df)
    if not isinstance(gap, dict):
        return computed

    merged = dict(computed)
    incoming_summary = gap.get("summary_text")
    if isinstance(incoming_summary, str) and incoming_summary.strip():
        merged["summary_text"] = incoming_summary.strip()

    sentiment_gaps = _normalize_gap_list(gap.get("sentiment_gaps"), "sentimiento")
    topic_gaps = _normalize_gap_list(gap.get("topic_gaps"), "topico")

    if sentiment_gaps is not None:
        merged["sentiment_gaps"] = sentiment_gaps
    if topic_gaps is not None:
        merged["topic_gaps"] = topic_gaps

    merged["status"] = "ok" if (merged["sentiment_gaps"] or merged["topic_gaps"]) else "empty"
    if not merged.get("summary_text"):
        merged["summary_text"] = _build_gap_summary_text(merged["sentiment_gaps"], merged["topic_gaps"])
    return merged


def _compute_gap_from_df(prepared_df: pd.DataFrame) -> dict[str, Any]:
    web_df = _build_qualitative_subset(prepared_df, "WEB")
    survey_df = _build_qualitative_subset(prepared_df, "SURVEY")

    sentiment_web = _distribution_map(web_df, "sentiment")
    sentiment_survey = _distribution_map(survey_df, "sentiment")
    topic_web = _distribution_map(web_df, "topic")
    topic_survey = _distribution_map(survey_df, "topic")

    sentiment_gaps = _build_gap_list(sentiment_web, sentiment_survey, "sentimiento")
    topic_gaps = _build_gap_list(topic_web, topic_survey, "topico")
    summary = _build_gap_summary_text(sentiment_gaps, topic_gaps)

    return {
        "status": "ok" if (sentiment_gaps or topic_gaps) else "empty",
        "summary_text": summary,
        "sentiment_gaps": sentiment_gaps,
        "topic_gaps": topic_gaps,
    }


def _distribution_map(source_df: pd.DataFrame, column: str) -> dict[str, float]:
    if source_df is None or source_df.empty or column not in source_df.columns:
        return {}

    series = source_df[column].astype(str).str.strip()
    series = series.loc[(series != "") & (~series.str.upper().isin({"NAN", "NONE"}))]
    if series.empty:
        return {}

    counts = series.value_counts()
    total = int(counts.sum())
    if total == 0:
        return {}
    return {str(category): round((int(count) / total) * 100.0, 2) for category, count in counts.items()}


def _build_gap_list(
    web_distribution: dict[str, float],
    survey_distribution: dict[str, float],
    dimension: str,
) -> list[dict[str, Any]]:
    categories = sorted(set(web_distribution).union(set(survey_distribution)))
    gaps: list[dict[str, Any]] = []
    for category in categories:
        web_pct = float(web_distribution.get(category, 0.0))
        survey_pct = float(survey_distribution.get(category, 0.0))
        gap_pp = round(survey_pct - web_pct, 2)
        gaps.append(
            {
                "dimension": dimension,
                "categoria": category,
                "web_pct": round(web_pct, 2),
                "survey_pct": round(survey_pct, 2),
                "gap_pp": gap_pp,
                "abs_gap_pp": round(abs(gap_pp), 2),
            }
        )
    gaps.sort(key=lambda item: float(item.get("abs_gap_pp", 0.0)), reverse=True)
    return gaps


def _build_gap_summary_text(
    sentiment_gaps: list[dict[str, Any]],
    topic_gaps: list[dict[str, Any]],
) -> str:
    if not sentiment_gaps and not topic_gaps:
        return "No hay datos cualitativos SUCCESS suficientes para comparar brechas entre WEB y SURVEY."

    lines: list[str] = []
    if sentiment_gaps:
        top_sentiment = sentiment_gaps[0]
        direction = "SURVEY sobre WEB" if float(top_sentiment["gap_pp"]) >= 0 else "WEB sobre SURVEY"
        lines.append(
            "Mayor brecha de sentimiento en "
            f"{top_sentiment['categoria']} ({float(top_sentiment['abs_gap_pp']):.2f} pp, {direction})."
        )
    if topic_gaps:
        top_topic = topic_gaps[0]
        direction = "SURVEY sobre WEB" if float(top_topic["gap_pp"]) >= 0 else "WEB sobre SURVEY"
        lines.append(
            "Mayor brecha de topico en "
            f"{top_topic['categoria']} ({float(top_topic['abs_gap_pp']):.2f} pp, {direction})."
        )
    return " ".join(lines)


def _normalize_gap_list(gaps: Any, dimension: str) -> list[dict[str, Any]] | None:
    if gaps is None:
        return None
    if not isinstance(gaps, list):
        return []

    normalized: list[dict[str, Any]] = []
    for raw_item in gaps:
        if not isinstance(raw_item, dict):
            continue
        category = _safe_label(raw_item.get("categoria") or raw_item.get("category"), "")
        if not category:
            continue
        web_pct = _to_float(raw_item.get("web_pct") if "web_pct" in raw_item else raw_item.get("web"))
        survey_pct = _to_float(
            raw_item.get("survey_pct")
            if "survey_pct" in raw_item
            else raw_item.get("encuestas_pct", raw_item.get("survey"))
        )
        gap_pp = raw_item.get("gap_pp")
        gap_value = _to_float(gap_pp)
        if gap_pp is None:
            gap_value = round(survey_pct - web_pct, 2)
        normalized.append(
            {
                "dimension": str(raw_item.get("dimension", dimension)),
                "categoria": category,
                "web_pct": round(web_pct, 2),
                "survey_pct": round(survey_pct, 2),
                "gap_pp": round(gap_value, 2),
                "abs_gap_pp": round(abs(gap_value), 2),
            }
        )

    normalized.sort(key=lambda item: float(item.get("abs_gap_pp", 0.0)), reverse=True)
    return normalized


def _ensure_four_recommendations(recommendations: Any) -> list[str]:
    clean = _clean_text_list(recommendations)
    merged = clean[:4]
    for default in DEFAULT_RECOMMENDATIONS:
        if len(merged) >= 4:
            break
        merged.append(default)
    return merged[:4]


def _clean_text_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    clean: list[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            clean.append(text)
    return clean


def _format_metric(value: Any) -> str:
    if value is None:
        return "N/D"
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        text_value = str(value).strip()
        return text_value if text_value else "N/D"
    if pd.isna(numeric_value):
        return "N/D"
    if abs(numeric_value - int(numeric_value)) < 1e-9:
        return str(int(numeric_value))
    return f"{numeric_value:.2f}"


def _safe_label(value: Any, default: str) -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _to_float(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if pd.isna(numeric):
        return 0.0
    return numeric


def _truncate(text: Any, max_len: int) -> str:
    text_value = _safe_label(text, "")
    if len(text_value) <= max_len:
        return text_value
    return f"{text_value[: max_len - 3]}..."

