"""Generación de reportes PDF ejecutivos para analítica hotelera."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_PAGE_WIDTH, _PAGE_HEIGHT = A4
_PRIMARY_COLOR = colors.HexColor("#0B3954")
_SECONDARY_COLOR = colors.HexColor("#1F77B4")
_ACCENT_COLOR = colors.HexColor("#FF7F0E")
_LIGHT_BG = colors.HexColor("#F4F7FA")
_TABLE_GRID = colors.HexColor("#D7DEE5")


def build_pdf_report(
    hotel_name: str,
    analysis_df: pd.DataFrame,
    kpis_by_source: pd.DataFrame,
    gap_analysis: dict[str, Any],
    insights_text: str,
    generated_at: datetime | None = None,
) -> bytes:
    """Construye un reporte PDF profesional y retorna su contenido en bytes."""
    hotel_label = (hotel_name or "").strip() or "Hotel sin nombre"
    issued_at = generated_at or datetime.now()
    issued_label = issued_at.strftime("%d/%m/%Y %H:%M")

    analysis = analysis_df.copy() if isinstance(analysis_df, pd.DataFrame) else pd.DataFrame()
    kpis = (
        kpis_by_source.copy()
        if isinstance(kpis_by_source, pd.DataFrame)
        else pd.DataFrame()
    )
    gap = gap_analysis if isinstance(gap_analysis, dict) else {}

    styles = _build_styles()
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"Reporte Ejecutivo - {hotel_label}",
        author="Sistema de Analítica Hotelera",
    )

    content: list[Any] = []
    content.extend(_build_cover_section(hotel_label, issued_label, styles))
    content.append(PageBreak())
    content.extend(_build_executive_section(analysis, kpis, insights_text, styles))
    content.append(PageBreak())
    content.extend(_build_web_granular_section(analysis, styles))
    content.append(PageBreak())
    content.extend(_build_internal_granular_section(analysis, kpis, styles))
    content.append(PageBreak())
    content.extend(_build_gap_section(gap, kpis, styles))

    footer_drawer = (
        lambda canvas, doc: _draw_footer(
            canvas=canvas,
            doc=doc,
            hotel_name=hotel_label,
            issued_label=issued_label,
        )
    )
    document.build(content, onFirstPage=footer_drawer, onLaterPages=footer_drawer)
    return buffer.getvalue()


def _build_styles() -> StyleSheet1:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=30,
            leading=34,
            textColor=_PRIMARY_COLOR,
            alignment=1,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CoverSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#334E68"),
            alignment=1,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionTitle",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=_PRIMARY_COLOR,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyTextEs",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=15,
            textColor=colors.HexColor("#1F2933"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Muted",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=12,
            textColor=colors.HexColor("#5F6C7B"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="TableTitle",
            parent=styles["Heading4"],
            fontName="Helvetica-Bold",
            fontSize=11,
            textColor=_PRIMARY_COLOR,
            spaceAfter=4,
            spaceBefore=6,
        )
    )
    return styles


def _build_cover_section(
    hotel_name: str,
    issued_label: str,
    styles: StyleSheet1,
) -> list[Any]:
    flowables: list[Any] = []
    flowables.append(Paragraph("1) Portada profesional", styles["Muted"]))
    flowables.append(Spacer(1, 65 * mm))
    flowables.append(Paragraph("Reporte Ejecutivo de Experiencia Hotelera", styles["CoverTitle"]))
    flowables.append(Spacer(1, 10 * mm))
    flowables.append(Paragraph(hotel_name, styles["CoverSubtitle"]))
    flowables.append(Spacer(1, 6 * mm))
    flowables.append(
        Paragraph(
            "Análisis comparativo entre reputación pública web y operación interna.",
            styles["CoverSubtitle"],
        )
    )
    flowables.append(Spacer(1, 20 * mm))

    meta_rows = [
        ["Fecha de generación", issued_label],
        ["Tipo de documento", "Diagnóstico ejecutivo con recomendaciones accionables"],
        ["Clasificación", "Uso interno gerencial"],
    ]
    metadata = Table(meta_rows, colWidths=[52 * mm, 110 * mm])
    metadata.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (0, -1), _PRIMARY_COLOR),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.4, _TABLE_GRID),
            ]
        )
    )
    flowables.append(metadata)
    flowables.append(Spacer(1, 12 * mm))
    flowables.append(
        Paragraph(
            "Este informe sintetiza hallazgos clave para orientar decisiones de "
            "servicio, reputación y eficiencia operativa.",
            styles["Muted"],
        )
    )
    return flowables


def _build_executive_section(
    analysis_df: pd.DataFrame,
    kpis_by_source: pd.DataFrame,
    insights_text: str,
    styles: StyleSheet1,
) -> list[Any]:
    flowables: list[Any] = [
        Paragraph("2) Resumen Ejecutivo General", styles["SectionTitle"]),
    ]

    insights = _normalize_insights(insights_text)
    if insights:
        flowables.append(Paragraph("Síntesis gerencial:", styles["TableTitle"]))
        insight_items = [
            ListItem(Paragraph(line, styles["BodyTextEs"]), leftIndent=8)
            for line in insights
        ]
        flowables.append(
            ListFlowable(
                insight_items,
                bulletType="bullet",
                start="circle",
                leftIndent=14,
            )
        )
    else:
        flowables.append(
            Paragraph(
                "No se recibieron conclusiones narrativas; se presenta diagnóstico basado en datos disponibles.",
                styles["BodyTextEs"],
            )
        )

    flowables.append(Spacer(1, 6 * mm))
    flowables.append(
        Paragraph("Comparativa de KPIs: Web pública vs Encuestas internas", styles["TableTitle"])
    )
    flowables.append(_build_kpi_table(kpis_by_source))
    flowables.append(Spacer(1, 4 * mm))

    sentiment_chart = _build_sentiment_chart(analysis_df)
    flowables.append(Paragraph("Gráfica: Sentimiento por fuente", styles["TableTitle"]))
    if sentiment_chart is not None:
        flowables.append(sentiment_chart)
    else:
        flowables.append(
            Paragraph(
                "Sin datos suficientes para graficar sentimientos por fuente.",
                styles["Muted"],
            )
        )

    flowables.append(Spacer(1, 4 * mm))
    topic_chart = _build_topic_chart(analysis_df)
    flowables.append(Paragraph("Gráfica: Tópicos por fuente", styles["TableTitle"]))
    if topic_chart is not None:
        flowables.append(topic_chart)
    else:
        flowables.append(
            Paragraph(
                "Sin datos suficientes para graficar tópicos por fuente.",
                styles["Muted"],
            )
        )

    return flowables


def _build_web_granular_section(
    analysis_df: pd.DataFrame,
    styles: StyleSheet1,
) -> list[Any]:
    flowables: list[Any] = [
        Paragraph("3) Bloque Granular - Reputación Web", styles["SectionTitle"]),
    ]
    web_df = _filter_by_source(analysis_df, "WEB")
    if web_df.empty:
        flowables.append(
            Paragraph(
                "No existen registros WEB para evaluar reputación pública en este corte.",
                styles["BodyTextEs"],
            )
        )
        return flowables

    flowables.append(
        Paragraph(
            f"Se analizaron {len(web_df)} menciones de canales públicos para identificar "
            "percepción externa del servicio.",
            styles["BodyTextEs"],
        )
    )
    flowables.append(Spacer(1, 3 * mm))
    flowables.append(Paragraph("Sentimientos públicos (WEB)", styles["TableTitle"]))
    flowables.append(_build_distribution_table(web_df, "sentiment", "Sentimiento", 8))
    flowables.append(Spacer(1, 3 * mm))
    flowables.append(Paragraph("Tópicos públicos más frecuentes", styles["TableTitle"]))
    flowables.append(_build_distribution_table(web_df, "topic", "Tópico", 10))
    return flowables


def _build_internal_granular_section(
    analysis_df: pd.DataFrame,
    kpis_by_source: pd.DataFrame,
    styles: StyleSheet1,
) -> list[Any]:
    flowables: list[Any] = [
        Paragraph("4) Bloque Granular - Operación Interna", styles["SectionTitle"]),
    ]
    survey_df = _filter_by_source(analysis_df, "SURVEY")
    if survey_df.empty:
        flowables.append(
            Paragraph(
                "No existen encuestas privadas disponibles para evaluar operación interna.",
                styles["BodyTextEs"],
            )
        )
        return flowables

    flowables.append(
        Paragraph(
            f"Se procesaron {len(survey_df)} respuestas privadas para detectar fricciones operativas.",
            styles["BodyTextEs"],
        )
    )
    flowables.append(Spacer(1, 3 * mm))
    flowables.append(Paragraph("Indicadores operativos (Encuestas)", styles["TableTitle"]))
    flowables.append(_build_internal_kpis_table(kpis_by_source))
    flowables.append(Spacer(1, 3 * mm))
    flowables.append(Paragraph("Sentimientos en encuestas privadas", styles["TableTitle"]))
    flowables.append(_build_distribution_table(survey_df, "sentiment", "Sentimiento", 8))
    flowables.append(Spacer(1, 3 * mm))
    flowables.append(Paragraph("Tópicos internos más reportados", styles["TableTitle"]))
    flowables.append(_build_distribution_table(survey_df, "topic", "Tópico", 10))
    return flowables


def _build_gap_section(
    gap_analysis: dict[str, Any],
    kpis_by_source: pd.DataFrame,
    styles: StyleSheet1,
) -> list[Any]:
    flowables: list[Any] = [
        Paragraph("5) Diagnóstico de Brechas y Recomendaciones", styles["SectionTitle"]),
    ]
    summary_text = str(gap_analysis.get("summary", "")).strip()
    flowables.append(
        Paragraph(
            summary_text
            or "No se recibió resumen de brechas; se incluyen recomendaciones base para continuidad operativa.",
            styles["BodyTextEs"],
        )
    )
    flowables.append(Spacer(1, 3 * mm))

    sentiment_gap = gap_analysis.get("sentiment", {}).get("gap_table", [])
    flowables.append(Paragraph("Brechas de sentimiento (pp)", styles["TableTitle"]))
    flowables.append(
        _build_gap_table(
            rows=sentiment_gap,
            label_key="sentiment",
            label_title="Sentimiento",
            empty_message="Sin brechas de sentimiento reportables.",
            styles=styles,
        )
    )

    flowables.append(Spacer(1, 3 * mm))
    topic_gap = gap_analysis.get("topics", {}).get("gap_table", [])
    flowables.append(Paragraph("Brechas de tópicos (pp)", styles["TableTitle"]))
    flowables.append(
        _build_gap_table(
            rows=topic_gap,
            label_key="topic",
            label_title="Tópico",
            empty_message="Sin brechas temáticas reportables.",
            styles=styles,
        )
    )

    recommendations = _build_recommendations(gap_analysis, kpis_by_source)
    flowables.append(Spacer(1, 4 * mm))
    flowables.append(Paragraph("4 recomendaciones estratégicas", styles["TableTitle"]))
    rec_items = [
        ListItem(Paragraph(recommendation, styles["BodyTextEs"]), leftIndent=8)
        for recommendation in recommendations
    ]
    flowables.append(
        ListFlowable(
            rec_items,
            bulletType="1",
            leftIndent=12,
        )
    )
    return flowables


def _draw_footer(canvas: Any, doc: SimpleDocTemplate, hotel_name: str, issued_label: str) -> None:
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#5F6C7B"))
    canvas.setFont("Helvetica", 8.5)
    canvas.drawString(doc.leftMargin, 10 * mm, f"{hotel_name} | Reporte Ejecutivo")
    canvas.drawRightString(
        _PAGE_WIDTH - doc.rightMargin,
        10 * mm,
        f"Generado: {issued_label} | Página {doc.page}",
    )
    canvas.restoreState()


def _normalize_insights(insights_text: str) -> list[str]:
    lines = []
    for raw_line in str(insights_text or "").splitlines():
        cleaned = raw_line.strip().lstrip("-").strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def _normalize_source(value: Any) -> str:
    label = str(value or "").strip().upper()
    if "WEB" in label:
        return "WEB"
    if "SURVEY" in label or "ENCUESTA" in label:
        return "SURVEY"
    return "OTRO"


def _filter_by_source(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if df.empty or "source_type" not in df.columns:
        return pd.DataFrame(columns=df.columns if not df.empty else [])
    working = df.copy()
    working["source_type"] = working["source_type"].map(_normalize_source)
    return working.loc[working["source_type"].eq(source)].copy()


def _kpi_lookup(kpis_by_source: pd.DataFrame) -> dict[str, dict[str, float]]:
    if kpis_by_source.empty or "source_type" not in kpis_by_source.columns:
        return {}

    lookup: dict[str, dict[str, float]] = {}
    for _, row in kpis_by_source.iterrows():
        source = _normalize_source(row.get("source_type", ""))
        lookup[source] = {
            "total_registros": _to_float(row.get("total_registros", 0.0)),
            "sat_llegada": _to_float(row.get("sat_llegada", 0.0)),
            "nps": _to_float(row.get("nps", 0.0)),
            "csat": _to_float(row.get("csat", 0.0)),
            "ces": _to_float(row.get("ces", 0.0)),
            "tasa_inconsistencias": _to_float(row.get("tasa_inconsistencias", 0.0)),
        }
    return lookup


def _build_kpi_table(kpis_by_source: pd.DataFrame) -> Table:
    lookup = _kpi_lookup(kpis_by_source if isinstance(kpis_by_source, pd.DataFrame) else pd.DataFrame())
    web = lookup.get("WEB", {})
    survey = lookup.get("SURVEY", {})

    rows = [
        ["KPI", "Web pública", "Encuestas privadas"],
        ["Total de registros", _format_number(web.get("total_registros", 0.0), 0), _format_number(survey.get("total_registros", 0.0), 0)],
        ["Sat. Llegada", _format_percentage(web.get("sat_llegada", 0.0)), _format_percentage(survey.get("sat_llegada", 0.0))],
        ["NPS", _format_number(web.get("nps", 0.0), 2), _format_number(survey.get("nps", 0.0), 2)],
        ["CSAT", _format_percentage(web.get("csat", 0.0)), _format_percentage(survey.get("csat", 0.0))],
        ["CES", _format_number(web.get("ces", 0.0), 2), _format_number(survey.get("ces", 0.0), 2)],
        ["Tasa de inconsistencias", _format_percentage(web.get("tasa_inconsistencias", 0.0)), _format_percentage(survey.get("tasa_inconsistencias", 0.0))],
    ]
    table = Table(rows, colWidths=[56 * mm, 53 * mm, 53 * mm], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _PRIMARY_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.2),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.45, _TABLE_GRID),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _build_internal_kpis_table(kpis_by_source: pd.DataFrame) -> Table:
    lookup = _kpi_lookup(kpis_by_source if isinstance(kpis_by_source, pd.DataFrame) else pd.DataFrame())
    survey = lookup.get("SURVEY", {})
    rows = [
        ["Métrica", "Valor"],
        ["NPS", _format_number(survey.get("nps", 0.0), 2)],
        ["CSAT", _format_percentage(survey.get("csat", 0.0))],
        ["Sat. Llegada", _format_percentage(survey.get("sat_llegada", 0.0))],
        ["CES", _format_number(survey.get("ces", 0.0), 2)],
        ["Tasa de inconsistencias", _format_percentage(survey.get("tasa_inconsistencias", 0.0))],
    ]
    table = Table(rows, colWidths=[80 * mm, 35 * mm], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _SECONDARY_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, _TABLE_GRID),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _build_distribution_table(
    df: pd.DataFrame,
    column: str,
    label_title: str,
    top_n: int,
) -> Table:
    if df.empty or column not in df.columns:
        return _build_empty_table_message("No hay datos disponibles para esta tabla.")

    normalized = (
        df[column]
        .astype("string")
        .fillna("Sin clasificar")
        .str.strip()
        .replace("", "Sin clasificar")
    )
    counts = normalized.value_counts(dropna=False).head(top_n)
    if counts.empty:
        return _build_empty_table_message("No hay datos disponibles para esta tabla.")

    total = int(counts.sum())
    rows: list[list[str]] = [[label_title, "Frecuencia", "Participación"]]
    for label, count in counts.items():
        pct = (float(count) * 100.0 / total) if total else 0.0
        rows.append([str(label), str(int(count)), f"{pct:.2f}%"])

    table = Table(rows, colWidths=[82 * mm, 34 * mm, 34 * mm], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _SECONDARY_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, _TABLE_GRID),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _build_gap_table(
    rows: Any,
    label_key: str,
    label_title: str,
    empty_message: str,
    styles: StyleSheet1,
) -> Any:
    if not isinstance(rows, list) or not rows:
        return Paragraph(empty_message, styles["Muted"])

    table_rows: list[list[str]] = [[label_title, "Web %", "Encuestas %", "Gap (pp)"]]
    for item in rows[:10]:
        if not isinstance(item, dict):
            continue
        table_rows.append(
            [
                str(item.get(label_key, "Sin clasificar")),
                f"{_to_float(item.get('web_pct', 0.0)):.2f}",
                f"{_to_float(item.get('survey_pct', 0.0)):.2f}",
                f"{_to_float(item.get('gap_pp', 0.0)):+.2f}",
            ]
        )

    if len(table_rows) == 1:
        return Paragraph(empty_message, styles["Muted"])

    table = Table(table_rows, colWidths=[70 * mm, 30 * mm, 30 * mm, 30 * mm], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _PRIMARY_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, _TABLE_GRID),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _build_empty_table_message(message: str) -> Table:
    table = Table([[message]], colWidths=[150 * mm], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#4A5568")),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Oblique"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.4, _TABLE_GRID),
            ]
        )
    )
    return table


def _build_sentiment_chart(df: pd.DataFrame) -> Drawing | None:
    categories, web_values, survey_values = _compute_chart_data(df, "sentiment", 8)
    if not categories:
        return None
    return _build_grouped_bar_chart(
        title="Distribución de sentimiento por fuente",
        categories=categories,
        web_values=web_values,
        survey_values=survey_values,
    )


def _build_topic_chart(df: pd.DataFrame) -> Drawing | None:
    categories, web_values, survey_values = _compute_chart_data(df, "topic", 10)
    if not categories:
        return None
    return _build_grouped_bar_chart(
        title="Distribución de tópicos por fuente",
        categories=categories,
        web_values=web_values,
        survey_values=survey_values,
    )


def _compute_chart_data(
    df: pd.DataFrame,
    field: str,
    top_n: int,
) -> tuple[list[str], list[float], list[float]]:
    if df.empty or field not in df.columns or "source_type" not in df.columns:
        return [], [], []

    working = df[[field, "source_type"]].copy()
    working[field] = (
        working[field]
        .astype("string")
        .fillna("Sin clasificar")
        .str.strip()
        .replace("", "Sin clasificar")
    )
    working["source_type"] = working["source_type"].map(_normalize_source)
    working = working.loc[working["source_type"].isin(["WEB", "SURVEY"])]
    if working.empty:
        return [], [], []

    pivot = (
        working.groupby([field, "source_type"], as_index=False)
        .size()
        .pivot(index=field, columns="source_type", values="size")
        .fillna(0)
    )
    for expected_col in ("WEB", "SURVEY"):
        if expected_col not in pivot.columns:
            pivot[expected_col] = 0

    pivot["total"] = pivot["WEB"] + pivot["SURVEY"]
    pivot = pivot.sort_values("total", ascending=False).head(top_n)
    if pivot.empty:
        return [], [], []

    labels = [str(item) for item in pivot.index.tolist()]
    web_values = [float(value) for value in pivot["WEB"].tolist()]
    survey_values = [float(value) for value in pivot["SURVEY"].tolist()]
    return labels, web_values, survey_values


def _build_grouped_bar_chart(
    title: str,
    categories: list[str],
    web_values: list[float],
    survey_values: list[float],
) -> Drawing:
    drawing = Drawing(510, 250)
    drawing.add(
        String(
            12,
            236,
            title,
            fontName="Helvetica-Bold",
            fontSize=11,
            fillColor=_PRIMARY_COLOR,
        )
    )

    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 50
    chart.width = 430
    chart.height = 160
    chart.data = [web_values, survey_values]
    chart.groupSpacing = 12
    chart.barSpacing = 3
    chart.categoryAxis.categoryNames = categories
    chart.categoryAxis.labels.angle = 28
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.dx = 8
    chart.categoryAxis.labels.dy = -2
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.valueMin = 0

    peak = max(web_values + survey_values) if (web_values or survey_values) else 1.0
    step = max(1.0, round(peak / 5.0))
    chart.valueAxis.valueStep = step
    chart.valueAxis.valueMax = max(step, peak + step)
    chart.valueAxis.labels.fontSize = 8
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.bars[0].fillColor = _SECONDARY_COLOR
    chart.bars[1].fillColor = _ACCENT_COLOR
    chart.strokeColor = colors.HexColor("#94A3B8")
    drawing.add(chart)

    drawing.add(Rect(55, 18, 10, 10, fillColor=_SECONDARY_COLOR, strokeColor=_SECONDARY_COLOR))
    drawing.add(String(70, 19, "WEB", fontName="Helvetica", fontSize=8))
    drawing.add(Rect(110, 18, 10, 10, fillColor=_ACCENT_COLOR, strokeColor=_ACCENT_COLOR))
    drawing.add(String(125, 19, "Encuestas", fontName="Helvetica", fontSize=8))
    return drawing


def _build_recommendations(
    gap_analysis: dict[str, Any],
    kpis_by_source: pd.DataFrame,
) -> list[str]:
    lookup = _kpi_lookup(kpis_by_source if isinstance(kpis_by_source, pd.DataFrame) else pd.DataFrame())
    survey_nps = lookup.get("SURVEY", {}).get("nps", 0.0)
    inconsistency = lookup.get("SURVEY", {}).get("tasa_inconsistencias", 0.0)
    largest_topic = gap_analysis.get("topics", {}).get("largest_gap", {})
    largest_sentiment = gap_analysis.get("sentiment", {}).get("largest_gap", {})
    overlap_topics = gap_analysis.get("topics", {}).get("overlap_topics", [])

    recommendations: list[str] = []
    if survey_nps < 20:
        recommendations.append(
            "Implementar un plan trimestral de recuperación de detractores, con seguimiento semanal de NPS por área operativa."
        )
    else:
        recommendations.append(
            "Consolidar un programa de fidelización para promotores y convertir opiniones positivas en reputación pública verificable."
        )

    if inconsistency >= 10:
        recommendations.append(
            "Reducir inconsistencias con una mesa de calidad de datos y revisión quincenal de reglas de clasificación de feedback."
        )
    else:
        recommendations.append(
            "Mantener control preventivo de calidad de datos para sostener coherencia entre señal cualitativa y métricas de encuesta."
        )

    if largest_topic:
        topic_name = str(largest_topic.get("topic", "servicio"))
        recommendations.append(
            f"Priorizar un plan de mejora operativa sobre '{topic_name}', con responsables, metas de 90 días y evidencia de cierre."
        )
    else:
        recommendations.append(
            "Definir frentes de mejora por proceso crítico (check-in, habitación y post-estadía) usando tableros de incidencias semanales."
        )

    if largest_sentiment:
        sentiment_name = str(largest_sentiment.get("sentiment", "percepción general"))
        recommendations.append(
            f"Diseñar acciones de comunicación y servicio para corregir la brecha de sentimiento '{sentiment_name}' entre canales."
        )
    elif overlap_topics:
        recommendations.append(
            "Alinear estrategia digital y operación interna en los tópicos compartidos para elevar consistencia de experiencia del huésped."
        )
    else:
        recommendations.append(
            "Institucionalizar comités mensuales de experiencia para traducir hallazgos cualitativos en decisiones operativas medibles."
        )

    return recommendations[:4]


def _to_float(value: Any) -> float:
    try:
        if pd.isna(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _format_number(value: float, decimals: int) -> str:
    return f"{_to_float(value):.{decimals}f}"


def _format_percentage(value: float) -> str:
    return f"{_to_float(value):.2f}%"
