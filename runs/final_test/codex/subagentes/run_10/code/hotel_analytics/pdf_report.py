"""Professional PDF report generator for hotel analytics."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


SOURCE_ORDER: tuple[str, str] = ("WEB", "SURVEY")
SENTIMENT_ORDER: tuple[str, str, str] = ("Positivo", "Neutral", "Negativo")
TOPIC_ORDER: tuple[str, str, str, str, str, str] = (
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
)

KPI_ROWS: tuple[tuple[str, str, str], ...] = (
    ("total_registros", "Total registros", "int"),
    ("sat_llegada_pct", "Satisfaccion Llegada (%)", "pct"),
    ("nps", "NPS", "float"),
    ("csat_pct", "CSAT (%)", "pct"),
    ("ces_promedio", "CES promedio", "float"),
    ("inconsistencia_pct", "Tasa inconsistencias (%)", "pct"),
)
PERCENT_KPIS: set[str] = {"sat_llegada_pct", "csat_pct", "inconsistencia_pct"}
KPI_LABEL_BY_KEY: dict[str, str] = {
    "total_registros": "Total registros",
    "sat_llegada_pct": "Satisfaccion Llegada (%)",
    "nps": "NPS",
    "csat_pct": "CSAT (%)",
    "ces_promedio": "CES promedio",
    "inconsistencia_pct": "Tasa inconsistencias (%)",
}


def build_pdf_report(
    hotel_name: str,
    kpis_df: pd.DataFrame,
    gap_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    topic_df: pd.DataFrame,
    insights: list[str],
    output_path: str | None = None,
) -> bytes:
    """Build a complete PDF report in memory and optionally persist it."""
    safe_hotel_name = (hotel_name or "").strip() or "Hotel sin nombre"
    styles = _build_styles()
    story: list[object] = []

    _add_cover_section(story, styles, safe_hotel_name)
    _add_executive_summary_section(story, styles, kpis_df)
    _add_web_reputation_section(story, styles, sentiment_df, topic_df)
    _add_internal_operation_section(story, styles, sentiment_df, topic_df)
    _add_gap_and_recommendations_section(story, styles, gap_df, insights)

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.4 * cm,
        title=f"Reporte Hotelero - {safe_hotel_name}",
        author="Hotel Analytics",
    )
    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)

    pdf_bytes = buffer.getvalue()
    if output_path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(pdf_bytes)
    return pdf_bytes


def _build_styles() -> dict[str, ParagraphStyle]:
    """Create reusable paragraph styles."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=26,
            leading=31,
            textColor=colors.HexColor("#0f3057"),
            alignment=1,
            spaceAfter=12,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#2c3e50"),
            alignment=1,
            spaceAfter=6,
        ),
        "section": ParagraphStyle(
            "section",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#0f3057"),
            spaceAfter=8,
        ),
        "subsection": ParagraphStyle(
            "subsection",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#1e4d7a"),
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#1f2937"),
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "small",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#4b5563"),
            spaceAfter=4,
        ),
    }


def _add_cover_section(
    story: list[object],
    styles: dict[str, ParagraphStyle],
    hotel_name: str,
) -> None:
    """Add professional cover page."""
    today_text = pd.Timestamp.now().strftime("%Y-%m-%d")
    story.append(Spacer(1, 4.0 * cm))
    story.append(Paragraph("Reporte Analitico Hotelero", styles["title"]))
    story.append(Paragraph(hotel_name, styles["subtitle"]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Plataforma de Analitica Unificada WEB y SURVEY", styles["subtitle"]))
    story.append(Spacer(1, 2.0 * cm))

    cover_data = [
        ["Fecha de emision", today_text],
        ["Version de prompt", "v1.0"],
        ["Modelo NLP", "gpt-4o-mini"],
    ]
    cover_table = _build_table(cover_data, [5.0 * cm, 8.5 * cm], align_numeric_from_col=1)
    story.append(cover_table)
    story.append(Spacer(1, 1.0 * cm))
    story.append(
        Paragraph(
            "Documento confidencial para toma de decisiones estrategicas.",
            styles["small"],
        )
    )
    story.append(PageBreak())


def _add_executive_summary_section(
    story: list[object],
    styles: dict[str, ParagraphStyle],
    kpis_df: pd.DataFrame,
) -> None:
    """Add executive summary and KPI comparison table."""
    story.append(Paragraph("2. Resumen Ejecutivo General", styles["section"]))
    story.append(
        Paragraph(
            "Comparativa consolidada de KPIs entre reputacion publica WEB y operacion interna SURVEY.",
            styles["body"],
        )
    )

    kpi_table = _build_kpi_comparison_table(kpis_df)
    story.append(kpi_table)
    story.append(Spacer(1, 0.4 * cm))
    story.append(
        Paragraph(
            "Interpretacion: valores altos en satisfaccion, CSAT y NPS reflejan mejor experiencia; la inconsistencia debe tender a 0%.",
            styles["small"],
        )
    )
    story.append(PageBreak())


def _add_web_reputation_section(
    story: list[object],
    styles: dict[str, ParagraphStyle],
    sentiment_df: pd.DataFrame,
    topic_df: pd.DataFrame,
) -> None:
    """Add WEB granular analysis block."""
    story.append(Paragraph("3. Bloque Granular - Reputacion Web (WEB)", styles["section"]))
    story.append(
        Paragraph(
            "Analisis cualitativo de comentarios publicos para identificar percepcion externa de clientes.",
            styles["body"],
        )
    )

    story.append(Paragraph("Sentimientos WEB", styles["subsection"]))
    story.append(_build_distribution_table(sentiment_df, "WEB", "sentiment"))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Topicos WEB", styles["subsection"]))
    story.append(_build_distribution_table(topic_df, "WEB", "topic"))
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Grafica de sentimientos por fuente", styles["subsection"]))
    story.append(
        _build_grouped_bar_chart(
            source_df=sentiment_df,
            category_col="sentiment",
            category_order=SENTIMENT_ORDER,
            title="Distribucion de sentimientos por fuente",
        )
    )
    story.append(PageBreak())


def _add_internal_operation_section(
    story: list[object],
    styles: dict[str, ParagraphStyle],
    sentiment_df: pd.DataFrame,
    topic_df: pd.DataFrame,
) -> None:
    """Add SURVEY granular analysis block."""
    story.append(
        Paragraph("4. Bloque Granular - Operacion Interna (Encuestas SURVEY)", styles["section"])
    )
    story.append(
        Paragraph(
            "Analisis cualitativo de encuestas internas para detectar fricciones operativas y oportunidades de mejora.",
            styles["body"],
        )
    )

    story.append(Paragraph("Sentimientos SURVEY", styles["subsection"]))
    story.append(_build_distribution_table(sentiment_df, "SURVEY", "sentiment"))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Topicos SURVEY", styles["subsection"]))
    story.append(_build_distribution_table(topic_df, "SURVEY", "topic"))
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Grafica de topicos por fuente", styles["subsection"]))
    story.append(
        _build_grouped_bar_chart(
            source_df=topic_df,
            category_col="topic",
            category_order=TOPIC_ORDER,
            title="Distribucion de topicos por fuente",
        )
    )
    story.append(PageBreak())


def _add_gap_and_recommendations_section(
    story: list[object],
    styles: dict[str, ParagraphStyle],
    gap_df: pd.DataFrame,
    insights: list[str],
) -> None:
    """Add gap analysis and strategic recommendations section."""
    story.append(Paragraph("5. Diagnostico de Brechas y Recomendaciones", styles["section"]))
    story.append(
        Paragraph(
            "Comparacion KPI a KPI entre SURVEY y WEB para priorizar acciones tacticas y estrategicas.",
            styles["body"],
        )
    )

    story.append(_build_gap_table(gap_df))
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Insights automaticos", styles["subsection"]))
    for line in _normalize_text_lines(insights)[:6]:
        story.append(Paragraph(f"- {line}", styles["body"]))
    if not _normalize_text_lines(insights):
        story.append(Paragraph("- No hay insights disponibles para el periodo.", styles["body"]))

    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("4 recomendaciones estrategicas", styles["subsection"]))
    for index, recommendation in enumerate(_build_recommendations(gap_df), start=1):
        story.append(Paragraph(f"{index}. {recommendation}", styles["body"]))


def _build_kpi_comparison_table(kpis_df: pd.DataFrame) -> Table:
    """Build WEB vs SURVEY KPI table."""
    frame = _ensure_frame(
        kpis_df,
        (
            "source_type",
            "total_registros",
            "sat_llegada_pct",
            "nps",
            "csat_pct",
            "ces_promedio",
            "inconsistencia_pct",
        ),
    )
    frame = frame.copy()
    frame["source_type"] = frame["source_type"].astype(str).str.upper().str.strip()
    numeric_cols = [
        "total_registros",
        "sat_llegada_pct",
        "nps",
        "csat_pct",
        "ces_promedio",
        "inconsistencia_pct",
    ]
    frame[numeric_cols] = frame[numeric_cols].apply(pd.to_numeric, errors="coerce")
    pivot = (
        frame.drop_duplicates(subset=["source_type"], keep="last")
        .set_index("source_type")
        .reindex(SOURCE_ORDER)
    )

    rows: list[list[str]] = [["KPI", "WEB", "SURVEY"]]
    for key, label, kind in KPI_ROWS:
        web_val = pivot.at["WEB", key] if key in pivot.columns else pd.NA
        survey_val = pivot.at["SURVEY", key] if key in pivot.columns else pd.NA
        rows.append([label, _format_value(web_val, kind), _format_value(survey_val, kind)])

    return _build_table(rows, [8.2 * cm, 3.5 * cm, 3.5 * cm], align_numeric_from_col=1)


def _build_distribution_table(
    source_df: pd.DataFrame,
    source_type: str,
    category_col: str,
) -> Table:
    """Build distribution table for a given source and category."""
    category_title = (
        "Sentimiento"
        if category_col == "sentiment"
        else "Topico"
        if category_col == "topic"
        else category_col
    )
    frame = _ensure_frame(source_df, ("source_type", category_col, "conteo", "pct_source"))
    frame = frame.copy()
    frame["source_type"] = frame["source_type"].astype(str).str.upper().str.strip()
    frame[category_col] = frame[category_col].astype(str).str.strip()
    frame["conteo"] = pd.to_numeric(frame["conteo"], errors="coerce").fillna(0.0)
    frame["pct_source"] = pd.to_numeric(frame["pct_source"], errors="coerce")

    filtered = frame[frame["source_type"] == source_type].copy()
    if filtered.empty:
        rows = [
            [category_title, "Conteo", "% fuente"],
            ["Sin datos", "0", "N/A"],
        ]
        return _build_table(rows, [7.6 * cm, 3.8 * cm, 3.8 * cm], align_numeric_from_col=1)

    grouped = (
        filtered.groupby(category_col, as_index=False)
        .agg({"conteo": "sum", "pct_source": "max"})
        .sort_values(["conteo", category_col], ascending=[False, True], kind="stable")
    )

    rows = [[category_title, "Conteo", "% fuente"]]
    for _, row in grouped.iterrows():
        rows.append(
            [
                str(row[category_col]),
                _format_value(row["conteo"], "int"),
                _format_value(row["pct_source"], "pct"),
            ]
        )
    return _build_table(rows, [7.6 * cm, 3.8 * cm, 3.8 * cm], align_numeric_from_col=1)


def _build_gap_table(gap_df: pd.DataFrame) -> Table:
    """Build gap analysis table."""
    frame = _ensure_frame(gap_df, ("kpi", "web", "survey", "gap_survey_minus_web")).copy()
    frame["kpi"] = frame["kpi"].astype(str).str.strip()
    for col in ("web", "survey", "gap_survey_minus_web"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    if frame.empty:
        rows = [
            ["KPI", "WEB", "SURVEY", "Brecha"],
            ["Sin datos", "N/A", "N/A", "N/A"],
        ]
        return _build_table(
            rows,
            [5.3 * cm, 2.9 * cm, 2.9 * cm, 3.7 * cm],
            align_numeric_from_col=1,
        )

    rows: list[list[str]] = [["KPI", "WEB", "SURVEY", "Brecha (SURVEY-WEB)"]]
    for _, row in frame.iterrows():
        kpi_key = str(row["kpi"])
        kind = "pct" if kpi_key in PERCENT_KPIS else "float"
        if kpi_key == "total_registros":
            kind = "int"
        label = KPI_LABEL_BY_KEY.get(kpi_key, kpi_key)
        rows.append(
            [
                label,
                _format_value(row["web"], kind),
                _format_value(row["survey"], kind),
                _format_value(row["gap_survey_minus_web"], kind),
            ]
        )
    return _build_table(rows, [5.3 * cm, 2.9 * cm, 2.9 * cm, 3.7 * cm], align_numeric_from_col=1)


def _build_grouped_bar_chart(
    source_df: pd.DataFrame,
    category_col: str,
    category_order: Sequence[str],
    title: str,
) -> Drawing:
    """Create grouped bar chart by source for a category."""
    frame = _ensure_frame(source_df, ("source_type", category_col, "conteo")).copy()
    frame["source_type"] = frame["source_type"].astype(str).str.upper().str.strip()
    frame[category_col] = frame[category_col].astype(str).str.strip()
    frame["conteo"] = pd.to_numeric(frame["conteo"], errors="coerce").fillna(0.0)
    frame = frame[
        frame["source_type"].isin(SOURCE_ORDER) & frame[category_col].isin(category_order)
    ]

    pivot = pd.DataFrame(0.0, index=list(SOURCE_ORDER), columns=list(category_order))
    if not frame.empty:
        grouped = frame.groupby(["source_type", category_col], as_index=False)["conteo"].sum()
        for _, row in grouped.iterrows():
            pivot.at[str(row["source_type"]), str(row[category_col])] = float(row["conteo"])

    web_values = [float(v) for v in pivot.loc["WEB"].tolist()]
    survey_values = [float(v) for v in pivot.loc["SURVEY"].tolist()]
    max_val = max(web_values + survey_values) if (web_values or survey_values) else 0.0

    drawing = Drawing(500, 230)
    drawing.add(String(10, 214, title, fontName="Helvetica-Bold", fontSize=10))

    chart = VerticalBarChart()
    chart.x = 44
    chart.y = 42
    chart.height = 145
    chart.width = 390
    chart.data = [web_values, survey_values]
    chart.categoryAxis.categoryNames = list(category_order)
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 25
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.dx = 6
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(5, int(max_val * 1.25) + 1)
    chart.valueAxis.valueStep = max(1, int(chart.valueAxis.valueMax / 5))
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 7
    chart.barWidth = 9
    chart.groupSpacing = 12
    chart.barSpacing = 3
    chart.bars[0].fillColor = colors.HexColor("#1f77b4")
    chart.bars[1].fillColor = colors.HexColor("#ff7f0e")
    drawing.add(chart)

    legend = Legend()
    legend.x = 442
    legend.y = 175
    legend.fontName = "Helvetica"
    legend.fontSize = 8
    legend.dxTextSpace = 4
    legend.deltax = 62
    legend.deltay = 12
    legend.autoXPadding = 4
    legend.colorNamePairs = [
        (colors.HexColor("#1f77b4"), "WEB"),
        (colors.HexColor("#ff7f0e"), "SURVEY"),
    ]
    drawing.add(legend)
    return drawing


def _build_recommendations(gap_df: pd.DataFrame) -> list[str]:
    """Build four strategic recommendations from gap values."""
    frame = _ensure_frame(gap_df, ("kpi", "gap_survey_minus_web")).copy()
    frame["kpi"] = frame["kpi"].astype(str).str.strip()
    frame["gap_survey_minus_web"] = pd.to_numeric(frame["gap_survey_minus_web"], errors="coerce")
    gap_map = frame.set_index("kpi")["gap_survey_minus_web"].to_dict()

    sat_gap = _to_number(gap_map.get("sat_llegada_pct"))
    nps_gap = _to_number(gap_map.get("nps"))
    csat_gap = _to_number(gap_map.get("csat_pct"))
    incons_gap = _to_number(gap_map.get("inconsistencia_pct"))

    recommendations: list[str] = []
    if sat_gap is not None and sat_gap < 0:
        recommendations.append(
            "Priorizar redisenio de llegada y check-in para cerrar la brecha negativa de satisfaccion inicial."
        )
    else:
        recommendations.append(
            "Consolidar buenas practicas de llegada y estandarizar protocolos de check-in entre turnos."
        )

    if nps_gap is not None and nps_gap < 0:
        recommendations.append(
            "Implementar plan de recuperacion de detractores con seguimiento en 24 horas y cierre de casos."
        )
    else:
        recommendations.append(
            "Potenciar programa de fidelizacion y referidos para convertir promotores en crecimiento organico."
        )

    if csat_gap is not None and csat_gap < 0:
        recommendations.append(
            "Reforzar control de calidad operativo diario en limpieza, tiempos de respuesta y resolucion de incidencias."
        )
    else:
        recommendations.append(
            "Mantener tablero de desempenio por area con alertas tempranas para sostener niveles altos de CSAT."
        )

    if incons_gap is not None and incons_gap > 0:
        recommendations.append(
            "Auditar consistencia entre rating y texto, con reglas de validacion y capacitacion de captura de feedback."
        )
    else:
        recommendations.append(
            "Mantener gobernanza de datos de feedback con muestreo semanal y trazabilidad de cambios en registros."
        )

    return recommendations[:4]


def _normalize_text_lines(lines: Iterable[str] | None) -> list[str]:
    """Normalize text lines and remove empty entries."""
    if lines is None:
        return []
    normalized: list[str] = []
    for line in lines:
        clean = str(line).strip()
        if clean:
            normalized.append(clean)
    return normalized


def _build_table(
    rows: list[list[str]],
    col_widths: list[float],
    align_numeric_from_col: int = 1,
) -> Table:
    """Build a consistent styled table."""
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    style = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3057")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
            ("TOPPADDING", (0, 1), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#f8fbff")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
    )
    if len(rows) > 1 and len(rows[0]) > align_numeric_from_col:
        style.add("ALIGN", (align_numeric_from_col, 1), (-1, -1), "RIGHT")
    table.setStyle(style)
    return table


def _ensure_frame(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Return dataframe with required columns."""
    safe = frame.copy() if frame is not None else pd.DataFrame()
    for col in columns:
        if col not in safe.columns:
            safe[col] = pd.NA
    return safe


def _format_value(value: object, kind: str) -> str:
    """Format KPI values with N/A fallback."""
    number = _to_number(value)
    if number is None:
        return "N/A"
    if abs(number) < 0.0000001:
        number = 0.0

    if kind == "int":
        return str(int(round(number)))
    if kind == "pct":
        return f"{number:.2f}%"
    return f"{number:.2f}"


def _to_number(value: object) -> float | None:
    """Convert value to float when possible."""
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _draw_footer(canvas, doc) -> None:
    """Draw footer with page number."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#6b7280"))
    canvas.drawRightString(A4[0] - doc.rightMargin, 0.75 * cm, f"Pagina {doc.page}")
    canvas.restoreState()


__all__ = ["build_pdf_report"]
