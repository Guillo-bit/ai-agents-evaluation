"""Generacion de informe PDF profesional para analitica hotelera."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Any

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_WEB_HINTS = ("web", "google", "tripadvisor", "booking", "expedia", "review", "facebook")
_SURVEY_HINTS = ("survey", "encuesta", "intern", "nps", "csat")
_SENTIMENT_ORDER = ["Positivo", "Neutral", "Negativo"]
_COLOR_WEB = colors.HexColor("#1D4ED8")
_COLOR_SURVEY = colors.HexColor("#D97706")
_COLOR_TEXT = colors.HexColor("#0F172A")
_COLOR_MUTED = colors.HexColor("#475569")
_GENERIC_RECOMMENDATIONS = [
    "Implementar un comite mensual de experiencia para revisar KPIs, comentarios y acciones de cierre.",
    "Estandarizar protocolos de respuesta al cliente (publico e interno) con SLA maximo de 24 horas.",
    "Capacitar al equipo operativo en recuperacion de servicio y comunicacion de alto impacto.",
    "Consolidar un tablero unico WEB + Encuestas para seguimiento semanal de tendencia y brechas.",
]


def _safe_float(value: Any) -> float | None:
    """Convierte un valor a float cuando es posible."""
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_number(value: Any, decimals: int = 2) -> str:
    """Formatea valores numericos de manera consistente para tablas."""
    number = _safe_float(value)
    if number is None:
        return "N/D"
    rendered = f"{number:.{decimals}f}"
    return rendered.rstrip("0").rstrip(".")


def _normalize_source_group(value: Any) -> str:
    """Normaliza fuente a WEB, SURVEY u OTRO."""
    if value is None or pd.isna(value):
        return "OTRO"
    source = str(value).strip().lower()
    if source in {"web", "survey", "otro"}:
        return source.upper()
    if any(token in source for token in _WEB_HINTS):
        return "WEB"
    if any(token in source for token in _SURVEY_HINTS):
        return "SURVEY"
    return "OTRO"


def _prepare_analysis_dataframe(analysis_df: Any) -> pd.DataFrame:
    """Devuelve un DataFrame preparado para analisis transversal del reporte."""
    if not isinstance(analysis_df, pd.DataFrame):
        return pd.DataFrame()

    prepared = analysis_df.copy()
    if "source_group" not in prepared.columns:
        source_series = prepared["source_type"] if "source_type" in prepared.columns else ""
        prepared["source_group"] = source_series.map(_normalize_source_group)
    else:
        prepared["source_group"] = prepared["source_group"].map(_normalize_source_group)

    if "fecha" not in prepared.columns:
        if "date" in prepared.columns:
            prepared["fecha"] = pd.to_datetime(prepared["date"], errors="coerce")
        else:
            prepared["fecha"] = pd.NaT
    else:
        prepared["fecha"] = pd.to_datetime(prepared["fecha"], errors="coerce")

    return prepared


def _sanitize_filename(value: str) -> str:
    """Limpia nombre para usarlo como archivo."""
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    return normalized or "hotel"


def _resolve_output_path(output_path: str | Path, hotel_name: str) -> Path:
    """Resuelve la ruta final del PDF a generar."""
    path = Path(output_path)
    if path.suffix.lower() == ".pdf":
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    filename = f"informe_{_sanitize_filename(hotel_name)}_{stamp}.pdf"
    return path / filename


def _build_styles() -> dict[str, ParagraphStyle]:
    """Construye el set de estilos tipograficos del informe."""
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "cover_title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=28,
            leading=34,
            textColor=colors.white,
            alignment=1,
            spaceAfter=16,
        ),
        "cover_subtitle": ParagraphStyle(
            "cover_subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#E2E8F0"),
            alignment=1,
        ),
        "section_title": ParagraphStyle(
            "section_title",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=_COLOR_TEXT,
            spaceAfter=10,
            spaceBefore=6,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=15,
            textColor=_COLOR_TEXT,
            spaceAfter=8,
        ),
        "body_muted": ParagraphStyle(
            "body_muted",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=_COLOR_MUTED,
            spaceAfter=6,
        ),
        "subheading": ParagraphStyle(
            "subheading",
            parent=base["Heading4"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=14,
            textColor=colors.HexColor("#1E293B"),
            spaceBefore=6,
            spaceAfter=4,
        ),
        "recommendation": ParagraphStyle(
            "recommendation",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10.2,
            leading=14,
            leftIndent=14,
            textColor=_COLOR_TEXT,
            spaceAfter=6,
        ),
    }


def _extract_kpi_rows(kpis: Any) -> list[dict[str, Any]]:
    """Extrae filas comparativas de KPI para tabla ejecutiva."""
    if not isinstance(kpis, dict):
        return []

    rows: list[dict[str, Any]] = []
    comparative = kpis.get("comparativa_web_survey")
    if isinstance(comparative, pd.DataFrame) and not comparative.empty:
        for _, row in comparative.iterrows():
            rows.append(
                {
                    "kpi": row.get("kpi", "KPI"),
                    "total": row.get("total"),
                    "web": row.get("web"),
                    "survey": row.get("survey"),
                    "unidad": row.get("unidad", ""),
                }
            )
        return rows

    for key in ("sat_llegada", "nps", "csat", "ces", "tasa_inconsistencias"):
        item = kpis.get(key)
        if isinstance(item, dict):
            rows.append(
                {
                    "kpi": item.get("nombre", key),
                    "total": item.get("total"),
                    "web": item.get("web"),
                    "survey": item.get("survey"),
                    "unidad": item.get("unidad", ""),
                }
            )

    return rows


def _build_standard_table(rows: list[list[Any]], column_widths: list[float]) -> Table:
    """Crea una tabla con estilo corporativo uniforme."""
    table = Table(rows, colWidths=column_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8.5),
                ("TEXTCOLOR", (0, 1), (-1, -1), _COLOR_TEXT),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _build_grouped_bar_chart(
    title: str,
    categories: list[str],
    series: list[list[float]],
    labels: list[str],
    palette: list[colors.Color],
    y_axis_label: str = "Valor",
) -> Drawing:
    """Construye una grafica de barras agrupadas para embebido en PDF."""
    drawing = Drawing(510, 250)
    drawing.add(String(0, 235, title, fontName="Helvetica-Bold", fontSize=12, fillColor=_COLOR_TEXT))

    has_data = bool(categories) and any(any(value > 0 for value in row) for row in series)
    if not has_data:
        drawing.add(
            String(
                0,
                120,
                "Sin datos suficientes para visualizacion.",
                fontName="Helvetica",
                fontSize=10,
                fillColor=_COLOR_MUTED,
            )
        )
        return drawing

    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 40
    chart.height = 165
    chart.width = 360
    chart.data = [tuple(row) for row in series]
    chart.categoryAxis.categoryNames = [str(category)[:16] for category in categories]
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 22
    chart.categoryAxis.labels.dy = -2
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 7
    chart.valueAxis.valueMin = 0

    max_value = max(max(row) for row in series) if series else 0
    if max_value <= 5:
        max_bound = 5
        step = 1
    elif max_value <= 20:
        max_bound = 20
        step = 5
    elif max_value <= 100:
        max_bound = ((int(max_value) // 20) + 1) * 20
        step = 20
    else:
        max_bound = ((int(max_value) // 50) + 1) * 50
        step = max(10, max_bound // 5)

    chart.valueAxis.valueMax = max_bound
    chart.valueAxis.valueStep = step
    chart.groupSpacing = 9
    chart.barSpacing = 2
    chart.strokeColor = colors.HexColor("#94A3B8")
    chart.categoryAxis.strokeColor = colors.HexColor("#94A3B8")
    chart.valueAxis.strokeColor = colors.HexColor("#94A3B8")

    for idx, color in enumerate(palette):
        if idx < len(chart.bars):
            chart.bars[idx].fillColor = color
            chart.bars[idx].strokeColor = color

    drawing.add(chart)
    drawing.add(String(422, 214, y_axis_label, fontName="Helvetica", fontSize=7, fillColor=_COLOR_MUTED))

    legend_y = 198
    for idx, label in enumerate(labels):
        color = palette[idx] if idx < len(palette) else colors.HexColor("#64748B")
        offset_y = legend_y - (idx * 14)
        drawing.add(Rect(420, offset_y, 8, 8, fillColor=color, strokeColor=color))
        drawing.add(String(433, offset_y + 1, label, fontName="Helvetica", fontSize=8, fillColor=_COLOR_TEXT))

    return drawing


def _build_pie_chart(
    title: str,
    labels: list[str],
    values: list[float],
    palette: list[colors.Color],
) -> Drawing:
    """Construye una grafica de pastel para distribuciones simples."""
    drawing = Drawing(510, 245)
    drawing.add(String(0, 230, title, fontName="Helvetica-Bold", fontSize=12, fillColor=_COLOR_TEXT))

    total = sum(values)
    if total <= 0 or not labels:
        drawing.add(
            String(
                0,
                120,
                "Sin datos suficientes para visualizacion.",
                fontName="Helvetica",
                fontSize=10,
                fillColor=_COLOR_MUTED,
            )
        )
        return drawing

    pie = Pie()
    pie.x = 35
    pie.y = 28
    pie.width = 170
    pie.height = 170
    pie.data = values
    pie.labels = [f"{label} ({int(value)})" for label, value in zip(labels, values)]
    pie.slices.strokeWidth = 0.2
    pie.simpleLabels = 0
    pie.sideLabels = 1

    for idx, _ in enumerate(values):
        color = palette[idx % len(palette)] if palette else colors.HexColor("#64748B")
        pie.slices[idx].fillColor = color
        pie.slices[idx].strokeColor = colors.white

    drawing.add(pie)

    legend_y = 182
    for idx, label in enumerate(labels):
        color = palette[idx % len(palette)] if palette else colors.HexColor("#64748B")
        share = (values[idx] / total) * 100 if total else 0
        offset = legend_y - (idx * 14)
        drawing.add(Rect(255, offset, 8, 8, fillColor=color, strokeColor=color))
        drawing.add(
            String(
                268,
                offset + 1,
                f"{label}: {_format_number(share, 1)}%",
                fontName="Helvetica",
                fontSize=8,
                fillColor=_COLOR_TEXT,
            )
        )

    return drawing


def _compute_distribution(
    dataframe: pd.DataFrame,
    column_name: str,
    order: list[str] | None = None,
    max_rows: int = 6,
) -> pd.DataFrame:
    """Construye tabla de frecuencia y porcentaje por categoria."""
    if dataframe.empty or column_name not in dataframe.columns:
        return pd.DataFrame(columns=[column_name, "conteo", "porcentaje"])

    valid = dataframe[column_name].dropna().astype(str).str.strip()
    valid = valid[valid != ""]
    if valid.empty:
        return pd.DataFrame(columns=[column_name, "conteo", "porcentaje"])

    counts = valid.value_counts().rename_axis(column_name).reset_index(name="conteo")
    total = counts["conteo"].sum()
    counts["porcentaje"] = (counts["conteo"] / total * 100).round(2)

    if order:
        order_map = {item: index for index, item in enumerate(order)}
        counts["order"] = counts[column_name].map(order_map).fillna(len(order_map) + 1)
        counts = counts.sort_values(["order", "conteo"], ascending=[True, False]).drop(columns=["order"])

    return counts.head(max_rows).reset_index(drop=True)


def _get_primary_sentiment_gap(gap_analysis: Any) -> dict[str, Any] | None:
    """Extrae la brecha de sentimiento principal si existe."""
    if not isinstance(gap_analysis, dict):
        return None

    summary = gap_analysis.get("resumen")
    if isinstance(summary, dict):
        top = summary.get("mayor_brecha_sentimiento")
        if isinstance(top, dict):
            return top

    sentiment_df = gap_analysis.get("sentimiento")
    if isinstance(sentiment_df, pd.DataFrame) and not sentiment_df.empty:
        row = sentiment_df.iloc[0]
        return {
            "sentiment": row.get("sentiment"),
            "gap_pp": _safe_float(row.get("gap_pp")) or 0.0,
            "web_pct": _safe_float(row.get("web_pct")),
            "survey_pct": _safe_float(row.get("survey_pct")),
        }
    return None


def _get_primary_topic_gap(gap_analysis: Any) -> dict[str, Any] | None:
    """Extrae la brecha de topico principal si existe."""
    if not isinstance(gap_analysis, dict):
        return None

    summary = gap_analysis.get("resumen")
    if isinstance(summary, dict):
        top = summary.get("mayor_brecha_topico")
        if isinstance(top, dict):
            return top

    topic_df = gap_analysis.get("topicos")
    if isinstance(topic_df, pd.DataFrame) and not topic_df.empty:
        row = topic_df.iloc[0]
        return {
            "topic": row.get("topic"),
            "gap_pp": _safe_float(row.get("gap_pp")) or 0.0,
            "web_pct": _safe_float(row.get("web_pct")),
            "survey_pct": _safe_float(row.get("survey_pct")),
        }
    return None


def _negative_share(dataframe: pd.DataFrame, source_group: str) -> float | None:
    """Calcula porcentaje de sentimientos negativos para una fuente."""
    if dataframe.empty or "sentiment" not in dataframe.columns:
        return None
    subset = dataframe.loc[dataframe["source_group"] == source_group, "sentiment"].dropna()
    if subset.empty:
        return None
    negative = int((subset.astype(str).str.lower() == "negativo").sum())
    return (negative / len(subset)) * 100


def build_strategic_recommendations(
    analysis_df: Any,
    gap_analysis: Any,
    insights: Any,
) -> list[str]:
    """Genera 4 recomendaciones estrategicas adaptadas a brechas observadas."""
    prepared = _prepare_analysis_dataframe(analysis_df)
    if prepared.empty:
        return _GENERIC_RECOMMENDATIONS.copy()

    recommendations: list[str] = []
    sentiment_gap = _get_primary_sentiment_gap(gap_analysis)
    topic_gap = _get_primary_topic_gap(gap_analysis)

    if isinstance(sentiment_gap, dict):
        sentiment = str(sentiment_gap.get("sentiment", "")).strip() or "sentimiento clave"
        gap_pp = _safe_float(sentiment_gap.get("gap_pp")) or 0.0
        if abs(gap_pp) >= 5:
            if sentiment.lower() == "negativo":
                if gap_pp < 0:
                    recommendations.append(
                        "Activar un plan de reputacion digital para reducir menciones negativas en WEB, con respuesta publica priorizada y cierre en 48 horas."
                    )
                else:
                    recommendations.append(
                        "Priorizar mejora operativa interna para disminuir sentimiento negativo en encuestas privadas, con entrenamiento de front desk y housekeeping."
                    )
            elif gap_pp < 0:
                recommendations.append(
                    f"Replicar en operacion interna los factores que ya funcionan en WEB para el sentimiento '{sentiment}', con guias de servicio estandarizadas."
                )
            else:
                recommendations.append(
                    f"Convertir los puntos fuertes internos del sentimiento '{sentiment}' en narrativa publica mediante seguimiento post-estadia y solicitudes de review."
                )

    if isinstance(topic_gap, dict):
        topic = str(topic_gap.get("topic", "")).strip() or "operacion"
        gap_pp = _safe_float(topic_gap.get("gap_pp")) or 0.0
        if abs(gap_pp) >= 5:
            if gap_pp < 0:
                recommendations.append(
                    f"Desplegar una celula de mejora para el topico '{topic}' en frentes publicos, corrigiendo causas raiz y comunicando cambios visibles al cliente."
                )
            else:
                recommendations.append(
                    f"Reforzar procesos internos en el topico '{topic}' con indicadores semanales por turno y responsables directos."
                )

    web_negative = _negative_share(prepared, "WEB")
    if web_negative is not None and web_negative >= 30:
        recommendations.append(
            "Implementar protocolo de recuperacion de servicio en canales publicos: contacto proactivo, compensacion acotada y seguimiento de caso."
        )

    survey_negative = _negative_share(prepared, "SURVEY")
    if survey_negative is not None and survey_negative >= 30:
        recommendations.append(
            "Ejecutar un sprint de excelencia operativa (30 dias) para reducir fricciones internas en check-in/out, limpieza y tiempos de respuesta."
        )

    if isinstance(insights, list) and insights:
        recommendations.append(
            "Consolidar un ciclo quincenal de decision ejecutiva usando insights combinados (WEB + Encuestas) con tracking de impacto por iniciativa."
        )

    deduped: list[str] = []
    for recommendation in recommendations:
        if recommendation and recommendation not in deduped:
            deduped.append(recommendation)

    for fallback in _GENERIC_RECOMMENDATIONS:
        if len(deduped) >= 4:
            break
        if fallback not in deduped:
            deduped.append(fallback)

    return deduped[:4]


def _build_cover(story: list[Any], styles: dict[str, ParagraphStyle], hotel_name: str) -> None:
    """Agrega portada profesional al documento."""
    cover = Table(
        [
            [""],
            [Paragraph("Informe Integral de Experiencia del Cliente", styles["cover_title"])],
            [Paragraph(f"Hotel: {hotel_name}", styles["cover_subtitle"])],
            [Paragraph(datetime.now().strftime("Fecha de emision: %d/%m/%Y"), styles["cover_subtitle"])],
            [Paragraph("Documento confidencial para uso gerencial", styles["cover_subtitle"])],
            [""],
        ],
        colWidths=[18.5 * cm],
        rowHeights=[1.4 * cm, 3.2 * cm, 1 * cm, 1 * cm, 1 * cm, 8 * cm],
    )
    cover.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0B1220")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#1E293B")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(Spacer(1, 2.6 * cm))
    story.append(cover)
    story.append(PageBreak())


def _build_summary_text(analysis_df: pd.DataFrame, insights: Any) -> str:
    """Construye parrafo narrativo para resumen ejecutivo."""
    total = int(len(analysis_df))
    web_count = int((analysis_df["source_group"] == "WEB").sum()) if not analysis_df.empty else 0
    survey_count = int((analysis_df["source_group"] == "SURVEY").sum()) if not analysis_df.empty else 0

    if not analysis_df.empty and "fecha" in analysis_df.columns and analysis_df["fecha"].notna().any():
        first = analysis_df["fecha"].min().strftime("%d/%m/%Y")
        last = analysis_df["fecha"].max().strftime("%d/%m/%Y")
        period = f"{first} a {last}"
    else:
        period = "sin rango temporal disponible"

    lead_insight = ""
    if isinstance(insights, list) and insights:
        lead_insight = f" Hallazgo principal: {insights[0]}"

    return (
        f"El analisis integrado considera {total} registros ({web_count} WEB y {survey_count} Encuestas) "
        f"en el periodo {period}. Este bloque resume desempeno general, consistencia entre fuentes y prioridades de accion.{lead_insight}"
    )


def _build_kpi_table_rows(kpi_rows: list[dict[str, Any]]) -> list[list[Any]]:
    """Formatea las filas de KPIs comparativos."""
    rows = [["KPI", "Total", "WEB", "Encuestas", "Unidad"]]
    if not kpi_rows:
        rows.append(["Sin datos", "N/D", "N/D", "N/D", "-"])
        return rows

    for row in kpi_rows:
        rows.append(
            [
                str(row.get("kpi", "KPI")),
                _format_number(row.get("total")),
                _format_number(row.get("web")),
                _format_number(row.get("survey")),
                str(row.get("unidad", "-")),
            ]
        )
    return rows


def _kpi_chart_data(kpi_rows: list[dict[str, Any]]) -> tuple[list[str], list[float], list[float]]:
    """Selecciona datos comparables para grafica KPI WEB vs Encuestas."""
    percent_rows = [
        row
        for row in kpi_rows
        if str(row.get("unidad", "")).strip() == "%"
        and (_safe_float(row.get("web")) is not None or _safe_float(row.get("survey")) is not None)
    ]
    selected = percent_rows[:4] if percent_rows else kpi_rows[:4]

    categories: list[str] = []
    web_values: list[float] = []
    survey_values: list[float] = []
    for row in selected:
        categories.append(str(row.get("kpi", ""))[:18])
        web_values.append(_safe_float(row.get("web")) or 0.0)
        survey_values.append(_safe_float(row.get("survey")) or 0.0)
    return categories, web_values, survey_values


def _build_gap_table(
    dataframe: pd.DataFrame,
    dimension: str,
    max_rows: int = 6,
) -> list[list[Any]]:
    """Construye filas para tabla de brechas."""
    rows = [[dimension.capitalize(), "WEB %", "Encuestas %", "Brecha (pp)"]]
    if dataframe.empty:
        rows.append(["Sin datos", "N/D", "N/D", "N/D"])
        return rows

    columns_ok = {"web_pct", "survey_pct", "gap_pp", dimension}
    if not columns_ok.issubset(set(dataframe.columns)):
        rows.append(["Estructura no valida", "N/D", "N/D", "N/D"])
        return rows

    subset = dataframe.head(max_rows)
    for _, row in subset.iterrows():
        rows.append(
            [
                str(row.get(dimension, "N/D")),
                _format_number(row.get("web_pct")),
                _format_number(row.get("survey_pct")),
                _format_number(row.get("gap_pp")),
            ]
        )
    return rows


def _draw_page_footer(canvas: Any, doc: SimpleDocTemplate, hotel_name: str) -> None:
    """Dibuja pie de pagina estandar."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(_COLOR_MUTED)
    canvas.drawString(doc.leftMargin, 1.2 * cm, f"Informe confidencial - {hotel_name}")
    canvas.drawRightString(
        doc.pagesize[0] - doc.rightMargin,
        1.2 * cm,
        f"Pagina {canvas.getPageNumber()}",
    )
    canvas.restoreState()


def build_pdf_report(
    output_path: str | Path,
    hotel_name: str,
    analysis_df: Any,
    kpis: Any,
    gap_analysis: Any,
    insights: Any,
) -> Path:
    """Genera el informe PDF profesional y retorna la ruta final del archivo."""
    pdf_path = _resolve_output_path(output_path, hotel_name)
    prepared_df = _prepare_analysis_dataframe(analysis_df)
    styles = _build_styles()
    kpi_rows = _extract_kpi_rows(kpis)
    recommendations = build_strategic_recommendations(prepared_df, gap_analysis, insights)

    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.7 * cm,
        title=f"Informe Hotelero - {hotel_name}",
        author="Sistema de Analitica Hotelera",
    )

    story: list[Any] = []
    _build_cover(story, styles, hotel_name)

    # 1) Resumen ejecutivo general + comparativa KPI WEB vs Encuestas.
    story.append(Paragraph("1. Resumen Ejecutivo General", styles["section_title"]))
    story.append(Paragraph(_build_summary_text(prepared_df, insights), styles["body"]))

    kpi_table_rows = _build_kpi_table_rows(kpi_rows)
    story.append(_build_standard_table(kpi_table_rows, [5.1 * cm, 2.8 * cm, 2.8 * cm, 3.3 * cm, 3.2 * cm]))
    story.append(Spacer(1, 0.4 * cm))

    categories, web_values, survey_values = _kpi_chart_data(kpi_rows)
    story.append(
        _build_grouped_bar_chart(
            "Comparativa KPI: WEB vs Encuestas",
            categories,
            [web_values, survey_values],
            ["WEB", "Encuestas"],
            [_COLOR_WEB, _COLOR_SURVEY],
            y_axis_label="Escala",
        )
    )
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Conclusiones automaticas destacadas", styles["subheading"]))
    if isinstance(insights, list) and insights:
        for idx, insight in enumerate(insights[:6], start=1):
            story.append(Paragraph(f"{idx}. {insight}", styles["body_muted"]))
    else:
        story.append(Paragraph("No hay suficientes datos para conclusiones automaticas.", styles["body_muted"]))
    story.append(PageBreak())

    # 2) Bloque granular Reputacion Web.
    story.append(Paragraph("2. Reputacion Web: Analisis Granular", styles["section_title"]))
    web_df = prepared_df.loc[prepared_df["source_group"] == "WEB"].copy()
    web_reviews = len(web_df)
    avg_rating = (
        pd.to_numeric(web_df["rating"], errors="coerce").mean()
        if "rating" in web_df.columns and not web_df.empty
        else None
    )
    web_sentiment = _compute_distribution(web_df, "sentiment", order=_SENTIMENT_ORDER, max_rows=3)
    web_topics = _compute_distribution(web_df, "topic", max_rows=6)
    story.append(
        Paragraph(
            f"Se analizaron {web_reviews} opiniones publicas. "
            f"Rating promedio estimado: {_format_number(avg_rating)} sobre 5. "
            "Este bloque identifica percepciones publicas y focos de reputacion digital.",
            styles["body"],
        )
    )
    story.append(Paragraph("Distribucion de sentimiento en canales WEB", styles["subheading"]))
    story.append(
        _build_standard_table(
            [["Sentimiento", "Conteo", "Porcentaje"]]
            + [
                [
                    str(row.get("sentiment", "N/D")),
                    _format_number(row.get("conteo"), decimals=0),
                    f"{_format_number(row.get('porcentaje'))}%",
                ]
                for _, row in web_sentiment.iterrows()
            ]
            if not web_sentiment.empty
            else [["Sentimiento", "Conteo", "Porcentaje"], ["Sin datos", "N/D", "N/D"]],
            [5.5 * cm, 3.2 * cm, 4.0 * cm],
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    sentiment_labels = web_sentiment["sentiment"].tolist() if not web_sentiment.empty else []
    sentiment_values = [float(value) for value in web_sentiment["conteo"].tolist()] if not web_sentiment.empty else []
    story.append(
        _build_pie_chart(
            "Sentimiento publico (WEB)",
            sentiment_labels,
            sentiment_values,
            [colors.HexColor("#16A34A"), colors.HexColor("#F59E0B"), colors.HexColor("#DC2626")],
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("Topicos mas frecuentes en reputacion WEB", styles["subheading"]))
    story.append(
        _build_standard_table(
            [["Topico", "Conteo", "Porcentaje"]]
            + [
                [
                    str(row.get("topic", "N/D")),
                    _format_number(row.get("conteo"), decimals=0),
                    f"{_format_number(row.get('porcentaje'))}%",
                ]
                for _, row in web_topics.iterrows()
            ]
            if not web_topics.empty
            else [["Topico", "Conteo", "Porcentaje"], ["Sin datos", "N/D", "N/D"]],
            [6.0 * cm, 3.0 * cm, 3.7 * cm],
        )
    )
    story.append(PageBreak())

    # 3) Bloque granular Operacion Interna.
    story.append(Paragraph("3. Operacion Interna: Encuestas Privadas", styles["section_title"]))
    survey_df = prepared_df.loc[prepared_df["source_group"] == "SURVEY"].copy()
    total_surveys = len(survey_df)
    csat_survey = (
        (pd.to_numeric(survey_df["csat"], errors="coerce").ge(4).mean() * 100)
        if "csat" in survey_df.columns and not survey_df.empty
        else None
    )
    nps_survey = None
    if "nps" in survey_df.columns and not survey_df.empty:
        nps_values = pd.to_numeric(survey_df["nps"], errors="coerce").dropna()
        if not nps_values.empty:
            promoters = (nps_values >= 9).sum() / len(nps_values) * 100
            detractors = (nps_values <= 6).sum() / len(nps_values) * 100
            nps_survey = promoters - detractors

    survey_sentiment = _compute_distribution(survey_df, "sentiment", order=_SENTIMENT_ORDER, max_rows=3)
    survey_topics = _compute_distribution(survey_df, "topic", max_rows=6)
    story.append(
        Paragraph(
            f"Se procesaron {total_surveys} encuestas privadas. "
            f"NPS estimado: {_format_number(nps_survey)} puntos; "
            f"CSAT interno: {_format_number(csat_survey)}%. "
            "Este bloque profundiza la percepcion interna de operacion y servicio.",
            styles["body"],
        )
    )

    survey_sent_rows = (
        [["Sentimiento", "Conteo", "Porcentaje"]]
        + [
            [
                str(row.get("sentiment", "N/D")),
                _format_number(row.get("conteo"), decimals=0),
                f"{_format_number(row.get('porcentaje'))}%",
            ]
            for _, row in survey_sentiment.iterrows()
        ]
        if not survey_sentiment.empty
        else [["Sentimiento", "Conteo", "Porcentaje"], ["Sin datos", "N/D", "N/D"]]
    )
    story.append(Paragraph("Sentimiento en encuestas privadas", styles["subheading"]))
    story.append(_build_standard_table(survey_sent_rows, [5.5 * cm, 3.2 * cm, 4.0 * cm]))
    story.append(Spacer(1, 0.35 * cm))

    topic_categories = survey_topics["topic"].tolist() if not survey_topics.empty else []
    topic_counts = [float(value) for value in survey_topics["conteo"].tolist()] if not survey_topics.empty else []
    story.append(
        _build_grouped_bar_chart(
            "Topicos de operacion interna (Encuestas)",
            topic_categories,
            [topic_counts],
            ["Conteo"],
            [colors.HexColor("#0EA5A4")],
            y_axis_label="Cantidad",
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("Detalle de topicos internos", styles["subheading"]))
    survey_topic_rows = (
        [["Topico", "Conteo", "Porcentaje"]]
        + [
            [
                str(row.get("topic", "N/D")),
                _format_number(row.get("conteo"), decimals=0),
                f"{_format_number(row.get('porcentaje'))}%",
            ]
            for _, row in survey_topics.iterrows()
        ]
        if not survey_topics.empty
        else [["Topico", "Conteo", "Porcentaje"], ["Sin datos", "N/D", "N/D"]]
    )
    story.append(_build_standard_table(survey_topic_rows, [6.0 * cm, 3.0 * cm, 3.7 * cm]))
    story.append(PageBreak())

    # 4) Diagnostico de brechas + recomendaciones estrategicas.
    story.append(Paragraph("4. Diagnostico de Brechas y Recomendaciones", styles["section_title"]))
    sentiment_gap_df = (
        gap_analysis.get("sentimiento")
        if isinstance(gap_analysis, dict) and isinstance(gap_analysis.get("sentimiento"), pd.DataFrame)
        else pd.DataFrame()
    )
    topic_gap_df = (
        gap_analysis.get("topicos")
        if isinstance(gap_analysis, dict) and isinstance(gap_analysis.get("topicos"), pd.DataFrame)
        else pd.DataFrame()
    )

    primary_sentiment_gap = _get_primary_sentiment_gap(gap_analysis)
    primary_topic_gap = _get_primary_topic_gap(gap_analysis)
    sentiment_txt = "No se detecta brecha de sentimiento concluyente."
    if isinstance(primary_sentiment_gap, dict):
        sentiment_txt = (
            f"Mayor brecha de sentimiento en '{primary_sentiment_gap.get('sentiment', 'N/D')}' "
            f"con diferencia de {_format_number(primary_sentiment_gap.get('gap_pp'))} pp (Encuestas - WEB)."
        )
    topic_txt = "No se detecta brecha de topico concluyente."
    if isinstance(primary_topic_gap, dict):
        topic_txt = (
            f"Mayor brecha tematica en '{primary_topic_gap.get('topic', 'N/D')}' "
            f"con diferencia de {_format_number(primary_topic_gap.get('gap_pp'))} pp (Encuestas - WEB)."
        )

    story.append(Paragraph(sentiment_txt, styles["body"]))
    story.append(Paragraph(topic_txt, styles["body"]))

    story.append(Paragraph("Brechas de sentimiento WEB vs Encuestas", styles["subheading"]))
    story.append(
        _build_standard_table(
            _build_gap_table(sentiment_gap_df, "sentiment", max_rows=5),
            [4.8 * cm, 2.9 * cm, 3.2 * cm, 3.2 * cm],
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("Brechas de topicos WEB vs Encuestas", styles["subheading"]))
    story.append(
        _build_standard_table(
            _build_gap_table(topic_gap_df, "topic", max_rows=6),
            [4.8 * cm, 2.9 * cm, 3.2 * cm, 3.2 * cm],
        )
    )
    story.append(Spacer(1, 0.4 * cm))

    if not topic_gap_df.empty and {"topic", "web_pct", "survey_pct"}.issubset(topic_gap_df.columns):
        topic_gap_slice = topic_gap_df.head(5)
        gap_categories = topic_gap_slice["topic"].astype(str).tolist()
        web_gap_values = [float(_safe_float(value) or 0.0) for value in topic_gap_slice["web_pct"].tolist()]
        survey_gap_values = [
            float(_safe_float(value) or 0.0) for value in topic_gap_slice["survey_pct"].tolist()
        ]
    else:
        gap_categories = []
        web_gap_values = []
        survey_gap_values = []

    story.append(
        _build_grouped_bar_chart(
            "Comparacion de participacion por topico (WEB vs Encuestas)",
            gap_categories,
            [web_gap_values, survey_gap_values],
            ["WEB %", "Encuestas %"],
            [_COLOR_WEB, _COLOR_SURVEY],
            y_axis_label="Porcentaje",
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("Recomendaciones estrategicas priorizadas", styles["subheading"]))
    for index, recommendation in enumerate(recommendations, start=1):
        story.append(Paragraph(f"{index}. {recommendation}", styles["recommendation"]))

    document.build(
        story,
        onFirstPage=lambda canvas, doc: _draw_page_footer(canvas, doc, hotel_name),
        onLaterPages=lambda canvas, doc: _draw_page_footer(canvas, doc, hotel_name),
    )

    return pdf_path


__all__ = ["build_pdf_report", "build_strategic_recommendations"]
