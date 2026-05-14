"""Generación de reporte PDF profesional para analítica hotelera."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .analytics import (
    SENTIMENT_ORDER,
    SURVEY_METRICS_STORE_PATH,
    TOPIC_ORDER,
    build_analytics_bundle,
)


def generate_pdf_report(
    output_path: str | Path,
    hotel_name: str,
    db_path: str | Path | None = None,
    metrics_store_path: str | Path = SURVEY_METRICS_STORE_PATH,
) -> Path:
    """Genera el informe PDF completo en la ruta destino."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    analytics_bundle = build_analytics_bundle(db_path=db_path, metrics_store_path=metrics_store_path)
    unified_df = analytics_bundle["unified_df"]
    survey_metrics_df = analytics_bundle["survey_metrics_df"]
    kpi_table = analytics_bundle["kpi_table"]
    gap_analysis = analytics_bundle["gap_analysis"]
    insights = analytics_bundle["insights"]

    styles = _build_styles()
    generation_date = datetime.now().strftime("%d/%m/%Y %H:%M")
    story: list[Any] = []

    _append_cover(
        story=story,
        hotel_name=hotel_name,
        generation_date=generation_date,
        styles=styles,
    )
    story.append(PageBreak())

    _append_executive_summary(
        story=story,
        kpi_table=kpi_table,
        insights=insights,
        styles=styles,
    )
    story.append(PageBreak())

    _append_web_reputation_block(
        story=story,
        unified_df=unified_df,
        gap_analysis=gap_analysis,
        styles=styles,
    )
    story.append(PageBreak())

    _append_internal_operations_block(
        story=story,
        survey_metrics_df=survey_metrics_df,
        gap_analysis=gap_analysis,
        kpi_table=kpi_table,
        styles=styles,
    )
    story.append(PageBreak())

    _append_gap_diagnosis_block(
        story=story,
        gap_analysis=gap_analysis,
        kpi_table=kpi_table,
        insights=insights,
        generation_date=generation_date,
        styles=styles,
    )

    document = SimpleDocTemplate(
        str(destination),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"Informe Hotelero - {hotel_name}",
        author="Sistema Analítico Hotelero",
    )
    document.build(story)
    return destination


def _append_cover(story: list[Any], hotel_name: str, generation_date: str, styles: dict[str, ParagraphStyle]) -> None:
    """Agrega portada del informe."""
    story.append(Spacer(1, 4 * cm))
    story.append(Paragraph("Informe Analítico Hotelero", styles["title"]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph(f"<b>Hotel:</b> {hotel_name or 'Sin nombre'}", styles["subtitle"]))
    story.append(Paragraph(f"<b>Fecha de generación:</b> {generation_date}", styles["normal"]))
    story.append(Spacer(1, 1.2 * cm))
    story.append(
        Paragraph(
            "Análisis integrado de reputación web y operación interna con enfoque en sentimiento, tópicos, brechas e indicadores clave.",
            styles["lead"],
        )
    )
    story.append(Spacer(1, 7 * cm))
    story.append(Paragraph("Confidencial - Uso interno", styles["muted"]))


def _append_executive_summary(
    story: list[Any],
    kpi_table: pd.DataFrame,
    insights: list[str],
    styles: dict[str, ParagraphStyle],
) -> None:
    """Agrega sección de resumen ejecutivo con tabla comparativa."""
    story.append(Paragraph("1. Resumen Ejecutivo General", styles["heading"]))
    story.append(
        Paragraph(
            "Comparativa de KPIs calculados con pandas para WEB y SURVEY. "
            "En WEB se usan proxys basados en rating cuando la métrica nativa no existe.",
            styles["normal"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(_build_kpi_table_flowable(kpi_table))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Insights automáticos", styles["subheading"]))
    story.append(_build_bullet_list(insights or ["Sin insights disponibles por falta de datos."], styles["normal"]))


def _append_web_reputation_block(
    story: list[Any],
    unified_df: pd.DataFrame,
    gap_analysis: dict[str, Any],
    styles: dict[str, ParagraphStyle],
) -> None:
    """Agrega análisis granular de reputación web."""
    story.append(Paragraph("2. Bloque Granular - Reputación Web", styles["heading"]))
    web_df = unified_df[(unified_df["source_type"] == "WEB") & (unified_df["status"] == "SUCCESS")].copy()
    summary = _summarize_source(web_df)

    story.append(Paragraph(f"Volumen procesado WEB: <b>{summary['total']}</b> comentarios.", styles["normal"]))
    story.append(
        Paragraph(
            f"Sentimiento predominante: <b>{summary['sentiment_top']}</b>. "
            f"Tópico predominante: <b>{summary['topic_top']}</b>.",
            styles["normal"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    sentiment_share = gap_analysis.get("sentiment_share", pd.DataFrame())
    story.append(
        _build_grouped_bar_chart(
            share_df=sentiment_share,
            title="Gráfica 1 - Distribución de sentimientos por fuente (%)",
            category_order=list(SENTIMENT_ORDER),
        )
    )
    story.append(Spacer(1, 0.3 * cm))


def _append_internal_operations_block(
    story: list[Any],
    survey_metrics_df: pd.DataFrame,
    gap_analysis: dict[str, Any],
    kpi_table: pd.DataFrame,
    styles: dict[str, ParagraphStyle],
) -> None:
    """Agrega análisis granular de operación interna."""
    story.append(Paragraph("3. Bloque Granular - Operación Interna", styles["heading"]))
    story.append(
        Paragraph(
            "Evaluación cualitativa de encuestas internas y lectura operativa de KPIs derivados de NPS/CSAT/Llegada.",
            styles["normal"],
        )
    )

    total_encuestas = int(len(survey_metrics_df))
    nps = _safe_lookup(kpi_table, "NPS", "SURVEY")
    csat = _safe_lookup(kpi_table, "CSAT (%)", "SURVEY")
    sat_llegada = _safe_lookup(kpi_table, "Sat. Llegada (%)", "SURVEY")
    ces = _safe_lookup(kpi_table, "CES (1-5)", "SURVEY")
    story.append(
        Paragraph(
            "Cobertura interna: "
            f"<b>{total_encuestas}</b> encuestas. "
            f"NPS: <b>{_format_value(nps, percent=False)}</b>, "
            f"CSAT: <b>{_format_value(csat, percent=True)}</b>, "
            f"Sat. Llegada: <b>{_format_value(sat_llegada, percent=True)}</b>, "
            f"CES: <b>{_format_value(ces, percent=False)}</b>.",
            styles["normal"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    topic_share = gap_analysis.get("topic_share", pd.DataFrame())
    story.append(
        _build_grouped_bar_chart(
            share_df=topic_share,
            title="Gráfica 2 - Distribución de tópicos por fuente (%)",
            category_order=list(TOPIC_ORDER),
        )
    )


def _append_gap_diagnosis_block(
    story: list[Any],
    gap_analysis: dict[str, Any],
    kpi_table: pd.DataFrame,
    insights: list[str],
    generation_date: str,
    styles: dict[str, ParagraphStyle],
) -> None:
    """Agrega diagnóstico de brechas y recomendaciones estratégicas."""
    story.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["heading"]))
    story.append(Paragraph("Gap analysis cualitativo WEB vs SURVEY:", styles["subheading"]))
    gap_summary = gap_analysis.get("resumen", []) or ["No hay brechas disponibles por falta de datos procesados."]
    story.append(_build_bullet_list(gap_summary, styles["normal"]))
    story.append(Spacer(1, 0.25 * cm))

    recommendations = _build_recommendations(kpi_table=kpi_table, gap_analysis=gap_analysis)
    story.append(Paragraph("Recomendaciones estratégicas (prioridad alta):", styles["subheading"]))
    story.append(_build_bullet_list(recommendations, styles["normal"]))
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("Conclusiones automáticas", styles["subheading"]))
    story.append(_build_bullet_list(insights or ["No hay conclusiones automáticas disponibles."], styles["normal"]))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph(f"Informe generado el {generation_date}.", styles["muted"]))


def _build_kpi_table_flowable(kpi_table: pd.DataFrame) -> Table:
    """Construye tabla de KPIs para ReportLab."""
    header = ["KPI", "WEB", "SURVEY"]
    rows: list[list[str]] = []

    if kpi_table.empty:
        rows.append(["Sin datos", "N/A", "N/A"])
    else:
        for kpi_name, row in kpi_table.iterrows():
            percent_metric = "%" in str(kpi_name)
            web_value = _format_value(_to_float(row.get("WEB")), percent=percent_metric)
            survey_value = _format_value(_to_float(row.get("SURVEY")), percent=percent_metric)
            rows.append([str(kpi_name), web_value, survey_value])

    table = Table([header, *rows], colWidths=[8.4 * cm, 4.1 * cm, 4.1 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D7DE")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#F7FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _build_grouped_bar_chart(
    share_df: pd.DataFrame,
    title: str,
    category_order: list[str],
) -> Drawing:
    """Construye una gráfica de barras agrupadas WEB vs SURVEY usando ReportLab."""
    drawing = Drawing(500, 250)
    drawing.add(String(20, 228, title, fontName="Helvetica-Bold", fontSize=10.5))

    chart = VerticalBarChart()
    chart.x = 52
    chart.y = 48
    chart.width = 370
    chart.height = 150

    categories, web_values, survey_values = _prepare_chart_data(share_df, category_order)
    chart.data = [web_values, survey_values]
    chart.categoryAxis.categoryNames = categories
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 20
    chart.categoryAxis.labels.dy = -6
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = _chart_max_value(web_values + survey_values)
    chart.valueAxis.valueStep = max(5, chart.valueAxis.valueMax / 5)
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 7
    chart.barSpacing = 3
    chart.groupSpacing = 9
    chart.bars[0].fillColor = colors.HexColor("#1F77B4")
    chart.bars[1].fillColor = colors.HexColor("#FF7F0E")
    chart.bars[0].strokeColor = colors.HexColor("#1F77B4")
    chart.bars[1].strokeColor = colors.HexColor("#FF7F0E")
    drawing.add(chart)

    drawing.add(Rect(432, 170, 9, 9, fillColor=colors.HexColor("#1F77B4"), strokeColor=colors.HexColor("#1F77B4")))
    drawing.add(String(446, 171, "WEB", fontName="Helvetica", fontSize=8))
    drawing.add(Rect(432, 154, 9, 9, fillColor=colors.HexColor("#FF7F0E"), strokeColor=colors.HexColor("#FF7F0E")))
    drawing.add(String(446, 155, "SURVEY", fontName="Helvetica", fontSize=8))
    drawing.add(String(52, 208, "Porcentaje de participación (%)", fontName="Helvetica", fontSize=7))
    return drawing


def _prepare_chart_data(share_df: pd.DataFrame, category_order: list[str]) -> tuple[list[str], list[float], list[float]]:
    """Prepara categorías y series numéricas para chart de barras."""
    if share_df is None or share_df.empty:
        return (["Sin datos"], [0.0], [0.0])

    safe_df = share_df.copy()
    if "categoria" not in safe_df.columns:
        return (["Sin datos"], [0.0], [0.0])

    for col in ("WEB", "SURVEY"):
        if col not in safe_df.columns:
            safe_df[col] = 0.0
        safe_df[col] = pd.to_numeric(safe_df[col], errors="coerce").fillna(0.0)

    safe_df["categoria"] = safe_df["categoria"].astype(str)
    ordered = safe_df.set_index("categoria").reindex(category_order).fillna(0.0).reset_index()
    categories = ordered["categoria"].tolist()
    web_values = ordered["WEB"].round(2).tolist()
    survey_values = ordered["SURVEY"].round(2).tolist()
    return categories, web_values, survey_values


def _build_recommendations(kpi_table: pd.DataFrame, gap_analysis: dict[str, Any]) -> list[str]:
    """Genera 4 recomendaciones estratégicas según KPIs y brechas."""
    recommendations: list[str] = []
    negative_gap = _gap_value(gap_analysis.get("sentiment_share"), "Negativo")
    if not np.isnan(negative_gap) and negative_gap > 3:
        recommendations.append(
            "Activar plan de mejora operativa en llegada/recepción para reducir la negatividad detectada en SURVEY."
        )
    else:
        recommendations.append(
            "Mantener monitoreo semanal unificado WEB+SURVEY para detectar desviaciones de sentimiento de forma temprana."
        )

    topic_gap_row = _max_gap_topic(gap_analysis.get("topic_share"))
    if topic_gap_row:
        recommendations.append(
            f"Priorizar acciones sobre el tópico '{topic_gap_row}' porque concentra la mayor brecha entre fuentes."
        )
    else:
        recommendations.append("Fortalecer taxonomía de tópicos en captura de comentarios para mejorar trazabilidad de causas.")

    inconsistency_rate = _safe_lookup(kpi_table, "Tasa inconsistencias (%)", "SURVEY")
    if not np.isnan(inconsistency_rate) and inconsistency_rate >= 8:
        recommendations.append(
            "Auditar respuestas inconsistentes (rating alto con texto negativo y viceversa) para depurar calidad de dato."
        )
    else:
        recommendations.append("Conservar control de calidad semántica para sostener baja tasa de inconsistencias en el pipeline.")

    nps_survey = _safe_lookup(kpi_table, "NPS", "SURVEY")
    csat_survey = _safe_lookup(kpi_table, "CSAT (%)", "SURVEY")
    if not np.isnan(nps_survey) and not np.isnan(csat_survey) and (nps_survey < 20 or csat_survey < 75):
        recommendations.append(
            "Diseñar programa de recuperación de detractores con seguimiento de NPS/CSAT por cohorte mensual."
        )
    else:
        recommendations.append(
            "Escalar buenas prácticas operativas actuales y formalizar un playbook para replicar desempeño en temporadas altas."
        )

    return recommendations[:4]


def _summarize_source(source_df: pd.DataFrame) -> dict[str, Any]:
    """Resume métricas descriptivas de una fuente."""
    if source_df.empty:
        return {"total": 0, "sentiment_top": "Sin datos", "topic_top": "Sin datos"}

    sentiment_top = source_df["sentiment"].value_counts(dropna=True).index[0] if source_df["sentiment"].notna().any() else "Sin datos"
    topic_top = source_df["topic"].value_counts(dropna=True).index[0] if source_df["topic"].notna().any() else "Sin datos"
    return {"total": int(len(source_df)), "sentiment_top": str(sentiment_top), "topic_top": str(topic_top)}


def _build_bullet_list(items: list[str], style: ParagraphStyle) -> ListFlowable:
    """Crea lista con viñetas en ReportLab."""
    safe_items = items or ["Sin información disponible."]
    return ListFlowable(
        [ListItem(Paragraph(text, style), leftIndent=8) for text in safe_items],
        bulletType="bullet",
        leftIndent=14,
        bulletFontName="Helvetica",
        bulletFontSize=8,
    )


def _build_styles() -> dict[str, ParagraphStyle]:
    """Define estilos tipográficos del documento."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=30,
            leading=34,
            textColor=colors.HexColor("#12355B"),
            alignment=1,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            textColor=colors.HexColor("#1F3A5F"),
            alignment=1,
        ),
        "heading": ParagraphStyle(
            "heading",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#12355B"),
            spaceAfter=6,
        ),
        "subheading": ParagraphStyle(
            "subheading",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#1F3A5F"),
            spaceAfter=4,
        ),
        "lead": ParagraphStyle(
            "lead",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#243447"),
            alignment=1,
        ),
        "normal": ParagraphStyle(
            "normal",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#1F2933"),
        ),
        "muted": ParagraphStyle(
            "muted",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#5A6B7B"),
            alignment=1,
        ),
    }


def _format_value(value: float, percent: bool) -> str:
    """Formatea número para tabla o párrafos."""
    if np.isnan(value):
        return "N/A"
    if percent:
        return f"{value:.1f}%"
    return f"{value:.2f}"


def _to_float(value: Any) -> float:
    """Convierte valor numérico de forma segura."""
    try:
        if value is None:
            return np.nan
        parsed = float(value)
        return parsed if np.isfinite(parsed) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _safe_lookup(table: pd.DataFrame, row: str, col: str) -> float:
    """Lee una celda de tabla KPI con retorno seguro."""
    if table is None or table.empty or row not in table.index or col not in table.columns:
        return np.nan
    return _to_float(table.at[row, col])


def _chart_max_value(values: list[float]) -> float:
    """Define techo del eje Y para barras."""
    raw_max = max(values or [0.0])
    if raw_max <= 10:
        return 20
    if raw_max <= 25:
        return 30
    if raw_max <= 50:
        return 60
    if raw_max <= 75:
        return 80
    return 100


def _gap_value(share_df: Any, category: str) -> float:
    """Obtiene brecha para una categoría puntual."""
    if not isinstance(share_df, pd.DataFrame) or share_df.empty or "categoria" not in share_df.columns:
        return np.nan
    if "brecha_survey_menos_web" not in share_df.columns:
        return np.nan
    row = share_df.loc[share_df["categoria"] == category]
    if row.empty:
        return np.nan
    return _to_float(row["brecha_survey_menos_web"].iloc[0])


def _max_gap_topic(share_df: Any) -> str:
    """Obtiene el tópico con mayor brecha absoluta."""
    if not isinstance(share_df, pd.DataFrame) or share_df.empty:
        return ""
    if "brecha_survey_menos_web" not in share_df.columns or "categoria" not in share_df.columns:
        return ""
    idx = pd.to_numeric(share_df["brecha_survey_menos_web"], errors="coerce").abs().idxmax()
    if pd.isna(idx):
        return ""
    return str(share_df.loc[idx, "categoria"])


__all__ = ["generate_pdf_report"]
