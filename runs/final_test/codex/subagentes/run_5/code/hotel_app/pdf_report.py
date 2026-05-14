"""Generacion de informe PDF profesional en espanol con ReportLab."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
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

from hotel_app.analytics import build_gap_analysis, compute_kpis, generate_insights_text, get_dashboard_tables


def _safe_df(df_joined: pd.DataFrame | None) -> pd.DataFrame:
    if isinstance(df_joined, pd.DataFrame):
        return df_joined.copy()
    return pd.DataFrame()


def _safe_kpis(kpis: dict[str, Any] | None, df_joined: pd.DataFrame) -> dict[str, Any]:
    if isinstance(kpis, dict) and kpis:
        return kpis
    return compute_kpis(df_joined)


def _safe_gap_df(gap_df: pd.DataFrame | None, df_joined: pd.DataFrame) -> pd.DataFrame:
    if isinstance(gap_df, pd.DataFrame) and not gap_df.empty:
        return gap_df.copy()
    return build_gap_analysis(df_joined)


def _safe_insights(
    insights: list[str] | None, df_joined: pd.DataFrame, kpis: dict[str, Any]
) -> list[str]:
    if isinstance(insights, list) and insights:
        return [str(item) for item in insights if str(item).strip()]
    return generate_insights_text(df_joined, kpis)


def _fmt_num(value: Any, decimals: int = 2) -> str:
    if value is None:
        return "N/D"
    try:
        if pd.isna(value):
            return "N/D"
    except TypeError:
        pass
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(value: Any) -> str:
    return f"{_fmt_num(value)}%"


def _extract_kpi(kpis: dict[str, Any], source: str | None, key: str) -> Any:
    if source is None:
        general = kpis.get("general", {})
        return general.get(key, kpis.get(key))
    return kpis.get("por_fuente", {}).get(source, {}).get(key)


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    styles: dict[str, ParagraphStyle] = {}

    styles["cover_title"] = ParagraphStyle(
        "cover_title",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=28,
        leading=32,
        textColor=colors.HexColor("#0F172A"),
        alignment=1,
    )
    styles["cover_subtitle"] = ParagraphStyle(
        "cover_subtitle",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=13,
        leading=18,
        textColor=colors.HexColor("#334155"),
        alignment=1,
    )
    styles["section_title"] = ParagraphStyle(
        "section_title",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=8,
    )
    styles["body"] = ParagraphStyle(
        "body",
        parent=base["BodyText"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#1E293B"),
    )
    styles["small"] = ParagraphStyle(
        "small",
        parent=base["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#475569"),
    )
    return styles


def _table_style(header_bg: str = "#0EA5E9") -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
    )


def _build_bar_chart(
    title: str,
    categories: list[str],
    values: list[float],
    bar_color: colors.Color,
    width: int = 470,
    height: int = 210,
) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(String(10, height - 18, title, fontSize=11, fontName="Helvetica-Bold"))

    if not categories or not values:
        drawing.add(String(10, height - 42, "Sin datos disponibles para esta grafica.", fontSize=9))
        return drawing

    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 35
    chart.width = width - 70
    chart.height = height - 70
    chart.data = [values]
    chart.categoryAxis.categoryNames = categories
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.angle = 25
    chart.categoryAxis.labels.dy = -4
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.labels.fontSize = 8
    chart.valueAxis.valueMin = 0
    max_value = max(values) if values else 0
    chart.valueAxis.valueMax = max(5, round(max_value * 1.25, 2))
    chart.valueAxis.valueStep = max(1, round(chart.valueAxis.valueMax / 5, 2))
    chart.bars[0].fillColor = bar_color
    chart.barLabelFormat = "%.0f"
    chart.barLabels.nudge = 6
    chart.barLabels.fontSize = 8
    chart.barLabels.fillColor = colors.HexColor("#0F172A")
    chart.barLabels.visible = True

    drawing.add(chart)
    return drawing


def _dataframe_to_table_data(df: pd.DataFrame) -> list[list[str]]:
    if df.empty:
        columns = [str(col) for col in df.columns]
        if not columns:
            return [["Mensaje"], ["Sin datos disponibles"]]
        return [columns, ["N/D"] * len(columns)]

    columns = [str(col) for col in df.columns]
    rows: list[list[str]] = [columns]
    for _, record in df.iterrows():
        rows.append([_fmt_num(record[col]) for col in df.columns])
    return rows


def _build_recommendations(kpis: dict[str, Any], gap_df: pd.DataFrame) -> list[str]:
    recommendations: list[str] = []

    web_pos = _extract_kpi(kpis, "WEB", "sentimiento_positivo_pct")
    survey_pos = _extract_kpi(kpis, "SURVEY", "sentimiento_positivo_pct")
    if web_pos is not None and survey_pos is not None:
        if float(web_pos) + 5 < float(survey_pos):
            recommendations.append(
                "Refuerza la reputacion digital: estandariza respuesta publica en menos de 24h y activa recuperacion de experiencia post-estadia."
            )
        else:
            recommendations.append(
                "Sostiene las practicas de reputacion digital y replica los rituales exitosos de atencion en canales privados."
            )

    incons_rate = _extract_kpi(kpis, None, "tasa_inconsistencias_pct")
    if incons_rate is not None and float(incons_rate) >= 8:
        recommendations.append(
            "Implementa control de calidad de datos semanal para detectar incoherencias entre rating y texto antes de decisiones operativas."
        )
    else:
        recommendations.append(
            "Mantiene monitoreo quincenal de consistencia para prevenir sesgos de clasificacion y degradacion de indicadores."
        )

    topic_row = pd.DataFrame()
    if isinstance(gap_df, pd.DataFrame) and not gap_df.empty and "Indicador" in gap_df.columns:
        topic_row = gap_df[gap_df["Indicador"].astype(str).str.contains("Tópico dominante", na=False)]
    if not topic_row.empty:
        web_topic = str(topic_row.iloc[0].get("WEB", "Sin datos"))
        survey_topic = str(topic_row.iloc[0].get("SURVEY", "Sin datos"))
        if web_topic != survey_topic and web_topic != "Sin datos" and survey_topic != "Sin datos":
            recommendations.append(
                f"Define un plan cruzado entre marketing y operaciones para cerrar la brecha tematica: WEB='{web_topic}' vs SURVEY='{survey_topic}'."
            )
        else:
            recommendations.append(
                "Consolida una hoja de ruta unica por topico dominante para alinear expectativas externas con ejecucion interna."
            )
    else:
        recommendations.append(
            "Prioriza el topico de mayor volumen con un owner unico y metas mensuales de mejora verificables."
        )

    survey_nps = _extract_kpi(kpis, "SURVEY", "nps")
    survey_csat = _extract_kpi(kpis, "SURVEY", "csat_pct")
    if survey_nps is not None and survey_csat is not None and (float(survey_nps) < 30 or float(survey_csat) < 70):
        recommendations.append(
            "Activa programa de excelencia operativa para front desk y housekeeping con indicadores diarios de NPS/CSAT por turno."
        )
    else:
        recommendations.append(
            "Escala las practicas internas de mayor impacto en NPS/CSAT mediante capacitacion estandar y seguimiento por lider de area."
        )

    generic_pool = [
        "Instala un comite mensual de voz del cliente con decisiones trazables por KPI y fecha de cierre.",
        "Integra alertas tempranas por sentimiento negativo para reaccion operativa durante la misma semana.",
        "Conecta metas de reputacion y metas internas en un unico tablero ejecutivo para evitar optimizacion aislada.",
    ]
    for item in generic_pool:
        if len(recommendations) >= 4:
            break
        recommendations.append(item)

    return recommendations[:4]


def generate_pdf_report(
    hotel_name: str,
    df_joined: pd.DataFrame,
    kpis: dict[str, Any],
    gap_df: pd.DataFrame,
    insights: list[str],
    output_path: str,
) -> str:
    """Genera PDF profesional en espanol con portada, KPI, brechas y recomendaciones."""
    df = _safe_df(df_joined)
    kpis_data = _safe_kpis(kpis, df)
    gap_data = _safe_gap_df(gap_df, df)
    insights_data = _safe_insights(insights, df, kpis_data)
    tables = get_dashboard_tables(df)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    styles = _build_styles()
    doc = SimpleDocTemplate(
        str(target),
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"Informe de Analitica Hotelera - {hotel_name}",
        author="Hotel Analytics Engine",
    )

    story = []

    # 1) Portada profesional.
    report_date = datetime.now().strftime("%Y-%m-%d %H:%M")
    story.append(Spacer(1, 5.2 * cm))
    story.append(Paragraph("Informe Integral de Experiencia Hotelera", styles["cover_title"]))
    story.append(Spacer(1, 0.45 * cm))
    story.append(Paragraph(f"Hotel: <b>{hotel_name}</b>", styles["cover_subtitle"]))
    story.append(Paragraph(f"Fecha de emision: {report_date}", styles["cover_subtitle"]))
    story.append(Spacer(1, 0.9 * cm))
    story.append(
        Paragraph(
            "Analitica unificada de reputacion publica (WEB) y operacion interna (SURVEY).",
            styles["cover_subtitle"],
        )
    )
    story.append(Spacer(1, 4.3 * cm))
    story.append(
        Paragraph(
            "Documento confidencial para seguimiento estrategico.",
            styles["small"],
        )
    )
    story.append(PageBreak())

    # 2) Resumen Ejecutivo General + tabla comparativa KPIs Web vs Encuestas.
    story.append(Paragraph("2. Resumen Ejecutivo General", styles["section_title"]))
    story.append(
        Paragraph(
            "La siguiente tabla consolida KPIs clave y permite contrastar resultados entre fuentes.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.2 * cm))

    kpi_table_data = [
        ["KPI", "WEB", "SURVEY", "General"],
        [
            "Sat. Llegada (%)",
            _fmt_pct(_extract_kpi(kpis_data, "WEB", "sat_llegada_pct")),
            _fmt_pct(_extract_kpi(kpis_data, "SURVEY", "sat_llegada_pct")),
            _fmt_pct(_extract_kpi(kpis_data, None, "sat_llegada_pct")),
        ],
        [
            "NPS",
            _fmt_num(_extract_kpi(kpis_data, "WEB", "nps")),
            _fmt_num(_extract_kpi(kpis_data, "SURVEY", "nps")),
            _fmt_num(_extract_kpi(kpis_data, None, "nps")),
        ],
        [
            "CSAT (% >= 4)",
            _fmt_pct(_extract_kpi(kpis_data, "WEB", "csat_pct")),
            _fmt_pct(_extract_kpi(kpis_data, "SURVEY", "csat_pct")),
            _fmt_pct(_extract_kpi(kpis_data, None, "csat_pct")),
        ],
        [
            "CES (1-5)",
            _fmt_num(_extract_kpi(kpis_data, "WEB", "ces")),
            _fmt_num(_extract_kpi(kpis_data, "SURVEY", "ces")),
            _fmt_num(_extract_kpi(kpis_data, None, "ces")),
        ],
        [
            "Tasa inconsistencias (%)",
            _fmt_pct(_extract_kpi(kpis_data, "WEB", "tasa_inconsistencias_pct")),
            _fmt_pct(_extract_kpi(kpis_data, "SURVEY", "tasa_inconsistencias_pct")),
            _fmt_pct(_extract_kpi(kpis_data, None, "tasa_inconsistencias_pct")),
        ],
    ]
    kpi_table = Table(kpi_table_data, colWidths=[6.7 * cm, 3.2 * cm, 3.2 * cm, 3.2 * cm])
    kpi_table.setStyle(_table_style(header_bg="#0284C7"))
    story.append(kpi_table)
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("Principales hallazgos automaticos:", styles["body"]))
    insights_list = [ListItem(Paragraph(item, styles["small"])) for item in insights_data[:5]]
    story.append(ListFlowable(insights_list, bulletType="bullet", leftIndent=15))
    story.append(Spacer(1, 0.2 * cm))
    story.append(PageBreak())

    # 3) Bloque Granular Reputacion Web.
    story.append(Paragraph("3. Bloque Granular Reputacion Web", styles["section_title"]))
    story.append(
        Paragraph(
            "Analisis especifico de senales publicas: sentimientos y topicos de reseñas WEB.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.2 * cm))

    sent_web = tables.get("sentimientos_por_fuente", pd.DataFrame())
    sent_web = sent_web[sent_web["fuente"] == "WEB"] if not sent_web.empty else sent_web
    topic_web = tables.get("topicos_por_fuente", pd.DataFrame())
    topic_web = topic_web[topic_web["fuente"] == "WEB"] if not topic_web.empty else topic_web

    sent_web_table = sent_web[["sentimiento", "total", "porcentaje_fuente"]] if not sent_web.empty else pd.DataFrame(columns=["sentimiento", "total", "porcentaje_fuente"])
    sent_web_table = sent_web_table.rename(
        columns={"sentimiento": "Sentimiento", "total": "Volumen", "porcentaje_fuente": "% fuente"}
    )
    sent_tbl = Table(_dataframe_to_table_data(sent_web_table), colWidths=[5.5 * cm, 4 * cm, 4 * cm])
    sent_tbl.setStyle(_table_style(header_bg="#0EA5E9"))
    story.append(sent_tbl)
    story.append(Spacer(1, 0.2 * cm))

    topic_web_table = topic_web[["topico", "total", "porcentaje_fuente"]] if not topic_web.empty else pd.DataFrame(columns=["topico", "total", "porcentaje_fuente"])
    topic_web_table = topic_web_table.rename(
        columns={"topico": "Topico", "total": "Volumen", "porcentaje_fuente": "% fuente"}
    )
    topic_tbl = Table(_dataframe_to_table_data(topic_web_table), colWidths=[5.5 * cm, 4 * cm, 4 * cm])
    topic_tbl.setStyle(_table_style(header_bg="#38BDF8"))
    story.append(topic_tbl)
    story.append(Spacer(1, 0.25 * cm))

    web_sent_chart = _build_bar_chart(
        title="Grafica WEB: volumen por sentimiento",
        categories=[str(v) for v in sent_web.get("sentimiento", pd.Series(dtype="object")).tolist()],
        values=[float(v) for v in sent_web.get("total", pd.Series(dtype="float64")).tolist()],
        bar_color=colors.HexColor("#0284C7"),
    )
    story.append(web_sent_chart)
    story.append(Spacer(1, 0.15 * cm))

    web_topic_chart = _build_bar_chart(
        title="Grafica WEB: volumen por topico",
        categories=[str(v) for v in topic_web.get("topico", pd.Series(dtype="object")).tolist()],
        values=[float(v) for v in topic_web.get("total", pd.Series(dtype="float64")).tolist()],
        bar_color=colors.HexColor("#0369A1"),
    )
    story.append(web_topic_chart)
    story.append(PageBreak())

    # 4) Bloque Granular Operacion Interna.
    story.append(Paragraph("4. Bloque Granular Operacion Interna", styles["section_title"]))
    story.append(
        Paragraph(
            "Analisis especifico de encuestas privadas (SURVEY) para seguimiento operativo.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.2 * cm))

    survey_metric_table = Table(
        [
            ["KPI interno", "Valor"],
            ["NPS", _fmt_num(_extract_kpi(kpis_data, "SURVEY", "nps"))],
            ["CSAT (% >= 4)", _fmt_pct(_extract_kpi(kpis_data, "SURVEY", "csat_pct"))],
            ["CES (1-5)", _fmt_num(_extract_kpi(kpis_data, "SURVEY", "ces"))],
            ["Sat. Llegada (%)", _fmt_pct(_extract_kpi(kpis_data, "SURVEY", "sat_llegada_pct"))],
        ],
        colWidths=[8.0 * cm, 4.2 * cm],
    )
    survey_metric_table.setStyle(_table_style(header_bg="#059669"))
    story.append(survey_metric_table)
    story.append(Spacer(1, 0.2 * cm))

    sent_survey = tables.get("sentimientos_por_fuente", pd.DataFrame())
    sent_survey = sent_survey[sent_survey["fuente"] == "SURVEY"] if not sent_survey.empty else sent_survey
    topic_survey = tables.get("topicos_por_fuente", pd.DataFrame())
    topic_survey = topic_survey[topic_survey["fuente"] == "SURVEY"] if not topic_survey.empty else topic_survey

    survey_sent_chart = _build_bar_chart(
        title="Grafica SURVEY: volumen por sentimiento",
        categories=[str(v) for v in sent_survey.get("sentimiento", pd.Series(dtype="object")).tolist()],
        values=[float(v) for v in sent_survey.get("total", pd.Series(dtype="float64")).tolist()],
        bar_color=colors.HexColor("#059669"),
    )
    story.append(survey_sent_chart)
    story.append(Spacer(1, 0.15 * cm))

    survey_topic_chart = _build_bar_chart(
        title="Grafica SURVEY: volumen por topico",
        categories=[str(v) for v in topic_survey.get("topico", pd.Series(dtype="object")).tolist()],
        values=[float(v) for v in topic_survey.get("total", pd.Series(dtype="float64")).tolist()],
        bar_color=colors.HexColor("#047857"),
    )
    story.append(survey_topic_chart)
    story.append(PageBreak())

    # 5) Diagnostico de Brechas + 4 recomendaciones estrategicas.
    story.append(Paragraph("5. Diagnostico de Brechas y Recomendaciones", styles["section_title"]))
    story.append(
        Paragraph(
            "Se presentan brechas entre WEB y SURVEY junto con recomendaciones accionables.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.2 * cm))

    gap_table = Table(_dataframe_to_table_data(gap_data), repeatRows=1)
    gap_table.setStyle(_table_style(header_bg="#7C3AED"))
    story.append(gap_table)
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("Conclusiones automaticas:", styles["body"]))
    insights_bullets = [ListItem(Paragraph(text, styles["small"])) for text in insights_data]
    story.append(ListFlowable(insights_bullets, bulletType="bullet", leftIndent=15))
    story.append(Spacer(1, 0.2 * cm))

    recommendations = _build_recommendations(kpis_data, gap_data)
    story.append(Paragraph("4 recomendaciones estrategicas priorizadas:", styles["body"]))
    rec_items = [ListItem(Paragraph(text, styles["small"])) for text in recommendations]
    story.append(ListFlowable(rec_items, bulletType="1", leftIndent=18))

    def _draw_footer(canvas: Any, document: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(1.8 * cm, 1.0 * cm, f"{hotel_name} | Informe analitico")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Pagina {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return str(target)
