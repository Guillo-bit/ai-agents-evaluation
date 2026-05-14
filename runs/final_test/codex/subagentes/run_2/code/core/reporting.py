"""Utilities to build Spanish PDF reports for Streamlit downloads."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

import pandas as pd
from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

_PRIMARY = colors.HexColor("#0F4C81")
_SECONDARY = colors.HexColor("#2E6EA6")
_ACCENT = colors.HexColor("#E89B2C")
_TEXT = colors.HexColor("#1F2A33")
_MUTED_TEXT = colors.HexColor("#5D6D7E")
_SOFT_BG = colors.HexColor("#EEF3F8")
_GRID = colors.HexColor("#D8E1EA")

_KPI_FIELDS: list[tuple[str, str, str]] = [
    ("sat_llegada_pct", "Satisfaccion de llegada (%)", "pct"),
    ("nps", "NPS", "num1"),
    ("csat_pct", "CSAT >= 4 (%)", "pct"),
    ("ces_promedio", "CES promedio", "num2"),
    ("inconsistencia_pct", "Inconsistencia (%)", "pct"),
]


def build_pdf_report(
    hotel_name: str,
    kpi_table: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    topic_df: pd.DataFrame,
    gap: dict,
    insights: list[str],
) -> bytes:
    """Build a professional Spanish report as PDF bytes using ReportLab."""
    hotel = (hotel_name or "").strip() or "Hotel sin nombre"
    kpis = _safe_df(kpi_table)
    sentiments = _safe_df(sentiment_df)
    topics = _safe_df(topic_df)
    gap_payload = gap if isinstance(gap, dict) else {}
    summary_insights = _sanitize_insights(insights)

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.4 * cm,
        title=f"Informe Integrado - {hotel}",
        author="Sistema de Analitica Hotelera",
    )

    styles = _build_styles()
    story: list[Any] = []

    story.extend(_build_cover(hotel, styles))
    story.append(PageBreak())

    story.append(Paragraph("2. Resumen Ejecutivo General", styles["h1"]))
    story.append(
        Paragraph(
            "Vision comparativa de desempeno entre reputacion web y operacion interna.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(_build_kpi_comparison_table(kpis))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Insights clave", styles["h2"]))
    for insight in summary_insights:
        story.append(Paragraph(f"- {insight}", styles["body"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Sentimiento comparado (WEB vs Encuestas)", styles["h2"]))
    story.append(_build_sentiment_chart(sentiments))
    story.append(Spacer(1, 14))
    story.append(Paragraph("Topicos mas frecuentes", styles["h2"]))
    story.append(_build_topic_chart(topics))
    story.append(PageBreak())

    story.append(Paragraph("3. Bloque Granular Reputacion Web", styles["h1"]))
    story.append(
        Paragraph(
            "Detalle de desempeno percibido en canales publicos y plataformas de resenas.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(_build_source_kpi_table(kpis, "WEB", "Reputacion WEB"))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Distribucion de sentimiento WEB", styles["h2"]))
    story.append(_build_distribution_table(_aggregate_sentiment(sentiments), "WEB", "sentiment"))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Topicos predominantes WEB", styles["h2"]))
    story.append(_build_distribution_table(_aggregate_topics(topics), "WEB", "topic"))
    story.append(PageBreak())

    story.append(Paragraph("4. Bloque Granular Operacion Interna", styles["h1"]))
    story.append(
        Paragraph(
            "Detalle de experiencia interna reportada por encuestas y retroalimentacion directa.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(_build_source_kpi_table(kpis, "SURVEY", "Operacion interna (Encuestas)"))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Distribucion de sentimiento Encuestas", styles["h2"]))
    story.append(_build_distribution_table(_aggregate_sentiment(sentiments), "SURVEY", "sentiment"))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Topicos predominantes Encuestas", styles["h2"]))
    story.append(_build_distribution_table(_aggregate_topics(topics), "SURVEY", "topic"))
    story.append(PageBreak())

    story.append(Paragraph("5. Diagnostico de Brechas y Recomendaciones", styles["h1"]))
    story.append(
        Paragraph(
            _safe_text(
                gap_payload.get("summary"),
                "No hay informacion suficiente para construir un diagnostico completo de brechas.",
            ),
            styles["body"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(_build_gap_table(gap_payload))
    story.append(Spacer(1, 10))
    story.append(Paragraph("4 recomendaciones estrategicas", styles["h2"]))
    for idx, rec in enumerate(_build_strategic_recommendations(gap_payload, kpis), start=1):
        story.append(Paragraph(f"{idx}. {rec}", styles["body"]))

    doc.build(
        story,
        onFirstPage=lambda canvas, page_doc: _draw_page_chrome(canvas, page_doc, hotel, True),
        onLaterPages=lambda canvas, page_doc: _draw_page_chrome(canvas, page_doc, hotel, False),
    )
    return buffer.getvalue()


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "cover_title",
            parent=base["Title"],
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
            fontSize=28,
            textColor=_PRIMARY,
            leading=34,
            spaceAfter=10,
        ),
        "cover_subtitle": ParagraphStyle(
            "cover_subtitle",
            parent=base["Heading2"],
            alignment=TA_CENTER,
            fontName="Helvetica",
            fontSize=14,
            textColor=_MUTED_TEXT,
            leading=18,
            spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            alignment=TA_LEFT,
            fontName="Helvetica-Bold",
            fontSize=16,
            textColor=_PRIMARY,
            leading=20,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            alignment=TA_LEFT,
            fontName="Helvetica-Bold",
            fontSize=12,
            textColor=_SECONDARY,
            leading=15,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            alignment=TA_LEFT,
            fontName="Helvetica",
            fontSize=10,
            textColor=_TEXT,
            leading=14,
            spaceAfter=3,
        ),
        "small": ParagraphStyle(
            "small",
            parent=base["BodyText"],
            alignment=TA_LEFT,
            fontName="Helvetica",
            fontSize=8.5,
            textColor=_MUTED_TEXT,
            leading=11,
        ),
    }


def _build_cover(hotel_name: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    generation_date = datetime.now().strftime("%d/%m/%Y %H:%M")
    card = Table(
        [
            [Paragraph("<b>Informe Integrado de Reputacion y Operacion</b>", styles["cover_subtitle"])],
            [Paragraph(hotel_name, styles["cover_title"])],
            [Paragraph(f"Fecha de emision: {generation_date}", styles["body"])],
        ],
        colWidths=[17.0 * cm],
    )
    card.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _SOFT_BG),
                ("BOX", (0, 0), (-1, -1), 1.2, _PRIMARY),
                ("LEFTPADDING", (0, 0), (-1, -1), 18),
                ("RIGHTPADDING", (0, 0), (-1, -1), 18),
                ("TOPPADDING", (0, 0), (-1, -1), 20),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 20),
            ]
        )
    )
    return [
        Spacer(1, 4.0 * cm),
        card,
        Spacer(1, 0.8 * cm),
        Paragraph(
            "Documento ejecutivo para descarga en Streamlit. Sintetiza KPI, sentimiento, topicos y acciones prioritarias.",
            styles["cover_subtitle"],
        ),
    ]


def _build_kpi_comparison_table(kpi_df: pd.DataFrame) -> Table:
    metrics = _kpi_by_source(kpi_df)
    web_metrics = metrics.get("WEB", {})
    survey_metrics = metrics.get("SURVEY", {})
    data = [["KPI", "Web", "Encuestas"]]
    for key, label, value_kind in _KPI_FIELDS:
        data.append(
            [
                label,
                _format_metric(web_metrics.get(key), value_kind),
                _format_metric(survey_metrics.get(key), value_kind),
            ]
        )
    table = Table(data, colWidths=[8.4 * cm, 4.2 * cm, 4.2 * cm], hAlign="LEFT")
    return _style_table(table, header_bg=_PRIMARY)


def _build_source_kpi_table(kpi_df: pd.DataFrame, source_type: str, title: str) -> Table:
    metrics = _kpi_by_source(kpi_df).get(source_type, {})
    data = [["Indicador", title]]
    for key, label, value_kind in _KPI_FIELDS:
        data.append([label, _format_metric(metrics.get(key), value_kind)])
    table = Table(data, colWidths=[8.8 * cm, 8.0 * cm], hAlign="LEFT")
    return _style_table(table, header_bg=_SECONDARY)


def _build_distribution_table(df: pd.DataFrame, source: str, kind: str) -> Table:
    source_df = df[df["source_type"] == source].copy() if not df.empty else pd.DataFrame()
    if kind == "sentiment":
        data = [["Sentimiento", "Volumen"]]
        if source_df.empty:
            data.append(["Sin datos disponibles", "0"])
        else:
            order = {"positivo": 0, "neutral": 1, "negativo": 2}
            source_df["_sort"] = source_df["sentiment"].map(lambda x: order.get(str(x).lower(), 99))
            source_df = source_df.sort_values(["_sort", "count"], ascending=[True, False])
            for _, row in source_df.iterrows():
                data.append([_safe_text(row.get("sentiment"), "N/D").capitalize(), str(int(_to_float(row.get("count"), 0.0)))])
    else:
        data = [["Topico", "Volumen"]]
        if source_df.empty:
            data.append(["Sin datos disponibles", "0"])
        else:
            source_df = source_df.sort_values("count", ascending=False).head(8)
            for _, row in source_df.iterrows():
                topic = _truncate(_safe_text(row.get("topic"), "N/D"), 48)
                data.append([topic, str(int(_to_float(row.get("count"), 0.0)))])

    table = Table(data, colWidths=[11.6 * cm, 5.2 * cm], hAlign="LEFT")
    return _style_table(table, header_bg=colors.HexColor("#526D82"))


def _build_gap_table(gap: dict[str, Any]) -> Table:
    web = gap.get("web", {}) if isinstance(gap.get("web"), dict) else {}
    survey = gap.get("survey", {}) if isinstance(gap.get("survey"), dict) else {}
    diffs = gap.get("differences", {}) if isinstance(gap.get("differences"), dict) else {}

    data = [
        ["Indicador de brecha", "WEB", "Encuestas"],
        ["Registros cualitativos", str(int(_to_float(web.get("total"), 0.0))), str(int(_to_float(survey.get("total"), 0.0)))],
        ["% sentimiento negativo", f"{_to_float(web.get('negative_pct'), 0.0):.1f}%", f"{_to_float(survey.get('negative_pct'), 0.0):.1f}%"],
        ["% sentimiento positivo", f"{_to_float(web.get('positive_pct'), 0.0):.1f}%", f"{_to_float(survey.get('positive_pct'), 0.0):.1f}%"],
        ["Topico dominante", _truncate(_safe_text(web.get("top_topic"), "N/D"), 35), _truncate(_safe_text(survey.get("top_topic"), "N/D"), 35)],
        ["Brecha negativa (pp)", f"{_to_float(diffs.get('negative_gap_pp'), 0.0):.1f}", "-"],
        ["Brecha positiva (pp)", f"{_to_float(diffs.get('positive_gap_pp'), 0.0):.1f}", "-"],
    ]
    table = Table(data, colWidths=[8.4 * cm, 4.2 * cm, 4.2 * cm], hAlign="LEFT")
    return _style_table(table, header_bg=_PRIMARY)


def _build_sentiment_chart(sentiment_df: pd.DataFrame) -> Drawing:
    grouped = _aggregate_sentiment(sentiment_df)
    if grouped.empty:
        return _empty_chart(520, 250, "Sin datos para graficar sentimiento.")

    sentiments = ["positivo", "neutral", "negativo"]
    preferred_sources = ["WEB", "SURVEY"]
    source_names: list[str] = []
    data: list[list[float]] = []

    for source in preferred_sources:
        counts = [
            float(
                grouped[
                    (grouped["source_type"] == source) & (grouped["sentiment"] == sentiment)
                ]["count"].sum()
            )
            for sentiment in sentiments
        ]
        if any(value > 0 for value in counts):
            source_names.append("Web" if source == "WEB" else "Encuestas")
            data.append(counts)

    if not data:
        fallback_sources = [value for value in grouped["source_type"].astype(str).unique() if value]
        for source in fallback_sources[:2]:
            counts = [
                float(
                    grouped[
                        (grouped["source_type"] == source)
                        & (grouped["sentiment"] == sentiment)
                    ]["count"].sum()
                )
                for sentiment in sentiments
            ]
            if any(value > 0 for value in counts):
                source_names.append(source)
                data.append(counts)

    if not data:
        return _empty_chart(520, 250, "No se encontraron valores de sentimiento validos.")

    drawing = Drawing(520, 250)
    drawing.add(Rect(0, 0, 520, 250, fillColor=colors.white, strokeColor=_GRID))
    drawing.add(
        String(
            16,
            228,
            "Distribucion de sentimiento",
            fontName="Helvetica-Bold",
            fontSize=11,
            fillColor=_TEXT,
        )
    )

    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 40
    chart.width = 360
    chart.height = 160
    chart.data = [tuple(values) for values in data]
    chart.categoryAxis.categoryNames = [item.capitalize() for item in sentiments]
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 8
    chart.valueAxis.forceZero = True
    max_val = max(max(series) for series in data)
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(4.0, max_val * 1.25)
    chart.valueAxis.valueStep = _calc_step(max_val)
    chart.barWidth = 16
    chart.barSpacing = 4
    chart.groupSpacing = 10
    palette = [colors.HexColor("#2D7DD2"), colors.HexColor("#2CA58D")]
    for idx, _ in enumerate(data):
        chart.bars[idx].fillColor = palette[idx % len(palette)]

    drawing.add(chart)

    legend_x = 420
    legend_y = 182
    for idx, label in enumerate(source_names):
        top = legend_y - (idx * 18)
        drawing.add(
            Rect(
                legend_x,
                top,
                10,
                10,
                fillColor=palette[idx % len(palette)],
                strokeColor=palette[idx % len(palette)],
            )
        )
        drawing.add(
            String(
                legend_x + 14,
                top + 1,
                label,
                fontName="Helvetica",
                fontSize=9,
                fillColor=_TEXT,
            )
        )
    return drawing


def _build_topic_chart(topic_df: pd.DataFrame) -> Drawing:
    grouped = _aggregate_topics(topic_df)
    if grouped.empty:
        return _empty_chart(520, 260, "Sin datos para graficar topicos.")

    top_topics = (
        grouped.groupby("topic", as_index=False)["count"]
        .sum()
        .sort_values("count", ascending=False)
        .head(6)
    )
    if top_topics.empty:
        return _empty_chart(520, 260, "No se encontraron topicos validos.")

    labels = [_truncate(_safe_text(item, "N/D"), 22) for item in top_topics["topic"].tolist()]
    values = [float(_to_float(value, 0.0)) for value in top_topics["count"].tolist()]
    labels = list(reversed(labels))
    values = list(reversed(values))

    drawing = Drawing(520, 260)
    drawing.add(Rect(0, 0, 520, 260, fillColor=colors.white, strokeColor=_GRID))
    drawing.add(
        String(
            16,
            238,
            "Topicos mas frecuentes (total consolidado)",
            fontName="Helvetica-Bold",
            fontSize=11,
            fillColor=_TEXT,
        )
    )

    chart = HorizontalBarChart()
    chart.x = 150
    chart.y = 36
    chart.width = 330
    chart.height = 170
    chart.data = [tuple(values)]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 8
    chart.valueAxis.forceZero = True
    max_val = max(values)
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(4.0, max_val * 1.25)
    chart.valueAxis.valueStep = _calc_step(max_val)
    chart.bars[0].fillColor = _ACCENT
    chart.barWidth = 10
    chart.groupSpacing = 5
    chart.barSpacing = 2

    drawing.add(chart)
    return drawing


def _aggregate_sentiment(sentiment_df: pd.DataFrame) -> pd.DataFrame:
    df = _safe_df(sentiment_df)
    if df.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "count"])

    source_col = _find_column(df, ["source_type", "source", "fuente", "origen", "canal"])
    sentiment_col = _find_column(df, ["sentiment", "sentimiento"])
    count_col = _find_column(df, ["count", "conteo", "total", "n"])
    if sentiment_col is None:
        return pd.DataFrame(columns=["source_type", "sentiment", "count"])

    work = df.copy()
    if source_col is None:
        work["_source_type"] = "GLOBAL"
        source_col = "_source_type"
    if count_col is None:
        work["_count"] = 1.0
        count_col = "_count"

    sentiment_map = {
        "positive": "positivo",
        "positivo": "positivo",
        "pos": "positivo",
        "neutral": "neutral",
        "neutro": "neutral",
        "negative": "negativo",
        "negativo": "negativo",
        "neg": "negativo",
    }

    work["source_type"] = work[source_col].map(_normalize_source)
    work["sentiment"] = (
        work[sentiment_col].astype(str).str.strip().str.lower().map(lambda x: sentiment_map.get(x, x))
    )
    work["count"] = pd.to_numeric(work[count_col], errors="coerce").fillna(0.0)
    work = work[work["sentiment"].astype(str).str.len() > 0]
    work = work[~work["sentiment"].isin(["nan", "none"])]
    if work.empty:
        return pd.DataFrame(columns=["source_type", "sentiment", "count"])

    grouped = (
        work.groupby(["source_type", "sentiment"], as_index=False)["count"]
        .sum()
        .sort_values(["source_type", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return grouped


def _aggregate_topics(topic_df: pd.DataFrame) -> pd.DataFrame:
    df = _safe_df(topic_df)
    if df.empty:
        return pd.DataFrame(columns=["source_type", "topic", "count"])

    source_col = _find_column(df, ["source_type", "source", "fuente", "origen", "canal"])
    topic_col = _find_column(df, ["topic", "topico", "tema"])
    count_col = _find_column(df, ["count", "conteo", "total", "n"])
    if topic_col is None:
        return pd.DataFrame(columns=["source_type", "topic", "count"])

    work = df.copy()
    if source_col is None:
        work["_source_type"] = "GLOBAL"
        source_col = "_source_type"
    if count_col is None:
        work["_count"] = 1.0
        count_col = "_count"

    work["source_type"] = work[source_col].map(_normalize_source)
    work["topic"] = work[topic_col].astype(str).str.strip()
    work["count"] = pd.to_numeric(work[count_col], errors="coerce").fillna(0.0)
    work = work[work["topic"].astype(str).str.len() > 0]
    work = work[~work["topic"].isin(["nan", "None", "none"])]
    if work.empty:
        return pd.DataFrame(columns=["source_type", "topic", "count"])

    grouped = (
        work.groupby(["source_type", "topic"], as_index=False)["count"]
        .sum()
        .sort_values(["source_type", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return grouped


def _kpi_by_source(kpi_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {"WEB": {}, "SURVEY": {}, "GLOBAL": {}}
    df = _safe_df(kpi_df)
    if df.empty:
        return output

    source_col = _find_column(df, ["source_type", "source", "fuente", "origen"])
    work = df.copy()
    if source_col is None:
        work = work.reset_index().rename(columns={"index": "source_type"})
        source_col = _find_column(work, ["source_type"])
        if source_col is None:
            return output

    for _, row in work.iterrows():
        source = _normalize_source(row.get(source_col))
        if source not in output:
            continue
        output[source] = {field: row.get(field) for field, _, _ in _KPI_FIELDS}
    return output


def _build_strategic_recommendations(gap: dict[str, Any], kpi_df: pd.DataFrame) -> list[str]:
    diffs = gap.get("differences", {}) if isinstance(gap.get("differences"), dict) else {}
    web = gap.get("web", {}) if isinstance(gap.get("web"), dict) else {}
    survey = gap.get("survey", {}) if isinstance(gap.get("survey"), dict) else {}
    kpi_by_source = _kpi_by_source(kpi_df)
    web_kpi = kpi_by_source.get("WEB", {})
    survey_kpi = kpi_by_source.get("SURVEY", {})

    recs: list[str] = []

    negative_gap = _to_float(diffs.get("negative_gap_pp"), 0.0)
    if negative_gap >= 5.0:
        recs.append(
            "Activar plan de recuperacion de reputacion digital en WEB: respuesta en menos de 24h y cierre de casos criticos."
        )
    elif negative_gap <= -5.0:
        recs.append(
            "Transferir practicas internas exitosas hacia canales WEB para homogeneizar la experiencia del cliente."
        )
    else:
        recs.append(
            "Mantener monitoreo semanal de sentimiento para evitar desviaciones entre WEB y Encuestas."
        )

    incons_web = _to_float(web_kpi.get("inconsistencia_pct"), 0.0)
    incons_survey = _to_float(survey_kpi.get("inconsistencia_pct"), 0.0)
    if max(incons_web, incons_survey) >= 8.0:
        recs.append(
            "Implementar control de consistencia entre score y texto en todos los canales para reducir sesgo de medicion."
        )
    else:
        recs.append(
            "Consolidar esquema de calidad de datos para sostener niveles bajos de inconsistencia."
        )

    web_topic = _safe_text(web.get("top_topic"), "")
    survey_topic = _safe_text(survey.get("top_topic"), "")
    if web_topic and survey_topic and web_topic.lower() != survey_topic.lower():
        recs.append(
            f"Disenar iniciativas separadas por topico dominante (WEB: {web_topic}; Encuestas: {survey_topic}) para atacar causas raiz."
        )
    else:
        recs.append(
            "Priorizar un programa transversal sobre el topico dominante para acelerar mejoras visibles al cliente."
        )

    csat_gap = _to_float(web_kpi.get("csat_pct"), 0.0) - _to_float(survey_kpi.get("csat_pct"), 0.0)
    if abs(csat_gap) >= 7.5:
        recs.append(
            "Definir meta trimestral de convergencia CSAT WEB vs Encuestas con tablero de seguimiento por area operativa."
        )
    else:
        recs.append(
            "Escalar una gobernanza VOC mensual con responsables de Operaciones, Marketing y Calidad para mejora continua."
        )

    while len(recs) < 4:
        recs.append(
            "Actualizar roadmap de experiencia con hitos, responsables y metricas de impacto en NPS/CSAT."
        )
    return recs[:4]


def _sanitize_insights(insights: list[str] | None) -> list[str]:
    cleaned = []
    for item in insights or []:
        value = _safe_text(item, "")
        if value:
            cleaned.append(value)
    if not cleaned:
        return [
            "No se recibieron insights adicionales; se recomienda validar tendencias por fuente.",
            "Mantener seguimiento semanal de KPIs para confirmar estabilidad operativa.",
            "Profundizar analisis cualitativo en comentarios de alto impacto.",
        ]
    return cleaned[:6]


def _style_table(table: Table, header_bg: colors.Color) -> Table:
    row_count = len(table._cellvalues)  # noqa: SLF001 - reportlab internal storage required here.
    style_ops: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9.5),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, _GRID),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for row in range(1, row_count):
        if row % 2 == 0:
            style_ops.append(("BACKGROUND", (0, row), (-1, row), _SOFT_BG))
    table.setStyle(TableStyle(style_ops))
    return table


def _draw_page_chrome(canvas: Any, doc: Any, hotel_name: str, first_page: bool) -> None:
    canvas.saveState()
    page_width, page_height = A4
    if first_page:
        canvas.setFillColor(_PRIMARY)
        canvas.rect(0, page_height - 1.1 * cm, page_width, 1.1 * cm, stroke=0, fill=1)
        canvas.setFillColor(_SOFT_BG)
        canvas.rect(0, 0, page_width, 0.65 * cm, stroke=0, fill=1)
    else:
        canvas.setStrokeColor(_GRID)
        canvas.line(doc.leftMargin, page_height - 0.8 * cm, page_width - doc.rightMargin, page_height - 0.8 * cm)

    canvas.setFillColor(_MUTED_TEXT)
    canvas.setFont("Helvetica", 8)
    timestamp = datetime.now().strftime("%d/%m/%Y %H:%M")
    footer_text = f"{hotel_name} | Informe integrado"
    canvas.drawString(doc.leftMargin, 0.45 * cm, footer_text)
    canvas.drawRightString(page_width - doc.rightMargin, 0.45 * cm, f"Pag. {canvas.getPageNumber()} | {timestamp}")
    canvas.restoreState()


def _empty_chart(width: int, height: int, message: str) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=_GRID))
    drawing.add(
        String(
            16,
            height / 2,
            message,
            fontName="Helvetica",
            fontSize=10,
            fillColor=_MUTED_TEXT,
        )
    )
    return drawing


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return str(lower_map[candidate.lower()])
    return None


def _safe_df(df: pd.DataFrame | None) -> pd.DataFrame:
    return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()


def _normalize_source(value: Any) -> str:
    source = _safe_text(value, "GLOBAL").upper()
    if source in {"WEB", "ONLINE", "DIGITAL", "REPUTACION_WEB"}:
        return "WEB"
    if source in {"SURVEY", "ENCUESTA", "ENCUESTAS", "INTERNA", "INTERNO"}:
        return "SURVEY"
    if source in {"", "NAN", "NONE"}:
        return "GLOBAL"
    return source


def _format_metric(value: Any, value_kind: str) -> str:
    number = _to_float(value, 0.0)
    if value_kind == "pct":
        return f"{number:.1f}%"
    if value_kind == "num2":
        return f"{number:.2f}"
    return f"{number:.1f}"


def _safe_text(value: Any, default: str) -> str:
    if value is None:
        return default
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return default
    return text


def _truncate(value: str, max_len: int) -> str:
    if len(value) <= max_len:
        return value
    if max_len <= 3:
        return value[:max_len]
    return value[: max_len - 3] + "..."


def _to_float(value: Any, default: float) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _calc_step(max_value: float) -> float:
    if max_value <= 5:
        return 1
    if max_value <= 20:
        return 2
    if max_value <= 50:
        return 5
    if max_value <= 100:
        return 10
    return 20
