"""Generación del reporte PDF profesional con ReportLab y gráficas Plotly."""

import io
import tempfile
import pandas as pd
import plotly.graph_objects as go
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image,
)

import kpis

PRIMARY_COLOR = HexColor("#1a3a5c")
ACCENT_COLOR = HexColor("#2980b9")
LIGHT_BG = HexColor("#ecf0f1")
WHITE = HexColor("#ffffff")
DARK_TEXT = HexColor("#2c3e50")
GREEN = HexColor("#27ae60")
RED = HexColor("#e74c3c")
GRAY = HexColor("#95a5a6")


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle(
        "CoverTitle", parent=ss["Title"], fontSize=28, textColor=PRIMARY_COLOR,
        spaceAfter=12, alignment=TA_CENTER,
    ))
    ss.add(ParagraphStyle(
        "CoverSubtitle", parent=ss["Normal"], fontSize=14, textColor=ACCENT_COLOR,
        alignment=TA_CENTER, spaceAfter=6,
    ))
    ss.add(ParagraphStyle(
        "SectionTitle", parent=ss["Heading1"], fontSize=16, textColor=PRIMARY_COLOR,
        spaceBefore=18, spaceAfter=10, borderWidth=1, borderColor=ACCENT_COLOR,
        borderPadding=4,
    ))
    ss.add(ParagraphStyle(
        "SubSection", parent=ss["Heading2"], fontSize=13, textColor=ACCENT_COLOR,
        spaceBefore=12, spaceAfter=6,
    ))
    ss.add(ParagraphStyle(
        "BodyText2", parent=ss["Normal"], fontSize=10, textColor=DARK_TEXT,
        alignment=TA_JUSTIFY, spaceAfter=6, leading=14,
    ))
    return ss


def _fig_to_image(fig: go.Figure, width: int = 550, height: int = 320) -> Image:
    img_bytes = fig.to_image(format="png", width=width, height=height, scale=2)
    buf = io.BytesIO(img_bytes)
    img = Image(buf, width=width * 0.72, height=height * 0.72)
    return img


def _make_sentiment_chart(df: pd.DataFrame) -> go.Figure | None:
    dist = kpis.sentiment_distribution(df)
    if dist.empty:
        return None
    fig = go.Figure()
    for st in ["WEB", "SURVEY"]:
        sub = dist[dist["source_type"] == st]
        if sub.empty:
            continue
        label = "Reseñas Web" if st == "WEB" else "Encuestas"
        fig.add_trace(go.Bar(
            x=sub["sentiment"], y=sub["count"], name=label,
            marker_color="#2980b9" if st == "WEB" else "#27ae60",
        ))
    fig.update_layout(
        title="Distribución de Sentimiento por Fuente",
        template="plotly_white", barmode="group",
        xaxis_title="Sentimiento", yaxis_title="Cantidad",
        font=dict(size=11),
    )
    return fig


def _make_topic_chart(df: pd.DataFrame) -> go.Figure | None:
    dist = kpis.topic_distribution(df)
    if dist.empty:
        return None
    fig = go.Figure()
    for st in ["WEB", "SURVEY"]:
        sub = dist[dist["source_type"] == st]
        if sub.empty:
            continue
        label = "Reseñas Web" if st == "WEB" else "Encuestas"
        fig.add_trace(go.Bar(
            x=sub["topic"], y=sub["count"], name=label,
            marker_color="#2980b9" if st == "WEB" else "#27ae60",
        ))
    fig.update_layout(
        title="Distribución de Tópicos por Fuente",
        template="plotly_white", barmode="group",
        xaxis_title="Tópico", yaxis_title="Cantidad",
        font=dict(size=11),
    )
    return fig


def _make_temporal_chart(df: pd.DataFrame) -> go.Figure | None:
    vol = kpis.temporal_volume(df)
    if vol.empty:
        return None
    fig = go.Figure()
    for st in ["WEB", "SURVEY"]:
        sub = vol[vol["source_type"] == st]
        if sub.empty:
            continue
        label = "Reseñas Web" if st == "WEB" else "Encuestas"
        fig.add_trace(go.Scatter(
            x=sub["month"], y=sub["count"], mode="lines+markers", name=label,
            line=dict(color="#2980b9" if st == "WEB" else "#27ae60", width=2),
        ))
    fig.update_layout(
        title="Evolución Temporal del Volumen de Feedback",
        template="plotly_white",
        xaxis_title="Mes", yaxis_title="Cantidad",
        font=dict(size=11),
    )
    return fig


def _kpi_table(df: pd.DataFrame, arrival_data: pd.Series | None) -> Table:
    nps = kpis.calc_nps(df)
    csat = kpis.calc_csat(df)
    ces = kpis.calc_ces(df)
    arrival = kpis.calc_arrival_satisfaction(df, arrival_data)
    incon = kpis.calc_inconsistency_rate(df)

    data = [
        ["KPI", "Valor", "Interpretación"],
        ["NPS (Encuestas)", f"{nps}" if nps is not None else "N/A",
         "Promotores - Detractores"],
        ["CSAT (General)", f"{csat}%" if csat is not None else "N/A",
         "% satisfechos (>= 4)"],
        ["CES (Web)", f"{ces}" if ces is not None else "N/A",
         "Promedio calificación web"],
        ["Sat. Llegada", f"{arrival}%" if arrival is not None else "N/A",
         "% satisfechos check-in (>= 4)"],
        ["Tasa Inconsistencias", f"{incon}%" if incon is not None else "N/A",
         "Discrepancias rating/sentimiento"],
    ]

    t = Table(data, colWidths=[2.2 * inch, 1.3 * inch, 3.0 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _gap_table(df: pd.DataFrame) -> Table:
    sent = kpis.sentiment_by_source(df)
    web = sent.get("WEB", {})
    survey = sent.get("SURVEY", {})

    data = [["Sentimiento", "Reseñas Web", "Encuestas", "Brecha (pp)"]]
    for s in ["Positivo", "Neutral", "Negativo"]:
        w = web.get(s, 0)
        sv = survey.get(s, 0)
        gap = round(w - sv, 1)
        data.append([s, f"{w}%", f"{sv}%", f"{gap:+.1f}"])

    t = Table(data, colWidths=[1.8 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _generate_recommendations(df: pd.DataFrame) -> list[str]:
    topics = kpis.topic_by_source(df)
    sent = kpis.sentiment_by_source(df)
    recommendations = []

    all_topics = {}
    for src in ["WEB", "SURVEY"]:
        for topic, pct in topics.get(src, {}).items():
            all_topics[topic] = all_topics.get(topic, 0) + pct

    if all_topics:
        sorted_topics = sorted(all_topics.items(), key=lambda x: x[1], reverse=True)
        top_topic = sorted_topics[0][0]
        recommendations.append(
            f"1. Priorizar mejoras en '{top_topic}': Es el tópico más mencionado en el feedback "
            f"global. Se recomienda realizar una auditoría operativa específica y establecer "
            f"indicadores de seguimiento mensual."
        )

    web_neg = sent.get("WEB", {}).get("Negativo", 0)
    survey_neg = sent.get("SURVEY", {}).get("Negativo", 0)
    if web_neg > survey_neg and web_neg > 0:
        recommendations.append(
            "2. Gestión de reputación online: El sentimiento negativo es mayor en plataformas "
            "públicas que en encuestas internas. Implementar un protocolo de respuesta a reseñas "
            "negativas en un plazo máximo de 24 horas."
        )
    elif survey_neg > web_neg and survey_neg > 0:
        recommendations.append(
            "2. Fortalecer canales internos de feedback: Las encuestas internas revelan mayor "
            "insatisfacción que las reseñas públicas. Revisar protocolos de atención y capacitar "
            "al personal en puntos críticos identificados."
        )
    else:
        recommendations.append(
            "2. Monitoreo continuo: Mantener el seguimiento periódico de ambas fuentes para "
            "detectar cambios de tendencia de forma temprana."
        )

    incon = kpis.calc_inconsistency_rate(df)
    if incon is not None and incon > 5:
        recommendations.append(
            f"3. Investigar inconsistencias ({incon:.1f}%): Un porcentaje relevante de registros "
            f"muestra discrepancia entre la calificación numérica y el sentimiento del texto. "
            f"Esto puede indicar problemas en la escala de medición o expectativas no alineadas."
        )
    else:
        recommendations.append(
            "3. Validación de métricas: Las bajas inconsistencias indican coherencia entre "
            "calificaciones y comentarios. Mantener la calibración actual del instrumento de medición."
        )

    recommendations.append(
        "4. Plan de acción trimestral: Establecer revisiones trimestrales del feedback unificado "
        "(web + encuestas) con responsables por área. Vincular los KPIs de satisfacción con "
        "objetivos de desempeño del personal."
    )

    return recommendations


def generate_pdf(hotel_name: str, df: pd.DataFrame, arrival_data: pd.Series | None = None) -> bytes:
    """Genera el PDF completo y retorna los bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=1.5 * cm, rightMargin=1.5 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
    )
    ss = _styles()
    story = []

    # --- PORTADA ---
    story.append(Spacer(1, 2.5 * inch))
    story.append(Paragraph("Informe de Análisis de Feedback", ss["CoverTitle"]))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(hotel_name, ss["CoverSubtitle"]))
    story.append(Spacer(1, 0.3 * inch))

    from datetime import datetime
    story.append(Paragraph(
        f"Generado: {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        ss["CoverSubtitle"],
    ))
    story.append(Spacer(1, 0.2 * inch))

    processed = df[df["status"] == "SUCCESS"]
    total_web = len(processed[processed["source_type"] == "WEB"])
    total_survey = len(processed[processed["source_type"] == "SURVEY"])
    story.append(Paragraph(
        f"Registros analizados: {len(processed)} ({total_web} reseñas web, {total_survey} encuestas)",
        ss["CoverSubtitle"],
    ))
    story.append(PageBreak())

    # --- RESUMEN EJECUTIVO ---
    story.append(Paragraph("1. Resumen Ejecutivo General", ss["SectionTitle"]))
    story.append(Paragraph(
        "A continuación se presenta la tabla comparativa de KPIs calculados a partir "
        "del corpus unificado de feedback (reseñas web y encuestas internas).",
        ss["BodyText2"],
    ))
    story.append(Spacer(1, 0.2 * inch))
    story.append(_kpi_table(df, arrival_data))
    story.append(Spacer(1, 0.3 * inch))

    # --- BLOQUE WEB ---
    story.append(Paragraph("2. Bloque Granular — Reputación Web", ss["SectionTitle"]))
    story.append(Paragraph(
        "Análisis de tópicos y sentimientos de las reseñas públicas en plataformas web.",
        ss["BodyText2"],
    ))

    web_df = processed[processed["source_type"] == "WEB"]
    if not web_df.empty:
        web_sent = web_df["sentiment"].value_counts()
        for s in ["Positivo", "Neutral", "Negativo"]:
            cnt = web_sent.get(s, 0)
            pct = round(cnt / len(web_df) * 100, 1) if len(web_df) > 0 else 0
            story.append(Paragraph(f"• {s}: {cnt} ({pct}%)", ss["BodyText2"]))

        web_topics = web_df["topic"].value_counts()
        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph("Tópicos más mencionados (Web):", ss["SubSection"]))
        for t, cnt in web_topics.head(5).items():
            story.append(Paragraph(f"• {t}: {cnt} menciones", ss["BodyText2"]))

    story.append(Spacer(1, 0.3 * inch))

    # --- BLOQUE ENCUESTAS ---
    story.append(Paragraph("3. Bloque Granular — Operación Interna", ss["SectionTitle"]))
    story.append(Paragraph(
        "Análisis cualitativo de las encuestas privadas de satisfacción.",
        ss["BodyText2"],
    ))

    survey_df = processed[processed["source_type"] == "SURVEY"]
    if not survey_df.empty:
        survey_sent = survey_df["sentiment"].value_counts()
        for s in ["Positivo", "Neutral", "Negativo"]:
            cnt = survey_sent.get(s, 0)
            pct = round(cnt / len(survey_df) * 100, 1) if len(survey_df) > 0 else 0
            story.append(Paragraph(f"• {s}: {cnt} ({pct}%)", ss["BodyText2"]))

        survey_topics = survey_df["topic"].value_counts()
        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph("Tópicos más mencionados (Encuestas):", ss["SubSection"]))
        for t, cnt in survey_topics.head(5).items():
            story.append(Paragraph(f"• {t}: {cnt} menciones", ss["BodyText2"]))

    story.append(Spacer(1, 0.3 * inch))

    # --- GRÁFICAS ---
    story.append(Paragraph("Visualizaciones", ss["SectionTitle"]))

    sent_fig = _make_sentiment_chart(df)
    if sent_fig:
        story.append(_fig_to_image(sent_fig))
        story.append(Spacer(1, 0.3 * inch))

    topic_fig = _make_topic_chart(df)
    if topic_fig:
        story.append(_fig_to_image(topic_fig))
        story.append(Spacer(1, 0.3 * inch))

    temporal_fig = _make_temporal_chart(df)
    if temporal_fig:
        story.append(PageBreak())
        story.append(_fig_to_image(temporal_fig))
        story.append(Spacer(1, 0.3 * inch))

    # --- GAP ANALYSIS ---
    story.append(PageBreak())
    story.append(Paragraph("4. Diagnóstico de Brechas (Gap Analysis)", ss["SectionTitle"]))
    story.append(Paragraph(
        "Comparación de sentimientos entre reseñas web públicas y encuestas internas.",
        ss["BodyText2"],
    ))
    story.append(Spacer(1, 0.15 * inch))
    story.append(_gap_table(df))
    story.append(Spacer(1, 0.3 * inch))

    # Insights
    story.append(Paragraph("Insights Automáticos", ss["SubSection"]))
    insights = kpis.generate_insights(df)
    for ins in insights:
        story.append(Paragraph(f"• {ins}", ss["BodyText2"]))
    story.append(Spacer(1, 0.3 * inch))

    # --- RECOMENDACIONES ---
    story.append(Paragraph("5. Recomendaciones Estratégicas", ss["SectionTitle"]))
    recs = _generate_recommendations(df)
    for rec in recs:
        story.append(Paragraph(rec, ss["BodyText2"]))
        story.append(Spacer(1, 0.1 * inch))

    # BUILD
    doc.build(story)
    return buf.getvalue()
