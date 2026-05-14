"""Generación de informe PDF profesional con ReportLab."""

import io
import os
import tempfile
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

import plotly.graph_objects as go

import database as db
import kpis


def _create_styles():
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="CoverTitle",
        parent=styles["Title"],
        fontSize=28,
        leading=34,
        alignment=TA_CENTER,
        spaceAfter=20,
        textColor=colors.HexColor("#1a1a2e"),
    ))

    styles.add(ParagraphStyle(
        name="CoverSubtitle",
        parent=styles["Normal"],
        fontSize=16,
        leading=20,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#16213e"),
        spaceAfter=12,
    ))

    styles.add(ParagraphStyle(
        name="SectionHeader",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0f3460"),
        spaceBefore=20,
        spaceAfter=12,
    ))

    styles.add(ParagraphStyle(
        name="SubSection",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#16213e"),
        spaceBefore=14,
        spaceAfter=8,
    ))

    styles.add(ParagraphStyle(
        name="BodyText2",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    ))

    styles.add(ParagraphStyle(
        name="SmallNote",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        textColor=colors.grey,
        alignment=TA_CENTER,
    ))

    return styles


def _plotly_to_image(fig, width=500, height=300):
    img_bytes = fig.to_image(format="png", width=width, height=height, scale=2)
    buf = io.BytesIO(img_bytes)
    return buf


def _create_sentiment_chart(kpi_data, source_filter=None):
    if source_filter == "WEB":
        data = kpi_data.get("web_sentiment", {})
        title = "Distribución de Sentimiento - Reseñas Web"
    elif source_filter == "SURVEY":
        data = kpi_data.get("survey_sentiment", {})
        title = "Distribución de Sentimiento - Encuestas"
    else:
        data = kpi_data.get("sentiment_distribution", {})
        title = "Distribución de Sentimiento - General"

    color_map = {"Positivo": "#2ecc71", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
    labels = list(data.keys())
    values = list(data.values())
    chart_colors = [color_map.get(l, "#95a5a6") for l in labels]

    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values,
        marker=dict(colors=chart_colors),
        textinfo="label+percent",
        hole=0.4,
    )])
    fig.update_layout(
        title=title,
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
        showlegend=True,
    )
    return fig


def _create_topic_chart(kpi_data, source_filter=None):
    if source_filter == "WEB":
        data = kpi_data.get("web_topics", {})
        title = "Distribución de Tópicos - Reseñas Web"
    elif source_filter == "SURVEY":
        data = kpi_data.get("survey_topics", {})
        title = "Distribución de Tópicos - Encuestas"
    else:
        data = kpi_data.get("topic_distribution", {})
        title = "Distribución de Tópicos - General"

    labels = list(data.keys())
    values = list(data.values())

    fig = go.Figure(data=[go.Bar(
        x=labels, y=values,
        marker_color="#3498db",
    )])
    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis_title="Tópico",
        yaxis_title="Cantidad",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def _create_temporal_chart():
    df = db.get_analysis_dataframe()
    if df.empty:
        return None

    df["date"] = pd.to_datetime(df["date"])
    grouped = df.groupby([pd.Grouper(key="date", freq="W"), "source_type"]).size().reset_index(name="count")

    fig = go.Figure()
    for src in ["WEB", "SURVEY"]:
        src_data = grouped[grouped["source_type"] == src]
        fig.add_trace(go.Scatter(
            x=src_data["date"], y=src_data["count"],
            mode="lines+markers",
            name="Reseñas Web" if src == "WEB" else "Encuestas",
            line=dict(width=2),
        ))

    fig.update_layout(
        title="Evolución Temporal del Volumen de Feedback",
        template="plotly_white",
        xaxis_title="Fecha",
        yaxis_title="Cantidad de Registros",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def _build_kpi_table(kpi_data, sat_llegada, nps_csv, csat_csv, styles):
    nps_display = nps_csv if nps_csv is not None else (kpi_data["nps"] if kpi_data["nps"] is not None else "N/A")
    csat_display = csat_csv if csat_csv is not None else (kpi_data["csat"] if kpi_data["csat"] is not None else "N/A")
    ces_display = kpi_data["ces"] if kpi_data["ces"] is not None else "N/A"
    llegada_display = sat_llegada if sat_llegada is not None else "N/A"

    data = [
        ["KPI", "Valor", "Fuente"],
        ["NPS (Net Promoter Score)", f"{nps_display}", "Encuestas"],
        ["CSAT (Satisfacción del Cliente)", f"{csat_display}%", "Encuestas"],
        ["CES (Esfuerzo del Cliente)", f"{ces_display}", "Todas"],
        ["Sat. Llegada", f"{llegada_display}%", "Encuestas"],
        ["Tasa de Inconsistencias", f"{kpi_data['inconsistency_rate']}%", "Todas"],
        ["Total Registros Analizados", f"{kpi_data['total_registros']}", "Todas"],
    ]

    table = Table(data, colWidths=[3.5 * inch, 1.5 * inch, 1.5 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3460")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 11),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8f9fa"), colors.white]),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return table


def _build_gap_table(gaps, styles):
    data = [["Tópico", "% Neg. Web", "% Neg. Encuestas", "Brecha", "Vol. Web", "Vol. Enc."]]

    for topic, info in gaps.items():
        data.append([
            topic,
            f"{info['web_negative_pct']}%",
            f"{info['survey_negative_pct']}%",
            f"{info['gap']:+.1f}%",
            str(info["web_count"]),
            str(info["survey_count"]),
        ])

    table = Table(data, colWidths=[1.6 * inch, 1.0 * inch, 1.2 * inch, 0.9 * inch, 0.8 * inch, 0.8 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16213e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8f9fa"), colors.white]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def _generate_recommendations(kpi_data, gaps):
    recs = []

    sorted_gaps = sorted(gaps.items(), key=lambda x: abs(x[1]["gap"]), reverse=True)

    if sorted_gaps and abs(sorted_gaps[0][1]["gap"]) > 10:
        topic = sorted_gaps[0][0]
        gap_val = sorted_gaps[0][1]["gap"]
        if gap_val > 0:
            recs.append(
                f"1. <b>Priorizar {topic} en canales públicos:</b> La brecha de {gap_val:+.1f}% indica que "
                f"los huéspedes expresan más insatisfacción sobre {topic} en plataformas web que en encuestas internas. "
                f"Se recomienda implementar un plan de acción inmediato para mejorar la percepción pública en este aspecto."
            )
        else:
            recs.append(
                f"1. <b>Investigar percepción interna de {topic}:</b> La brecha de {gap_val:+.1f}% sugiere que "
                f"las encuestas internas detectan más negatividad que las reseñas públicas. "
                f"Revisar los procesos internos asociados a {topic}."
            )

    if kpi_data["inconsistency_rate"] > 10:
        recs.append(
            f"2. <b>Revisar inconsistencias en feedback ({kpi_data['inconsistency_rate']}%):</b> "
            f"Un porcentaje significativo de registros muestra contradicción entre la calificación numérica "
            f"y el sentimiento del texto. Se recomienda revisar estos casos para identificar posibles "
            f"problemas en la recolección de datos o patrones de comportamiento inusuales."
        )

    sentiment = kpi_data.get("sentiment_distribution", {})
    neg_count = sentiment.get("Negativo", 0)
    total = sum(sentiment.values()) if sentiment else 1
    neg_pct = (neg_count / total) * 100 if total > 0 else 0
    if neg_pct > 30:
        recs.append(
            f"3. <b>Plan de recuperación de satisfacción:</b> El {neg_pct:.0f}% de sentimiento negativo "
            f"indica una tendencia preocupante. Se recomienda implementar un programa de seguimiento "
            f"post-estancia y capacitación del personal en las áreas más mencionadas."
        )

    topics = kpi_data.get("topic_distribution", {})
    if topics:
        top_topic = max(topics, key=topics.get)
        recs.append(
            f"4. <b>Foco estratégico en '{top_topic}':</b> Es el tópico más mencionado con {topics[top_topic]} "
            f"menciones. Se recomienda establecer indicadores de gestión específicos para este aspecto "
            f"y realizar auditorías periódicas para asegurar la mejora continua."
        )

    while len(recs) < 4:
        idx = len(recs) + 1
        recs.append(
            f"{idx}. <b>Monitoreo continuo:</b> Implementar un ciclo de revisión mensual del feedback "
            f"para detectar tendencias emergentes y actuar proactivamente ante cambios en la percepción."
        )

    return recs[:4]


def generate_pdf(hotel_name: str, survey_csv_path: str = None) -> bytes:
    import pandas as pd

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=1 * inch,
        leftMargin=1 * inch,
        topMargin=1 * inch,
        bottomMargin=1 * inch,
    )

    styles = _create_styles()
    elements = []

    # === PORTADA ===
    elements.append(Spacer(1, 2 * inch))
    elements.append(HRFlowable(width="80%", thickness=2, color=colors.HexColor("#0f3460")))
    elements.append(Spacer(1, 20))
    elements.append(Paragraph("Informe de Análisis de Feedback Hotelero", styles["CoverTitle"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(hotel_name, styles["CoverSubtitle"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(
        f"Fecha de generación: {datetime.now().strftime('%d de %B de %Y')}",
        styles["CoverSubtitle"],
    ))
    elements.append(Spacer(1, 20))
    elements.append(HRFlowable(width="80%", thickness=2, color=colors.HexColor("#0f3460")))
    elements.append(Spacer(1, 1 * inch))
    elements.append(Paragraph(
        "Análisis integral de reputación web y operación interna mediante procesamiento de lenguaje natural.",
        styles["BodyText2"],
    ))
    elements.append(Spacer(1, 20))
    elements.append(Paragraph("Generado automáticamente por el Sistema de Análisis de Feedback Hotelero", styles["SmallNote"]))
    elements.append(PageBreak())

    # === DATOS ===
    kpi_data = kpis.compute_kpis()
    gaps = kpis.get_gap_analysis()

    sat_llegada = None
    nps_csv = None
    csat_csv = None
    if survey_csv_path and os.path.exists(survey_csv_path):
        sat_llegada = kpis.compute_sat_llegada(survey_csv_path)
        nps_csv = kpis.compute_nps_from_csv(survey_csv_path)
        csat_csv = kpis.compute_csat_from_csv(survey_csv_path)

    # === RESUMEN EJECUTIVO ===
    elements.append(Paragraph("1. Resumen Ejecutivo General", styles["SectionHeader"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(
        f"Este informe analiza un total de <b>{kpi_data['total_registros']}</b> registros de feedback, "
        f"compuestos por <b>{kpi_data['registros_web']}</b> reseñas web y "
        f"<b>{kpi_data['registros_survey']}</b> respuestas de encuestas internas.",
        styles["BodyText2"],
    ))
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("Tabla Comparativa de KPIs", styles["SubSection"]))
    kpi_table = _build_kpi_table(kpi_data, sat_llegada, nps_csv, csat_csv, styles)
    elements.append(kpi_table)
    elements.append(Spacer(1, 15))

    # Gráfica de sentimiento general
    try:
        fig_sent = _create_sentiment_chart(kpi_data)
        img_buf = _plotly_to_image(fig_sent)
        elements.append(Image(img_buf, width=5 * inch, height=3 * inch))
        elements.append(Spacer(1, 10))
    except Exception:
        elements.append(Paragraph("(Gráfica de sentimiento no disponible)", styles["BodyText2"]))

    elements.append(PageBreak())

    # === BLOQUE REPUTACIÓN WEB ===
    elements.append(Paragraph("2. Bloque Granular - Reputación Web", styles["SectionHeader"]))
    elements.append(Spacer(1, 10))

    web_total = kpi_data["registros_web"]
    web_sent = kpi_data.get("web_sentiment", {})
    web_pos = web_sent.get("Positivo", 0)
    web_neg = web_sent.get("Negativo", 0)
    web_neu = web_sent.get("Neutral", 0)

    elements.append(Paragraph(
        f"Se analizaron <b>{web_total}</b> reseñas web. "
        f"Distribución de sentimiento: <b>{web_pos}</b> positivas, <b>{web_neu}</b> neutrales, <b>{web_neg}</b> negativas.",
        styles["BodyText2"],
    ))
    elements.append(Spacer(1, 10))

    try:
        fig_web_sent = _create_sentiment_chart(kpi_data, "WEB")
        img_buf = _plotly_to_image(fig_web_sent)
        elements.append(Image(img_buf, width=5 * inch, height=3 * inch))
        elements.append(Spacer(1, 10))
    except Exception:
        pass

    try:
        fig_web_topic = _create_topic_chart(kpi_data, "WEB")
        img_buf = _plotly_to_image(fig_web_topic)
        elements.append(Image(img_buf, width=5 * inch, height=3 * inch))
        elements.append(Spacer(1, 10))
    except Exception:
        pass

    if web_sent:
        top_sentiment = max(web_sent, key=web_sent.get)
        elements.append(Paragraph(
            f"<b>Insight:</b> El sentimiento predominante en reseñas web es <b>{top_sentiment}</b>. "
            f"Esto refleja la percepción pública del hotel en plataformas de terceros.",
            styles["BodyText2"],
        ))

    elements.append(PageBreak())

    # === BLOQUE OPERACIÓN INTERNA ===
    elements.append(Paragraph("3. Bloque Granular - Operación Interna (Encuestas)", styles["SectionHeader"]))
    elements.append(Spacer(1, 10))

    survey_total = kpi_data["registros_survey"]
    survey_sent = kpi_data.get("survey_sentiment", {})
    survey_pos = survey_sent.get("Positivo", 0)
    survey_neg = survey_sent.get("Negativo", 0)
    survey_neu = survey_sent.get("Neutral", 0)

    elements.append(Paragraph(
        f"Se analizaron <b>{survey_total}</b> encuestas internas. "
        f"Distribución: <b>{survey_pos}</b> positivas, <b>{survey_neu}</b> neutrales, <b>{survey_neg}</b> negativas.",
        styles["BodyText2"],
    ))
    elements.append(Spacer(1, 10))

    try:
        fig_survey_sent = _create_sentiment_chart(kpi_data, "SURVEY")
        img_buf = _plotly_to_image(fig_survey_sent)
        elements.append(Image(img_buf, width=5 * inch, height=3 * inch))
        elements.append(Spacer(1, 10))
    except Exception:
        pass

    try:
        fig_survey_topic = _create_topic_chart(kpi_data, "SURVEY")
        img_buf = _plotly_to_image(fig_survey_topic)
        elements.append(Image(img_buf, width=5 * inch, height=3 * inch))
        elements.append(Spacer(1, 10))
    except Exception:
        pass

    if survey_sent:
        top_sentiment = max(survey_sent, key=survey_sent.get)
        elements.append(Paragraph(
            f"<b>Insight:</b> El sentimiento predominante en encuestas internas es <b>{top_sentiment}</b>. "
            f"Las encuestas reflejan la experiencia directa reportada por los huéspedes al hotel.",
            styles["BodyText2"],
        ))

    elements.append(PageBreak())

    # === EVOLUCIÓN TEMPORAL ===
    elements.append(Paragraph("4. Evolución Temporal", styles["SectionHeader"]))
    elements.append(Spacer(1, 10))

    try:
        fig_temporal = _create_temporal_chart()
        if fig_temporal:
            img_buf = _plotly_to_image(fig_temporal, width=550, height=300)
            elements.append(Image(img_buf, width=5.5 * inch, height=3 * inch))
            elements.append(Spacer(1, 10))
    except Exception:
        elements.append(Paragraph("(Gráfica temporal no disponible)", styles["BodyText2"]))

    elements.append(PageBreak())

    # === GAP ANALYSIS Y RECOMENDACIONES ===
    elements.append(Paragraph("5. Diagnóstico de Brechas y Recomendaciones", styles["SectionHeader"]))
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("Análisis de Brechas (Gap Analysis)", styles["SubSection"]))
    elements.append(Paragraph(
        "La siguiente tabla compara el porcentaje de sentimiento negativo entre reseñas web y encuestas "
        "internas por cada tópico. Una brecha positiva indica mayor negatividad en canales públicos.",
        styles["BodyText2"],
    ))
    elements.append(Spacer(1, 8))

    if gaps:
        gap_table = _build_gap_table(gaps, styles)
        elements.append(gap_table)
    elements.append(Spacer(1, 15))

    elements.append(Paragraph("Recomendaciones Estratégicas", styles["SubSection"]))
    elements.append(Spacer(1, 8))

    recommendations = _generate_recommendations(kpi_data, gaps)
    for rec in recommendations:
        elements.append(Paragraph(rec, styles["BodyText2"]))
        elements.append(Spacer(1, 8))

    # === INSIGHTS AUTOMÁTICOS ===
    elements.append(Spacer(1, 15))
    elements.append(Paragraph("Conclusiones Comparativas", styles["SubSection"]))

    web_sentiment_summary = kpi_data.get("web_sentiment", {})
    survey_sentiment_summary = kpi_data.get("survey_sentiment", {})

    web_pos_pct = (web_sentiment_summary.get("Positivo", 0) / max(kpi_data["registros_web"], 1)) * 100
    survey_pos_pct = (survey_sentiment_summary.get("Positivo", 0) / max(kpi_data["registros_survey"], 1)) * 100

    if abs(web_pos_pct - survey_pos_pct) > 15:
        if web_pos_pct > survey_pos_pct:
            conclusion = (
                "La percepción pública (web) es significativamente más positiva que la reportada en "
                "encuestas internas. Esto puede indicar que los huéspedes que dejan reseñas públicas "
                "tienden a ser los más satisfechos, o que las encuestas capturan problemas que no "
                "se mencionan públicamente."
            )
        else:
            conclusion = (
                "Las encuestas internas muestran una percepción más positiva que las reseñas web. "
                "Esto sugiere que la experiencia directa es mejor de lo que reflejan las plataformas "
                "públicas, posiblemente por sesgo de reseñas negativas en web."
            )
    else:
        conclusion = (
            "La percepción entre reseñas web y encuestas internas es relativamente consistente. "
            "Esto indica que la experiencia reportada por los huéspedes se alinea tanto en "
            "canales públicos como privados."
        )

    elements.append(Paragraph(conclusion, styles["BodyText2"]))

    # Build PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()
