import os
import io
import tempfile
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from kpi_calculator import (
    get_processed_dataframe, get_all_kpis, get_sentiment_distribution,
    get_topic_distribution, get_gap_analysis
)


def create_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle",
        fontSize=28,
        leading=34,
        alignment=TA_CENTER,
        spaceAfter=20,
        textColor=colors.HexColor("#1a1a2e"),
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="CoverSubtitle",
        fontSize=14,
        leading=18,
        alignment=TA_CENTER,
        spaceAfter=10,
        textColor=colors.HexColor("#16213e"),
        fontName="Helvetica",
    ))
    styles.add(ParagraphStyle(
        name="SectionTitle",
        fontSize=16,
        leading=20,
        spaceBefore=20,
        spaceAfter=10,
        textColor=colors.HexColor("#0f3460"),
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="SubSection",
        fontSize=12,
        leading=16,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#16213e"),
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="BodyText2",
        fontSize=10,
        leading=14,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
        fontName="Helvetica",
    ))
    styles.add(ParagraphStyle(
        name="SmallNote",
        fontSize=8,
        leading=10,
        alignment=TA_CENTER,
        textColor=colors.grey,
        fontName="Helvetica-Oblique",
    ))
    return styles


def fig_to_image(fig, width=450, height=300):
    img_bytes = fig.to_image(format="png", width=width, height=height, scale=2)
    img_buffer = io.BytesIO(img_bytes)
    return Image(img_buffer, width=width * 0.75, height=height * 0.75)


def build_cover(hotel_name, styles):
    elements = []
    elements.append(Spacer(1, 2 * inch))
    elements.append(Paragraph("INFORME DE ANÁLISIS", styles["CoverTitle"]))
    elements.append(Paragraph("FEEDBACK HOTELERO", styles["CoverTitle"]))
    elements.append(Spacer(1, 0.5 * inch))
    elements.append(HRFlowable(width="60%", thickness=2, color=colors.HexColor("#0f3460")))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph(hotel_name, styles["CoverSubtitle"]))
    elements.append(Spacer(1, 0.2 * inch))
    fecha = datetime.now().strftime("%d de %B de %Y")
    elements.append(Paragraph(f"Fecha de generación: {fecha}", styles["CoverSubtitle"]))
    elements.append(Spacer(1, 0.2 * inch))
    elements.append(Paragraph("Generado automáticamente por el Sistema de Análisis de Feedback Hotelero", styles["SmallNote"]))
    elements.append(PageBreak())
    return elements


def build_executive_summary(kpis, styles):
    elements = []
    elements.append(Paragraph("1. Resumen Ejecutivo General", styles["SectionTitle"]))
    elements.append(Paragraph(
        "Este informe presenta un análisis integral del feedback recibido por el hotel, "
        "combinando reseñas web públicas y encuestas internas. A continuación se muestra "
        "una tabla comparativa de los principales indicadores de rendimiento.",
        styles["BodyText2"]
    ))
    elements.append(Spacer(1, 0.2 * inch))

    web = kpis.get("web", {})
    survey = kpis.get("survey", {})
    general = kpis.get("general", {})

    data = [
        ["Indicador", "Reseñas Web", "Encuestas Internas"],
        ["Total Registros", str(general.get("registros_web", 0)), str(general.get("registros_encuestas", 0))],
        ["CSAT (%)", f"{web.get('csat', 0):.1f}%", f"{survey.get('csat', 0):.1f}%"],
        ["CES (promedio)", f"{web.get('ces', 0):.2f}", f"{survey.get('ces', 0):.2f}"],
        ["NPS", "N/A", f"{survey.get('nps', 0):.1f}"],
        ["Sat. Llegada (%)", "N/A", f"{survey.get('satisfaccion_llegada', 0):.1f}%"],
        ["Tasa Inconsistencias (%)", f"{web.get('tasa_inconsistencias', 0):.1f}%", f"{survey.get('tasa_inconsistencias', 0):.1f}%"],
    ]

    table = Table(data, colWidths=[2.5 * inch, 1.8 * inch, 1.8 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3460")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
        ("TOPPADDING", (0, 0), (-1, 0), 10),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f0f0f0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 0.3 * inch))

    total = general.get("total_registros", 0)
    incons = general.get("tasa_inconsistencias", 0)
    elements.append(Paragraph(
        f"Se analizaron un total de <b>{total}</b> registros. "
        f"La tasa global de inconsistencias (discrepancia entre calificación numérica y sentimiento detectado) "
        f"es del <b>{incons:.1f}%</b>.",
        styles["BodyText2"]
    ))
    elements.append(PageBreak())
    return elements


def build_web_block(df, styles):
    elements = []
    elements.append(Paragraph("2. Bloque Granular — Reputación Web", styles["SectionTitle"]))
    df_web = df[df["source_type"] == "WEB"]
    if df_web.empty:
        elements.append(Paragraph("No hay datos de reseñas web procesados.", styles["BodyText2"]))
        elements.append(PageBreak())
        return elements

    elements.append(Paragraph(
        f"Se analizaron <b>{len(df_web)}</b> reseñas web públicas. "
        "A continuación se presentan las distribuciones de sentimiento y tópicos detectados.",
        styles["BodyText2"]
    ))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("2.1 Distribución de Sentimiento (Web)", styles["SubSection"]))
    sent_counts = df_web["sentiment"].value_counts()
    color_map = {"Positivo": "#2ecc71", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
    fig_sent = go.Figure(data=[go.Pie(
        labels=sent_counts.index.tolist(),
        values=sent_counts.values.tolist(),
        marker=dict(colors=[color_map.get(s, "#999") for s in sent_counts.index]),
        hole=0.4,
    )])
    fig_sent.update_layout(template="plotly_white", title="Sentimiento — Reseñas Web", margin=dict(t=40, b=20, l=20, r=20))
    try:
        elements.append(fig_to_image(fig_sent))
    except Exception:
        elements.append(Paragraph("[Gráfica de sentimiento no disponible]", styles["BodyText2"]))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("2.2 Distribución de Tópicos (Web)", styles["SubSection"]))
    topic_counts = df_web["topic"].value_counts()
    fig_topic = go.Figure(data=[go.Bar(
        x=topic_counts.index.tolist(),
        y=topic_counts.values.tolist(),
        marker_color="#3498db",
    )])
    fig_topic.update_layout(template="plotly_white", title="Tópicos — Reseñas Web", xaxis_title="Tópico", yaxis_title="Cantidad", margin=dict(t=40, b=20, l=40, r=20))
    try:
        elements.append(fig_to_image(fig_topic))
    except Exception:
        elements.append(Paragraph("[Gráfica de tópicos no disponible]", styles["BodyText2"]))

    elements.append(PageBreak())
    return elements


def build_survey_block(df, styles):
    elements = []
    elements.append(Paragraph("3. Bloque Granular — Operación Interna", styles["SectionTitle"]))
    df_survey = df[df["source_type"] == "SURVEY"]
    if df_survey.empty:
        elements.append(Paragraph("No hay datos de encuestas procesados.", styles["BodyText2"]))
        elements.append(PageBreak())
        return elements

    elements.append(Paragraph(
        f"Se analizaron <b>{len(df_survey)}</b> encuestas internas. "
        "Este bloque presenta el análisis cualitativo de la operación desde la perspectiva del huésped encuestado.",
        styles["BodyText2"]
    ))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("3.1 Distribución de Sentimiento (Encuestas)", styles["SubSection"]))
    sent_counts = df_survey["sentiment"].value_counts()
    color_map = {"Positivo": "#2ecc71", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
    fig_sent = go.Figure(data=[go.Pie(
        labels=sent_counts.index.tolist(),
        values=sent_counts.values.tolist(),
        marker=dict(colors=[color_map.get(s, "#999") for s in sent_counts.index]),
        hole=0.4,
    )])
    fig_sent.update_layout(template="plotly_white", title="Sentimiento — Encuestas", margin=dict(t=40, b=20, l=20, r=20))
    try:
        elements.append(fig_to_image(fig_sent))
    except Exception:
        elements.append(Paragraph("[Gráfica de sentimiento no disponible]", styles["BodyText2"]))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("3.2 Distribución de Tópicos (Encuestas)", styles["SubSection"]))
    topic_counts = df_survey["topic"].value_counts()
    fig_topic = go.Figure(data=[go.Bar(
        x=topic_counts.index.tolist(),
        y=topic_counts.values.tolist(),
        marker_color="#9b59b6",
    )])
    fig_topic.update_layout(template="plotly_white", title="Tópicos — Encuestas", xaxis_title="Tópico", yaxis_title="Cantidad", margin=dict(t=40, b=20, l=40, r=20))
    try:
        elements.append(fig_to_image(fig_topic))
    except Exception:
        elements.append(Paragraph("[Gráfica de tópicos no disponible]", styles["BodyText2"]))

    elements.append(PageBreak())
    return elements


def build_gap_analysis(gap, df, styles):
    elements = []
    elements.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["SectionTitle"]))
    elements.append(Paragraph(
        "El análisis de brechas compara el porcentaje de sentimiento negativo entre reseñas web (percepción pública) "
        "y encuestas internas (experiencia directa del huésped) para cada tópico.",
        styles["BodyText2"]
    ))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("4.1 Tabla de Brechas por Tópico", styles["SubSection"]))
    data = [["Tópico", "% Neg. Web", "% Neg. Encuestas", "Brecha (pp)"]]
    for topic, vals in gap.items():
        data.append([
            topic,
            f"{vals['web_negative_pct']:.1f}%",
            f"{vals['survey_negative_pct']:.1f}%",
            f"{vals['gap']:+.1f}",
        ])
    table = Table(data, colWidths=[1.8 * inch, 1.3 * inch, 1.5 * inch, 1.2 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3460")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("4.2 Visualización de Brechas", styles["SubSection"]))
    topics = list(gap.keys())
    web_neg = [gap[t]["web_negative_pct"] for t in topics]
    survey_neg = [gap[t]["survey_negative_pct"] for t in topics]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Web (% Negativo)", x=topics, y=web_neg, marker_color="#e74c3c"))
    fig.add_trace(go.Bar(name="Encuestas (% Negativo)", x=topics, y=survey_neg, marker_color="#3498db"))
    fig.update_layout(
        template="plotly_white", barmode="group",
        title="Brechas: % Sentimiento Negativo por Tópico",
        xaxis_title="Tópico", yaxis_title="% Negativo",
        margin=dict(t=40, b=20, l=40, r=20),
    )
    try:
        elements.append(fig_to_image(fig, width=500, height=320))
    except Exception:
        elements.append(Paragraph("[Gráfica de brechas no disponible]", styles["BodyText2"]))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("4.3 Recomendaciones Estratégicas", styles["SubSection"]))
    recommendations = generate_recommendations(gap, df)
    for i, rec in enumerate(recommendations, 1):
        elements.append(Paragraph(f"<b>Recomendación {i}:</b> {rec}", styles["BodyText2"]))
        elements.append(Spacer(1, 0.1 * inch))

    return elements


def generate_recommendations(gap, df):
    recommendations = []

    sorted_topics = sorted(gap.items(), key=lambda x: x[1]["web_negative_pct"], reverse=True)
    if sorted_topics:
        worst = sorted_topics[0]
        recommendations.append(
            f"Priorizar mejoras en <b>{worst[0]}</b>: es el tópico con mayor porcentaje de comentarios "
            f"negativos en reseñas web ({worst[1]['web_negative_pct']:.1f}%). Se recomienda implementar "
            f"un plan de acción inmediato con métricas de seguimiento mensuales."
        )

    biggest_gap = sorted(gap.items(), key=lambda x: abs(x[1]["gap"]), reverse=True)
    if biggest_gap and abs(biggest_gap[0][1]["gap"]) > 0:
        bg = biggest_gap[0]
        direction = "más negativa en web que en encuestas" if bg[1]["gap"] > 0 else "más negativa en encuestas que en web"
        recommendations.append(
            f"Investigar la brecha en <b>{bg[0]}</b>: la percepción es {direction} "
            f"(brecha de {abs(bg[1]['gap']):.1f} pp). Esto sugiere una diferencia entre la experiencia "
            f"real y la percepción pública que debe abordarse."
        )

    df_web = df[df["source_type"] == "WEB"] if not df.empty else pd.DataFrame()
    df_survey = df[df["source_type"] == "SURVEY"] if not df.empty else pd.DataFrame()
    incons_web = len(df_web[df_web["inconsistency_flag"] == 1]) if not df_web.empty and "inconsistency_flag" in df_web.columns else 0
    incons_survey = len(df_survey[df_survey["inconsistency_flag"] == 1]) if not df_survey.empty and "inconsistency_flag" in df_survey.columns else 0
    total_incons = incons_web + incons_survey
    if total_incons > 0:
        recommendations.append(
            f"Revisar los <b>{total_incons}</b> registros con inconsistencias detectadas "
            f"(calificación numérica contradice el sentimiento del texto). "
            f"Estos casos pueden indicar problemas en la recolección de datos o experiencias complejas "
            f"que requieren atención personalizada."
        )

    if len(recommendations) < 4:
        recommendations.append(
            "Implementar un sistema de monitoreo continuo que integre ambas fuentes de feedback "
            "(reseñas web y encuestas internas) para detectar tendencias emergentes y responder "
            "proactivamente a cambios en la satisfacción del huésped."
        )

    return recommendations[:4]


def generate_pdf(hotel_name):
    df = get_processed_dataframe()
    if df.empty:
        return None

    kpis = get_all_kpis()
    gap = get_gap_analysis(df)
    styles = create_styles()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        topMargin=1 * inch, bottomMargin=0.75 * inch,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
    )

    elements = []
    elements.extend(build_cover(hotel_name, styles))
    elements.extend(build_executive_summary(kpis, styles))
    elements.extend(build_web_block(df, styles))
    elements.extend(build_survey_block(df, styles))
    elements.extend(build_gap_analysis(gap, df, styles))

    doc.build(elements)
    buffer.seek(0)
    return buffer
