import os
import io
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

from kpi_calculator import (
    calc_all_kpis, get_gap_analysis,
    get_web_data_df, get_survey_data_df, get_all_data_df
)
from dashboard import (
    fig_sentiment_pie, fig_topic_bar, fig_sentiment_by_topic,
    fig_gap_analysis_sentiment, fig_gap_analysis_topics,
    generate_insights
)


def get_styles():
    """Create custom paragraph styles."""
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name='CoverTitle',
        parent=styles['Title'],
        fontSize=28,
        spaceAfter=20,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#2c3e50")
    ))

    styles.add(ParagraphStyle(
        name='CoverSubtitle',
        parent=styles['Normal'],
        fontSize=16,
        spaceAfter=10,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#7f8c8d")
    ))

    styles.add(ParagraphStyle(
        name='SectionTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=12,
        spaceBefore=20,
        textColor=colors.HexColor("#2c3e50"),
        borderWidth=1,
        borderColor=colors.HexColor("#3498db"),
        borderPadding=5
    ))

    styles.add(ParagraphStyle(
        name='SubsectionTitle',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=8,
        spaceBefore=12,
        textColor=colors.HexColor("#34495e")
    ))

    styles.add(ParagraphStyle(
        name='BodyText2',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6,
        alignment=TA_JUSTIFY,
        leading=14
    ))

    styles.add(ParagraphStyle(
        name='InsightText',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=8,
        leftIndent=20,
        bulletIndent=10,
        alignment=TA_LEFT,
        leading=14,
        textColor=colors.HexColor("#2c3e50")
    ))

    return styles


def fig_to_image(fig, width=500, height=300):
    """Convert a Plotly figure to a ReportLab Image."""
    img_bytes = fig.to_image(format="png", width=width, height=height, scale=2)
    img_buffer = io.BytesIO(img_bytes)
    return Image(img_buffer, width=width * 0.75, height=height * 0.75)


def build_cover(hotel_name, styles):
    """Build the cover page elements."""
    elements = []
    elements.append(Spacer(1, 2 * inch))

    elements.append(Paragraph("INFORME DE ANÁLISIS", styles['CoverTitle']))
    elements.append(Paragraph("DE FEEDBACK HOTELERO", styles['CoverTitle']))
    elements.append(Spacer(1, 0.5 * inch))

    elements.append(HRFlowable(
        width="60%", thickness=2, color=colors.HexColor("#3498db"),
        spaceAfter=20, spaceBefore=10
    ))

    elements.append(Paragraph(hotel_name, styles['CoverSubtitle']))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph(
        f"Fecha de generación: {datetime.now().strftime('%d de %B de %Y')}",
        styles['CoverSubtitle']
    ))
    elements.append(Paragraph("Versión del análisis: v1.0", styles['CoverSubtitle']))

    elements.append(Spacer(1, 1.5 * inch))
    elements.append(Paragraph(
        "Generado automáticamente por el Sistema de Análisis de Feedback Hotelero",
        ParagraphStyle('Footer', parent=styles['Normal'], fontSize=9,
                       alignment=TA_CENTER, textColor=colors.HexColor("#95a5a6"))
    ))

    elements.append(PageBreak())
    return elements


def build_executive_summary(kpis, styles):
    """Build the executive summary section with KPI comparison table."""
    elements = []
    elements.append(Paragraph("1. Resumen Ejecutivo General", styles['SectionTitle']))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph(
        "Este informe presenta un análisis integral del feedback recopilado a través de "
        "reseñas web públicas y encuestas internas de satisfacción. A continuación se "
        "presenta una tabla comparativa de los principales indicadores.",
        styles['BodyText2']
    ))
    elements.append(Spacer(1, 0.2 * inch))

    web = kpis.get("web", {})
    survey = kpis.get("survey", {})

    table_data = [
        ["Indicador", "Reseñas Web", "Encuestas Internas"],
        ["Total de registros", str(web.get("total", 0)), str(survey.get("total", 0))],
        ["CSAT (%)", f"{web.get('csat', 0)}%", f"{survey.get('csat', 0)}%"],
        ["CES (promedio)", str(web.get("ces", 0)), str(survey.get("ces", 0))],
        ["NPS", "N/A", f"{survey.get('nps', 0)}"],
        ["Sat. Llegada (%)", "N/A", f"{survey.get('satisfaction_llegada', 0)}%"],
        ["Tasa Inconsistencias (%)", f"{web.get('inconsistency_rate', 0)}%", f"{survey.get('inconsistency_rate', 0)}%"],
        ["% Positivo", f"{web.get('sentiment', {}).get('Positivo', 0)}%", f"{survey.get('sentiment', {}).get('Positivo', 0)}%"],
        ["% Neutral", f"{web.get('sentiment', {}).get('Neutral', 0)}%", f"{survey.get('sentiment', {}).get('Neutral', 0)}%"],
        ["% Negativo", f"{web.get('sentiment', {}).get('Negativo', 0)}%", f"{survey.get('sentiment', {}).get('Negativo', 0)}%"],
    ]

    table = Table(table_data, colWidths=[2.5 * inch, 2 * inch, 2 * inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#3498db")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor("#ecf0f1")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#ecf0f1")]),
    ]))

    elements.append(table)
    elements.append(PageBreak())
    return elements


def build_web_reputation_block(styles):
    """Build the web reputation analysis block."""
    elements = []
    elements.append(Paragraph("2. Bloque Granular - Reputación Web", styles['SectionTitle']))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph(
        "Análisis detallado de las reseñas públicas recopiladas de plataformas web. "
        "Este bloque examina la distribución de sentimientos y los tópicos más mencionados "
        "por los huéspedes en sus opiniones públicas.",
        styles['BodyText2']
    ))
    elements.append(Spacer(1, 0.2 * inch))

    web_df = get_web_data_df()

    if not web_df.empty:
        elements.append(Paragraph("2.1 Distribución de Sentimiento (Web)", styles['SubsectionTitle']))
        try:
            fig = fig_sentiment_pie(web_df, "Sentimiento - Reseñas Web")
            elements.append(fig_to_image(fig))
        except Exception:
            elements.append(Paragraph("(Gráfica no disponible)", styles['BodyText2']))
        elements.append(Spacer(1, 0.2 * inch))

        elements.append(Paragraph("2.2 Distribución por Tópico (Web)", styles['SubsectionTitle']))
        try:
            fig = fig_topic_bar(web_df, "Tópicos - Reseñas Web")
            elements.append(fig_to_image(fig))
        except Exception:
            elements.append(Paragraph("(Gráfica no disponible)", styles['BodyText2']))
        elements.append(Spacer(1, 0.2 * inch))

        elements.append(Paragraph("2.3 Sentimiento por Tópico (Web)", styles['SubsectionTitle']))
        try:
            fig = fig_sentiment_by_topic(web_df, "Sentimiento por Tópico - Web")
            elements.append(fig_to_image(fig))
        except Exception:
            elements.append(Paragraph("(Gráfica no disponible)", styles['BodyText2']))
    else:
        elements.append(Paragraph("No hay datos de reseñas web procesados.", styles['BodyText2']))

    elements.append(PageBreak())
    return elements


def build_internal_operations_block(styles):
    """Build the internal operations (survey) analysis block."""
    elements = []
    elements.append(Paragraph("3. Bloque Granular - Operación Interna", styles['SectionTitle']))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph(
        "Análisis cualitativo de las encuestas internas de satisfacción. "
        "Este bloque presenta los resultados del feedback privado recopilado directamente "
        "de los huéspedes durante o después de su estancia.",
        styles['BodyText2']
    ))
    elements.append(Spacer(1, 0.2 * inch))

    survey_df = get_survey_data_df()

    if not survey_df.empty:
        elements.append(Paragraph("3.1 Distribución de Sentimiento (Encuestas)", styles['SubsectionTitle']))
        try:
            fig = fig_sentiment_pie(survey_df, "Sentimiento - Encuestas Internas")
            elements.append(fig_to_image(fig))
        except Exception:
            elements.append(Paragraph("(Gráfica no disponible)", styles['BodyText2']))
        elements.append(Spacer(1, 0.2 * inch))

        elements.append(Paragraph("3.2 Distribución por Tópico (Encuestas)", styles['SubsectionTitle']))
        try:
            fig = fig_topic_bar(survey_df, "Tópicos - Encuestas Internas")
            elements.append(fig_to_image(fig))
        except Exception:
            elements.append(Paragraph("(Gráfica no disponible)", styles['BodyText2']))
        elements.append(Spacer(1, 0.2 * inch))

        elements.append(Paragraph("3.3 Sentimiento por Tópico (Encuestas)", styles['SubsectionTitle']))
        try:
            fig = fig_sentiment_by_topic(survey_df, "Sentimiento por Tópico - Encuestas")
            elements.append(fig_to_image(fig))
        except Exception:
            elements.append(Paragraph("(Gráfica no disponible)", styles['BodyText2']))
    else:
        elements.append(Paragraph("No hay datos de encuestas procesados.", styles['BodyText2']))

    elements.append(PageBreak())
    return elements


def build_gap_analysis_block(styles):
    """Build the gap analysis and recommendations block."""
    elements = []
    elements.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles['SectionTitle']))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph(
        "Análisis comparativo entre la percepción pública (reseñas web) y la retroalimentación "
        "privada (encuestas internas), identificando brechas significativas y oportunidades de mejora.",
        styles['BodyText2']
    ))
    elements.append(Spacer(1, 0.2 * inch))

    # Gap analysis charts
    elements.append(Paragraph("4.1 Comparativa de Sentimiento", styles['SubsectionTitle']))
    try:
        fig = fig_gap_analysis_sentiment()
        elements.append(fig_to_image(fig))
    except Exception:
        elements.append(Paragraph("(Gráfica no disponible)", styles['BodyText2']))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("4.2 Comparativa de Tópicos", styles['SubsectionTitle']))
    try:
        fig = fig_gap_analysis_topics()
        elements.append(fig_to_image(fig))
    except Exception:
        elements.append(Paragraph("(Gráfica no disponible)", styles['BodyText2']))
    elements.append(Spacer(1, 0.2 * inch))

    # Insights
    elements.append(Paragraph("4.3 Insights Automáticos", styles['SubsectionTitle']))
    insights = generate_insights()
    for i, insight in enumerate(insights, 1):
        elements.append(Paragraph(f"• {insight}", styles['InsightText']))
    elements.append(Spacer(1, 0.3 * inch))

    # Strategic recommendations
    elements.append(Paragraph("4.4 Recomendaciones Estratégicas", styles['SubsectionTitle']))

    gap = get_gap_analysis()
    kpis = calc_all_kpis()
    recommendations = _generate_recommendations(gap, kpis)

    for i, rec in enumerate(recommendations, 1):
        elements.append(Paragraph(f"<b>Recomendación {i}:</b> {rec}", styles['InsightText']))
        elements.append(Spacer(1, 0.1 * inch))

    return elements


def _generate_recommendations(gap, kpis):
    """Generate 4 strategic recommendations based on data analysis."""
    recommendations = []

    # Recommendation 1: Based on dominant negative topic
    all_topics = kpis.get("general", {}).get("topics", {})
    web_sent = gap.get("web_sentiment", {})
    survey_sent = gap.get("survey_sentiment", {})

    if all_topics:
        top_topic = max(all_topics, key=all_topics.get)
        recommendations.append(
            f"Priorizar la mejora en '{top_topic}', que representa el {all_topics[top_topic]}% "
            f"de todas las menciones. Se sugiere implementar un plan de acción específico "
            f"con métricas de seguimiento mensual para esta categoría."
        )
    else:
        recommendations.append(
            "Implementar un sistema de categorización de feedback más granular "
            "para identificar áreas específicas de mejora con mayor precisión."
        )

    # Recommendation 2: Based on gap analysis
    gap_sent = gap.get("gap_sentiment", {})
    neg_gap = gap_sent.get("Negativo", 0)
    if abs(neg_gap) > 5:
        if neg_gap > 0:
            recommendations.append(
                f"Atender la brecha de percepción negativa en reseñas web ({abs(neg_gap)}% más "
                f"que en encuestas). Se recomienda mejorar la gestión de expectativas en canales "
                f"digitales y responder proactivamente a las reseñas negativas publicadas."
            )
        else:
            recommendations.append(
                f"Investigar por qué las encuestas internas reflejan más negatividad ({abs(neg_gap)}% más "
                f"que las reseñas web). Los huéspedes podrían ser más honestos en encuestas privadas. "
                f"Aprovechar esta información para mejoras operativas reales."
            )
    else:
        recommendations.append(
            "Mantener la coherencia entre la experiencia pública y privada del huésped. "
            "La alineación actual entre ambas fuentes es un indicador positivo de consistencia operativa."
        )

    # Recommendation 3: Based on inconsistency rate
    inc_rate = kpis.get("general", {}).get("inconsistency_rate", 0)
    if inc_rate > 10:
        recommendations.append(
            f"La tasa de inconsistencias ({inc_rate}%) sugiere posibles problemas con la "
            f"recopilación de datos o experiencias mixtas de los huéspedes. Se recomienda "
            f"revisar el instrumento de encuesta y validar los registros marcados manualmente."
        )
    else:
        recommendations.append(
            "La baja tasa de inconsistencias indica buena calidad en los datos recopilados. "
            "Continuar con los protocolos actuales de recopilación y considerar ampliar "
            "el volumen de muestreo para mayor representatividad estadística."
        )

    # Recommendation 4: Forward-looking
    total = kpis.get("general", {}).get("total", 0)
    pos_pct = kpis.get("general", {}).get("sentiment", {}).get("Positivo", 0)
    if pos_pct >= 60:
        recommendations.append(
            f"Con un {pos_pct}% de sentimiento positivo general, el hotel tiene una base sólida "
            f"de satisfacción. Se recomienda implementar un programa de fidelización que capitalice "
            f"esta percepción positiva y convierta huéspedes satisfechos en promotores activos."
        )
    elif pos_pct >= 40:
        recommendations.append(
            f"El sentimiento positivo general ({pos_pct}%) tiene margen de mejora. Se recomienda "
            f"establecer un comité de experiencia del huésped que revise mensualmente los resultados "
            f"y defina acciones correctivas con plazos específicos."
        )
    else:
        recommendations.append(
            f"Con solo un {pos_pct}% de sentimiento positivo, se requiere una intervención urgente. "
            f"Se recomienda una auditoría completa de la operación hotelera, priorizando los tópicos "
            f"con mayor incidencia negativa y estableciendo un plan de recuperación a 90 días."
        )

    return recommendations


def generate_pdf(hotel_name, output_path=None):
    """Generate the complete PDF report."""
    if output_path is None:
        output_path = os.path.join(tempfile.gettempdir(), "informe_hotel.pdf")

    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=72
    )

    styles = get_styles()
    kpis = calc_all_kpis()

    elements = []

    # 1. Cover
    elements.extend(build_cover(hotel_name, styles))

    # 2. Executive Summary
    elements.extend(build_executive_summary(kpis, styles))

    # 3. Web Reputation Block
    elements.extend(build_web_reputation_block(styles))

    # 4. Internal Operations Block
    elements.extend(build_internal_operations_block(styles))

    # 5. Gap Analysis and Recommendations
    elements.extend(build_gap_analysis_block(styles))

    doc.build(elements)
    return output_path
