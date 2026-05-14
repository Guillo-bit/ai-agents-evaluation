import io
import os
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
import pandas as pd


def create_styles():
    """Create custom paragraph styles for the report."""
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name='CoverTitle',
        parent=styles['Title'],
        fontSize=28,
        spaceAfter=20,
        textColor=colors.HexColor('#1a237e'),
        alignment=TA_CENTER,
    ))

    styles.add(ParagraphStyle(
        name='CoverSubtitle',
        parent=styles['Normal'],
        fontSize=16,
        spaceAfter=12,
        textColor=colors.HexColor('#424242'),
        alignment=TA_CENTER,
    ))

    styles.add(ParagraphStyle(
        name='SectionTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=12,
        spaceBefore=20,
        textColor=colors.HexColor('#1a237e'),
        borderWidth=1,
        borderColor=colors.HexColor('#1a237e'),
        borderPadding=5,
    ))

    styles.add(ParagraphStyle(
        name='SubsectionTitle',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=8,
        spaceBefore=12,
        textColor=colors.HexColor('#283593'),
    ))

    styles.add(ParagraphStyle(
        name='BodyText2',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6,
        alignment=TA_JUSTIFY,
        leading=14,
    ))

    styles.add(ParagraphStyle(
        name='InsightText',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=4,
        leftIndent=20,
        textColor=colors.HexColor('#1b5e20'),
        leading=13,
    ))

    return styles


def fig_to_image(fig, width=450, height=300):
    """Convert a Plotly figure to a ReportLab Image object."""
    img_bytes = fig.to_image(format="png", width=width, height=height, scale=2)
    img_buffer = io.BytesIO(img_bytes)
    img = Image(img_buffer, width=width*0.75, height=height*0.75)
    return img


def build_kpi_table(kpis_web: dict, kpis_survey: dict, styles):
    """Build a comparative KPI table.
    kpis_web and kpis_survey are dicts with keys like: csat, ces, inconsistency_rate
    kpis_survey additionally has: nps, arrival_satisfaction
    """
    data = [
        ['KPI', 'Reseñas Web', 'Encuestas Internas'],
        ['CSAT (%)', f"{kpis_web.get('csat', 0):.1f}%", f"{kpis_survey.get('csat', 0):.1f}%"],
        ['CES (1-5)', f"{kpis_web.get('ces', 0):.2f}", f"{kpis_survey.get('ces', 0):.2f}"],
        ['NPS', 'N/A', f"{kpis_survey.get('nps', 0):.1f}"],
        ['Sat. Llegada (%)', 'N/A', f"{kpis_survey.get('arrival_satisfaction', 0):.1f}%"],
        ['Tasa Inconsistencias (%)', f"{kpis_web.get('inconsistency_rate', 0):.1f}%", f"{kpis_survey.get('inconsistency_rate', 0):.1f}%"],
    ]

    table = Table(data, colWidths=[180, 140, 140])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a237e')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f5f5f5')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f5f5f5'), colors.white]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bdbdbd')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    return table


def generate_recommendations(df: pd.DataFrame, kpis_web: dict, kpis_survey: dict) -> list[str]:
    """Generate 4 strategic recommendations in Spanish based on the data analysis."""
    recommendations = []

    # Recommendation 1: Based on dominant negative topic
    if not df.empty and 'topic' in df.columns and 'sentiment' in df.columns:
        neg = df[df['sentiment'] == 'Negativo']
        if not neg.empty:
            top_neg_topic = neg['topic'].mode()
            if not top_neg_topic.empty:
                topic = top_neg_topic.iloc[0]
                topic_recs = {
                    'Staff': 'Implementar un programa de capacitación en atención al cliente y protocolos de servicio para todo el personal de contacto directo.',
                    'Limpieza': 'Establecer un protocolo de inspección de habitaciones con checklist verificable antes de cada check-in y auditorías aleatorias semanales.',
                    'Comida': 'Revisar el menú del restaurante con un consultor gastronómico, implementar encuestas de satisfacción post-comida y diversificar opciones.',
                    'Precio': 'Realizar un análisis de benchmarking de precios con la competencia directa y ajustar la propuesta de valor percibida.',
                    'Instalaciones': 'Priorizar un plan de mantenimiento preventivo trimestral y renovación de las áreas más mencionadas negativamente.',
                    'Check-in/out': 'Optimizar el proceso de check-in/out con tecnología de pre-registro digital y ampliar los horarios de atención en recepción.',
                }
                recommendations.append(topic_recs.get(topic, f'Mejorar el área de {topic} según el feedback recibido.'))

    # Recommendation 2: Based on inconsistency rate
    inc_rate = max(kpis_web.get('inconsistency_rate', 0), kpis_survey.get('inconsistency_rate', 0))
    if inc_rate > 15:
        recommendations.append('Revisar la metodología de recolección de feedback: la alta tasa de inconsistencias sugiere posibles problemas en la escala de valoración o en la comprensión de las preguntas por parte de los huéspedes.')
    else:
        recommendations.append('Mantener los canales actuales de recolección de feedback, que muestran consistencia adecuada entre valoraciones numéricas y comentarios cualitativos.')

    # Recommendation 3: Based on gap analysis (WEB vs SURVEY)
    if not df.empty and 'source_type' in df.columns and 'sentiment' in df.columns:
        web = df[df['source_type'] == 'WEB']
        survey = df[df['source_type'] == 'SURVEY']
        if not web.empty and not survey.empty:
            web_neg_pct = len(web[web['sentiment'] == 'Negativo']) / len(web) * 100
            survey_neg_pct = len(survey[survey['sentiment'] == 'Negativo']) / len(survey) * 100
            if web_neg_pct > survey_neg_pct + 10:
                recommendations.append('Existe una brecha significativa entre la percepción pública y la interna. Priorizar la gestión de reputación online y responder activamente a reseñas negativas en plataformas públicas.')
            elif survey_neg_pct > web_neg_pct + 10:
                recommendations.append('Las encuestas internas revelan mayor insatisfacción que las reseñas públicas. Investigar si existe un sesgo de cortesía en las plataformas online y profundizar en los pain points reportados internamente.')
            else:
                recommendations.append('La percepción interna y externa están alineadas. Fortalecer los canales de comunicación bidireccional con los huéspedes para mantener esta coherencia.')

    # Recommendation 4: Based on NPS
    nps = kpis_survey.get('nps', 0)
    if nps < 0:
        recommendations.append('El NPS negativo indica que los detractores superan a los promotores. Implementar un programa de recuperación de servicio inmediato para huéspedes insatisfechos y un sistema de seguimiento post-estadía.')
    elif nps < 30:
        recommendations.append('El NPS moderado sugiere oportunidad de mejora. Crear un programa de fidelización que incentive a los huéspedes satisfechos a convertirse en promotores activos de la marca.')
    else:
        recommendations.append('El NPS positivo refleja buena lealtad. Capitalizar esta fortaleza implementando un programa de referidos y testimonios para atraer nuevos huéspedes.')

    # Ensure we always have exactly 4
    while len(recommendations) < 4:
        recommendations.append('Establecer un sistema de monitoreo continuo de feedback con alertas automáticas para identificar tendencias negativas de forma temprana.')

    return recommendations[:4]


def generate_pdf(hotel_name: str, df: pd.DataFrame, df_surveys_raw: pd.DataFrame,
                 kpis_web: dict, kpis_survey: dict, insights: list[str],
                 sentiment_fig=None, topic_fig=None, temporal_fig=None,
                 sentiment_web_fig=None, sentiment_survey_fig=None,
                 topic_web_fig=None, topic_survey_fig=None) -> bytes:
    """Generate the complete PDF report and return it as bytes.

    Parameters:
    - hotel_name: Name of the hotel
    - df: Full DataFrame with all feedback + analysis
    - df_surveys_raw: Raw survey DataFrame (with NPS, CSAT, Llegada columns)
    - kpis_web: Dict of KPIs for web reviews
    - kpis_survey: Dict of KPIs for surveys
    - insights: List of insight strings
    - Various Plotly figures for charts (optional - if None, skip that chart)

    Returns bytes of the PDF.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50,
    )

    styles = create_styles()
    story = []

    # ==========================================
    # BLOCK 1: PORTADA PROFESIONAL
    # ==========================================
    story.append(Spacer(1, 100))
    story.append(HRFlowable(width="80%", thickness=2, color=colors.HexColor('#1a237e')))
    story.append(Spacer(1, 30))
    story.append(Paragraph("Informe de Análisis de", styles['CoverTitle']))
    story.append(Paragraph("Feedback Hotelero", styles['CoverTitle']))
    story.append(Spacer(1, 20))
    story.append(Paragraph(hotel_name, styles['CoverSubtitle']))
    story.append(Spacer(1, 15))
    story.append(Paragraph(f"Fecha: {datetime.now().strftime('%d/%m/%Y')}", styles['CoverSubtitle']))
    story.append(Spacer(1, 10))

    total_records = len(df) if not df.empty else 0
    web_count = len(df[df['source_type'] == 'WEB']) if not df.empty and 'source_type' in df.columns else 0
    survey_count = len(df[df['source_type'] == 'SURVEY']) if not df.empty and 'source_type' in df.columns else 0
    story.append(Paragraph(f"Total de registros analizados: {total_records} ({web_count} web + {survey_count} encuestas)", styles['CoverSubtitle']))
    story.append(Spacer(1, 30))
    story.append(HRFlowable(width="80%", thickness=2, color=colors.HexColor('#1a237e')))
    story.append(Paragraph("Generado automáticamente por el Sistema de Análisis de Feedback Hotelero",
                           ParagraphStyle('Footer', parent=styles['Normal'], fontSize=9, alignment=TA_CENTER, textColor=colors.grey)))
    story.append(PageBreak())

    # ==========================================
    # BLOCK 2: RESUMEN EJECUTIVO GENERAL
    # ==========================================
    story.append(Paragraph("1. Resumen Ejecutivo General", styles['SectionTitle']))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "A continuación se presenta una tabla comparativa de los principales indicadores de rendimiento "
        "calculados a partir de las reseñas web públicas y las encuestas internas del hotel.",
        styles['BodyText2']))
    story.append(Spacer(1, 10))

    # KPI comparison table
    kpi_table = build_kpi_table(kpis_web, kpis_survey, styles)
    story.append(kpi_table)
    story.append(Spacer(1, 15))

    # Insights
    story.append(Paragraph("Insights Automáticos:", styles['SubsectionTitle']))
    for insight in insights:
        story.append(Paragraph(f"• {insight}", styles['InsightText']))
    story.append(Spacer(1, 5))

    # Overall sentiment chart if provided
    if sentiment_fig:
        try:
            story.append(Spacer(1, 10))
            story.append(Paragraph("Distribución General de Sentimiento:", styles['SubsectionTitle']))
            img = fig_to_image(sentiment_fig)
            story.append(img)
        except Exception:
            story.append(Paragraph("[Gráfica de sentimiento no disponible]", styles['BodyText2']))

    story.append(PageBreak())

    # ==========================================
    # BLOCK 3: BLOQUE GRANULAR - REPUTACIÓN WEB
    # ==========================================
    story.append(Paragraph("2. Análisis Granular - Reputación Web", styles['SectionTitle']))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Este bloque analiza exclusivamente las reseñas provenientes de plataformas públicas "
        "(TripAdvisor, Google Maps, Booking.com, Expedia). Estos comentarios impactan directamente "
        "en la reputación online del hotel y en la decisión de compra de potenciales huéspedes.",
        styles['BodyText2']))
    story.append(Spacer(1, 10))

    if not df.empty and 'source_type' in df.columns:
        web_df = df[df['source_type'] == 'WEB']
        if not web_df.empty:
            # Sentiment distribution for web
            if 'sentiment' in web_df.columns:
                sent_counts = web_df['sentiment'].value_counts()
                story.append(Paragraph(f"Total reseñas web analizadas: {len(web_df)}", styles['BodyText2']))
                for sent, count in sent_counts.items():
                    pct = round(count / len(web_df) * 100, 1)
                    story.append(Paragraph(f"  • {sent}: {count} ({pct}%)", styles['BodyText2']))

            # Topic distribution for web
            if 'topic' in web_df.columns:
                story.append(Spacer(1, 8))
                story.append(Paragraph("Distribución de Tópicos (Web):", styles['SubsectionTitle']))
                topic_counts = web_df['topic'].value_counts()
                for topic, count in topic_counts.items():
                    pct = round(count / len(web_df) * 100, 1)
                    story.append(Paragraph(f"  • {topic}: {count} ({pct}%)", styles['BodyText2']))

    if sentiment_web_fig:
        try:
            story.append(Spacer(1, 10))
            img = fig_to_image(sentiment_web_fig)
            story.append(img)
        except Exception:
            pass

    if topic_web_fig:
        try:
            story.append(Spacer(1, 10))
            img = fig_to_image(topic_web_fig)
            story.append(img)
        except Exception:
            pass

    story.append(PageBreak())

    # ==========================================
    # BLOCK 4: BLOQUE GRANULAR - OPERACIÓN INTERNA
    # ==========================================
    story.append(Paragraph("3. Análisis Granular - Operación Interna", styles['SectionTitle']))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Este bloque presenta el análisis cualitativo de las encuestas internas realizadas a los huéspedes. "
        "Estas encuestas proporcionan información privada y detallada sobre la experiencia operativa del hotel.",
        styles['BodyText2']))
    story.append(Spacer(1, 10))

    if not df.empty and 'source_type' in df.columns:
        survey_df = df[df['source_type'] == 'SURVEY']
        if not survey_df.empty:
            if 'sentiment' in survey_df.columns:
                sent_counts = survey_df['sentiment'].value_counts()
                story.append(Paragraph(f"Total encuestas analizadas: {len(survey_df)}", styles['BodyText2']))
                for sent, count in sent_counts.items():
                    pct = round(count / len(survey_df) * 100, 1)
                    story.append(Paragraph(f"  • {sent}: {count} ({pct}%)", styles['BodyText2']))

            if 'topic' in survey_df.columns:
                story.append(Spacer(1, 8))
                story.append(Paragraph("Distribución de Tópicos (Encuestas):", styles['SubsectionTitle']))
                topic_counts = survey_df['topic'].value_counts()
                for topic, count in topic_counts.items():
                    pct = round(count / len(survey_df) * 100, 1)
                    story.append(Paragraph(f"  • {topic}: {count} ({pct}%)", styles['BodyText2']))

    # Survey-specific KPIs
    story.append(Spacer(1, 10))
    story.append(Paragraph("Indicadores Específicos de Encuestas:", styles['SubsectionTitle']))
    story.append(Paragraph(f"  • NPS: {kpis_survey.get('nps', 0):.1f}", styles['BodyText2']))
    story.append(Paragraph(f"  • Satisfacción de Llegada: {kpis_survey.get('arrival_satisfaction', 0):.1f}%", styles['BodyText2']))
    story.append(Paragraph(f"  • CSAT: {kpis_survey.get('csat', 0):.1f}%", styles['BodyText2']))

    if sentiment_survey_fig:
        try:
            story.append(Spacer(1, 10))
            img = fig_to_image(sentiment_survey_fig)
            story.append(img)
        except Exception:
            pass

    if topic_survey_fig:
        try:
            story.append(Spacer(1, 10))
            img = fig_to_image(topic_survey_fig)
            story.append(img)
        except Exception:
            pass

    story.append(PageBreak())

    # ==========================================
    # BLOCK 5: DIAGNÓSTICO DE BRECHAS Y RECOMENDACIONES
    # ==========================================
    story.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles['SectionTitle']))
    story.append(Spacer(1, 10))

    # Gap Analysis
    story.append(Paragraph("Análisis de Brechas (Gap Analysis):", styles['SubsectionTitle']))
    story.append(Paragraph(
        "El análisis de brechas compara la percepción externa (reseñas web públicas) con la percepción "
        "interna (encuestas privadas) para identificar discrepancias entre lo que el huésped expresa "
        "públicamente y lo que reporta de manera confidencial.",
        styles['BodyText2']))
    story.append(Spacer(1, 8))

    # Build gap analysis table
    if not df.empty and 'source_type' in df.columns and 'sentiment' in df.columns:
        web_df = df[df['source_type'] == 'WEB']
        survey_df = df[df['source_type'] == 'SURVEY']
        if not web_df.empty and not survey_df.empty:
            gap_data = [['Sentimiento', 'Web (%)', 'Encuestas (%)', 'Brecha (pp)']]
            for sent in ['Positivo', 'Neutral', 'Negativo']:
                web_pct = round(len(web_df[web_df['sentiment'] == sent]) / len(web_df) * 100, 1) if len(web_df) > 0 else 0
                survey_pct = round(len(survey_df[survey_df['sentiment'] == sent]) / len(survey_df) * 100, 1) if len(survey_df) > 0 else 0
                gap = round(web_pct - survey_pct, 1)
                gap_data.append([sent, f"{web_pct}%", f"{survey_pct}%", f"{gap:+.1f}"])

            gap_table = Table(gap_data, colWidths=[120, 100, 100, 100])
            gap_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#283593')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bdbdbd')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f5f5f5'), colors.white]),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(gap_table)

    story.append(Spacer(1, 15))

    # Temporal evolution chart
    if temporal_fig:
        try:
            story.append(Paragraph("Evolución Temporal del Volumen de Feedback:", styles['SubsectionTitle']))
            img = fig_to_image(temporal_fig, width=500, height=280)
            story.append(img)
            story.append(Spacer(1, 10))
        except Exception:
            pass

    # Strategic Recommendations
    story.append(Paragraph("Recomendaciones Estratégicas:", styles['SubsectionTitle']))
    story.append(Spacer(1, 8))

    recommendations = generate_recommendations(df, kpis_web, kpis_survey)
    for i, rec in enumerate(recommendations, 1):
        story.append(Paragraph(f"<b>Recomendación {i}:</b> {rec}", styles['BodyText2']))
        story.append(Spacer(1, 6))

    # Final footer
    story.append(Spacer(1, 30))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    story.append(Paragraph(
        f"Informe generado el {datetime.now().strftime('%d/%m/%Y a las %H:%M')} | "
        f"Sistema de Análisis de Feedback Hotelero v1.0",
        ParagraphStyle('ReportFooter', parent=styles['Normal'], fontSize=8, alignment=TA_CENTER, textColor=colors.grey)))

    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer.read()
