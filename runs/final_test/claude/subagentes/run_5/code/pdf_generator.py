import io
import os
import tempfile
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

import plotly.graph_objects as go
import plotly.io as pio
import pandas as pd


def create_styles():
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name='CoverTitle',
        parent=styles['Title'],
        fontSize=28,
        leading=34,
        alignment=TA_CENTER,
        spaceAfter=20,
        textColor=colors.HexColor("#1a1a2e"),
    ))

    styles.add(ParagraphStyle(
        name='CoverSubtitle',
        parent=styles['Normal'],
        fontSize=14,
        leading=18,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#16213e"),
        spaceAfter=10,
    ))

    styles.add(ParagraphStyle(
        name='SectionTitle',
        parent=styles['Heading1'],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0f3460"),
        spaceBefore=20,
        spaceAfter=12,
    ))

    styles.add(ParagraphStyle(
        name='SubSectionTitle',
        parent=styles['Heading2'],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#16213e"),
        spaceBefore=14,
        spaceAfter=8,
    ))

    styles.add(ParagraphStyle(
        name='BodyText2',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    ))

    styles.add(ParagraphStyle(
        name='SmallText',
        parent=styles['Normal'],
        fontSize=8,
        leading=10,
        alignment=TA_CENTER,
        textColor=colors.grey,
    ))

    return styles


def fig_to_image(fig, width=450, height=300):
    """Converts a Plotly figure to a ReportLab Image flowable."""
    img_bytes = pio.to_image(fig, format="png", width=width, height=height, scale=2)
    img_buffer = io.BytesIO(img_bytes)
    img = Image(img_buffer, width=width * 0.8, height=height * 0.8)
    return img


def create_sentiment_chart(df):
    """Creates a grouped bar chart of sentiment by source type."""
    if df.empty:
        return None

    sent_data = df.groupby(["source_type", "sentiment"]).size().reset_index(name="count")

    fig = go.Figure()
    color_map = {"Positivo": "#2ecc71", "Neutral": "#f39c12", "Negativo": "#e74c3c"}

    for sentiment in ["Positivo", "Neutral", "Negativo"]:
        subset = sent_data[sent_data["sentiment"] == sentiment]
        fig.add_trace(go.Bar(
            name=sentiment,
            x=subset["source_type"].replace({"WEB": "Reseñas Web", "SURVEY": "Encuestas"}),
            y=subset["count"],
            marker_color=color_map[sentiment],
        ))

    fig.update_layout(
        title="Distribución de Sentimiento por Fuente",
        xaxis_title="Fuente",
        yaxis_title="Cantidad",
        barmode="group",
        template="plotly_white",
        legend_title="Sentimiento",
        margin=dict(l=50, r=30, t=50, b=50),
    )
    return fig


def create_topic_chart(df):
    """Creates a horizontal bar chart of topics by source type."""
    if df.empty:
        return None

    topic_data = df.groupby(["source_type", "topic"]).size().reset_index(name="count")

    fig = go.Figure()
    source_colors = {"WEB": "#3498db", "SURVEY": "#9b59b6"}
    source_labels = {"WEB": "Reseñas Web", "SURVEY": "Encuestas"}

    for source in ["WEB", "SURVEY"]:
        subset = topic_data[topic_data["source_type"] == source]
        fig.add_trace(go.Bar(
            name=source_labels[source],
            y=subset["topic"],
            x=subset["count"],
            orientation="h",
            marker_color=source_colors[source],
        ))

    fig.update_layout(
        title="Distribución de Tópicos por Fuente",
        xaxis_title="Cantidad",
        yaxis_title="Tópico",
        barmode="group",
        template="plotly_white",
        legend_title="Fuente",
        margin=dict(l=120, r=30, t=50, b=50),
    )
    return fig


def create_temporal_chart(df):
    """Creates a line chart of feedback volume over time."""
    if df.empty:
        return None

    df_copy = df.copy()
    df_copy["month"] = df_copy["date"].dt.to_period("M").astype(str)
    temporal = df_copy.groupby(["month", "source_type"]).size().reset_index(name="count")

    fig = go.Figure()
    source_colors = {"WEB": "#3498db", "SURVEY": "#9b59b6"}
    source_labels = {"WEB": "Reseñas Web", "SURVEY": "Encuestas"}

    for source in ["WEB", "SURVEY"]:
        subset = temporal[temporal["source_type"] == source]
        fig.add_trace(go.Scatter(
            name=source_labels[source],
            x=subset["month"],
            y=subset["count"],
            mode="lines+markers",
            line=dict(color=source_colors[source], width=2),
        ))

    fig.update_layout(
        title="Evolución Temporal del Volumen de Feedback",
        xaxis_title="Mes",
        yaxis_title="Cantidad",
        template="plotly_white",
        legend_title="Fuente",
        margin=dict(l=50, r=30, t=50, b=50),
    )
    return fig


def build_kpi_table(kpis, styles):
    """Creates a formatted KPI comparison table."""
    data = [
        ["Indicador", "Valor"],
        ["Satisfacción de Llegada", f"{kpis['satisfaction_llegada']}%"],
        ["NPS", f"{kpis['nps']}"],
        ["CSAT", f"{kpis['csat']}%"],
        ["CES (Promedio)", f"{kpis['ces']}"],
        ["Tasa de Inconsistencias", f"{kpis['inconsistency_rate']}%"],
        ["Total Registros", f"{kpis['total_records']}"],
        ["Registros Web", f"{kpis['web_records']}"],
        ["Registros Encuestas", f"{kpis['survey_records']}"],
    ]

    table = Table(data, colWidths=[250, 150])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0f3460")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('TOPPADDING', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor("#f8f9fa")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#dee2e6")),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('TOPPADDING', (0, 1), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#f8f9fa"), colors.white]),
    ]))
    return table


def build_gap_table(gap_data, key, styles):
    """Creates a formatted gap analysis comparison table."""
    if key not in gap_data or gap_data[key].empty:
        return None

    comparison_df = gap_data[key]
    header = ["Categoría"] + list(comparison_df.columns)
    data = [header]

    for idx, row in comparison_df.iterrows():
        data.append([str(idx)] + [f"{v:.1f}%" for v in row.values])

    table = Table(data, colWidths=[150] + [120] * len(comparison_df.columns))
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#16213e")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
        ('TOPPADDING', (0, 0), (-1, 0), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#dee2e6")),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('TOPPADDING', (0, 1), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 5),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#f0f0f0"), colors.white]),
    ]))
    return table


def generate_recommendations(kpis, gap_data, df):
    """Generates 4 strategic recommendations based on data analysis."""
    recommendations = []

    # Recommendation 1: Based on NPS
    nps = kpis["nps"]
    if nps < 0:
        recommendations.append(
            "<b>1. Plan de Recuperación de Detractores:</b> Con un NPS negativo de "
            f"{nps}, se recomienda implementar un programa de seguimiento post-estadía "
            "para identificar y resolver las insatisfacciones principales. Establecer un "
            "protocolo de contacto directo con huéspedes que otorguen puntuaciones bajas "
            "dentro de las 24 horas posteriores a su salida."
        )
    elif nps < 50:
        recommendations.append(
            "<b>1. Programa de Fidelización:</b> Con un NPS de "
            f"{nps}, existe potencial para convertir huéspedes pasivos en promotores. "
            "Se sugiere implementar un programa de beneficios para huéspedes recurrentes "
            "y personalizar la experiencia basándose en las preferencias registradas."
        )
    else:
        recommendations.append(
            "<b>1. Capitalizar la Lealtad:</b> Con un NPS excelente de "
            f"{nps}, se recomienda activar un programa de referidos donde los promotores "
            "reciban incentivos por recomendar el hotel. Aprovechar las reseñas positivas "
            "como testimonios en canales de marketing digital."
        )

    # Recommendation 2: Based on top negative topic
    if not df.empty:
        neg_df = df[df["sentiment"] == "Negativo"]
        if not neg_df.empty:
            top_neg_topic = neg_df["topic"].value_counts().idxmax()
            top_neg_count = neg_df["topic"].value_counts().max()
            recommendations.append(
                f"<b>2. Mejora Operativa en '{top_neg_topic}':</b> Este tópico concentra "
                f"la mayor cantidad de comentarios negativos ({top_neg_count} menciones). "
                "Se recomienda realizar una auditoría específica de los procesos relacionados, "
                "establecer indicadores de seguimiento semanal y capacitar al personal involucrado "
                "para elevar el estándar de servicio en esta área."
            )
        else:
            recommendations.append(
                "<b>2. Mantenimiento de Estándares:</b> No se detectaron patrones negativos "
                "concentrados en un solo tópico. Se recomienda mantener los protocolos actuales "
                "y realizar auditorías preventivas trimestrales."
            )
    else:
        recommendations.append(
            "<b>2. Establecer Línea Base:</b> Se requieren más datos para identificar "
            "áreas específicas de mejora operativa."
        )

    # Recommendation 3: Based on gap analysis
    if gap_data and "sentiment_comparison" in gap_data and not gap_data["sentiment_comparison"].empty:
        sent_comp = gap_data["sentiment_comparison"]
        if "Negativo" in sent_comp.index:
            web_neg = sent_comp.loc["Negativo", "Web (%)"] if "Web (%)" in sent_comp.columns else 0
            survey_neg = sent_comp.loc["Negativo", "Encuestas (%)"] if "Encuestas (%)" in sent_comp.columns else 0
            if web_neg > survey_neg + 10:
                recommendations.append(
                    "<b>3. Gestión de Reputación Digital:</b> Las reseñas web muestran un "
                    f"{web_neg:.1f}% de sentimiento negativo frente al {survey_neg:.1f}% en "
                    "encuestas internas. Esta brecha sugiere que los huéspedes expresan mayor "
                    "insatisfacción en canales públicos. Se recomienda implementar un protocolo "
                    "de respuesta activa en plataformas de reseñas y un sistema de resolución "
                    "de quejas durante la estadía para evitar que se trasladen a canales públicos."
                )
            elif survey_neg > web_neg + 10:
                recommendations.append(
                    "<b>3. Atención a Feedback Interno:</b> Las encuestas internas muestran un "
                    f"{survey_neg:.1f}% de sentimiento negativo frente al {web_neg:.1f}% en "
                    "reseñas web. Esto indica que existen insatisfacciones que no se expresan "
                    "públicamente. Se recomienda profundizar en las encuestas de salida y "
                    "realizar entrevistas cualitativas para identificar causas raíz."
                )
            else:
                recommendations.append(
                    "<b>3. Consistencia en la Experiencia:</b> Los niveles de sentimiento negativo "
                    "son similares entre fuentes web y encuestas internas, lo que indica coherencia "
                    "en la percepción del huésped. Se recomienda mantener ambos canales de feedback "
                    "activos y correlacionar hallazgos trimestralmente."
                )
        else:
            recommendations.append(
                "<b>3. Monitoreo Continuo:</b> Se recomienda establecer un dashboard de seguimiento "
                "mensual para detectar tempranamente brechas entre la percepción pública y privada."
            )
    else:
        recommendations.append(
            "<b>3. Implementar Medición Dual:</b> Se recomienda recopilar feedback tanto de "
            "fuentes web como de encuestas internas para habilitar el análisis de brechas."
        )

    # Recommendation 4: Based on inconsistencies
    incons_rate = kpis["inconsistency_rate"]
    if incons_rate > 15:
        recommendations.append(
            f"<b>4. Revisión de Escala de Valoración:</b> La tasa de inconsistencias del "
            f"{incons_rate}% es significativa. Esto puede indicar que los huéspedes no "
            "comprenden bien la escala de valoración o que existen factores emocionales que "
            "distorsionan las puntuaciones. Se recomienda simplificar las encuestas y agregar "
            "instrucciones claras sobre el significado de cada nivel de la escala."
        )
    elif incons_rate > 5:
        recommendations.append(
            f"<b>4. Análisis de Casos Atípicos:</b> Con una tasa de inconsistencias del "
            f"{incons_rate}%, se recomienda revisar individualmente los casos flaggeados para "
            "determinar si responden a patrones específicos (ej: huéspedes que valoran alto "
            "por cortesía pero expresan quejas reales en el texto libre)."
        )
    else:
        recommendations.append(
            f"<b>4. Validación de Metodología:</b> La baja tasa de inconsistencias ({incons_rate}%) "
            "valida la coherencia del instrumento de medición. Se recomienda documentar la "
            "metodología actual como referencia para futuras implementaciones."
        )

    return recommendations


def generate_pdf(hotel_name, kpis, gap_data, df, insights):
    """Generates the complete PDF report. Returns bytes buffer."""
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
    elements = []

    # ==================== PORTADA ====================
    elements.append(Spacer(1, 100))
    elements.append(Paragraph("Informe de Análisis", styles["CoverTitle"]))
    elements.append(Paragraph("de Feedback Hotelero", styles["CoverTitle"]))
    elements.append(Spacer(1, 20))
    elements.append(HRFlowable(width="60%", thickness=2, color=colors.HexColor("#0f3460")))
    elements.append(Spacer(1, 20))
    elements.append(Paragraph(hotel_name if hotel_name else "Hotel Sin Nombre", styles["CoverSubtitle"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(f"Fecha de generación: {datetime.now().strftime('%d/%m/%Y %H:%M')}", styles["CoverSubtitle"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(f"Total de registros analizados: {kpis['total_records']}", styles["CoverSubtitle"]))
    elements.append(Spacer(1, 30))
    elements.append(Paragraph(
        "Este informe presenta un análisis integral del feedback recibido por el hotel, "
        "combinando reseñas web públicas y encuestas internas para ofrecer una visión "
        "360° de la experiencia del huésped.",
        styles["BodyText2"]
    ))
    elements.append(PageBreak())

    # ==================== RESUMEN EJECUTIVO ====================
    elements.append(Paragraph("1. Resumen Ejecutivo General", styles["SectionTitle"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(
        "A continuación se presenta la tabla comparativa de los indicadores clave de rendimiento (KPIs) "
        "calculados a partir del análisis de todas las fuentes de feedback disponibles.",
        styles["BodyText2"]
    ))
    elements.append(Spacer(1, 10))
    elements.append(build_kpi_table(kpis, styles))
    elements.append(Spacer(1, 15))

    # Insights
    elements.append(Paragraph("Hallazgos Principales:", styles["SubSectionTitle"]))
    for insight in insights:
        elements.append(Paragraph(f"• {insight}", styles["BodyText2"]))
    elements.append(PageBreak())

    # ==================== BLOQUE REPUTACIÓN WEB ====================
    elements.append(Paragraph("2. Bloque Granular - Reputación Web", styles["SectionTitle"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(
        "Este bloque analiza específicamente los comentarios provenientes de plataformas "
        "de reseñas web públicas, reflejando la percepción externa del hotel.",
        styles["BodyText2"]
    ))

    web_df = df[df["source_type"] == "WEB"] if not df.empty else pd.DataFrame()
    if not web_df.empty:
        elements.append(Paragraph(f"Total de reseñas web analizadas: {len(web_df)}", styles["BodyText2"]))

        web_sentiment = web_df["sentiment"].value_counts()
        elements.append(Paragraph(
            f"Distribución de sentimiento - Positivo: {web_sentiment.get('Positivo', 0)}, "
            f"Neutral: {web_sentiment.get('Neutral', 0)}, "
            f"Negativo: {web_sentiment.get('Negativo', 0)}",
            styles["BodyText2"]
        ))

        web_topics = web_df["topic"].value_counts()
        top_web_topic = web_topics.idxmax() if not web_topics.empty else "N/A"
        elements.append(Paragraph(
            f"Tópico más mencionado en reseñas web: {top_web_topic} ({web_topics.max()} menciones)",
            styles["BodyText2"]
        ))

    # Sentiment chart
    sent_fig = create_sentiment_chart(df)
    if sent_fig:
        elements.append(Spacer(1, 10))
        try:
            elements.append(fig_to_image(sent_fig))
        except Exception:
            elements.append(Paragraph("[Gráfica de sentimiento no disponible]", styles["SmallText"]))
    elements.append(PageBreak())

    # ==================== BLOQUE OPERACIÓN INTERNA ====================
    elements.append(Paragraph("3. Bloque Granular - Operación Interna", styles["SectionTitle"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(
        "Este bloque analiza los comentarios provenientes de encuestas internas, "
        "reflejando la percepción privada y operativa del servicio hotelero.",
        styles["BodyText2"]
    ))

    survey_df = df[df["source_type"] == "SURVEY"] if not df.empty else pd.DataFrame()
    if not survey_df.empty:
        elements.append(Paragraph(f"Total de encuestas analizadas: {len(survey_df)}", styles["BodyText2"]))

        survey_sentiment = survey_df["sentiment"].value_counts()
        elements.append(Paragraph(
            f"Distribución de sentimiento - Positivo: {survey_sentiment.get('Positivo', 0)}, "
            f"Neutral: {survey_sentiment.get('Neutral', 0)}, "
            f"Negativo: {survey_sentiment.get('Negativo', 0)}",
            styles["BodyText2"]
        ))

        survey_topics = survey_df["topic"].value_counts()
        top_survey_topic = survey_topics.idxmax() if not survey_topics.empty else "N/A"
        elements.append(Paragraph(
            f"Tópico más mencionado en encuestas: {top_survey_topic} ({survey_topics.max()} menciones)",
            styles["BodyText2"]
        ))

    # Topic chart
    topic_fig = create_topic_chart(df)
    if topic_fig:
        elements.append(Spacer(1, 10))
        try:
            elements.append(fig_to_image(topic_fig))
        except Exception:
            elements.append(Paragraph("[Gráfica de tópicos no disponible]", styles["SmallText"]))
    elements.append(PageBreak())

    # ==================== DIAGNÓSTICO DE BRECHAS ====================
    elements.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["SectionTitle"]))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(
        "El análisis de brechas (Gap Analysis) compara los resultados cualitativos entre "
        "las reseñas web públicas y las encuestas internas para identificar discrepancias "
        "en la percepción del servicio.",
        styles["BodyText2"]
    ))

    # Sentiment gap table
    elements.append(Paragraph("Comparativa de Sentimiento:", styles["SubSectionTitle"]))
    sent_table = build_gap_table(gap_data, "sentiment_comparison", styles)
    if sent_table:
        elements.append(sent_table)
    else:
        elements.append(Paragraph("No hay datos suficientes para la comparativa de sentimiento.", styles["BodyText2"]))
    elements.append(Spacer(1, 10))

    # Topic gap table
    elements.append(Paragraph("Comparativa de Tópicos:", styles["SubSectionTitle"]))
    topic_table = build_gap_table(gap_data, "topic_comparison", styles)
    if topic_table:
        elements.append(topic_table)
    else:
        elements.append(Paragraph("No hay datos suficientes para la comparativa de tópicos.", styles["BodyText2"]))
    elements.append(Spacer(1, 10))

    # Rating comparison
    if gap_data:
        elements.append(Paragraph(
            f"Calificación promedio - Web: {gap_data.get('web_avg_rating', 0):.2f} | "
            f"Encuestas: {gap_data.get('survey_avg_rating', 0):.2f}",
            styles["BodyText2"]
        ))
        elements.append(Paragraph(
            f"Tasa de inconsistencias - Web: {gap_data.get('web_inconsistency_rate', 0):.1f}% | "
            f"Encuestas: {gap_data.get('survey_inconsistency_rate', 0):.1f}%",
            styles["BodyText2"]
        ))

    # Temporal chart
    temp_fig = create_temporal_chart(df)
    if temp_fig:
        elements.append(Spacer(1, 10))
        try:
            elements.append(fig_to_image(temp_fig))
        except Exception:
            elements.append(Paragraph("[Gráfica temporal no disponible]", styles["SmallText"]))
    elements.append(PageBreak())

    # ==================== RECOMENDACIONES ====================
    elements.append(Paragraph("Recomendaciones Estratégicas", styles["SectionTitle"]))
    elements.append(Spacer(1, 10))

    recommendations = generate_recommendations(kpis, gap_data, df)
    for rec in recommendations:
        elements.append(Paragraph(rec, styles["BodyText2"]))
        elements.append(Spacer(1, 8))

    # Footer
    elements.append(Spacer(1, 30))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#dee2e6")))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph(
        f"Informe generado automáticamente el {datetime.now().strftime('%d/%m/%Y a las %H:%M')} | "
        "Sistema de Análisis de Feedback Hotelero v1.0",
        styles["SmallText"]
    ))

    doc.build(elements)
    buffer.seek(0)
    return buffer
