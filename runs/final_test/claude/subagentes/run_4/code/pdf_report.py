from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
import os
import io
import tempfile
from datetime import datetime
import pandas as pd


def _fig_to_image(fig, width=5*inch, height=3.5*inch):
    try:
        img_bytes = fig.to_image(format="png", width=600, height=400, scale=2)
        buf = io.BytesIO(img_bytes)
        img = Image(buf, width=width, height=height)
        return img
    except Exception:
        return None


def _generate_recommendations(kpi_data, gap_data, df):
    recommendations = []

    if not df.empty:
        negative = df[df["sentiment"] == "Negativo"]
        if not negative.empty:
            top_negative_topic = negative["topic"].value_counts().idxmax()
            recommendations.append(
                f"Se recomienda priorizar mejoras en el area de '{top_negative_topic}', "
                f"ya que es el topico con mayor volumen de comentarios negativos. "
                f"Implementar un plan de accion especifico con metas medibles a 90 dias."
            )
        else:
            recommendations.append(
                "No se detectaron comentarios negativos significativos. "
                "Se recomienda mantener los estandares actuales de servicio."
            )
    else:
        recommendations.append(
            "No hay datos suficientes para generar una recomendacion sobre topicos negativos."
        )

    inconsistency_rate = kpi_data.get("inconsistency_rate", 0)
    if inconsistency_rate > 10:
        recommendations.append(
            f"La tasa de inconsistencias es del {inconsistency_rate:.1f}%, lo cual indica "
            f"discrepancias entre las puntuaciones numericas y los comentarios textuales. "
            f"Se recomienda revisar los procesos de recoleccion de feedback y capacitar al personal "
            f"para interpretar correctamente las evaluaciones."
        )
    else:
        recommendations.append(
            f"La tasa de inconsistencias ({inconsistency_rate:.1f}%) se encuentra en niveles aceptables. "
            f"Se recomienda mantener los controles actuales de calidad en la recoleccion de datos."
        )

    web_neg = gap_data.get("web_sentiment", {}).get("Negativo", 0)
    survey_neg = gap_data.get("survey_sentiment", {}).get("Negativo", 0)
    if abs(web_neg - survey_neg) > 5:
        if web_neg > survey_neg:
            recommendations.append(
                f"Existe una brecha significativa: la percepcion negativa en web ({web_neg:.1f}%) "
                f"supera a la de encuestas internas ({survey_neg:.1f}%). Se recomienda fortalecer "
                f"la gestion de reputacion online y responder proactivamente a resenas negativas."
            )
        else:
            recommendations.append(
                f"La percepcion negativa en encuestas internas ({survey_neg:.1f}%) supera "
                f"a la de web ({web_neg:.1f}%). Se recomienda investigar posibles problemas "
                f"operativos internos que no se reflejan en las resenas publicas."
            )
    else:
        recommendations.append(
            "La percepcion entre fuentes web y encuestas internas esta alineada. "
            "Se recomienda continuar con las estrategias actuales de comunicacion."
        )

    recommendations.append(
        "Se recomienda implementar un sistema de monitoreo continuo que integre "
        "las fuentes de feedback web y encuestas internas, con reportes mensuales "
        "automatizados y alertas tempranas ante cambios significativos en los indicadores clave. "
        "La mejora continua debe ser un pilar estrategico del hotel."
    )

    return recommendations


def generate_pdf(hotel_name: str, kpi_data: dict, gap_data: dict, figures: dict, df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75*inch,
        leftMargin=0.75*inch,
        topMargin=0.75*inch,
        bottomMargin=0.75*inch,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=28,
        leading=34,
        alignment=TA_CENTER,
        spaceAfter=12,
        textColor=colors.HexColor("#2c3e50"),
    )

    subtitle_style = ParagraphStyle(
        "CustomSubtitle",
        parent=styles["Title"],
        fontSize=16,
        leading=20,
        alignment=TA_CENTER,
        spaceAfter=8,
        textColor=colors.HexColor("#7f8c8d"),
    )

    date_style = ParagraphStyle(
        "DateStyle",
        parent=styles["Normal"],
        fontSize=12,
        alignment=TA_CENTER,
        spaceAfter=20,
        textColor=colors.HexColor("#95a5a6"),
    )

    section_title_style = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        spaceAfter=12,
        spaceBefore=6,
        textColor=colors.HexColor("#2c3e50"),
    )

    subsection_title_style = ParagraphStyle(
        "SubsectionTitle",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        spaceAfter=8,
        spaceBefore=6,
        textColor=colors.HexColor("#34495e"),
    )

    body_style = ParagraphStyle(
        "BodyText",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    )

    bullet_style = ParagraphStyle(
        "BulletStyle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        leftIndent=20,
        spaceAfter=6,
        alignment=TA_LEFT,
    )

    elements = []

    header_color = colors.HexColor("#2c3e50")
    alt_row_color = colors.HexColor("#f2f2f2")

    def make_table_style():
        return TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), header_color),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 10),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
            ("TOPPADDING", (0, 1), (-1, -1), 6),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])

    def add_alternating_rows(style, num_rows):
        for i in range(1, num_rows):
            if i % 2 == 0:
                style.add("BACKGROUND", (0, i), (-1, i), alt_row_color)
            else:
                style.add("BACKGROUND", (0, i), (-1, i), colors.white)
        return style

    elements.append(Spacer(1, 2*inch))
    elements.append(Paragraph(hotel_name, title_style))
    elements.append(Spacer(1, 0.3*inch))
    elements.append(Paragraph("Informe de Analisis de Feedback", subtitle_style))
    elements.append(Spacer(1, 0.2*inch))
    fecha = datetime.now().strftime("%d de %B de %Y")
    elements.append(Paragraph(f"Fecha de generacion: {fecha}", date_style))
    elements.append(Spacer(1, 0.5*inch))

    line_data = [["" for _ in range(1)]]
    line_table = Table(line_data, colWidths=[6.5*inch], rowHeights=[2])
    line_table.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 2, header_color),
    ]))
    elements.append(line_table)

    elements.append(PageBreak())

    elements.append(Paragraph("Resumen Ejecutivo", section_title_style))
    elements.append(Spacer(1, 0.2*inch))

    web_count = kpi_data.get("web_count", 0)
    survey_count = kpi_data.get("survey_count", 0)
    total_count = web_count + survey_count

    elements.append(Paragraph(
        f"Este informe analiza un total de <b>{total_count}</b> registros de feedback, "
        f"compuestos por <b>{web_count}</b> resenas web y <b>{survey_count}</b> encuestas internas.",
        body_style
    ))
    elements.append(Spacer(1, 0.15*inch))

    kpi_table_data = [
        ["Indicador", "Valor"],
        ["Satisfaccion de Llegada", f"{kpi_data.get('arrival_satisfaction', 0):.1f}%"],
        ["NPS (Net Promoter Score)", f"{kpi_data.get('nps', 0):.1f}"],
        ["CSAT (Customer Satisfaction)", f"{kpi_data.get('csat', 0):.1f}%"],
        ["CES (Customer Effort Score)", f"{kpi_data.get('ces', 0):.2f}"],
        ["Tasa de Inconsistencias", f"{kpi_data.get('inconsistency_rate', 0):.1f}%"],
    ]

    kpi_table = Table(kpi_table_data, colWidths=[3.5*inch, 3*inch])
    kpi_style = make_table_style()
    kpi_style = add_alternating_rows(kpi_style, len(kpi_table_data))
    kpi_table.setStyle(kpi_style)
    elements.append(kpi_table)
    elements.append(Spacer(1, 0.2*inch))

    nps_val = kpi_data.get("nps", 0)
    csat_val = kpi_data.get("csat", 0)
    if nps_val >= 50:
        nps_interpretation = "excelente"
    elif nps_val >= 0:
        nps_interpretation = "aceptable"
    else:
        nps_interpretation = "critico y requiere atencion inmediata"

    if csat_val >= 80:
        csat_interpretation = "alta satisfaccion general"
    elif csat_val >= 60:
        csat_interpretation = "satisfaccion moderada con oportunidades de mejora"
    else:
        csat_interpretation = "baja satisfaccion que requiere acciones correctivas"

    elements.append(Paragraph(
        f"El NPS de {nps_val:.1f} indica un nivel {nps_interpretation} de lealtad del cliente. "
        f"El CSAT de {csat_val:.1f}% refleja {csat_interpretation}. "
        f"La tasa de inconsistencias del {kpi_data.get('inconsistency_rate', 0):.1f}% "
        f"muestra el grado de coherencia entre las puntuaciones y los comentarios recibidos.",
        body_style
    ))

    elements.append(PageBreak())

    elements.append(Paragraph("Analisis de Reputacion Web", section_title_style))
    elements.append(Spacer(1, 0.2*inch))

    web_sentiment = gap_data.get("web_sentiment", {})
    if web_sentiment:
        elements.append(Paragraph("Distribucion de Sentimiento (Web)", subsection_title_style))
        sent_table_data = [["Sentimiento", "Porcentaje"]]
        for sentiment, pct in sorted(web_sentiment.items()):
            sent_table_data.append([sentiment, f"{pct:.1f}%"])
        sent_table = Table(sent_table_data, colWidths=[3.5*inch, 3*inch])
        sent_style = make_table_style()
        sent_style = add_alternating_rows(sent_style, len(sent_table_data))
        sent_table.setStyle(sent_style)
        elements.append(sent_table)
        elements.append(Spacer(1, 0.2*inch))

    web_topics = gap_data.get("web_topics", {})
    if web_topics:
        elements.append(Paragraph("Distribucion de Topicos (Web)", subsection_title_style))
        topic_table_data = [["Topico", "Porcentaje"]]
        for topic, pct in sorted(web_topics.items(), key=lambda x: x[1], reverse=True):
            topic_table_data.append([topic, f"{pct:.1f}%"])
        topic_table = Table(topic_table_data, colWidths=[3.5*inch, 3*inch])
        topic_style = make_table_style()
        topic_style = add_alternating_rows(topic_style, len(topic_table_data))
        topic_table.setStyle(topic_style)
        elements.append(topic_table)
        elements.append(Spacer(1, 0.2*inch))

    sentiment_pie_fig = figures.get("sentiment_pie")
    if sentiment_pie_fig:
        img = _fig_to_image(sentiment_pie_fig)
        if img:
            elements.append(Spacer(1, 0.1*inch))
            elements.append(img)
        else:
            elements.append(Paragraph(
                "Grafica no disponible (instale kaleido)", body_style
            ))

    elements.append(PageBreak())

    elements.append(Paragraph("Analisis de Operacion Interna (Encuestas)", section_title_style))
    elements.append(Spacer(1, 0.2*inch))

    survey_sentiment = gap_data.get("survey_sentiment", {})
    if survey_sentiment:
        elements.append(Paragraph("Distribucion de Sentimiento (Encuestas)", subsection_title_style))
        sent_table_data = [["Sentimiento", "Porcentaje"]]
        for sentiment, pct in sorted(survey_sentiment.items()):
            sent_table_data.append([sentiment, f"{pct:.1f}%"])
        sent_table = Table(sent_table_data, colWidths=[3.5*inch, 3*inch])
        sent_style = make_table_style()
        sent_style = add_alternating_rows(sent_style, len(sent_table_data))
        sent_table.setStyle(sent_style)
        elements.append(sent_table)
        elements.append(Spacer(1, 0.2*inch))

    survey_topics = gap_data.get("survey_topics", {})
    if survey_topics:
        elements.append(Paragraph("Distribucion de Topicos (Encuestas)", subsection_title_style))
        topic_table_data = [["Topico", "Porcentaje"]]
        for topic, pct in sorted(survey_topics.items(), key=lambda x: x[1], reverse=True):
            topic_table_data.append([topic, f"{pct:.1f}%"])
        topic_table = Table(topic_table_data, colWidths=[3.5*inch, 3*inch])
        topic_style = make_table_style()
        topic_style = add_alternating_rows(topic_style, len(topic_table_data))
        topic_table.setStyle(topic_style)
        elements.append(topic_table)
        elements.append(Spacer(1, 0.2*inch))

    elements.append(PageBreak())

    elements.append(Paragraph("Diagnostico de Brechas (Gap Analysis)", section_title_style))
    elements.append(Spacer(1, 0.2*inch))

    gap_fig = figures.get("gap_comparison")
    if gap_fig:
        img = _fig_to_image(gap_fig)
        if img:
            elements.append(img)
            elements.append(Spacer(1, 0.2*inch))
        else:
            elements.append(Paragraph(
                "Grafica no disponible (instale kaleido)", body_style
            ))
            elements.append(Spacer(1, 0.1*inch))

    gaps = gap_data.get("gaps", [])
    if gaps:
        elements.append(Paragraph("Brechas Identificadas", subsection_title_style))
        for gap in gaps:
            elements.append(Paragraph(f"• {gap}", bullet_style))
        elements.append(Spacer(1, 0.2*inch))
    else:
        elements.append(Paragraph(
            "No se identificaron brechas significativas entre las fuentes de datos.",
            body_style
        ))
        elements.append(Spacer(1, 0.2*inch))

    elements.append(Paragraph("Recomendaciones Estrategicas", subsection_title_style))
    recommendations = _generate_recommendations(kpi_data, gap_data, df)
    for i, rec in enumerate(recommendations, 1):
        elements.append(Paragraph(f"<b>{i}.</b> {rec}", bullet_style))
        elements.append(Spacer(1, 0.05*inch))

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
