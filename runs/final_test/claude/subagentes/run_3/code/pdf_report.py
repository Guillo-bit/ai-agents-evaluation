import io
import os
import tempfile
from datetime import datetime

import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib.colors import HexColor
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image,
)
from reportlab.lib import colors

PRIMARY_COLOR = HexColor("#1a5276")
SECONDARY_COLOR = HexColor("#2e86c1")
LIGHT_BG = HexColor("#eaf2f8")
WHITE = colors.white
BLACK = colors.black
GREY = HexColor("#7f8c8d")

MESES_ES = {
    1: "enero", 2: "febrero", 3: "marzo", 4: "abril",
    5: "mayo", 6: "junio", 7: "julio", 8: "agosto",
    9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre",
}


def _fecha_es() -> str:
    now = datetime.now()
    return f"{now.day} de {MESES_ES[now.month]} de {now.year}"


def _get_dominant(counts_dict: dict) -> tuple:
    if not counts_dict:
        return ("N/A", 0)
    key = max(counts_dict, key=counts_dict.get)
    return (key, counts_dict[key])


def _fig_to_image(fig, width=450, height=300):
    if fig is None:
        return None
    try:
        img_bytes = fig.to_image(format="png", width=width, height=height)
        buf = io.BytesIO(img_bytes)
        img = Image(buf, width=width * 0.75, height=height * 0.75)
        return img
    except Exception:
        try:
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            fig.write_image(tmp.name, format="png", width=width, height=height)
            tmp.close()
            img = Image(tmp.name, width=width * 0.75, height=height * 0.75)
            return img
        except Exception:
            return None


def _generate_recommendations(kpis: dict, gap_analysis: dict) -> list:
    recommendations = []

    sentiment_gap = gap_analysis.get("sentiment_gap", {})
    neg_gap_val = sentiment_gap.get("Negativo", {}).get("gap", 0)
    web_neg = sentiment_gap.get("Negativo", {}).get("WEB", 0)
    survey_neg = sentiment_gap.get("Negativo", {}).get("SURVEY", 0)

    if abs(neg_gap_val) > 5:
        if neg_gap_val > 0:
            recommendations.append(
                "<b>1. Gestión de la Percepción Online:</b> "
                f"La proporción de sentimiento negativo en reseñas web ({web_neg:.1f}%) "
                f"supera al de encuestas internas ({survey_neg:.1f}%) en {abs(neg_gap_val):.1f} puntos. "
                "Se recomienda implementar un protocolo de respuesta activa en plataformas de reseñas, "
                "abordando las quejas públicas en menos de 24 horas y ofreciendo soluciones concretas "
                "para mejorar la imagen digital del hotel."
            )
        else:
            recommendations.append(
                "<b>1. Mejora de la Experiencia Interna:</b> "
                f"La proporción de sentimiento negativo en encuestas ({survey_neg:.1f}%) "
                f"supera al de reseñas web ({web_neg:.1f}%) en {abs(neg_gap_val):.1f} puntos. "
                "Se recomienda revisar los procesos operativos internos que generan insatisfacción "
                "no expresada públicamente, enfocándose en los puntos de contacto donde el huésped "
                "reporta mayor fricción."
            )
    else:
        recommendations.append(
            "<b>1. Mantener la Coherencia de Percepción:</b> "
            "La brecha de sentimiento negativo entre canales es reducida, lo cual indica consistencia. "
            "Se recomienda seguir monitoreando ambos canales para detectar desviaciones tempranas "
            "y mantener la alineación entre la experiencia percibida y la reportada internamente."
        )

    topic_gap = gap_analysis.get("topic_gap", {})
    if topic_gap:
        worst_topic = max(topic_gap, key=lambda t: abs(topic_gap[t].get("gap", 0)))
        worst_data = topic_gap[worst_topic]
        gap_val = worst_data.get("gap", 0)
        recommendations.append(
            f"<b>2. Foco en Tópico Crítico - {worst_topic}:</b> "
            f"Este tópico presenta la mayor brecha entre canales "
            f"(Web: {worst_data.get('WEB', 0):.1f}%, Encuestas: {worst_data.get('SURVEY', 0):.1f}%, "
            f"brecha: {gap_val:+.1f} pp). "
            "Se recomienda realizar un análisis causal de las menciones relacionadas con este tópico "
            "y definir un plan de acción específico con responsables y plazos para cerrar la brecha "
            "en los próximos 90 días."
        )
    else:
        recommendations.append(
            "<b>2. Diversificación del Análisis Temático:</b> "
            "No se identificaron brechas significativas por tópico. Se recomienda ampliar las categorías "
            "de análisis para capturar matices adicionales en el feedback de los huéspedes."
        )

    inconsistency_rate = kpis.get("inconsistency_rate", 0)
    if inconsistency_rate > 10:
        recommendations.append(
            f"<b>3. Reducción de Inconsistencias:</b> "
            f"La tasa de inconsistencias detectadas es del {inconsistency_rate:.1f}%, "
            "lo cual indica desalineación entre las calificaciones numéricas y el contenido textual. "
            "Se recomienda revisar el diseño de las encuestas internas para evitar ambigüedades, "
            "y capacitar al personal de recepción en la correcta captura de feedback para reducir "
            "esta tasa por debajo del 5%."
        )
    else:
        recommendations.append(
            f"<b>3. Calidad de Datos Consistente:</b> "
            f"La tasa de inconsistencias es del {inconsistency_rate:.1f}%, un nivel aceptable. "
            "Se recomienda mantener los controles de calidad actuales y realizar auditorías "
            "trimestrales para asegurar que la integridad de los datos se preserve a largo plazo."
        )

    nps = kpis.get("nps", 0)
    csat = kpis.get("csat", 0)
    if nps < 30:
        recommendations.append(
            f"<b>4. Programa de Fidelización y NPS:</b> "
            f"El NPS actual de {nps} se ubica en una zona de mejora. "
            "Se recomienda implementar un programa de seguimiento post-estancia que incluya "
            "contacto personalizado con detractores dentro de las 48 horas, identificación de "
            "patrones recurrentes en sus quejas, y un programa de recuperación de servicio "
            "que convierta detractores en promotores."
        )
    elif nps < 50:
        recommendations.append(
            f"<b>4. Potenciar Promotores:</b> "
            f"El NPS de {nps} es positivo pero tiene margen de crecimiento. "
            f"Con un CSAT del {csat:.1f}%, se recomienda crear un programa de embajadores "
            "que incentive a los promotores a compartir sus experiencias en plataformas públicas, "
            "amplificando así la reputación positiva del hotel."
        )
    else:
        recommendations.append(
            f"<b>4. Excelencia Sostenida:</b> "
            f"El NPS de {nps} y el CSAT de {csat:.1f}% reflejan un alto nivel de satisfacción. "
            "Se recomienda documentar las mejores prácticas actuales, compartirlas entre todas "
            "las áreas del hotel y establecer benchmarks internos para mantener estos estándares "
            "de manera consistente."
        )

    return recommendations


def _build_styles():
    base = getSampleStyleSheet()

    styles = {
        "cover_hotel": ParagraphStyle(
            "cover_hotel",
            parent=base["Title"],
            fontSize=28,
            textColor=PRIMARY_COLOR,
            alignment=1,
            spaceAfter=12,
            fontName="Helvetica-Bold",
        ),
        "cover_title": ParagraphStyle(
            "cover_title",
            parent=base["Title"],
            fontSize=20,
            textColor=SECONDARY_COLOR,
            alignment=1,
            spaceAfter=8,
            fontName="Helvetica",
        ),
        "cover_subtitle": ParagraphStyle(
            "cover_subtitle",
            parent=base["Normal"],
            fontSize=13,
            textColor=GREY,
            alignment=1,
            spaceAfter=6,
        ),
        "cover_date": ParagraphStyle(
            "cover_date",
            parent=base["Normal"],
            fontSize=12,
            textColor=GREY,
            alignment=1,
            spaceAfter=6,
        ),
        "heading1": ParagraphStyle(
            "heading1",
            parent=base["Heading1"],
            fontSize=16,
            textColor=PRIMARY_COLOR,
            spaceBefore=20,
            spaceAfter=10,
            fontName="Helvetica-Bold",
        ),
        "heading2": ParagraphStyle(
            "heading2",
            parent=base["Heading2"],
            fontSize=13,
            textColor=SECONDARY_COLOR,
            spaceBefore=14,
            spaceAfter=8,
            fontName="Helvetica-Bold",
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontSize=10,
            leading=14,
            spaceAfter=8,
            fontName="Helvetica",
        ),
        "body_bold": ParagraphStyle(
            "body_bold",
            parent=base["Normal"],
            fontSize=10,
            leading=14,
            spaceAfter=8,
            fontName="Helvetica-Bold",
        ),
        "recommendation": ParagraphStyle(
            "recommendation",
            parent=base["Normal"],
            fontSize=10,
            leading=14,
            spaceAfter=12,
            leftIndent=12,
            fontName="Helvetica",
        ),
    }
    return styles


def _make_table(data, col_widths=None):
    table = Table(data, colWidths=col_widths)
    style_commands = [
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
        ("TOPPADDING", (0, 1), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style_commands.append(("BACKGROUND", (0, i), (-1, i), LIGHT_BG))

    table.setStyle(TableStyle(style_commands))
    return table


def _build_cover(elements, styles, hotel_name):
    elements.append(Spacer(1, 2.5 * inch))
    elements.append(Paragraph(hotel_name, styles["cover_hotel"]))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph("Informe de Análisis de Feedback", styles["cover_title"]))
    elements.append(Spacer(1, 0.15 * inch))
    elements.append(
        Paragraph(
            "Análisis Integral de Reseñas Web y Encuestas Internas",
            styles["cover_subtitle"],
        )
    )
    elements.append(Spacer(1, 0.5 * inch))
    elements.append(Paragraph(_fecha_es(), styles["cover_date"]))
    elements.append(PageBreak())


def _build_executive_summary(elements, styles, kpis):
    elements.append(Paragraph("Resumen Ejecutivo General", styles["heading1"]))
    elements.append(
        Paragraph(
            "A continuación se presenta una tabla comparativa con los indicadores clave "
            "de desempeño (KPIs) calculados a partir de las fuentes de feedback analizadas.",
            styles["body"],
        )
    )

    data = [
        ["Indicador", "Valor"],
        ["Total Registros", str(kpis.get("total_records", 0))],
        ["Registros Web", str(kpis.get("total_web", 0))],
        ["Registros Encuestas", str(kpis.get("total_survey", 0))],
        ["NPS", str(kpis.get("nps", 0))],
        ["CSAT (%)", f"{kpis.get('csat', 0):.2f}"],
        ["Sat. Llegada (%)", f"{kpis.get('sat_llegada', 0):.2f}"],
        ["CES", f"{kpis.get('ces', 0):.2f}"],
        ["Tasa de Inconsistencias (%)", f"{kpis.get('inconsistency_rate', 0):.2f}"],
    ]

    table = _make_table(data, col_widths=[3.5 * inch, 2.5 * inch])
    elements.append(table)
    elements.append(Spacer(1, 0.3 * inch))


def _build_web_block(elements, styles, kpis, figures):
    elements.append(PageBreak())
    elements.append(Paragraph("Análisis de Reputación Web", styles["heading1"]))

    sentiment_counts = kpis.get("sentiment_counts", {})
    web_sentiments = sentiment_counts.get("WEB", {})
    total_web_sent = sum(web_sentiments.values()) if web_sentiments else 0

    if total_web_sent > 0:
        parts = []
        for sent_name in ["Positivo", "Neutral", "Negativo"]:
            count = web_sentiments.get(sent_name, 0)
            pct = count / total_web_sent * 100
            parts.append(f"{sent_name}: {count} ({pct:.1f}%)")
        dist_text = ", ".join(parts)
        elements.append(
            Paragraph(
                f"<b>Distribución de sentimiento web:</b> {dist_text}. "
                f"Total de registros web analizados: {total_web_sent}.",
                styles["body"],
            )
        )
    else:
        elements.append(
            Paragraph(
                "No se encontraron registros web con sentimiento asignado.",
                styles["body"],
            )
        )

    img = _fig_to_image(figures.get("sentiment_by_source"))
    if img:
        elements.append(Spacer(1, 0.2 * inch))
        elements.append(img)

    img2 = _fig_to_image(figures.get("topics_by_source"))
    if img2:
        elements.append(Spacer(1, 0.2 * inch))
        elements.append(img2)

    topic_counts = kpis.get("topic_counts", {})
    web_topics = topic_counts.get("WEB", {})
    dominant_sent, dominant_sent_count = _get_dominant(web_sentiments)
    dominant_topic, dominant_topic_count = _get_dominant(web_topics)

    elements.append(Spacer(1, 0.15 * inch))
    elements.append(Paragraph("Hallazgos Clave - Web", styles["heading2"]))
    elements.append(
        Paragraph(
            f"El sentimiento predominante en las reseñas web es <b>{dominant_sent}</b> "
            f"con {dominant_sent_count} menciones. El tópico más frecuente es "
            f"<b>{dominant_topic}</b> con {dominant_topic_count} menciones. "
            "Estos resultados reflejan la percepción pública del hotel en plataformas digitales "
            "y deben considerarse como un indicador directo de la reputación online.",
            styles["body"],
        )
    )


def _build_survey_block(elements, styles, kpis):
    elements.append(PageBreak())
    elements.append(Paragraph("Análisis de Operación Interna (Encuestas)", styles["heading1"]))

    sentiment_counts = kpis.get("sentiment_counts", {})
    survey_sentiments = sentiment_counts.get("SURVEY", {})
    total_survey_sent = sum(survey_sentiments.values()) if survey_sentiments else 0

    if total_survey_sent > 0:
        parts = []
        for sent_name in ["Positivo", "Neutral", "Negativo"]:
            count = survey_sentiments.get(sent_name, 0)
            pct = count / total_survey_sent * 100
            parts.append(f"{sent_name}: {count} ({pct:.1f}%)")
        dist_text = ", ".join(parts)
        elements.append(
            Paragraph(
                f"<b>Distribución de sentimiento en encuestas:</b> {dist_text}. "
                f"Total de registros de encuestas analizados: {total_survey_sent}.",
                styles["body"],
            )
        )
    else:
        elements.append(
            Paragraph(
                "No se encontraron registros de encuestas con sentimiento asignado.",
                styles["body"],
            )
        )

    topic_counts = kpis.get("topic_counts", {})
    survey_topics = topic_counts.get("SURVEY", {})
    dominant_sent, dominant_sent_count = _get_dominant(survey_sentiments)
    dominant_topic, dominant_topic_count = _get_dominant(survey_topics)

    elements.append(Spacer(1, 0.15 * inch))
    elements.append(Paragraph("Hallazgos Clave - Encuestas", styles["heading2"]))
    elements.append(
        Paragraph(
            f"El sentimiento predominante en las encuestas internas es <b>{dominant_sent}</b> "
            f"con {dominant_sent_count} menciones. El tópico más frecuente es "
            f"<b>{dominant_topic}</b> con {dominant_topic_count} menciones. "
            "Estos datos representan la voz directa del huésped capturada durante su estancia "
            "y permiten identificar oportunidades de mejora en la operación diaria del hotel.",
            styles["body"],
        )
    )


def _build_gap_analysis(elements, styles, kpis, gap_analysis, figures):
    elements.append(PageBreak())
    elements.append(Paragraph("Diagnóstico de Brechas (Gap Analysis)", styles["heading1"]))

    # Sentiment gap table
    sentiment_gap = gap_analysis.get("sentiment_gap", {})
    if sentiment_gap:
        elements.append(Paragraph("Brecha de Sentimiento", styles["heading2"]))
        data = [["Sentimiento", "Web %", "Encuestas %", "Brecha"]]
        for sent_name, vals in sentiment_gap.items():
            data.append([
                sent_name,
                f"{vals.get('WEB', 0):.2f}",
                f"{vals.get('SURVEY', 0):.2f}",
                f"{vals.get('gap', 0):+.2f}",
            ])
        table = _make_table(data, col_widths=[2 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])
        elements.append(table)
        elements.append(Spacer(1, 0.2 * inch))

    # Topic gap table
    topic_gap = gap_analysis.get("topic_gap", {})
    if topic_gap:
        elements.append(Paragraph("Brecha de Tópicos", styles["heading2"]))
        data = [["Tópico", "Web %", "Encuestas %", "Brecha"]]
        for topic_name, vals in topic_gap.items():
            data.append([
                topic_name,
                f"{vals.get('WEB', 0):.2f}",
                f"{vals.get('SURVEY', 0):.2f}",
                f"{vals.get('gap', 0):+.2f}",
            ])
        table = _make_table(data, col_widths=[2 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])
        elements.append(table)
        elements.append(Spacer(1, 0.2 * inch))

    img = _fig_to_image(figures.get("gap_analysis"))
    if img:
        elements.append(img)
        elements.append(Spacer(1, 0.3 * inch))

    # Recommendations
    elements.append(Paragraph("Recomendaciones Estratégicas", styles["heading1"]))
    elements.append(
        Paragraph(
            "Con base en el análisis integral de los datos recopilados, se presentan las "
            "siguientes recomendaciones estratégicas para la mejora continua del hotel:",
            styles["body"],
        )
    )

    recommendations = _generate_recommendations(kpis, gap_analysis)
    for rec in recommendations:
        elements.append(Paragraph(rec, styles["recommendation"]))


def generate_pdf(
    hotel_name: str,
    kpis: dict,
    gap_analysis: dict,
    df: pd.DataFrame,
    figures: dict,
) -> bytes:
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        topMargin=1 * inch,
        bottomMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        title=f"Informe de Feedback - {hotel_name}",
        author="Sistema de Análisis de Feedback Hotelero",
    )

    styles = _build_styles()
    elements = []

    _build_cover(elements, styles, hotel_name)
    _build_executive_summary(elements, styles, kpis)
    _build_web_block(elements, styles, kpis, figures)
    _build_survey_block(elements, styles, kpis)
    _build_gap_analysis(elements, styles, kpis, gap_analysis, figures)

    doc.build(elements)
    return buffer.getvalue()
