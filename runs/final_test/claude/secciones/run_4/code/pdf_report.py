"""Generación de reporte PDF profesional con ReportLab — SPEC §9."""

import io
import os
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

import kpis


def _get_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle",
        fontSize=28,
        leading=34,
        alignment=TA_CENTER,
        spaceAfter=20,
        textColor=colors.HexColor("#1a237e"),
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="CoverSubtitle",
        fontSize=14,
        leading=18,
        alignment=TA_CENTER,
        spaceAfter=10,
        textColor=colors.HexColor("#424242"),
    ))
    styles.add(ParagraphStyle(
        name="SectionTitle",
        fontSize=16,
        leading=20,
        spaceBefore=20,
        spaceAfter=10,
        textColor=colors.HexColor("#1a237e"),
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="SubSection",
        fontSize=12,
        leading=15,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#303f9f"),
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="BodyText2",
        fontSize=10,
        leading=13,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="Recommendation",
        fontSize=10,
        leading=13,
        alignment=TA_LEFT,
        leftIndent=20,
        spaceAfter=8,
        textColor=colors.HexColor("#1b5e20"),
        fontName="Helvetica-Oblique",
    ))
    return styles


def _make_table(data: list[list], col_widths=None) -> Table:
    style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f5f5f5"), colors.white]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])
    t = Table(data, colWidths=col_widths)
    t.setStyle(style)
    return t


def _add_chart_image(elements: list, fig, width=5.5 * inch, height=3 * inch):
    img_bytes = fig.to_image(format="png", width=800, height=450, scale=2)
    img_buf = io.BytesIO(img_bytes)
    img = Image(img_buf, width=width, height=height)
    elements.append(img)
    elements.append(Spacer(1, 12))


def _generate_insights(kpi_data: dict, gap_df) -> list[str]:
    insights = []

    nps = kpi_data.get("nps")
    if nps is not None:
        if nps >= 50:
            insights.append(f"El NPS de {nps} indica una excelente lealtad de los huéspedes. La mayoría son promotores activos.")
        elif nps >= 0:
            insights.append(f"El NPS de {nps} es aceptable pero mejorable. Existe una base de promotores que puede crecer.")
        else:
            insights.append(f"El NPS de {nps} es negativo, lo que indica más detractores que promotores. Se requiere intervención urgente.")

    csat_web = kpi_data.get("csat_web")
    csat_survey = kpi_data.get("csat_survey")
    if csat_web is not None and csat_survey is not None:
        diff = abs(csat_web - csat_survey)
        if diff > 15:
            higher = "reseñas web" if csat_web > csat_survey else "encuestas internas"
            insights.append(
                f"Existe una brecha significativa de {diff:.1f}pp entre el CSAT web ({csat_web}%) "
                f"y el de encuestas ({csat_survey}%). Las {higher} son más favorables."
            )

    inc_rate = kpi_data.get("inconsistency_rate")
    if inc_rate is not None and inc_rate > 5:
        insights.append(
            f"La tasa de inconsistencias es del {inc_rate}%, lo que sugiere "
            f"posibles sesgos en las calificaciones numéricas o respuestas apresuradas."
        )

    if not gap_df.empty and "Negativo" in gap_df.columns:
        try:
            web_neg = gap_df.loc["WEB", "Negativo"] if "WEB" in gap_df.index else 0
            survey_neg = gap_df.loc["SURVEY", "Negativo"] if "SURVEY" in gap_df.index else 0
            if web_neg > survey_neg + 10:
                insights.append(
                    f"Los comentarios web muestran un {web_neg:.1f}% de sentimiento negativo frente "
                    f"al {survey_neg:.1f}% en encuestas, sugiriendo que la percepción pública es peor "
                    f"que la experiencia reportada internamente."
                )
            elif survey_neg > web_neg + 10:
                insights.append(
                    f"Las encuestas internas muestran más negatividad ({survey_neg:.1f}%) que las reseñas "
                    f"web ({web_neg:.1f}%), lo que podría indicar que los huéspedes reservan sus quejas "
                    f"para canales privados."
                )
        except (KeyError, TypeError):
            pass

    if not insights:
        insights.append("Los datos recopilados aún no son suficientes para generar insights significativos.")

    return insights


def _generate_recommendations(kpi_data: dict, gap_df) -> list[str]:
    recs = []

    nps = kpi_data.get("nps")
    if nps is not None and nps < 30:
        recs.append(
            "1. Programa de recuperación de detractores: Implementar un sistema de seguimiento "
            "post-estancia para contactar a huéspedes con NPS bajo en las 24 horas siguientes "
            "a su salida y ofrecer soluciones compensatorias."
        )

    inc_rate = kpi_data.get("inconsistency_rate")
    if inc_rate is not None and inc_rate > 5:
        recs.append(
            "2. Auditoría de consistencia en feedback: Revisar los procesos de recolección "
            "de encuestas para reducir la tasa de inconsistencias. Considerar la simplificación "
            "de la escala de valoración o añadir preguntas de verificación."
        )

    if not gap_df.empty and "Negativo" in gap_df.columns:
        try:
            web_neg = gap_df.loc["WEB", "Negativo"] if "WEB" in gap_df.index else 0
            if web_neg > 30:
                recs.append(
                    "3. Gestión de reputación online: Designar un responsable de respuesta a reseñas "
                    "negativas en plataformas públicas dentro de las 48 horas. Implementar protocolos "
                    "de respuesta empática y resolución visible."
                )
        except (KeyError, TypeError):
            pass

    csat_web = kpi_data.get("csat_web")
    if csat_web is not None and csat_web < 70:
        recs.append(
            "4. Plan de mejora operativa: Focalizar inversión en las áreas con mayor concentración "
            "de comentarios negativos. Establecer objetivos trimestrales de mejora del CSAT "
            "con indicadores intermedios semanales."
        )

    if len(recs) < 4:
        defaults = [
            "Capacitación continua del personal: Implementar programas de formación trimestrales "
            "enfocados en las áreas temáticas con mayor volumen de quejas identificadas por el análisis NLP.",
            "Monitoreo en tiempo real: Establecer un dashboard operativo con alertas automáticas "
            "cuando el sentimiento negativo supere umbrales predefinidos por categoría.",
            "Programa de fidelización: Crear incentivos para que los promotores compartan su "
            "experiencia en plataformas públicas, mejorando la reputación online.",
            "Benchmarking competitivo: Comparar periódicamente los KPIs con establecimientos "
            "similares de la zona para identificar ventajas competitivas y áreas de mejora.",
        ]
        idx = len(recs) + 1
        for d in defaults:
            if len(recs) >= 4:
                break
            recs.append(f"{idx}. {d}")
            idx += 1

    return recs[:4]


def generate_pdf(hotel_name: str, chart_figures: dict | None = None) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        topMargin=1 * inch, bottomMargin=0.75 * inch,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
    )
    styles = _get_styles()
    elements = []

    # --- BLOQUE 1: Portada ---
    elements.append(Spacer(1, 2 * inch))
    elements.append(Paragraph("Informe de Análisis", styles["CoverTitle"]))
    elements.append(Paragraph("Feedback Hotelero", styles["CoverTitle"]))
    elements.append(Spacer(1, 0.5 * inch))
    elements.append(Paragraph(hotel_name, styles["CoverSubtitle"]))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph(
        f"Fecha de generación: {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        styles["CoverSubtitle"],
    ))
    elements.append(Paragraph("Versión del prompt: v1.0", styles["CoverSubtitle"]))
    elements.append(PageBreak())

    kpi_data = kpis.get_all_kpis()
    gap_df = kpis.get_gap_analysis()

    # --- BLOQUE 2: Resumen Ejecutivo ---
    elements.append(Paragraph("1. Resumen Ejecutivo General", styles["SectionTitle"]))
    elements.append(Paragraph(
        "A continuación se presenta una tabla comparativa de los indicadores clave "
        "de desempeño (KPIs) calculados a partir de las reseñas web y encuestas internas.",
        styles["BodyText2"],
    ))
    elements.append(Spacer(1, 10))

    kpi_table_data = [
        ["KPI", "Reseñas Web", "Encuestas", "Global"],
        ["CSAT (%)",
         f"{kpi_data['csat_web']:.1f}" if kpi_data["csat_web"] is not None else "N/A",
         f"{kpi_data['csat_survey']:.1f}" if kpi_data["csat_survey"] is not None else "N/A",
         f"{kpi_data['csat_global']:.1f}" if kpi_data["csat_global"] is not None else "N/A"],
        ["CES (promedio)",
         f"{kpi_data['ces_web']:.2f}" if kpi_data["ces_web"] is not None else "N/A",
         f"{kpi_data['ces_survey']:.2f}" if kpi_data["ces_survey"] is not None else "N/A",
         "—"],
        ["NPS", "—",
         f"{kpi_data['nps']:.1f}" if kpi_data["nps"] is not None else "N/A",
         "—"],
        ["Sat. Llegada (%)", "—",
         f"{kpi_data['sat_llegada']:.1f}" if kpi_data["sat_llegada"] is not None else "N/A",
         "—"],
        ["Inconsistencias (%)",
         f"{kpi_data['inconsistency_rate_web']:.1f}" if kpi_data["inconsistency_rate_web"] is not None else "N/A",
         f"{kpi_data['inconsistency_rate_survey']:.1f}" if kpi_data["inconsistency_rate_survey"] is not None else "N/A",
         f"{kpi_data['inconsistency_rate']:.1f}" if kpi_data["inconsistency_rate"] is not None else "N/A"],
        ["Total registros",
         str(kpi_data["total_web"]),
         str(kpi_data["total_survey"]),
         str(kpi_data["total"])],
    ]
    elements.append(_make_table(kpi_table_data, col_widths=[2 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch]))
    elements.append(Spacer(1, 15))

    # Insights automáticos
    elements.append(Paragraph("Insights Clave", styles["SubSection"]))
    for insight in _generate_insights(kpi_data, gap_df):
        elements.append(Paragraph(f"• {insight}", styles["BodyText2"]))
    elements.append(PageBreak())

    # --- BLOQUE 3: Reputación Web ---
    elements.append(Paragraph("2. Bloque Granular — Reputación Web", styles["SectionTitle"]))
    elements.append(Paragraph(
        "Análisis detallado de las reseñas públicas recopiladas de plataformas web. "
        "Se presentan distribuciones de sentimiento y tópicos identificados por el motor NLP.",
        styles["BodyText2"],
    ))
    elements.append(Spacer(1, 10))

    sent_web = kpis.get_sentiment_distribution("WEB")
    if not sent_web.empty:
        elements.append(Paragraph("Distribución de Sentimiento (Web)", styles["SubSection"]))
        sent_table = [["Sentimiento", "Cantidad"]] + sent_web.values.tolist()
        elements.append(_make_table(sent_table, col_widths=[3 * inch, 2 * inch]))
        elements.append(Spacer(1, 10))

    topic_web = kpis.get_topic_distribution("WEB")
    if not topic_web.empty:
        elements.append(Paragraph("Distribución de Tópicos (Web)", styles["SubSection"]))
        topic_table = [["Tópico", "Cantidad"]] + topic_web.values.tolist()
        elements.append(_make_table(topic_table, col_widths=[3 * inch, 2 * inch]))
        elements.append(Spacer(1, 10))

    if chart_figures and "sentiment_web" in chart_figures:
        try:
            _add_chart_image(elements, chart_figures["sentiment_web"])
        except Exception:
            pass
    if chart_figures and "topic_web" in chart_figures:
        try:
            _add_chart_image(elements, chart_figures["topic_web"])
        except Exception:
            pass

    elements.append(PageBreak())

    # --- BLOQUE 4: Operación Interna ---
    elements.append(Paragraph("3. Bloque Granular — Operación Interna", styles["SectionTitle"]))
    elements.append(Paragraph(
        "Análisis cualitativo de las encuestas internas de satisfacción. "
        "Estas respuestas reflejan la percepción directa del huésped en un canal privado.",
        styles["BodyText2"],
    ))
    elements.append(Spacer(1, 10))

    sent_survey = kpis.get_sentiment_distribution("SURVEY")
    if not sent_survey.empty:
        elements.append(Paragraph("Distribución de Sentimiento (Encuestas)", styles["SubSection"]))
        sent_table = [["Sentimiento", "Cantidad"]] + sent_survey.values.tolist()
        elements.append(_make_table(sent_table, col_widths=[3 * inch, 2 * inch]))
        elements.append(Spacer(1, 10))

    topic_survey = kpis.get_topic_distribution("SURVEY")
    if not topic_survey.empty:
        elements.append(Paragraph("Distribución de Tópicos (Encuestas)", styles["SubSection"]))
        topic_table = [["Tópico", "Cantidad"]] + topic_survey.values.tolist()
        elements.append(_make_table(topic_table, col_widths=[3 * inch, 2 * inch]))
        elements.append(Spacer(1, 10))

    if chart_figures and "sentiment_survey" in chart_figures:
        try:
            _add_chart_image(elements, chart_figures["sentiment_survey"])
        except Exception:
            pass
    if chart_figures and "topic_survey" in chart_figures:
        try:
            _add_chart_image(elements, chart_figures["topic_survey"])
        except Exception:
            pass

    elements.append(PageBreak())

    # --- BLOQUE 5: Diagnóstico de Brechas y Recomendaciones ---
    elements.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["SectionTitle"]))

    elements.append(Paragraph("Gap Analysis: Web vs. Encuestas", styles["SubSection"]))
    if not gap_df.empty:
        elements.append(Paragraph(
            "Comparativa porcentual de la distribución de sentimiento entre fuentes externas (web) "
            "e internas (encuestas). Las diferencias significativas revelan brechas de percepción.",
            styles["BodyText2"],
        ))
        gap_table_data = [["Fuente"] + list(gap_df.columns)]
        for idx_name, row in gap_df.iterrows():
            gap_table_data.append([str(idx_name)] + [f"{v:.1f}%" for v in row.values])
        elements.append(_make_table(gap_table_data))
        elements.append(Spacer(1, 15))
    else:
        elements.append(Paragraph("No hay datos suficientes para el análisis de brechas.", styles["BodyText2"]))

    if chart_figures and "gap" in chart_figures:
        try:
            _add_chart_image(elements, chart_figures["gap"])
        except Exception:
            pass

    elements.append(Paragraph("Recomendaciones Estratégicas", styles["SubSection"]))
    for rec in _generate_recommendations(kpi_data, gap_df):
        elements.append(Paragraph(rec, styles["Recommendation"]))
        elements.append(Spacer(1, 4))

    doc.build(elements)
    return buffer.getvalue()
