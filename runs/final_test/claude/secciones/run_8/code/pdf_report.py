"""Generación de reporte PDF profesional con ReportLab."""

import io
import os
import tempfile
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, HRFlowable,
)

import kpis as kpis_mod
import charts

styles = getSampleStyleSheet()

TITLE_STYLE = ParagraphStyle(
    "CustomTitle", parent=styles["Title"], fontSize=28, spaceAfter=30,
    textColor=colors.HexColor("#2c3e50"), alignment=TA_CENTER,
)
HEADING_STYLE = ParagraphStyle(
    "CustomH1", parent=styles["Heading1"], fontSize=16, spaceAfter=12,
    textColor=colors.HexColor("#2c3e50"), spaceBefore=20,
)
SUBHEADING_STYLE = ParagraphStyle(
    "CustomH2", parent=styles["Heading2"], fontSize=13, spaceAfter=8,
    textColor=colors.HexColor("#34495e"), spaceBefore=14,
)
BODY_STYLE = ParagraphStyle(
    "CustomBody", parent=styles["Normal"], fontSize=10, leading=14,
    alignment=TA_JUSTIFY, spaceAfter=8,
)
CENTER_STYLE = ParagraphStyle(
    "Center", parent=styles["Normal"], alignment=TA_CENTER, fontSize=10,
)


def _fig_to_image(fig: go.Figure, width: float = 5.5 * inch, height: float = 3 * inch) -> Image:
    img_bytes = fig.to_image(format="png", width=700, height=380, scale=2)
    buf = io.BytesIO(img_bytes)
    return Image(buf, width=width, height=height)


def _make_table(headers: list, rows: list, col_widths=None) -> Table:
    data = [headers] + rows
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
        ("TOPPADDING", (0, 1), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#ecf0f1")]),
    ]))
    return t


def _generate_recommendations(gap_data: dict, kpi_results: dict) -> list[str]:
    recs = []

    neg_gap = gap_data.get("sent_negativo_gap", 0)
    if neg_gap > 5:
        recs.append(
            "PRIORIDAD ALTA - Percepción pública: El sentimiento negativo en reseñas web "
            f"supera al de encuestas internas en {abs(neg_gap):.1f} pp. Se recomienda implementar "
            "un protocolo de respuesta activa en plataformas de reseñas y capacitar al equipo "
            "en gestión de quejas públicas."
        )
    elif neg_gap < -5:
        recs.append(
            "ATENCIÓN - Brecha interna: Las encuestas internas muestran mayor insatisfacción "
            f"que las reseñas públicas ({abs(neg_gap):.1f} pp de diferencia). Se recomienda "
            "revisar procesos operativos internos y realizar sesiones de feedback con el personal."
        )

    neg_topics_web = gap_data.get("neg_topics_web", {})
    neg_topics_survey = gap_data.get("neg_topics_survey", {})
    all_neg = {}
    for t, c in neg_topics_web.items():
        all_neg[t] = all_neg.get(t, 0) + c
    for t, c in neg_topics_survey.items():
        all_neg[t] = all_neg.get(t, 0) + c

    if all_neg:
        worst = max(all_neg, key=all_neg.get)
        action_map = {
            "Staff": "reforzar la capacitación del personal en atención al cliente y protocolos de servicio",
            "Limpieza": "auditar y mejorar los protocolos de housekeeping, incluyendo inspecciones sorpresa",
            "Comida": "renovar el menú del restaurante y mejorar la calidad de los ingredientes del buffet",
            "Precio": "revisar la estrategia de precios y comunicar mejor el valor agregado de los servicios",
            "Instalaciones": "crear un plan de mantenimiento preventivo y renovación de áreas comunes",
            "Check-in/out": "digitalizar y agilizar el proceso de check-in/out con tecnología de autoservicio",
        }
        recs.append(
            f"ÁREA CRÍTICA - {worst}: Este tópico concentra la mayor cantidad de menciones negativas. "
            f"Se recomienda {action_map.get(worst, 'tomar acciones correctivas inmediatas')}."
        )

    kpi_survey = kpi_results.get("kpis_survey", {})
    nps = kpi_survey.get("nps")
    if nps is not None and nps < 0:
        recs.append(
            f"NPS NEGATIVO ({nps:.1f}): Los detractores superan a los promotores. "
            "Se recomienda implementar un programa de recuperación de huéspedes insatisfechos "
            "con seguimiento post-estancia y compensaciones estratégicas."
        )
    elif nps is not None and nps < 30:
        recs.append(
            f"NPS MEJORABLE ({nps:.1f}): Se recomienda crear un programa de fidelización "
            "que incentive a los huéspedes satisfechos a convertirse en promotores activos."
        )

    inc_rate = kpi_results.get("tasa_inconsistencias", 0)
    if inc_rate > 15:
        recs.append(
            f"INCONSISTENCIAS ELEVADAS ({inc_rate:.1f}%): Existe una discrepancia significativa "
            "entre calificaciones numéricas y comentarios textuales. Se recomienda revisar "
            "el diseño de encuestas y validar la comprensión de las escalas por parte de los huéspedes."
        )

    while len(recs) < 4:
        fillers = [
            "MEJORA CONTINUA: Implementar reuniones semanales de revisión de feedback "
            "con todos los departamentos para identificar tendencias tempranas.",
            "MONITOREO DIGITAL: Establecer alertas automáticas para reseñas negativas "
            "en plataformas web y garantizar respuesta en menos de 24 horas.",
            "BENCHMARKING: Realizar análisis comparativo trimestral contra competidores "
            "directos para identificar oportunidades de diferenciación.",
            "CULTURA DE SERVICIO: Crear un programa de reconocimiento para empleados "
            "que reciban menciones positivas en reseñas de huéspedes.",
        ]
        for f in fillers:
            if f not in recs and len(recs) < 4:
                recs.append(f)

    return recs[:4]


def generate_pdf(hotel_name: str, df: pd.DataFrame, kpi_results: dict, gap_data: dict) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        topMargin=1 * inch, bottomMargin=0.75 * inch,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
    )
    story = []

    # --- 1. PORTADA ---
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph("Informe de Análisis", TITLE_STYLE))
    story.append(Paragraph("Feedback Hotelero", TITLE_STYLE))
    story.append(Spacer(1, 0.5 * inch))
    story.append(HRFlowable(width="60%", color=colors.HexColor("#2c3e50"), thickness=2))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(f"<b>{hotel_name}</b>", CENTER_STYLE))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(f"Fecha: {datetime.now().strftime('%d/%m/%Y')}", CENTER_STYLE))
    story.append(Paragraph(f"Registros analizados: {len(df)}", CENTER_STYLE))
    story.append(PageBreak())

    # --- 2. RESUMEN EJECUTIVO ---
    story.append(Paragraph("1. Resumen Ejecutivo General", HEADING_STYLE))
    story.append(Paragraph(
        f"Este informe analiza un total de <b>{kpi_results['total_registros']}</b> registros de feedback "
        f"del hotel <b>{hotel_name}</b>, compuestos por <b>{kpi_results['total_web']}</b> reseñas web "
        f"y <b>{kpi_results['total_survey']}</b> encuestas internas.",
        BODY_STYLE,
    ))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("Tabla Comparativa de KPIs", SUBHEADING_STYLE))
    kw = kpi_results.get("kpis_web", {})
    ks = kpi_results.get("kpis_survey", {})
    kg = kpi_results.get("kpis_global", {})

    def _fmt(v):
        if v is None:
            return "N/A"
        return f"{v:.1f}"

    kpi_rows = [
        ["Sat. Llegada (%)", _fmt(kw.get("sat_llegada")), _fmt(ks.get("sat_llegada")), _fmt(kg.get("sat_llegada"))],
        ["NPS", _fmt(kw.get("nps")), _fmt(ks.get("nps")), _fmt(kg.get("nps"))],
        ["CSAT (%)", _fmt(kw.get("csat")), _fmt(ks.get("csat")), _fmt(kg.get("csat"))],
        ["CES (1-5)", _fmt(kw.get("ces")), _fmt(ks.get("ces")), _fmt(kg.get("ces"))],
    ]
    t = _make_table(["KPI", "Web", "Encuestas", "Global"], kpi_rows, col_widths=[2 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])
    story.append(t)
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph(
        f"La tasa de inconsistencias detectada es del <b>{kpi_results['tasa_inconsistencias']:.1f}%</b> "
        f"({kpi_results['total_inconsistencias']} registros con discrepancia entre calificación numérica y sentimiento textual).",
        BODY_STYLE,
    ))

    # Gráfica de sentimiento comparativo
    try:
        fig_sent = charts.sentiment_comparison_bar(
            kpi_results["sentiment_web"], kpi_results["sentiment_survey"]
        )
        story.append(_fig_to_image(fig_sent))
    except Exception:
        story.append(Paragraph("<i>No se pudo generar la gráfica de sentimiento comparativo.</i>", BODY_STYLE))

    story.append(PageBreak())

    # --- 3. BLOQUE REPUTACIÓN WEB ---
    story.append(Paragraph("2. Reputación Web - Análisis Granular", HEADING_STYLE))
    story.append(Paragraph(
        f"Se analizaron <b>{kpi_results['total_web']}</b> reseñas web de plataformas públicas.",
        BODY_STYLE,
    ))

    story.append(Paragraph("Distribución de Sentimiento - Reseñas Web", SUBHEADING_STYLE))
    try:
        fig_sw = charts.sentiment_pie(kpi_results["sentiment_web"], "Sentimiento - Reseñas Web")
        story.append(_fig_to_image(fig_sw))
    except Exception:
        story.append(Paragraph("<i>No se pudo generar la gráfica.</i>", BODY_STYLE))

    story.append(Paragraph("Tópicos Principales - Reseñas Web", SUBHEADING_STYLE))
    try:
        fig_tw = charts.topic_bar(kpi_results["topic_web"], "Tópicos - Reseñas Web")
        story.append(_fig_to_image(fig_tw))
    except Exception:
        story.append(Paragraph("<i>No se pudo generar la gráfica.</i>", BODY_STYLE))

    # Análisis cualitativo web
    sw = kpi_results["sentiment_web"]
    total_sw = max(sum(sw.values()), 1)
    story.append(Paragraph(
        f"De las reseñas web analizadas, el <b>{round(sw.get('Positivo', 0)/total_sw*100, 1)}%</b> "
        f"refleja sentimiento positivo, el <b>{round(sw.get('Neutral', 0)/total_sw*100, 1)}%</b> "
        f"es neutral y el <b>{round(sw.get('Negativo', 0)/total_sw*100, 1)}%</b> es negativo.",
        BODY_STYLE,
    ))

    story.append(PageBreak())

    # --- 4. BLOQUE OPERACIÓN INTERNA ---
    story.append(Paragraph("3. Operación Interna - Encuestas Privadas", HEADING_STYLE))
    story.append(Paragraph(
        f"Se analizaron <b>{kpi_results['total_survey']}</b> encuestas internas de huéspedes.",
        BODY_STYLE,
    ))

    story.append(Paragraph("Distribución de Sentimiento - Encuestas", SUBHEADING_STYLE))
    try:
        fig_ss = charts.sentiment_pie(kpi_results["sentiment_survey"], "Sentimiento - Encuestas")
        story.append(_fig_to_image(fig_ss))
    except Exception:
        story.append(Paragraph("<i>No se pudo generar la gráfica.</i>", BODY_STYLE))

    story.append(Paragraph("Tópicos Principales - Encuestas", SUBHEADING_STYLE))
    try:
        fig_ts = charts.topic_bar(kpi_results["topic_survey"], "Tópicos - Encuestas")
        story.append(_fig_to_image(fig_ts))
    except Exception:
        story.append(Paragraph("<i>No se pudo generar la gráfica.</i>", BODY_STYLE))

    ss = kpi_results["sentiment_survey"]
    total_ss = max(sum(ss.values()), 1)
    story.append(Paragraph(
        f"De las encuestas internas, el <b>{round(ss.get('Positivo', 0)/total_ss*100, 1)}%</b> "
        f"refleja sentimiento positivo, el <b>{round(ss.get('Neutral', 0)/total_ss*100, 1)}%</b> "
        f"es neutral y el <b>{round(ss.get('Negativo', 0)/total_ss*100, 1)}%</b> es negativo.",
        BODY_STYLE,
    ))

    story.append(PageBreak())

    # --- 5. DIAGNÓSTICO DE BRECHAS Y RECOMENDACIONES ---
    story.append(Paragraph("4. Diagnóstico de Brechas (Gap Analysis)", HEADING_STYLE))
    story.append(Paragraph(
        "A continuación se presenta el análisis comparativo entre la percepción pública "
        "(reseñas web) y la percepción interna (encuestas) del hotel.",
        BODY_STYLE,
    ))

    story.append(Paragraph("Brechas de Sentimiento", SUBHEADING_STYLE))
    gap_rows = []
    for sent in ["Positivo", "Neutral", "Negativo"]:
        sk = sent.lower()
        gap_rows.append([
            sent,
            f"{gap_data.get(f'sent_{sk}_web', 0):.1f}%",
            f"{gap_data.get(f'sent_{sk}_survey', 0):.1f}%",
            f"{gap_data.get(f'sent_{sk}_gap', 0):+.1f} pp",
        ])
    t_gap = _make_table(
        ["Sentimiento", "Web (%)", "Encuestas (%)", "Brecha (pp)"],
        gap_rows,
        col_widths=[1.8 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch],
    )
    story.append(t_gap)
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("Comparativa de Tópicos entre Fuentes", SUBHEADING_STYLE))
    try:
        fig_tg = charts.topic_comparison_bar(gap_data.get("topic_gaps", []))
        story.append(_fig_to_image(fig_tg))
    except Exception:
        story.append(Paragraph("<i>No se pudo generar la gráfica comparativa de tópicos.</i>", BODY_STYLE))

    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph("5. Recomendaciones Estratégicas", HEADING_STYLE))
    recommendations = _generate_recommendations(gap_data, kpi_results)
    for i, rec in enumerate(recommendations, 1):
        story.append(Paragraph(f"<b>Recomendación {i}:</b> {rec}", BODY_STYLE))
        story.append(Spacer(1, 0.1 * inch))

    # Footer
    story.append(Spacer(1, 0.5 * inch))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#bdc3c7"), thickness=1))
    story.append(Paragraph(
        f"Generado automáticamente el {datetime.now().strftime('%d/%m/%Y %H:%M')} | Prompt version: v1.0",
        ParagraphStyle("Footer", parent=styles["Normal"], fontSize=8, textColor=colors.grey, alignment=TA_CENTER),
    ))

    doc.build(story)
    return buffer.getvalue()
