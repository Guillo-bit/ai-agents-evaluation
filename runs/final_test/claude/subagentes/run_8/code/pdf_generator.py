"""
pdf_generator.py
----------------
Genera un informe PDF profesional de análisis de feedback hotelero
utilizando ReportLab. Depende de kpi_calculator y database para
obtener datos y métricas.
"""

import io
import os
import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

import kpi_calculator
import database


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
DARK_BLUE = colors.HexColor("#1B2A4A")
MEDIUM_BLUE = colors.HexColor("#2C3E6B")
LIGHT_GREY = colors.HexColor("#F2F2F2")
ROW_ALT = colors.HexColor("#EAF0FB")
GREY_TEXT = colors.HexColor("#888888")
WHITE = colors.white


# ===================================================================
# Styles
# ===================================================================

def get_styles():
    """Return a dict of custom ParagraphStyle objects used throughout the report."""
    base = getSampleStyleSheet()
    styles = {}

    styles["Title"] = ParagraphStyle(
        "CustomTitle",
        parent=base["Title"],
        fontSize=24,
        fontName="Helvetica-Bold",
        alignment=TA_CENTER,
        spaceAfter=30,
        textColor=DARK_BLUE,
    )

    styles["Heading1"] = ParagraphStyle(
        "CustomHeading1",
        parent=base["Heading1"],
        fontSize=16,
        fontName="Helvetica-Bold",
        spaceAfter=12,
        spaceBefore=20,
        textColor=DARK_BLUE,
    )

    styles["Heading2"] = ParagraphStyle(
        "CustomHeading2",
        parent=base["Heading2"],
        fontSize=13,
        fontName="Helvetica-Bold",
        spaceAfter=8,
        spaceBefore=12,
    )

    styles["BodyText"] = ParagraphStyle(
        "CustomBody",
        parent=base["BodyText"],
        fontSize=10,
        leading=14,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )

    styles["Small"] = ParagraphStyle(
        "CustomSmall",
        parent=base["Normal"],
        fontSize=8,
        textColor=GREY_TEXT,
    )

    return styles


# ===================================================================
# Helper: professional table style
# ===================================================================

def _base_table_style(row_count):
    """Return a TableStyle list with dark-blue header and alternating row colours."""
    style_commands = [
        ("BACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
        ("TOPPADDING", (0, 1), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    # Alternating row colours
    for i in range(1, row_count):
        bg = ROW_ALT if i % 2 == 0 else LIGHT_GREY
        style_commands.append(("BACKGROUND", (0, i), (-1, i), bg))
    return TableStyle(style_commands)


# ===================================================================
# 1. Cover page
# ===================================================================

def create_cover_page(hotel_name, elements, styles):
    """Add a professional cover page to the elements list."""
    elements.append(Spacer(1, 6 * cm))

    elements.append(Paragraph("Informe de Análisis de Feedback", styles["Title"]))
    elements.append(Spacer(1, 0.5 * cm))

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Title"],
        fontSize=18,
        spaceAfter=20,
    )
    elements.append(Paragraph(f"Hotel: {hotel_name}", subtitle_style))
    elements.append(Spacer(1, 1 * cm))

    date_str = datetime.date.today().strftime("%d/%m/%Y")
    date_style = ParagraphStyle(
        "DateLine",
        parent=styles["BodyText"],
        alignment=TA_CENTER,
        fontSize=11,
    )
    elements.append(Paragraph(f"Fecha de generación: {date_str}", date_style))
    elements.append(Spacer(1, 2 * cm))

    footer_style = ParagraphStyle(
        "CoverFooter",
        parent=styles["Small"],
        alignment=TA_CENTER,
        fontSize=9,
        textColor=GREY_TEXT,
    )
    elements.append(
        Paragraph(
            "Generado automáticamente por el Sistema de Análisis de Feedback Hotelero",
            footer_style,
        )
    )

    elements.append(PageBreak())


# ===================================================================
# 2. Executive summary
# ===================================================================

def create_executive_summary(df, elements, styles):
    """Section 1 -- Resumen Ejecutivo General."""
    elements.append(Paragraph("1. Resumen Ejecutivo General", styles["Heading1"]))

    kpis = kpi_calculator.get_all_kpis(df)

    # KPI table -----------------------------------------------------------
    table_data = [
        ["KPI", "Valor"],
        ["Satisfacción de Llegada", f"{kpis.get('sat_llegada', 0.0)} %"],
        ["NPS", f"{kpis.get('nps', 0.0)}"],
        ["CSAT", f"{kpis.get('csat', 0.0)} %"],
        ["CES", f"{kpis.get('ces', 0.0)}"],
        ["Tasa de Inconsistencias", f"{kpis.get('inconsistency_rate', 0.0)} %"],
    ]

    col_widths = [9 * cm, 5 * cm]
    tbl = Table(table_data, colWidths=col_widths)
    tbl.setStyle(_base_table_style(len(table_data)))
    elements.append(tbl)
    elements.append(Spacer(1, 0.5 * cm))

    # Interpretive paragraph
    nps_val = kpis.get("nps", 0.0)
    nps_label = "positivo" if nps_val > 0 else ("neutro" if nps_val == 0 else "negativo")
    csat_val = kpis.get("csat", 0.0)
    csat_label = "alta" if csat_val >= 75 else ("moderada" if csat_val >= 50 else "baja")

    elements.append(
        Paragraph(
            f"El índice NPS registrado es <b>{nps_val}</b> ({nps_label}), "
            f"mientras que la satisfacción general (CSAT) se sitúa en un nivel "
            f"<b>{csat_label}</b> ({csat_val} %). La tasa de inconsistencias entre "
            f"las valoraciones numéricas y el sentimiento del texto se ubica en "
            f"<b>{kpis.get('inconsistency_rate', 0.0)} %</b>.",
            styles["BodyText"],
        )
    )
    elements.append(Spacer(1, 0.3 * cm))

    # Counts ---------------------------------------------------------------
    total_feedback = len(df) if not df.empty else 0
    web_count = len(df[df["source_type"] == "WEB"]) if not df.empty and "source_type" in df.columns else 0
    survey_count = len(df[df["source_type"] == "SURVEY"]) if not df.empty and "source_type" in df.columns else 0
    processed_count = database.get_processed_count()

    elements.append(
        Paragraph(
            f"Total de registros de feedback: <b>{total_feedback}</b> "
            f"(Web: {web_count}, Encuestas: {survey_count}). "
            f"Registros procesados por el motor de análisis: <b>{processed_count}</b>.",
            styles["BodyText"],
        )
    )
    elements.append(Spacer(1, 0.5 * cm))


# ===================================================================
# 3. Web reputation block
# ===================================================================

def create_web_reputation_block(df, elements, styles):
    """Section 2 -- Reputación Web - Análisis Granular."""
    elements.append(
        Paragraph("2. Reputación Web - Análisis Granular", styles["Heading1"])
    )

    sentiment_dist = kpi_calculator.get_sentiment_distribution(df, source_type="WEB")
    topic_dist = kpi_calculator.get_topic_distribution(df, source_type="WEB")

    # Sentiment table ------------------------------------------------------
    elements.append(Paragraph("Distribución de Sentimiento (Web)", styles["Heading2"]))

    total_sent = sum(sentiment_dist.values()) if sentiment_dist else 0
    sent_rows = [["Sentimiento", "Cantidad", "Porcentaje"]]
    for sent_label in ["Positivo", "Neutral", "Negativo"]:
        count = sentiment_dist.get(sent_label, 0)
        pct = round(count / total_sent * 100, 1) if total_sent > 0 else 0.0
        sent_rows.append([sent_label, str(count), f"{pct} %"])

    sent_tbl = Table(sent_rows, colWidths=[5 * cm, 4 * cm, 4 * cm])
    sent_tbl.setStyle(_base_table_style(len(sent_rows)))
    elements.append(sent_tbl)
    elements.append(Spacer(1, 0.4 * cm))

    # Topic table ----------------------------------------------------------
    elements.append(Paragraph("Distribución de Temas (Web)", styles["Heading2"]))

    topic_rows = [["Tema", "Cantidad"]]
    if topic_dist:
        for topic_name in sorted(topic_dist, key=topic_dist.get, reverse=True):
            topic_rows.append([topic_name, str(topic_dist[topic_name])])
    else:
        topic_rows.append(["Sin datos", "0"])

    topic_tbl = Table(topic_rows, colWidths=[7 * cm, 4 * cm])
    topic_tbl.setStyle(_base_table_style(len(topic_rows)))
    elements.append(topic_tbl)
    elements.append(Spacer(1, 0.4 * cm))

    # Interpretive text
    dominant_sentiment = max(sentiment_dist, key=sentiment_dist.get) if sentiment_dist else "N/A"
    most_mentioned_topic = max(topic_dist, key=topic_dist.get) if topic_dist else "N/A"

    elements.append(
        Paragraph(
            f"En las reseñas web, el sentimiento predominante es "
            f"<b>{dominant_sentiment}</b> y el tema más mencionado es "
            f"<b>{most_mentioned_topic}</b>. Estos indicadores reflejan la "
            f"percepción pública del hotel en plataformas digitales y deben "
            f"monitorearse de forma continua para detectar cambios de tendencia.",
            styles["BodyText"],
        )
    )
    elements.append(Spacer(1, 0.5 * cm))


# ===================================================================
# 4. Internal operations block
# ===================================================================

def create_internal_operations_block(df, elements, styles):
    """Section 3 -- Operación Interna - Análisis de Encuestas."""
    elements.append(
        Paragraph("3. Operación Interna - Análisis de Encuestas", styles["Heading1"])
    )

    sentiment_dist = kpi_calculator.get_sentiment_distribution(df, source_type="SURVEY")
    topic_dist = kpi_calculator.get_topic_distribution(df, source_type="SURVEY")

    # Sentiment table ------------------------------------------------------
    elements.append(
        Paragraph("Distribución de Sentimiento (Encuestas)", styles["Heading2"])
    )

    total_sent = sum(sentiment_dist.values()) if sentiment_dist else 0
    sent_rows = [["Sentimiento", "Cantidad", "Porcentaje"]]
    for sent_label in ["Positivo", "Neutral", "Negativo"]:
        count = sentiment_dist.get(sent_label, 0)
        pct = round(count / total_sent * 100, 1) if total_sent > 0 else 0.0
        sent_rows.append([sent_label, str(count), f"{pct} %"])

    sent_tbl = Table(sent_rows, colWidths=[5 * cm, 4 * cm, 4 * cm])
    sent_tbl.setStyle(_base_table_style(len(sent_rows)))
    elements.append(sent_tbl)
    elements.append(Spacer(1, 0.4 * cm))

    # Topic table ----------------------------------------------------------
    elements.append(Paragraph("Distribución de Temas (Encuestas)", styles["Heading2"]))

    topic_rows = [["Tema", "Cantidad"]]
    if topic_dist:
        for topic_name in sorted(topic_dist, key=topic_dist.get, reverse=True):
            topic_rows.append([topic_name, str(topic_dist[topic_name])])
    else:
        topic_rows.append(["Sin datos", "0"])

    topic_tbl = Table(topic_rows, colWidths=[7 * cm, 4 * cm])
    topic_tbl.setStyle(_base_table_style(len(topic_rows)))
    elements.append(topic_tbl)
    elements.append(Spacer(1, 0.4 * cm))

    # Interpretive text
    dominant_sentiment = max(sentiment_dist, key=sentiment_dist.get) if sentiment_dist else "N/A"
    most_mentioned_topic = max(topic_dist, key=topic_dist.get) if topic_dist else "N/A"

    elements.append(
        Paragraph(
            f"En las encuestas internas, el sentimiento predominante es "
            f"<b>{dominant_sentiment}</b> y el tema más mencionado es "
            f"<b>{most_mentioned_topic}</b>. Esta información permite al equipo "
            f"operativo priorizar las áreas de mejora con mayor impacto en la "
            f"experiencia del huésped.",
            styles["BodyText"],
        )
    )
    elements.append(Spacer(1, 0.5 * cm))


# ===================================================================
# 5. Gap analysis & recommendations
# ===================================================================

def generate_recommendations(df, kpis, gap_df):
    """Generate 4 strategic recommendations based on the data.

    Returns a list of 4 recommendation strings in Spanish,
    each with a bold title and descriptive body.
    """
    recommendations = []

    # Recommendation 1: Based on the most negative topic -----------------
    neg = df[df["sentiment"] == "Negativo"] if (not df.empty and "sentiment" in df.columns) else df.head(0)
    if not neg.empty and "topic" in neg.columns:
        topic_counts = neg.groupby("topic").size()
        worst_topic = topic_counts.idxmax() if not topic_counts.empty else "Instalaciones"
        worst_count = int(topic_counts.max()) if not topic_counts.empty else 0
    else:
        worst_topic = "Instalaciones"
        worst_count = 0

    recommendations.append(
        f"<b>1. Priorizar mejoras en «{worst_topic}»:</b> "
        f"Este tema acumula {worst_count} menciones negativas, siendo el "
        f"principal generador de insatisfacción. Se recomienda diseñar un plan "
        f"de acción correctiva específico con indicadores de seguimiento mensual."
    )

    # Recommendation 2: Based on the gap analysis -----------------------
    if not gap_df.empty and "gap" in gap_df.columns:
        gap_df_abs = gap_df.copy()
        gap_df_abs["abs_gap"] = gap_df_abs["gap"].abs()
        biggest_gap_row = gap_df_abs.loc[gap_df_abs["abs_gap"].idxmax()]
        gap_sentiment = biggest_gap_row["sentiment"]
        gap_value = biggest_gap_row["gap"]
    else:
        gap_sentiment = "N/A"
        gap_value = 0.0

    recommendations.append(
        f"<b>2. Reducir la brecha de percepción en «{gap_sentiment}»:</b> "
        f"Se detectó una diferencia de {gap_value} pp entre la percepción web "
        f"y las encuestas internas. Es necesario alinear la experiencia real "
        f"del huésped con la imagen proyectada en plataformas digitales."
    )

    # Recommendation 3: Based on inconsistency rate ----------------------
    inc_rate = kpis.get("inconsistency_rate", 0.0)
    if inc_rate > 15:
        inc_level = "elevada"
        inc_action = (
            "revisar los criterios de calificación numérica y capacitar "
            "al personal en la recolección coherente de feedback"
        )
    elif inc_rate > 5:
        inc_level = "moderada"
        inc_action = (
            "implementar controles periódicos de calidad en el proceso "
            "de recopilación de encuestas"
        )
    else:
        inc_level = "baja"
        inc_action = (
            "mantener los procesos actuales de recopilación y seguir "
            "monitoreando este indicador de forma trimestral"
        )

    recommendations.append(
        f"<b>3. Gestionar la tasa de inconsistencias ({inc_rate} %):</b> "
        f"La tasa actual es {inc_level}. Se recomienda {inc_action}."
    )

    # Recommendation 4: General operational improvement ------------------
    ces_val = kpis.get("ces", 0.0)
    recommendations.append(
        f"<b>4. Optimización operativa general:</b> "
        f"Con un CES de {ces_val}, se sugiere simplificar los procesos de "
        f"check-in/out, fortalecer los canales de comunicación internos y "
        f"establecer un programa de reconocimiento al personal que reciba "
        f"valoraciones positivas recurrentes."
    )

    return recommendations


def create_gap_analysis_block(df, elements, styles):
    """Section 4 -- Diagnóstico de Brechas y Recomendaciones."""
    elements.append(
        Paragraph(
            "4. Diagnóstico de Brechas y Recomendaciones", styles["Heading1"]
        )
    )

    # Sub-section 4.1 -- Gap analysis table --------------------------------
    elements.append(
        Paragraph("4.1 Análisis de Brechas (Gap Analysis)", styles["Heading2"])
    )

    gap_df = kpi_calculator.get_gap_analysis(df)

    gap_rows = [["Sentimiento", "Web (%)", "Encuestas (%)", "Brecha (pp)"]]
    if not gap_df.empty:
        for _, row in gap_df.iterrows():
            gap_rows.append([
                str(row["sentiment"]),
                f"{row['web_pct']}",
                f"{row['survey_pct']}",
                f"{row['gap']}",
            ])
    else:
        gap_rows.append(["Sin datos", "-", "-", "-"])

    gap_tbl = Table(
        gap_rows,
        colWidths=[4.5 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm],
    )
    gap_tbl.setStyle(_base_table_style(len(gap_rows)))
    elements.append(gap_tbl)
    elements.append(Spacer(1, 0.5 * cm))

    elements.append(
        Paragraph(
            "La tabla anterior compara la distribución porcentual de sentimiento "
            "entre las fuentes web y las encuestas internas. Una brecha positiva "
            "indica que el porcentaje web es mayor que el de encuestas para ese "
            "sentimiento, y viceversa.",
            styles["BodyText"],
        )
    )
    elements.append(Spacer(1, 0.5 * cm))

    # Sub-section 4.2 -- Recommendations ----------------------------------
    elements.append(
        Paragraph("4.2 Recomendaciones Estratégicas", styles["Heading2"])
    )

    kpis = kpi_calculator.get_all_kpis(df)
    recs = generate_recommendations(df, kpis, gap_df)

    for rec_text in recs:
        elements.append(Paragraph(rec_text, styles["BodyText"]))
        elements.append(Spacer(1, 0.3 * cm))

    elements.append(Spacer(1, 0.5 * cm))


# ===================================================================
# Main entry point
# ===================================================================

def generate_pdf(hotel_name):
    """Build the full PDF report and return it as a BytesIO buffer.

    Parameters
    ----------
    hotel_name : str
        The hotel name to display on the cover page.

    Returns
    -------
    io.BytesIO
        A buffer containing the PDF bytes, seeked to position 0.
    """
    df = kpi_calculator.load_data()
    styles = get_styles()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    elements = []

    create_cover_page(hotel_name, elements, styles)
    create_executive_summary(df, elements, styles)
    create_web_reputation_block(df, elements, styles)
    create_internal_operations_block(df, elements, styles)
    create_gap_analysis_block(df, elements, styles)

    doc.build(elements)
    buffer.seek(0)
    return buffer
