import io
import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image
)
from reportlab.lib import colors
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


PRIMARY_COLOR = HexColor("#1B3A5C")
ACCENT_COLOR = HexColor("#2E86AB")
LIGHT_BG = HexColor("#F0F4F8")
WHITE = colors.white
BLACK = colors.black
GRAY = HexColor("#666666")


def create_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle",
        parent=styles["Title"],
        fontSize=28,
        textColor=PRIMARY_COLOR,
        alignment=TA_CENTER,
        spaceAfter=20,
    ))
    styles.add(ParagraphStyle(
        name="CoverSubtitle",
        parent=styles["Normal"],
        fontSize=16,
        textColor=ACCENT_COLOR,
        alignment=TA_CENTER,
        spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="SectionTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=PRIMARY_COLOR,
        spaceAfter=12,
        spaceBefore=20,
    ))
    styles.add(ParagraphStyle(
        name="SubSection",
        parent=styles["Heading2"],
        fontSize=14,
        textColor=ACCENT_COLOR,
        spaceAfter=8,
        spaceBefore=12,
    ))
    styles.add(ParagraphStyle(
        name="BodyText2",
        parent=styles["Normal"],
        fontSize=10,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
        leading=14,
    ))
    styles.add(ParagraphStyle(
        name="SmallGray",
        parent=styles["Normal"],
        fontSize=8,
        textColor=GRAY,
        alignment=TA_CENTER,
    ))
    return styles


def fig_to_image(fig, width=450, height=300):
    img_bytes = fig.to_image(format="png", width=width, height=height, scale=2)
    buf = io.BytesIO(img_bytes)
    return Image(buf, width=width * 0.75, height=height * 0.75)


def build_cover(hotel_name: str, styles) -> list:
    elements = []
    elements.append(Spacer(1, 2 * inch))
    elements.append(Paragraph("INFORME DE ANÁLISIS", styles["CoverTitle"]))
    elements.append(Paragraph("FEEDBACK HOTELERO", styles["CoverTitle"]))
    elements.append(Spacer(1, 0.5 * inch))
    elements.append(Paragraph(hotel_name, styles["CoverSubtitle"]))
    elements.append(Spacer(1, 0.3 * inch))
    fecha = datetime.now().strftime("%d de %B de %Y")
    elements.append(Paragraph(f"Fecha: {fecha}", styles["CoverSubtitle"]))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph("Generado automáticamente por el Sistema de Análisis de Feedback Hotelero", styles["SmallGray"]))
    elements.append(PageBreak())
    return elements


def build_executive_summary(kpis: dict, gap_df: pd.DataFrame, styles) -> list:
    elements = []
    elements.append(Paragraph("1. Resumen Ejecutivo", styles["SectionTitle"]))
    elements.append(Paragraph(
        "Este informe presenta un análisis integral del feedback recibido a través de reseñas web "
        "públicas y encuestas internas de satisfacción. A continuación se presentan los indicadores "
        "clave de rendimiento (KPIs) del establecimiento.",
        styles["BodyText2"]
    ))
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("Indicadores Clave de Rendimiento", styles["SubSection"]))

    kpi_data = [
        ["Indicador", "Valor", "Interpretación"],
        ["Satisfacción de Llegada", f"{kpis['satisfaccion_llegada']}%",
         "Porcentaje de huéspedes que califican ≥ 4"],
        ["NPS (Net Promoter Score)", f"{kpis['nps']}",
         "Promotores (9-10) menos Detractores (0-6)"],
        ["CSAT (Customer Satisfaction)", f"{kpis['csat']}%",
         "Porcentaje de respuestas ≥ 4"],
        ["CES (Customer Effort Score)", f"{kpis['ces']}",
         "Promedio aritmético escala 1-5"],
        ["Tasa de Inconsistencias", f"{kpis['tasa_inconsistencias']}%",
         "Registros con contradicción rating/sentimiento"],
    ]

    table = Table(kpi_data, colWidths=[2.2 * inch, 1.2 * inch, 3 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 0.2 * inch))

    if not gap_df.empty:
        elements.append(Paragraph("Comparativa de Sentimiento: Web vs. Encuestas", styles["SubSection"]))
        gap_data = [["Sentimiento", "Web (%)", "Encuestas (%)", "Brecha (pp)"]]
        for _, row in gap_df.iterrows():
            gap_data.append([
                str(row["Sentimiento"]),
                str(row["Web (%)"]),
                str(row["Encuestas (%)"]),
                str(row["Brecha (pp)"]),
            ])
        gap_table = Table(gap_data, colWidths=[1.8 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])
        gap_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT_COLOR),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.append(gap_table)

    elements.append(PageBreak())
    return elements


def build_web_reputation_block(df: pd.DataFrame, styles) -> list:
    elements = []
    elements.append(Paragraph("2. Bloque Granular — Reputación Web", styles["SectionTitle"]))
    elements.append(Paragraph(
        "Análisis detallado de las reseñas públicas recibidas en portales web de viajes. "
        "Este bloque examina la distribución de sentimientos y los tópicos más mencionados "
        "por los huéspedes en plataformas como Booking.com, TripAdvisor, Google Reviews y Expedia.",
        styles["BodyText2"]
    ))

    web = df[df["source_type"] == "WEB"]
    if web.empty:
        elements.append(Paragraph("No se encontraron reseñas web procesadas.", styles["BodyText2"]))
        elements.append(PageBreak())
        return elements

    processed = web[web["sentiment"].notna()]
    if processed.empty:
        elements.append(Paragraph("No se encontraron reseñas web procesadas.", styles["BodyText2"]))
        elements.append(PageBreak())
        return elements

    elements.append(Paragraph("Distribución de Sentimiento — Reseñas Web", styles["SubSection"]))
    sent_counts = processed["sentiment"].value_counts()
    sent_data = [["Sentimiento", "Cantidad", "Porcentaje"]]
    total = len(processed)
    for sent in ["Positivo", "Neutral", "Negativo"]:
        count = int(sent_counts.get(sent, 0))
        pct = round(count / total * 100, 1) if total > 0 else 0
        sent_data.append([sent, str(count), f"{pct}%"])

    sent_table = Table(sent_data, colWidths=[2 * inch, 1.5 * inch, 1.5 * inch])
    sent_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(sent_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("Distribución de Tópicos — Reseñas Web", styles["SubSection"]))
    topic_counts = processed["topic"].value_counts()
    topic_data = [["Tópico", "Cantidad", "Porcentaje"]]
    for topic in sorted(topic_counts.index):
        count = int(topic_counts[topic])
        pct = round(count / total * 100, 1) if total > 0 else 0
        topic_data.append([topic, str(count), f"{pct}%"])

    topic_table = Table(topic_data, colWidths=[2 * inch, 1.5 * inch, 1.5 * inch])
    topic_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(topic_table)
    elements.append(Spacer(1, 0.2 * inch))

    pos_pct = round(float(sent_counts.get("Positivo", 0)) / total * 100, 1) if total > 0 else 0
    neg_pct = round(float(sent_counts.get("Negativo", 0)) / total * 100, 1) if total > 0 else 0
    top_topic = topic_counts.index[0] if len(topic_counts) > 0 else "N/A"

    elements.append(Paragraph("Insights — Reputación Web", styles["SubSection"]))
    elements.append(Paragraph(
        f"Del total de {total} reseñas web analizadas, el {pos_pct}% expresan un sentimiento positivo "
        f"mientras que el {neg_pct}% son negativas. El tópico más mencionado es <b>{top_topic}</b>. "
        f"Se recomienda monitorear activamente las reseñas negativas y responder de forma oportuna "
        f"para mejorar la percepción pública del establecimiento.",
        styles["BodyText2"]
    ))

    elements.append(PageBreak())
    return elements


def build_survey_block(df: pd.DataFrame, kpis: dict, styles) -> list:
    elements = []
    elements.append(Paragraph("3. Bloque Granular — Operación Interna", styles["SectionTitle"]))
    elements.append(Paragraph(
        "Análisis cualitativo de las encuestas internas de satisfacción. Este bloque evalúa "
        "la percepción directa de los huéspedes sobre los procesos operativos del hotel.",
        styles["BodyText2"]
    ))

    survey = df[df["source_type"] == "SURVEY"]
    if survey.empty:
        elements.append(Paragraph("No se encontraron encuestas procesadas.", styles["BodyText2"]))
        elements.append(PageBreak())
        return elements

    processed = survey[survey["sentiment"].notna()]
    if processed.empty:
        elements.append(Paragraph("No se encontraron encuestas procesadas.", styles["BodyText2"]))
        elements.append(PageBreak())
        return elements

    elements.append(Paragraph("Indicadores de Encuestas", styles["SubSection"]))
    survey_kpi_data = [
        ["Indicador", "Valor"],
        ["Satisfacción de Llegada", f"{kpis['satisfaccion_llegada']}%"],
        ["NPS", f"{kpis['nps']}"],
        ["CSAT", f"{kpis['csat']}%"],
    ]
    survey_kpi_table = Table(survey_kpi_data, colWidths=[3 * inch, 2 * inch])
    survey_kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(survey_kpi_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("Distribución de Sentimiento — Encuestas", styles["SubSection"]))
    sent_counts = processed["sentiment"].value_counts()
    total = len(processed)
    sent_data = [["Sentimiento", "Cantidad", "Porcentaje"]]
    for sent in ["Positivo", "Neutral", "Negativo"]:
        count = int(sent_counts.get(sent, 0))
        pct = round(count / total * 100, 1) if total > 0 else 0
        sent_data.append([sent, str(count), f"{pct}%"])

    sent_table = Table(sent_data, colWidths=[2 * inch, 1.5 * inch, 1.5 * inch])
    sent_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(sent_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("Distribución de Tópicos — Encuestas", styles["SubSection"]))
    topic_counts = processed["topic"].value_counts()
    topic_data = [["Tópico", "Cantidad", "Porcentaje"]]
    for topic in sorted(topic_counts.index):
        count = int(topic_counts[topic])
        pct = round(count / total * 100, 1) if total > 0 else 0
        topic_data.append([topic, str(count), f"{pct}%"])

    topic_table = Table(topic_data, colWidths=[2 * inch, 1.5 * inch, 1.5 * inch])
    topic_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(topic_table)
    elements.append(Spacer(1, 0.2 * inch))

    pos_pct = round(float(sent_counts.get("Positivo", 0)) / total * 100, 1) if total > 0 else 0
    neg_pct = round(float(sent_counts.get("Negativo", 0)) / total * 100, 1) if total > 0 else 0

    elements.append(Paragraph("Insights — Operación Interna", styles["SubSection"]))
    elements.append(Paragraph(
        f"De las {total} encuestas internas analizadas, el {pos_pct}% reflejan satisfacción positiva "
        f"y el {neg_pct}% expresan insatisfacción. El NPS actual es de {kpis['nps']}, "
        f"lo que indica {'una percepción favorable' if kpis['nps'] > 0 else 'áreas de mejora significativas'} "
        f"entre los huéspedes encuestados.",
        styles["BodyText2"]
    ))

    elements.append(PageBreak())
    return elements


def build_gap_and_recommendations(gap_df: pd.DataFrame, topic_gap_df: pd.DataFrame,
                                   df: pd.DataFrame, styles) -> list:
    elements = []
    elements.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["SectionTitle"]))
    elements.append(Paragraph(
        "Este bloque compara los resultados cualitativos entre las fuentes web y las encuestas internas "
        "para identificar discrepancias significativas y generar recomendaciones estratégicas.",
        styles["BodyText2"]
    ))

    if not gap_df.empty:
        elements.append(Paragraph("Análisis de Brechas por Sentimiento", styles["SubSection"]))
        gap_data = [["Sentimiento", "Web (%)", "Encuestas (%)", "Brecha (pp)"]]
        for _, row in gap_df.iterrows():
            gap_data.append([
                str(row["Sentimiento"]),
                str(row["Web (%)"]),
                str(row["Encuestas (%)"]),
                str(row["Brecha (pp)"]),
            ])
        gap_table = Table(gap_data, colWidths=[1.8 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])
        gap_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.append(gap_table)
        elements.append(Spacer(1, 0.2 * inch))

    if not topic_gap_df.empty:
        elements.append(Paragraph("Análisis de Brechas por Tópico", styles["SubSection"]))
        tgap_data = [["Tópico", "Web (%)", "Encuestas (%)", "Brecha (pp)"]]
        for _, row in topic_gap_df.iterrows():
            tgap_data.append([
                str(row["Tópico"]),
                str(row["Web (%)"]),
                str(row["Encuestas (%)"]),
                str(row["Brecha (pp)"]),
            ])
        tgap_table = Table(tgap_data, colWidths=[1.8 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])
        tgap_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT_COLOR),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.append(tgap_table)
        elements.append(Spacer(1, 0.2 * inch))

    processed = df[df["sentiment"].notna()]
    web = processed[processed["source_type"] == "WEB"]
    survey = processed[processed["source_type"] == "SURVEY"]
    inconsistencies = processed[processed["inconsistency_flag"] == 1]

    web_neg_topics = web[web["sentiment"] == "Negativo"]["topic"].value_counts()
    survey_neg_topics = survey[survey["sentiment"] == "Negativo"]["topic"].value_counts()
    top_web_neg = web_neg_topics.index[0] if len(web_neg_topics) > 0 else "N/A"
    top_survey_neg = survey_neg_topics.index[0] if len(survey_neg_topics) > 0 else "N/A"

    elements.append(Paragraph("Recomendaciones Estratégicas", styles["SubSection"]))

    recommendations = [
        f"<b>1. Gestión de Reputación Online:</b> El tópico más criticado en reseñas web es "
        f"<b>{top_web_neg}</b>. Se recomienda implementar un plan de acción correctiva inmediato "
        f"enfocado en esta área, incluyendo capacitación del personal y revisión de protocolos operativos.",

        f"<b>2. Mejora de Operación Interna:</b> En las encuestas internas, el área más mencionada "
        f"negativamente es <b>{top_survey_neg}</b>. Se sugiere realizar auditorías internas periódicas "
        f"y establecer indicadores de seguimiento para medir la evolución de la satisfacción.",

        f"<b>3. Reducción de Inconsistencias:</b> Se detectaron {len(inconsistencies)} registros con "
        f"inconsistencias entre la calificación numérica y el sentimiento del texto. Esto puede indicar "
        f"problemas en la recopilación de datos o expectativas no alineadas. Se recomienda revisar "
        f"los instrumentos de medición y realizar entrevistas de seguimiento.",

        "<b>4. Estrategia de Cierre de Brechas:</b> Las diferencias entre la percepción pública (web) "
        "y la interna (encuestas) revelan oportunidades de alineación. Se recomienda crear un comité "
        "interdepartamental que analice mensualmente estas brechas y defina acciones correctivas "
        "coordinadas entre marketing, operaciones y recursos humanos.",
    ]

    for rec in recommendations:
        elements.append(Paragraph(rec, styles["BodyText2"]))
        elements.append(Spacer(1, 0.1 * inch))

    return elements


def generate_pdf(hotel_name: str, conn) -> bytes:
    from kpi_calculator import (
        get_all_kpis, get_gap_analysis, get_topic_gap_analysis, load_dataframe
    )

    kpis = get_all_kpis(conn)
    gap_df = get_gap_analysis(conn)
    topic_gap_df = get_topic_gap_analysis(conn)
    df = load_dataframe(conn)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    styles = create_styles()
    elements = []

    elements.extend(build_cover(hotel_name, styles))
    elements.extend(build_executive_summary(kpis, gap_df, styles))
    elements.extend(build_web_reputation_block(df, styles))
    elements.extend(build_survey_block(df, kpis, styles))
    elements.extend(build_gap_and_recommendations(gap_df, topic_gap_df, df, styles))

    doc.build(elements)
    return buffer.getvalue()
