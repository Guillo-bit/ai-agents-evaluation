import io
import os
import datetime
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
)
from reportlab.lib import colors

PRIMARY_COLOR = HexColor("#1a237e")
ACCENT_COLOR = HexColor("#0d47a1")
SUCCESS_COLOR = HexColor("#2e7d32")
DANGER_COLOR = HexColor("#c62828")
NEUTRAL_COLOR = HexColor("#f57f17")


def _get_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle",
        fontSize=28,
        leading=34,
        alignment=TA_CENTER,
        textColor=PRIMARY_COLOR,
        spaceAfter=20,
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="CoverSubtitle",
        fontSize=14,
        leading=18,
        alignment=TA_CENTER,
        textColor=ACCENT_COLOR,
        spaceAfter=12,
        fontName="Helvetica",
    ))
    styles.add(ParagraphStyle(
        name="SectionTitle",
        fontSize=16,
        leading=20,
        textColor=PRIMARY_COLOR,
        spaceAfter=12,
        spaceBefore=20,
        fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="SubSection",
        fontSize=12,
        leading=16,
        textColor=ACCENT_COLOR,
        spaceAfter=8,
        spaceBefore=12,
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
    return styles


def _fig_to_image(fig, width=6 * inch, height=3 * inch):
    img_bytes = fig.to_image(format="png", width=800, height=400, scale=2)
    buf = io.BytesIO(img_bytes)
    return Image(buf, width=width, height=height)


def _make_table(data, col_widths=None):
    table = Table(data, colWidths=col_widths)
    style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HexColor("#f5f5f5")]),
        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#e0e0e0")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ])
    table.setStyle(style)
    return table


def generate_pdf(hotel_name: str, kpis: dict, analysis_df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = _get_styles()
    elements = []

    # --- 1. PORTADA ---
    elements.append(Spacer(1, 2 * inch))
    elements.append(Paragraph("Informe de Experiencia del Huésped", styles["CoverTitle"]))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph(hotel_name if hotel_name else "Hotel", styles["CoverSubtitle"]))
    elements.append(Spacer(1, 0.5 * inch))
    elements.append(Paragraph(
        f"Fecha de generación: {datetime.datetime.now().strftime('%d de %B de %Y')}",
        styles["CoverSubtitle"],
    ))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph(
        "Análisis de Sentimiento y Tópicos — Reseñas Web y Encuestas Internas",
        styles["CoverSubtitle"],
    ))
    elements.append(PageBreak())

    # --- 2. RESUMEN EJECUTIVO ---
    elements.append(Paragraph("1. Resumen Ejecutivo General", styles["SectionTitle"]))

    general = kpis.get("general", {})
    web_kpi = kpis.get("web", {})
    survey_kpi = kpis.get("survey", {})

    summary_data = [
        ["Métrica", "Web", "Encuestas", "Global"],
        [
            "Total Registros",
            str(web_kpi.get("total", 0)),
            str(survey_kpi.get("total", 0)),
            str(general.get("total_registros", 0)),
        ],
        [
            "% Positivos",
            f"{web_kpi.get('positivos_pct', 0)}%",
            "-",
            f"{round(general.get('positivos', 0) / max(general.get('total_registros', 1), 1) * 100, 1)}%",
        ],
        [
            "% Negativos",
            f"{web_kpi.get('negativos_pct', 0)}%",
            "-",
            f"{round(general.get('negativos', 0) / max(general.get('total_registros', 1), 1) * 100, 1)}%",
        ],
        [
            "NPS",
            "-",
            str(survey_kpi.get("nps", "-")),
            "-",
        ],
        [
            "CSAT (%)",
            "-",
            f"{survey_kpi.get('csat', 0)}%",
            "-",
        ],
        [
            "Sat. Llegada (%)",
            "-",
            f"{survey_kpi.get('sat_llegada', 0)}%",
            "-",
        ],
        [
            "CES (promedio)",
            "-",
            str(survey_kpi.get("ces", "-")),
            "-",
        ],
        [
            "Confianza Promedio",
            "-",
            "-",
            str(general.get("confianza_promedio", 0)),
        ],
        [
            "Tasa Inconsistencias",
            "-",
            "-",
            f"{general.get('tasa_inconsistencias', 0)}%",
        ],
    ]
    elements.append(_make_table(summary_data, col_widths=[2 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch]))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph(
        f"Se analizaron un total de <b>{general.get('total_registros', 0)}</b> registros. "
        f"El <b>{round(general.get('positivos', 0) / max(general.get('total_registros', 1), 1) * 100, 1)}%</b> "
        f"refleja un sentimiento positivo, mientras que el "
        f"<b>{round(general.get('negativos', 0) / max(general.get('total_registros', 1), 1) * 100, 1)}%</b> "
        f"presenta percepciones negativas. La tasa de inconsistencias entre calificación numérica y "
        f"sentimiento textual es del <b>{general.get('tasa_inconsistencias', 0)}%</b>.",
        styles["BodyText2"],
    ))
    elements.append(PageBreak())

    # --- 3. BLOQUE REPUTACIÓN WEB ---
    elements.append(Paragraph("2. Reputación Web — Análisis Público", styles["SectionTitle"]))

    if not analysis_df.empty:
        web_df = analysis_df[analysis_df["source_type"] == "WEB"]
        if not web_df.empty:
            elements.append(Paragraph("2.1. Distribución de Sentimiento (Web)", styles["SubSection"]))
            try:
                fig_sent = px.pie(
                    web_df, names="sentiment",
                    color="sentiment",
                    color_discrete_map={"Positivo": "#2e7d32", "Neutral": "#f57f17", "Negativo": "#c62828"},
                    title="Sentimiento — Reseñas Web",
                )
                fig_sent.update_layout(template="plotly_white", width=800, height=400)
                elements.append(_fig_to_image(fig_sent))
            except Exception:
                elements.append(Paragraph("(Gráfica no disponible)", styles["BodyText2"]))

            elements.append(Spacer(1, 0.2 * inch))
            elements.append(Paragraph("2.2. Distribución de Tópicos (Web)", styles["SubSection"]))
            try:
                topic_counts = web_df["topic"].value_counts().reset_index()
                topic_counts.columns = ["topic", "count"]
                fig_topic = px.bar(
                    topic_counts, x="topic", y="count",
                    color="topic",
                    title="Tópicos — Reseñas Web",
                )
                fig_topic.update_layout(template="plotly_white", width=800, height=400, showlegend=False)
                elements.append(_fig_to_image(fig_topic))
            except Exception:
                elements.append(Paragraph("(Gráfica no disponible)", styles["BodyText2"]))

            elements.append(Spacer(1, 0.2 * inch))
            top_topic = web_df["topic"].value_counts().index[0] if not web_df["topic"].value_counts().empty else "N/A"
            neg_pct = round(len(web_df[web_df["sentiment"] == "Negativo"]) / max(len(web_df), 1) * 100, 1)
            elements.append(Paragraph(
                f"El tópico más frecuente en las reseñas web es <b>{top_topic}</b>. "
                f"Un <b>{neg_pct}%</b> de las opiniones públicas son negativas, lo que requiere "
                f"atención para mejorar la percepción online del hotel.",
                styles["BodyText2"],
            ))

    elements.append(PageBreak())

    # --- 4. BLOQUE OPERACIÓN INTERNA ---
    elements.append(Paragraph("3. Operación Interna — Encuestas", styles["SectionTitle"]))

    if not analysis_df.empty:
        survey_df = analysis_df[analysis_df["source_type"] == "SURVEY"]
        if not survey_df.empty:
            elements.append(Paragraph("3.1. Distribución de Sentimiento (Encuestas)", styles["SubSection"]))
            try:
                fig_sent_s = px.pie(
                    survey_df, names="sentiment",
                    color="sentiment",
                    color_discrete_map={"Positivo": "#2e7d32", "Neutral": "#f57f17", "Negativo": "#c62828"},
                    title="Sentimiento — Encuestas Internas",
                )
                fig_sent_s.update_layout(template="plotly_white", width=800, height=400)
                elements.append(_fig_to_image(fig_sent_s))
            except Exception:
                elements.append(Paragraph("(Gráfica no disponible)", styles["BodyText2"]))

            elements.append(Spacer(1, 0.2 * inch))
            elements.append(Paragraph("3.2. Distribución de Tópicos (Encuestas)", styles["SubSection"]))
            try:
                topic_counts_s = survey_df["topic"].value_counts().reset_index()
                topic_counts_s.columns = ["topic", "count"]
                fig_topic_s = px.bar(
                    topic_counts_s, x="topic", y="count",
                    color="topic",
                    title="Tópicos — Encuestas Internas",
                )
                fig_topic_s.update_layout(template="plotly_white", width=800, height=400, showlegend=False)
                elements.append(_fig_to_image(fig_topic_s))
            except Exception:
                elements.append(Paragraph("(Gráfica no disponible)", styles["BodyText2"]))

            elements.append(Spacer(1, 0.2 * inch))

            elements.append(Paragraph("3.3. KPIs Operativos", styles["SubSection"]))
            kpi_data = [
                ["KPI", "Valor"],
                ["NPS", str(survey_kpi.get("nps", "N/A"))],
                ["CSAT (%)", f"{survey_kpi.get('csat', 'N/A')}%"],
                ["Satisfacción Llegada (%)", f"{survey_kpi.get('sat_llegada', 'N/A')}%"],
                ["CES (promedio)", str(survey_kpi.get("ces", "N/A"))],
            ]
            elements.append(_make_table(kpi_data, col_widths=[3 * inch, 2 * inch]))

    elements.append(PageBreak())

    # --- 5. DIAGNÓSTICO DE BRECHAS Y RECOMENDACIONES ---
    elements.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["SectionTitle"]))

    elements.append(Paragraph("4.1. Gap Analysis: Web vs. Encuestas", styles["SubSection"]))

    if not analysis_df.empty:
        web_df = analysis_df[analysis_df["source_type"] == "WEB"]
        survey_df = analysis_df[analysis_df["source_type"] == "SURVEY"]

        try:
            fig_gap = go.Figure()
            for source, sdf in [("WEB", web_df), ("SURVEY", survey_df)]:
                topic_counts = sdf["topic"].value_counts()
                fig_gap.add_trace(go.Bar(
                    name=source,
                    x=topic_counts.index.tolist(),
                    y=topic_counts.values.tolist(),
                ))
            fig_gap.update_layout(
                barmode="group",
                title="Comparativa de Tópicos: Web vs. Encuestas",
                template="plotly_white",
                width=800, height=400,
            )
            elements.append(_fig_to_image(fig_gap))
        except Exception:
            elements.append(Paragraph("(Gráfica de brechas no disponible)", styles["BodyText2"]))

        elements.append(Spacer(1, 0.2 * inch))

        # Evolución temporal
        elements.append(Paragraph("4.2. Evolución Temporal del Volumen", styles["SubSection"]))
        try:
            temporal_df = analysis_df.copy()
            temporal_df["month"] = pd.to_datetime(temporal_df["date"]).dt.to_period("M").astype(str)
            vol = temporal_df.groupby(["month", "source_type"]).size().reset_index(name="count")
            fig_temp = px.line(
                vol, x="month", y="count", color="source_type",
                title="Volumen Mensual por Fuente",
                markers=True,
            )
            fig_temp.update_layout(template="plotly_white", width=800, height=400)
            elements.append(_fig_to_image(fig_temp))
        except Exception:
            elements.append(Paragraph("(Gráfica temporal no disponible)", styles["BodyText2"]))

        elements.append(Spacer(1, 0.3 * inch))

        # Gap textual
        web_neg_pct = round(len(web_df[web_df["sentiment"] == "Negativo"]) / max(len(web_df), 1) * 100, 1) if not web_df.empty else 0
        survey_neg_pct = round(len(survey_df[survey_df["sentiment"] == "Negativo"]) / max(len(survey_df), 1) * 100, 1) if not survey_df.empty else 0

        gap_data = [
            ["Indicador", "Web", "Encuestas", "Brecha"],
            [
                "% Negativos",
                f"{web_neg_pct}%",
                f"{survey_neg_pct}%",
                f"{round(abs(web_neg_pct - survey_neg_pct), 1)}pp",
            ],
        ]

        web_top = web_df["topic"].value_counts().index[0] if not web_df.empty and not web_df["topic"].value_counts().empty else "N/A"
        survey_top = survey_df["topic"].value_counts().index[0] if not survey_df.empty and not survey_df["topic"].value_counts().empty else "N/A"
        gap_data.append([
            "Tópico Principal",
            web_top,
            survey_top,
            "Coincide" if web_top == survey_top else "Difiere",
        ])

        incons = kpis.get("inconsistencies", {})
        gap_data.append([
            "Inconsistencias",
            str(incons.get("por_fuente", {}).get("WEB", 0)),
            str(incons.get("por_fuente", {}).get("SURVEY", 0)),
            str(incons.get("total_inconsistencias", 0)),
        ])

        elements.append(Paragraph("4.3. Tabla de Brechas", styles["SubSection"]))
        elements.append(_make_table(gap_data, col_widths=[1.8 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch]))

    elements.append(Spacer(1, 0.3 * inch))

    # --- RECOMENDACIONES ---
    elements.append(Paragraph("4.4. Recomendaciones Estratégicas", styles["SubSection"]))

    recommendations = _generate_recommendations(kpis, analysis_df)
    for i, rec in enumerate(recommendations, 1):
        elements.append(Paragraph(f"<b>Recomendación {i}:</b> {rec}", styles["BodyText2"]))
        elements.append(Spacer(1, 0.1 * inch))

    doc.build(elements)
    return buffer.getvalue()


def _generate_recommendations(kpis: dict, analysis_df: pd.DataFrame) -> list[str]:
    recs = []
    general = kpis.get("general", {})
    web_kpi = kpis.get("web", {})
    survey_kpi = kpis.get("survey", {})
    inconsistencies = kpis.get("inconsistencies", {})

    neg_pct = general.get("negativos", 0) / max(general.get("total_registros", 1), 1) * 100
    if neg_pct > 30:
        recs.append(
            "El porcentaje de sentimiento negativo supera el 30%. Se recomienda implementar un "
            "programa de recuperación de servicio con protocolos claros para gestionar quejas en "
            "tiempo real y realizar seguimiento post-estancia a los huéspedes insatisfechos."
        )
    else:
        recs.append(
            "El nivel de sentimiento positivo es favorable. Se recomienda mantener los estándares "
            "actuales y enfocarse en convertir las experiencias neutrales en positivas mediante "
            "acciones de personalización del servicio."
        )

    if not analysis_df.empty:
        top_neg_topic = (
            analysis_df[analysis_df["sentiment"] == "Negativo"]["topic"]
            .value_counts()
        )
        if not top_neg_topic.empty:
            worst = top_neg_topic.index[0]
            recs.append(
                f"El tópico con mayor concentración de quejas es '{worst}'. Se sugiere realizar "
                f"una auditoría operativa específica en esta área, establecer indicadores de mejora "
                f"y capacitar al equipo correspondiente con un plan de acción a 90 días."
            )

    if inconsistencies.get("tasa", 0) > 5:
        recs.append(
            f"La tasa de inconsistencias entre calificación numérica y sentimiento textual es del "
            f"{inconsistencies.get('tasa', 0)}%. Esto sugiere posibles problemas en la recolección "
            f"de datos o expectativas no alineadas. Se recomienda revisar el diseño de las encuestas "
            f"y validar la escala de calificación utilizada."
        )
    else:
        recs.append(
            "La consistencia entre calificaciones numéricas y sentimiento textual es adecuada. "
            "Se recomienda mantener el monitoreo periódico para detectar desviaciones tempranas."
        )

    nps = survey_kpi.get("nps", 0)
    if isinstance(nps, (int, float)) and nps < 20:
        recs.append(
            f"El NPS actual es {nps}, lo cual indica una oportunidad significativa de mejora en "
            f"lealtad. Se recomienda implementar un programa de fidelización que incluya "
            f"seguimiento personalizado, beneficios para huéspedes recurrentes y un sistema de "
            f"respuesta rápida a detractores dentro de las primeras 24 horas."
        )
    else:
        recs.append(
            "Los indicadores de lealtad muestran una base sólida. Se recomienda fortalecer "
            "la propuesta de valor diferenciada y explorar programas de referidos para capitalizar "
            "la satisfacción actual de los promotores."
        )

    return recs[:4]
