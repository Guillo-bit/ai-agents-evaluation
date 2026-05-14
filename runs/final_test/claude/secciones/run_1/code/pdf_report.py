"""Generación de informe PDF profesional con ReportLab."""

import os
import io
import tempfile
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable,
)

import kpis

PRIMARY_COLOR = HexColor("#1a237e")
ACCENT_COLOR = HexColor("#0d47a1")
LIGHT_BG = HexColor("#e3f2fd")
WHITE = HexColor("#ffffff")
DARK_TEXT = HexColor("#212121")
GRAY = HexColor("#9e9e9e")


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        "CoverTitle", parent=styles["Title"], fontSize=28, textColor=PRIMARY_COLOR,
        spaceAfter=20, alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        "CoverSubtitle", parent=styles["Normal"], fontSize=14, textColor=ACCENT_COLOR,
        spaceAfter=10, alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        "SectionHeader", parent=styles["Heading1"], fontSize=16, textColor=PRIMARY_COLOR,
        spaceBefore=20, spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        "SubHeader", parent=styles["Heading2"], fontSize=13, textColor=ACCENT_COLOR,
        spaceBefore=12, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        "BodyText2", parent=styles["Normal"], fontSize=10, leading=14,
        textColor=DARK_TEXT, alignment=TA_JUSTIFY,
    ))
    styles.add(ParagraphStyle(
        "SmallCenter", parent=styles["Normal"], fontSize=9, textColor=GRAY,
        alignment=TA_CENTER,
    ))
    return styles


def _fig_to_image(fig, width=450, height=300) -> Image:
    img_bytes = fig.to_image(format="png", width=width, height=height, scale=2)
    buf = io.BytesIO(img_bytes)
    return Image(buf, width=width * 0.75, height=height * 0.75)


def _make_table(headers: list, data: list[list]) -> Table:
    table_data = [headers] + data
    n_cols = len(headers)
    col_width = (6.5 * inch) / n_cols

    t = Table(table_data, colWidths=[col_width] * n_cols)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def generate_pdf(
    hotel_name: str,
    df_all: pd.DataFrame,
    df_web: pd.DataFrame,
    df_survey: pd.DataFrame,
    survey_raw: pd.DataFrame | None = None,
) -> bytes:
    """Genera el PDF completo y devuelve los bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=1 * inch, bottomMargin=0.75 * inch)
    styles = _styles()
    elements = []

    # --- PORTADA ---
    elements.append(Spacer(1, 2 * inch))
    elements.append(Paragraph("Informe de Análisis de Retroalimentación", styles["CoverTitle"]))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(Paragraph(hotel_name, styles["CoverSubtitle"]))
    elements.append(Spacer(1, 0.2 * inch))
    elements.append(Paragraph(f"Fecha de generación: {datetime.now().strftime('%d/%m/%Y %H:%M')}", styles["SmallCenter"]))
    elements.append(Spacer(1, 0.2 * inch))
    elements.append(HRFlowable(width="60%", thickness=2, color=PRIMARY_COLOR, spaceAfter=20))
    elements.append(Paragraph("Documento generado automáticamente por el sistema de análisis NLP.", styles["SmallCenter"]))
    elements.append(PageBreak())

    # --- RESUMEN EJECUTIVO ---
    elements.append(Paragraph("1. Resumen Ejecutivo General", styles["SectionHeader"]))
    elements.append(Spacer(1, 0.1 * inch))

    kpi_general = kpis.compute_kpis(df_all)
    kpi_web = kpis.compute_kpis(df_web)
    kpi_survey = kpis.compute_kpis(df_survey)

    nps_val = 0.0
    csat_val = 0.0
    sat_llegada_val = 0.0
    ces_val = 0.0
    if survey_raw is not None and len(survey_raw) > 0:
        sr = survey_raw.copy()
        sr.columns = [c.lower().strip() for c in sr.columns]
        if "nps" in sr.columns:
            nps_val = kpis.compute_nps(sr.astype({"nps": float}), "nps")
        if "csat" in sr.columns:
            csat_val = kpis.compute_csat(sr.astype({"csat": float}), "csat")
        if "llegada" in sr.columns:
            sat_llegada_val = kpis.compute_sat_llegada(sr.astype({"llegada": float}), "llegada")
            ces_val = kpis.compute_ces(sr.astype({"llegada": float}), "llegada")

    headers = ["KPI", "General", "Web", "Encuestas"]
    data = [
        ["Total Registros", str(kpi_general["total_registros"]), str(kpi_web["total_registros"]), str(kpi_survey["total_registros"])],
        ["% Positivo", f"{kpi_general['sentimiento_positivo_pct']}%", f"{kpi_web['sentimiento_positivo_pct']}%", f"{kpi_survey['sentimiento_positivo_pct']}%"],
        ["% Neutral", f"{kpi_general['sentimiento_neutral_pct']}%", f"{kpi_web['sentimiento_neutral_pct']}%", f"{kpi_survey['sentimiento_neutral_pct']}%"],
        ["% Negativo", f"{kpi_general['sentimiento_negativo_pct']}%", f"{kpi_web['sentimiento_negativo_pct']}%", f"{kpi_survey['sentimiento_negativo_pct']}%"],
        ["Rating Promedio", str(kpi_general["rating_promedio"]), str(kpi_web["rating_promedio"]), str(kpi_survey["rating_promedio"])],
        ["Tasa Inconsistencias", f"{kpi_general['tasa_inconsistencias']}%", f"{kpi_web['tasa_inconsistencias']}%", f"{kpi_survey['tasa_inconsistencias']}%"],
        ["NPS", "-", "-", str(nps_val)],
        ["CSAT", "-", "-", f"{csat_val}%"],
        ["Sat. Llegada", "-", "-", f"{sat_llegada_val}%"],
        ["CES (Llegada)", "-", "-", str(ces_val)],
    ]
    elements.append(_make_table(headers, data))
    elements.append(Spacer(1, 0.2 * inch))

    total_reg = kpi_general["total_registros"]
    pct_pos = kpi_general["sentimiento_positivo_pct"]
    pct_neg = kpi_general["sentimiento_negativo_pct"]
    elements.append(Paragraph(
        f"Se analizaron <b>{total_reg}</b> registros en total. "
        f"El <b>{pct_pos}%</b> de los comentarios son positivos y el <b>{pct_neg}%</b> son negativos. "
        f"La tasa de inconsistencias es del <b>{kpi_general['tasa_inconsistencias']}%</b>.",
        styles["BodyText2"],
    ))
    elements.append(PageBreak())

    # --- BLOQUE REPUTACIÓN WEB ---
    elements.append(Paragraph("2. Reputación Web — Análisis Detallado", styles["SectionHeader"]))

    if len(df_web) > 0 and "sentiment" in df_web.columns and df_web["sentiment"].notna().any():
        elements.append(Paragraph("Distribución de Sentimiento (Reseñas Web)", styles["SubHeader"]))
        sent_counts = df_web["sentiment"].value_counts().reset_index()
        sent_counts.columns = ["Sentimiento", "Conteo"]
        fig_sent = px.pie(
            sent_counts, values="Conteo", names="Sentimiento",
            color="Sentimiento",
            color_discrete_map={"Positivo": "#4caf50", "Neutral": "#ff9800", "Negativo": "#f44336"},
            template="plotly_white",
        )
        fig_sent.update_layout(margin=dict(l=20, r=20, t=40, b=20), title_text="Sentimiento — Reseñas Web")
        elements.append(_fig_to_image(fig_sent))
        elements.append(Spacer(1, 0.15 * inch))

        elements.append(Paragraph("Distribución de Tópicos (Reseñas Web)", styles["SubHeader"]))
        topic_dist = kpis.compute_topic_distribution(df_web)
        if len(topic_dist) > 0:
            fig_topic = px.bar(
                topic_dist, x="Tópico", y="Conteo", text="Porcentaje",
                template="plotly_white", color="Tópico",
            )
            fig_topic.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_topic.update_layout(margin=dict(l=20, r=20, t=40, b=20), title_text="Tópicos — Reseñas Web", showlegend=False)
            elements.append(_fig_to_image(fig_topic))
    else:
        elements.append(Paragraph("No hay datos de reseñas web procesados.", styles["BodyText2"]))

    elements.append(PageBreak())

    # --- BLOQUE OPERACIÓN INTERNA ---
    elements.append(Paragraph("3. Operación Interna — Análisis de Encuestas", styles["SectionHeader"]))

    if len(df_survey) > 0 and "sentiment" in df_survey.columns and df_survey["sentiment"].notna().any():
        elements.append(Paragraph("Distribución de Sentimiento (Encuestas)", styles["SubHeader"]))
        sent_counts_s = df_survey["sentiment"].value_counts().reset_index()
        sent_counts_s.columns = ["Sentimiento", "Conteo"]
        fig_sent_s = px.pie(
            sent_counts_s, values="Conteo", names="Sentimiento",
            color="Sentimiento",
            color_discrete_map={"Positivo": "#4caf50", "Neutral": "#ff9800", "Negativo": "#f44336"},
            template="plotly_white",
        )
        fig_sent_s.update_layout(margin=dict(l=20, r=20, t=40, b=20), title_text="Sentimiento — Encuestas")
        elements.append(_fig_to_image(fig_sent_s))
        elements.append(Spacer(1, 0.15 * inch))

        elements.append(Paragraph("Distribución de Tópicos (Encuestas)", styles["SubHeader"]))
        topic_dist_s = kpis.compute_topic_distribution(df_survey)
        if len(topic_dist_s) > 0:
            fig_topic_s = px.bar(
                topic_dist_s, x="Tópico", y="Conteo", text="Porcentaje",
                template="plotly_white", color="Tópico",
            )
            fig_topic_s.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_topic_s.update_layout(margin=dict(l=20, r=20, t=40, b=20), title_text="Tópicos — Encuestas", showlegend=False)
            elements.append(_fig_to_image(fig_topic_s))
    else:
        elements.append(Paragraph("No hay datos de encuestas procesados.", styles["BodyText2"]))

    elements.append(PageBreak())

    # --- DIAGNÓSTICO DE BRECHAS Y RECOMENDACIONES ---
    elements.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["SectionHeader"]))

    elements.append(Paragraph("Gap Analysis: Web vs. Encuestas", styles["SubHeader"]))
    gap_df = kpis.compute_sentiment_by_source(df_all)
    if len(gap_df) > 0:
        gap_headers = ["Fuente"] + list(gap_df.columns)
        gap_data = []
        for idx, row in gap_df.iterrows():
            gap_data.append([str(idx)] + [f"{v}%" for v in row.values])
        elements.append(_make_table(gap_headers, gap_data))
        elements.append(Spacer(1, 0.15 * inch))

        fig_gap = go.Figure()
        for col in gap_df.columns:
            fig_gap.add_trace(go.Bar(name=col, x=gap_df.index.tolist(), y=gap_df[col].tolist()))
        fig_gap.update_layout(
            barmode="group", template="plotly_white",
            title_text="Comparativa Sentimiento: Web vs. Encuestas",
            yaxis_title="Porcentaje (%)",
            margin=dict(l=20, r=20, t=40, b=20),
        )
        elements.append(_fig_to_image(fig_gap))
    else:
        elements.append(Paragraph("Datos insuficientes para el análisis de brechas.", styles["BodyText2"]))

    elements.append(Spacer(1, 0.2 * inch))
    elements.append(Paragraph("Recomendaciones Estratégicas", styles["SubHeader"]))

    recommendations = _generate_recommendations(df_all, df_web, df_survey, kpi_general, kpi_web, kpi_survey, nps_val)
    for i, rec in enumerate(recommendations, 1):
        elements.append(Paragraph(f"<b>{i}. {rec['titulo']}</b>", styles["BodyText2"]))
        elements.append(Paragraph(rec["detalle"], styles["BodyText2"]))
        elements.append(Spacer(1, 0.1 * inch))

    elements.append(Spacer(1, 0.3 * inch))
    elements.append(HRFlowable(width="100%", thickness=1, color=GRAY))
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(Paragraph("Fin del informe. Generado automáticamente por el sistema de análisis NLP.", styles["SmallCenter"]))

    doc.build(elements)
    return buf.getvalue()


def _generate_recommendations(
    df_all: pd.DataFrame,
    df_web: pd.DataFrame,
    df_survey: pd.DataFrame,
    kpi_general: dict,
    kpi_web: dict,
    kpi_survey: dict,
    nps_val: float,
) -> list[dict]:
    recs = []

    # 1. Tópico más negativo
    neg = df_all[(df_all["sentiment"] == "Negativo") & df_all["topic"].notna()]
    if len(neg) > 0:
        worst_topic = neg["topic"].value_counts().index[0]
        count = neg["topic"].value_counts().iloc[0]
        recs.append({
            "titulo": f"Atención prioritaria al área de {worst_topic}",
            "detalle": (
                f"El tópico '{worst_topic}' concentra la mayor cantidad de comentarios negativos "
                f"({count} menciones). Se recomienda implementar un plan de mejora inmediato "
                f"en esta área, incluyendo capacitación del personal y revisión de protocolos operativos."
            ),
        })

    # 2. Brecha web vs encuestas
    pct_neg_web = kpi_web.get("sentimiento_negativo_pct", 0)
    pct_neg_survey = kpi_survey.get("sentimiento_negativo_pct", 0)
    if abs(pct_neg_web - pct_neg_survey) > 10:
        if pct_neg_web > pct_neg_survey:
            recs.append({
                "titulo": "Gestión de reputación online",
                "detalle": (
                    f"La percepción negativa en reseñas web ({pct_neg_web}%) es significativamente mayor "
                    f"que en encuestas internas ({pct_neg_survey}%). Esto sugiere que los huéspedes insatisfechos "
                    f"tienden a expresar su descontento públicamente. Se recomienda implementar un protocolo de "
                    f"respuesta activa en plataformas de reseñas y un programa de recuperación de servicio."
                ),
            })
        else:
            recs.append({
                "titulo": "Mejora de la experiencia operativa interna",
                "detalle": (
                    f"Las encuestas internas muestran mayor insatisfacción ({pct_neg_survey}%) que las "
                    f"reseñas web ({pct_neg_web}%). Esto puede indicar que los huéspedes son más honestos "
                    f"en encuestas privadas. Se recomienda revisar los procesos internos y fortalecer "
                    f"la comunicación con los huéspedes durante su estadía."
                ),
            })

    # 3. Inconsistencias
    tasa = kpi_general.get("tasa_inconsistencias", 0)
    if tasa > 5:
        recs.append({
            "titulo": "Investigación de inconsistencias rating-sentimiento",
            "detalle": (
                f"Se detectó una tasa de inconsistencias del {tasa}% entre las calificaciones numéricas "
                f"y el sentimiento expresado en los comentarios. Esto podría indicar problemas en la "
                f"recolección de datos o expectativas no alineadas. Se recomienda revisar el instrumento "
                f"de encuesta y capacitar al personal para identificar estas discrepancias."
            ),
        })

    # 4. NPS
    if nps_val < 0:
        recs.append({
            "titulo": "Plan de recuperación de NPS",
            "detalle": (
                f"El NPS actual es de {nps_val}, lo que indica que hay más detractores que promotores. "
                f"Se recomienda implementar un programa de fidelización, mejorar los puntos de contacto "
                f"críticos y realizar seguimiento post-estadía para convertir detractores en promotores."
            ),
        })
    elif nps_val >= 0:
        recs.append({
            "titulo": "Consolidar y elevar el NPS",
            "detalle": (
                f"El NPS actual es de {nps_val}. Para elevarlo, se recomienda identificar a los huéspedes "
                f"pasivos (puntuación 7-8) e implementar acciones específicas para convertirlos en "
                f"promotores, como programas de lealtad y experiencias personalizadas."
            ),
        })

    return recs[:4]
