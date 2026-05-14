"""Generación del reporte PDF profesional con ReportLab y gráficas Plotly exportadas."""

import io
import os
import tempfile
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, HRFlowable,
)

from kpis import (
    compute_kpis, topic_distribution, sentiment_distribution,
    temporal_volume, compute_kpis_from_surveys,
)


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle(
        "TitleCustom", parent=ss["Title"], fontSize=26,
        spaceAfter=6, textColor=colors.HexColor("#1a237e"),
    ))
    ss.add(ParagraphStyle(
        "SubtitleCustom", parent=ss["Normal"], fontSize=14,
        spaceAfter=20, textColor=colors.HexColor("#455a64"), alignment=TA_CENTER,
    ))
    ss.add(ParagraphStyle(
        "SectionHeader", parent=ss["Heading1"], fontSize=16,
        spaceBefore=18, spaceAfter=8, textColor=colors.HexColor("#1a237e"),
    ))
    ss.add(ParagraphStyle(
        "BodyCustom", parent=ss["Normal"], fontSize=10,
        leading=14, alignment=TA_JUSTIFY,
    ))
    ss.add(ParagraphStyle(
        "SmallNote", parent=ss["Normal"], fontSize=8,
        textColor=colors.gray, alignment=TA_CENTER,
    ))
    return ss


def _plotly_to_image(fig: go.Figure, width=520, height=320) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.write_image(tmp.name, width=width, height=height, scale=2)
    tmp.close()
    return tmp.name


def _make_sentiment_chart(df: pd.DataFrame, source_type: str | None, title: str) -> go.Figure:
    dist = sentiment_distribution(df, source_type)
    color_map = {"Positivo": "#43a047", "Neutral": "#fdd835", "Negativo": "#e53935"}
    fig = go.Figure(data=[go.Pie(
        labels=dist["sentiment"], values=dist["count"],
        marker=dict(colors=[color_map.get(s, "#999") for s in dist["sentiment"]]),
        textinfo="label+percent",
    )])
    fig.update_layout(title=title, template="plotly_white",
                      width=520, height=320, margin=dict(t=50, b=30, l=30, r=30))
    return fig


def _make_topic_chart(df: pd.DataFrame, source_type: str | None, title: str) -> go.Figure:
    dist = topic_distribution(df, source_type)
    fig = go.Figure(data=[go.Bar(
        x=dist["topic"], y=dist["count"],
        marker_color="#1a237e", text=dist["count"], textposition="auto",
    )])
    fig.update_layout(title=title, template="plotly_white",
                      xaxis_title="Tópico", yaxis_title="Cantidad",
                      width=520, height=320, margin=dict(t=50, b=30, l=30, r=30))
    return fig


def _make_temporal_chart(df: pd.DataFrame) -> go.Figure:
    vol = temporal_volume(df)
    fig = go.Figure()
    for st in vol["source_type"].unique():
        sub = vol[vol["source_type"] == st]
        fig.add_trace(go.Bar(x=sub["month"], y=sub["count"], name=st))
    fig.update_layout(title="Evolución Temporal de Volumen", template="plotly_white",
                      barmode="group", xaxis_title="Mes", yaxis_title="Cantidad",
                      width=520, height=320, margin=dict(t=50, b=30, l=30, r=30))
    return fig


def _kpi_table(kpis_web: dict, kpis_survey: dict, styles) -> Table:
    data = [
        ["KPI", "Reseñas Web", "Encuestas"],
        ["CSAT (%)", f"{kpis_web['csat']}%", f"{kpis_survey.get('csat_survey', kpis_survey.get('csat', 0))}%"],
        ["CES (1-5)", f"{kpis_web['ces']}", f"{kpis_survey.get('ces_survey', kpis_survey.get('ces', 0))}"],
        ["NPS", f"{kpis_web['nps']}", f"{kpis_survey['nps']}"],
        ["Sat. Llegada (%)", "N/A", f"{kpis_survey['satisfaccion_llegada']}%"],
        ["Tasa Inconsistencias (%)", f"{kpis_web['tasa_inconsistencias']}%", f"{kpis_survey.get('tasa_inconsistencias', 0)}%"],
        ["% Positivo", f"{kpis_web['sentimiento_positivo_pct']}%", f"{kpis_survey.get('sentimiento_positivo_pct', 0)}%"],
        ["% Negativo", f"{kpis_web['sentimiento_negativo_pct']}%", f"{kpis_survey.get('sentimiento_negativo_pct', 0)}%"],
    ]
    t = Table(data, colWidths=[2.5 * inch, 1.8 * inch, 1.8 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f5f5f5"), colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _generate_recommendations(kpis_web: dict, kpis_survey: dict, df: pd.DataFrame) -> list[str]:
    recs = []

    # Recomendación 1: basada en sentimiento negativo
    neg_web = kpis_web.get("sentimiento_negativo_pct", 0)
    neg_survey = kpis_survey.get("sentimiento_negativo_pct", 0)
    if neg_web > 30 or neg_survey > 30:
        topic_web = topic_distribution(df, "WEB")
        top_neg_topic = "Staff"
        if not topic_web.empty:
            web_neg = df[(df["source_type"] == "WEB") & (df["sentiment"] == "Negativo")]
            if not web_neg.empty and "topic" in web_neg.columns:
                neg_topics = web_neg["topic"].value_counts()
                if not neg_topics.empty:
                    top_neg_topic = neg_topics.index[0]
        recs.append(
            f"Accion Prioritaria en {top_neg_topic}: El {max(neg_web, neg_survey):.0f}% de los comentarios son negativos. "
            f"Se recomienda implementar un plan de mejora inmediata en el area de {top_neg_topic}, "
            f"incluyendo capacitacion del personal y revision de protocolos."
        )
    else:
        recs.append(
            "Mantener Estandares Actuales: Los niveles de sentimiento negativo se encuentran controlados. "
            "Se recomienda monitoreo continuo y refuerzo positivo al equipo."
        )

    # Recomendación 2: basada en brechas web vs encuestas
    gap_sent = abs(kpis_web.get("sentimiento_positivo_pct", 0) - kpis_survey.get("sentimiento_positivo_pct", 0))
    if gap_sent > 15:
        recs.append(
            f"Cerrar Brecha de Percepcion: Existe una diferencia de {gap_sent:.0f}pp entre la percepcion web y las encuestas internas. "
            "Investigar que aspectos de la experiencia del huesped no se reflejan consistentemente en ambos canales."
        )
    else:
        recs.append(
            "Alineacion de Canales: La percepcion entre canales web e internos es consistente. "
            "Aprovechar esta coherencia para fortalecer la marca en plataformas publicas."
        )

    # Recomendación 3: NPS
    nps_val = kpis_survey.get("nps", 0)
    if nps_val < 0:
        recs.append(
            f"Mejora del NPS (actual: {nps_val}): El NPS es negativo, lo que indica mas detractores que promotores. "
            "Implementar programa de recuperacion de clientes insatisfechos y encuestas de seguimiento post-estadia."
        )
    elif nps_val < 30:
        recs.append(
            f"Potenciar NPS (actual: {nps_val}): El NPS es positivo pero tiene margen de mejora. "
            "Identificar los momentos clave del viaje del huesped que generan mayor satisfaccion y potenciarlos."
        )
    else:
        recs.append(
            f"NPS Saludable (actual: {nps_val}): Mantener las practicas que generan promotores "
            "y considerar un programa de referidos para capitalizar la satisfaccion."
        )

    # Recomendación 4: inconsistencias
    tasa_web = kpis_web.get("tasa_inconsistencias", 0)
    tasa_survey = kpis_survey.get("tasa_inconsistencias", 0)
    if tasa_web > 10 or tasa_survey > 10:
        recs.append(
            f"Revision de Inconsistencias ({max(tasa_web, tasa_survey):.0f}%): Se detecta un porcentaje significativo "
            "de registros donde la calificacion numerica no coincide con el tono del comentario. "
            "Esto puede indicar errores en la recoleccion de datos o experiencias mixtas que requieren atencion."
        )
    else:
        recs.append(
            "Consistencia en la Retroalimentacion: Los datos muestran buena coherencia entre calificaciones "
            "numericas y comentarios cualitativos, lo que refuerza la fiabilidad del analisis."
        )

    return recs


def generate_pdf(df: pd.DataFrame, df_surveys_raw: pd.DataFrame,
                 hotel_name: str) -> bytes:
    """Genera el PDF completo y devuelve los bytes."""
    ss = _styles()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                            topMargin=0.8 * inch, bottomMargin=0.6 * inch,
                            leftMargin=0.75 * inch, rightMargin=0.75 * inch)

    story = []
    img_files = []

    # --- PORTADA ---
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph(f"Informe de Reputacion y Satisfaccion", ss["TitleCustom"]))
    story.append(Paragraph(hotel_name or "Hotel", ss["SubtitleCustom"]))
    story.append(Spacer(1, 0.5 * inch))
    story.append(HRFlowable(width="80%", thickness=2, color=colors.HexColor("#1a237e")))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(
        f"Fecha de generacion: {datetime.now().strftime('%d/%m/%Y %H:%M')}",
        ss["SmallNote"],
    ))
    story.append(Paragraph("Generado automaticamente por el Sistema de Analisis Hotelero", ss["SmallNote"]))
    story.append(PageBreak())

    # --- KPIs ---
    kpis_web = compute_kpis(df, "WEB")
    kpis_survey_unified = compute_kpis(df, "SURVEY")
    kpis_survey_raw = compute_kpis_from_surveys(df_surveys_raw)
    kpis_survey = {**kpis_survey_unified, **kpis_survey_raw}

    # --- RESUMEN EJECUTIVO ---
    story.append(Paragraph("1. Resumen Ejecutivo General", ss["SectionHeader"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph(
        f"Este informe analiza un total de <b>{len(df)}</b> registros de retroalimentacion "
        f"del hotel <b>{hotel_name or 'Hotel'}</b>, compuestos por resenas web y encuestas internas. "
        f"A continuacion se presenta la tabla comparativa de KPIs clave.",
        ss["BodyCustom"],
    ))
    story.append(Spacer(1, 0.15 * inch))
    story.append(_kpi_table(kpis_web, kpis_survey, ss))
    story.append(PageBreak())

    # --- BLOQUE WEB ---
    story.append(Paragraph("2. Bloque Granular - Reputacion Web", ss["SectionHeader"]))
    story.append(Spacer(1, 0.1 * inch))

    web_count = len(df[df["source_type"] == "WEB"])
    story.append(Paragraph(
        f"Se analizaron <b>{web_count}</b> resenas web publicas. El sentimiento general es "
        f"<b>{kpis_web['sentimiento_positivo_pct']}%</b> positivo, "
        f"<b>{kpis_web['sentimiento_neutral_pct']}%</b> neutral y "
        f"<b>{kpis_web['sentimiento_negativo_pct']}%</b> negativo.",
        ss["BodyCustom"],
    ))
    story.append(Spacer(1, 0.15 * inch))

    try:
        fig_sent_web = _make_sentiment_chart(df, "WEB", "Sentimiento - Resenas Web")
        img_path = _plotly_to_image(fig_sent_web)
        img_files.append(img_path)
        story.append(Image(img_path, width=4.5 * inch, height=2.8 * inch))
        story.append(Spacer(1, 0.1 * inch))

        fig_topic_web = _make_topic_chart(df, "WEB", "Topicos - Resenas Web")
        img_path = _plotly_to_image(fig_topic_web)
        img_files.append(img_path)
        story.append(Image(img_path, width=4.5 * inch, height=2.8 * inch))
    except Exception:
        story.append(Paragraph("(Graficas no disponibles - instalar kaleido para exportar imagenes)", ss["BodyCustom"]))

    story.append(PageBreak())

    # --- BLOQUE ENCUESTAS ---
    story.append(Paragraph("3. Bloque Granular - Operacion Interna", ss["SectionHeader"]))
    story.append(Spacer(1, 0.1 * inch))

    survey_count = len(df[df["source_type"] == "SURVEY"])
    story.append(Paragraph(
        f"Se analizaron <b>{survey_count}</b> encuestas internas. "
        f"NPS: <b>{kpis_survey['nps']}</b> | "
        f"CSAT: <b>{kpis_survey.get('csat_survey', 0)}%</b> | "
        f"Satisfaccion de Llegada: <b>{kpis_survey['satisfaccion_llegada']}%</b>.",
        ss["BodyCustom"],
    ))
    story.append(Spacer(1, 0.15 * inch))

    try:
        fig_sent_survey = _make_sentiment_chart(df, "SURVEY", "Sentimiento - Encuestas Internas")
        img_path = _plotly_to_image(fig_sent_survey)
        img_files.append(img_path)
        story.append(Image(img_path, width=4.5 * inch, height=2.8 * inch))
        story.append(Spacer(1, 0.1 * inch))

        fig_topic_survey = _make_topic_chart(df, "SURVEY", "Topicos - Encuestas Internas")
        img_path = _plotly_to_image(fig_topic_survey)
        img_files.append(img_path)
        story.append(Image(img_path, width=4.5 * inch, height=2.8 * inch))
    except Exception:
        story.append(Paragraph("(Graficas no disponibles - instalar kaleido para exportar imagenes)", ss["BodyCustom"]))

    story.append(PageBreak())

    # --- EVOLUCIÓN TEMPORAL ---
    story.append(Paragraph("4. Evolucion Temporal", ss["SectionHeader"]))
    story.append(Spacer(1, 0.1 * inch))

    try:
        fig_temp = _make_temporal_chart(df)
        img_path = _plotly_to_image(fig_temp)
        img_files.append(img_path)
        story.append(Image(img_path, width=4.5 * inch, height=2.8 * inch))
    except Exception:
        story.append(Paragraph("(Grafica temporal no disponible)", ss["BodyCustom"]))

    story.append(Spacer(1, 0.2 * inch))

    # --- GAP ANALYSIS Y RECOMENDACIONES ---
    story.append(Paragraph("5. Diagnostico de Brechas y Recomendaciones", ss["SectionHeader"]))
    story.append(Spacer(1, 0.1 * inch))

    gap_pos = kpis_web.get("sentimiento_positivo_pct", 0) - kpis_survey_unified.get("sentimiento_positivo_pct", 0)
    gap_neg = kpis_web.get("sentimiento_negativo_pct", 0) - kpis_survey_unified.get("sentimiento_negativo_pct", 0)
    story.append(Paragraph(
        f"<b>Analisis de Brechas (Web vs. Encuestas):</b><br/>"
        f"- Diferencia en sentimiento positivo: <b>{gap_pos:+.1f}pp</b><br/>"
        f"- Diferencia en sentimiento negativo: <b>{gap_neg:+.1f}pp</b><br/>"
        f"- CSAT Web: <b>{kpis_web['csat']}%</b> vs. CSAT Encuestas: <b>{kpis_survey.get('csat_survey', 0)}%</b>",
        ss["BodyCustom"],
    ))
    story.append(Spacer(1, 0.15 * inch))

    recs = _generate_recommendations(kpis_web, kpis_survey, df)
    story.append(Paragraph("<b>Recomendaciones Estrategicas:</b>", ss["BodyCustom"]))
    story.append(Spacer(1, 0.1 * inch))
    for i, rec in enumerate(recs, 1):
        story.append(Paragraph(f"<b>{i}.</b> {rec}", ss["BodyCustom"]))
        story.append(Spacer(1, 0.08 * inch))

    # --- PIE ---
    story.append(Spacer(1, 0.5 * inch))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    story.append(Paragraph(
        f"Reporte generado el {datetime.now().strftime('%d/%m/%Y %H:%M')} | prompt_version v1.0",
        ss["SmallNote"],
    ))

    doc.build(story)

    for f in img_files:
        try:
            os.unlink(f)
        except OSError:
            pass

    buffer.seek(0)
    return buffer.read()
