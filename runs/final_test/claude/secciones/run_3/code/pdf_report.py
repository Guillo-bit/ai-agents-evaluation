"""Genera un reporte PDF profesional con portada, KPIs, gráficas y recomendaciones."""

import io
import os
import tempfile
import datetime
import plotly.graph_objects as go
import pandas as pd

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image,
)

from kpis import compute_kpis, get_gap_analysis

PRIMARY = HexColor("#1a5276")
SECONDARY = HexColor("#2e86c1")
ACCENT = HexColor("#e74c3c")
LIGHT_BG = HexColor("#eaf2f8")
WHITE = HexColor("#ffffff")
BLACK = HexColor("#000000")
GRAY = HexColor("#666666")


def _get_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        "TitleCover", parent=styles["Title"], fontSize=28, leading=34,
        textColor=PRIMARY, alignment=TA_CENTER, spaceAfter=20,
    ))
    styles.add(ParagraphStyle(
        "SubtitleCover", parent=styles["Normal"], fontSize=14, leading=18,
        textColor=SECONDARY, alignment=TA_CENTER, spaceAfter=40,
    ))
    styles.add(ParagraphStyle(
        "SectionHeader", parent=styles["Heading1"], fontSize=16, leading=20,
        textColor=PRIMARY, spaceBefore=20, spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        "SubSection", parent=styles["Heading2"], fontSize=13, leading=16,
        textColor=SECONDARY, spaceBefore=14, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        "BodyText2", parent=styles["Normal"], fontSize=10, leading=14,
        textColor=BLACK, alignment=TA_JUSTIFY, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        "SmallGray", parent=styles["Normal"], fontSize=8, leading=10,
        textColor=GRAY, alignment=TA_CENTER,
    ))
    return styles


def _plotly_to_image(fig, width=480, height=320) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.write_image(tmp.name, width=width, height=height, scale=2)
    tmp.close()
    return tmp.name


def _make_sentiment_chart(kpi_data: dict) -> str:
    labels = list(kpi_data["sentiment_distribution"].keys())
    values = list(kpi_data["sentiment_distribution"].values())
    colors = {"Positivo": "#27ae60", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
    bar_colors = [colors.get(l, "#95a5a6") for l in labels]

    fig = go.Figure(data=[go.Bar(x=labels, y=values, marker_color=bar_colors)])
    fig.update_layout(
        title="Distribución de Sentimiento General",
        template="plotly_white", font=dict(size=12),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return _plotly_to_image(fig)


def _make_topic_chart(kpi_data: dict) -> str:
    labels = list(kpi_data["topic_distribution"].keys())
    values = list(kpi_data["topic_distribution"].values())

    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.4)])
    fig.update_layout(
        title="Distribución de Tópicos",
        template="plotly_white", font=dict(size=12),
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return _plotly_to_image(fig)


def _make_gap_chart(gaps: list[dict]) -> str:
    sentiment_gaps = [g for g in gaps if g["dimension"] == "Sentimiento"]
    if not sentiment_gaps:
        return None

    cats = [g["categoria"] for g in sentiment_gaps]
    web_vals = [g["web_pct"] for g in sentiment_gaps]
    surv_vals = [g["survey_pct"] for g in sentiment_gaps]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Web", x=cats, y=web_vals, marker_color="#2e86c1"))
    fig.add_trace(go.Bar(name="Encuestas", x=cats, y=surv_vals, marker_color="#e67e22"))
    fig.update_layout(
        title="Brecha de Sentimiento: Web vs. Encuestas",
        barmode="group", template="plotly_white", font=dict(size=12),
        yaxis_title="Porcentaje (%)",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return _plotly_to_image(fig)


def _make_temporal_chart(df: pd.DataFrame) -> str:
    if df.empty or "date" not in df.columns:
        return None
    df_temp = df.copy()
    df_temp["date"] = pd.to_datetime(df_temp["date"], errors="coerce")
    df_temp = df_temp.dropna(subset=["date"])
    if df_temp.empty:
        return None

    df_temp["month"] = df_temp["date"].dt.to_period("M").astype(str)
    monthly = df_temp.groupby(["month", "source_type"]).size().reset_index(name="count")

    fig = go.Figure()
    for stype in ["WEB", "SURVEY"]:
        subset = monthly[monthly["source_type"] == stype]
        fig.add_trace(go.Scatter(
            x=subset["month"], y=subset["count"],
            mode="lines+markers", name=stype,
        ))
    fig.update_layout(
        title="Evolución Temporal de Volumen",
        template="plotly_white", font=dict(size=12),
        yaxis_title="Cantidad de registros",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return _plotly_to_image(fig)


def _build_kpi_table(kpi_data: dict, styles) -> Table:
    data = [
        ["KPI", "Valor"],
        ["Satisfacción de Llegada", f"{kpi_data['sat_llegada']:.1f}%"],
        ["NPS", f"{kpi_data['nps']:.1f}"],
        ["CSAT", f"{kpi_data['csat']:.1f}%"],
        ["CES (promedio 1-5)", f"{kpi_data['ces']:.2f}"],
        ["Tasa de Inconsistencias", f"{kpi_data['tasa_inconsistencias']:.1f}%"],
        ["Total Registros", str(kpi_data["total_registros"])],
        ["Registros Web", str(kpi_data["total_web"])],
        ["Registros Encuestas", str(kpi_data["total_survey"])],
    ]
    t = Table(data, colWidths=[9 * cm, 5 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _build_gap_table(gaps: list[dict]) -> Table:
    data = [["Dimensión", "Categoría", "Web %", "Encuestas %", "Brecha"]]
    for g in gaps:
        data.append([
            g["dimension"], g["categoria"],
            f"{g['web_pct']:.1f}%", f"{g['survey_pct']:.1f}%",
            f"{g['gap']:+.1f}%",
        ])
    t = Table(data, colWidths=[3 * cm, 3.5 * cm, 2.5 * cm, 3 * cm, 2.5 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SECONDARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def _generate_recommendations(kpi_data: dict, gaps: list[dict]) -> list[str]:
    recs = []

    if kpi_data["csat"] < 70:
        recs.append(
            "Priorizar un programa de mejora en la experiencia general del huésped. "
            "Con un CSAT por debajo del 70%, se recomienda realizar auditorías de "
            "calidad en los puntos de contacto principales y establecer metas mensuales de mejora."
        )
    else:
        recs.append(
            "Mantener los estándares actuales de satisfacción y explorar oportunidades "
            "de diferenciación a través de experiencias personalizadas para el huésped."
        )

    if kpi_data["nps"] < 0:
        recs.append(
            "Implementar un programa urgente de recuperación de detractores. "
            "Un NPS negativo indica que hay más críticos que promotores. Se sugiere "
            "contactar a los detractores dentro de las 24 horas para resolver sus quejas."
        )
    else:
        recs.append(
            "Potenciar el programa de fidelización aprovechando la base actual de promotores. "
            "Considerar incentivos de referidos y programas de lealtad escalonados."
        )

    sentiment_gaps = [g for g in gaps if g["dimension"] == "Sentimiento"]
    neg_gap = next((g for g in sentiment_gaps if g["categoria"] == "Negativo"), None)
    if neg_gap and abs(neg_gap["gap"]) > 10:
        if neg_gap["gap"] > 0:
            recs.append(
                "Se detecta una brecha significativa: la percepción pública (web) es más "
                "negativa que la interna (encuestas). Reforzar la gestión de reputación "
                "online y responder activamente a las reseñas negativas en plataformas públicas."
            )
        else:
            recs.append(
                "La percepción interna es más negativa que la pública. Esto sugiere problemas "
                "operativos que aún no se reflejan públicamente. Actuar preventivamente "
                "antes de que impacten la reputación online."
            )
    else:
        recs.append(
            "La brecha entre percepción web y encuestas internas es moderada. "
            "Mantener monitoreo continuo y asegurar coherencia entre ambos canales."
        )

    if kpi_data["tasa_inconsistencias"] > 10:
        recs.append(
            "La tasa de inconsistencias supera el 10%. Revisar los protocolos de "
            "recolección de feedback para asegurar que las calificaciones numéricas "
            "reflejan fielmente la experiencia descrita en los comentarios."
        )
    else:
        recs.append(
            "La coherencia entre calificaciones y comentarios es adecuada. "
            "Continuar con los procesos actuales de recolección de feedback."
        )

    return recs


def _generate_insights(kpi_data: dict, gaps: list[dict]) -> str:
    lines = []

    total = kpi_data["total_registros"]
    web_n = kpi_data["total_web"]
    surv_n = kpi_data["total_survey"]
    lines.append(
        f"Se analizaron {total} registros en total: {web_n} reseñas web y "
        f"{surv_n} encuestas internas."
    )

    # Sentimiento dominante
    sd = kpi_data.get("sentiment_distribution", {})
    if sd:
        dominant = max(sd, key=sd.get)
        lines.append(
            f"El sentimiento predominante es {dominant} con {sd[dominant]} registros."
        )

    # Tópico dominante
    td = kpi_data.get("topic_distribution", {})
    if td:
        top_topic = max(td, key=td.get)
        lines.append(
            f"El tópico más mencionado es '{top_topic}' con {td[top_topic]} menciones."
        )

    # Brechas
    sentiment_gaps = [g for g in gaps if g["dimension"] == "Sentimiento"]
    if sentiment_gaps:
        max_gap = max(sentiment_gaps, key=lambda g: abs(g["gap"]))
        if abs(max_gap["gap"]) > 5:
            lines.append(
                f"La mayor brecha de sentimiento se encuentra en '{max_gap['categoria']}' "
                f"con una diferencia de {max_gap['gap']:+.1f} puntos porcentuales entre web y encuestas."
            )

    return " ".join(lines)


def generate_pdf(df: pd.DataFrame, hotel_name: str) -> bytes:
    """Genera el PDF completo y devuelve los bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
    )

    styles = _get_styles()
    elements = []
    kpi_data = compute_kpis(df)
    gaps = get_gap_analysis(df)
    temp_images = []

    # === PORTADA ===
    elements.append(Spacer(1, 4 * cm))
    elements.append(Paragraph("Informe de Análisis de Feedback Hotelero", styles["TitleCover"]))
    elements.append(Spacer(1, 1 * cm))
    elements.append(Paragraph(hotel_name or "Hotel", styles["SubtitleCover"]))
    elements.append(Spacer(1, 1 * cm))
    fecha = datetime.datetime.now().strftime("%d de %B de %Y")
    elements.append(Paragraph(f"Fecha de generación: {fecha}", styles["SmallGray"]))
    elements.append(Paragraph("Generado automáticamente por el Sistema de Análisis de Feedback", styles["SmallGray"]))
    elements.append(PageBreak())

    # === RESUMEN EJECUTIVO ===
    elements.append(Paragraph("1. Resumen Ejecutivo General", styles["SectionHeader"]))
    elements.append(Paragraph(
        "A continuación se presentan los indicadores clave de rendimiento (KPIs) "
        "calculados a partir del análisis unificado de reseñas web y encuestas internas.",
        styles["BodyText2"],
    ))
    elements.append(Spacer(1, 0.5 * cm))
    elements.append(_build_kpi_table(kpi_data, styles))
    elements.append(Spacer(1, 0.5 * cm))

    insights_text = _generate_insights(kpi_data, gaps)
    elements.append(Paragraph("Hallazgos principales:", styles["SubSection"]))
    elements.append(Paragraph(insights_text, styles["BodyText2"]))
    elements.append(PageBreak())

    # === BLOQUE REPUTACIÓN WEB ===
    elements.append(Paragraph("2. Reputación Web — Análisis de Reseñas Públicas", styles["SectionHeader"]))

    web_sent = kpi_data.get("web_sentiment", {})
    if web_sent:
        elements.append(Paragraph("Distribución de sentimiento en reseñas web:", styles["SubSection"]))
        for sent, count in web_sent.items():
            elements.append(Paragraph(f"• {sent}: {count} registros", styles["BodyText2"]))

    web_top = kpi_data.get("web_topic", {})
    if web_top:
        elements.append(Paragraph("Tópicos principales en reseñas web:", styles["SubSection"]))
        for topic, count in web_top.items():
            elements.append(Paragraph(f"• {topic}: {count} menciones", styles["BodyText2"]))

    if kpi_data.get("sentiment_distribution"):
        img_path = _make_sentiment_chart(kpi_data)
        temp_images.append(img_path)
        elements.append(Spacer(1, 0.3 * cm))
        elements.append(Image(img_path, width=14 * cm, height=9 * cm))

    if kpi_data.get("topic_distribution"):
        img_path = _make_topic_chart(kpi_data)
        temp_images.append(img_path)
        elements.append(Spacer(1, 0.3 * cm))
        elements.append(Image(img_path, width=14 * cm, height=9 * cm))

    elements.append(PageBreak())

    # === BLOQUE OPERACIÓN INTERNA ===
    elements.append(Paragraph("3. Operación Interna — Análisis de Encuestas", styles["SectionHeader"]))

    surv_sent = kpi_data.get("survey_sentiment", {})
    if surv_sent:
        elements.append(Paragraph("Distribución de sentimiento en encuestas:", styles["SubSection"]))
        for sent, count in surv_sent.items():
            elements.append(Paragraph(f"• {sent}: {count} registros", styles["BodyText2"]))

    surv_top = kpi_data.get("survey_topic", {})
    if surv_top:
        elements.append(Paragraph("Tópicos principales en encuestas:", styles["SubSection"]))
        for topic, count in surv_top.items():
            elements.append(Paragraph(f"• {topic}: {count} menciones", styles["BodyText2"]))

    # Evolución temporal
    img_path = _make_temporal_chart(df)
    if img_path:
        temp_images.append(img_path)
        elements.append(Spacer(1, 0.3 * cm))
        elements.append(Paragraph("Evolución temporal del volumen de feedback:", styles["SubSection"]))
        elements.append(Image(img_path, width=14 * cm, height=9 * cm))

    elements.append(PageBreak())

    # === DIAGNÓSTICO DE BRECHAS ===
    elements.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["SectionHeader"]))
    elements.append(Paragraph(
        "El siguiente análisis compara los resultados cualitativos entre las reseñas web "
        "públicas y las encuestas internas para identificar discrepancias.",
        styles["BodyText2"],
    ))

    if gaps:
        elements.append(Spacer(1, 0.3 * cm))
        elements.append(_build_gap_table(gaps))

        img_path = _make_gap_chart(gaps)
        if img_path:
            temp_images.append(img_path)
            elements.append(Spacer(1, 0.3 * cm))
            elements.append(Image(img_path, width=14 * cm, height=9 * cm))

    elements.append(Spacer(1, 0.5 * cm))
    elements.append(Paragraph("Recomendaciones Estratégicas:", styles["SubSection"]))
    recs = _generate_recommendations(kpi_data, gaps)
    for i, rec in enumerate(recs, 1):
        elements.append(Paragraph(f"<b>{i}.</b> {rec}", styles["BodyText2"]))
        elements.append(Spacer(1, 0.2 * cm))

    # Build PDF
    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    for img in temp_images:
        try:
            os.unlink(img)
        except OSError:
            pass

    return pdf_bytes
