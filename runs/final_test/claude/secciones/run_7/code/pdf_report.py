"""Generación de reporte PDF profesional con ReportLab."""

import io
import os
import tempfile

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak, HRFlowable,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

import kpis


def _get_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="TitleCover",
        parent=styles["Title"],
        fontSize=28,
        spaceAfter=20,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1a1a2e"),
    ))
    styles.add(ParagraphStyle(
        name="SubtitleCover",
        parent=styles["Normal"],
        fontSize=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#16213e"),
        spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="SectionHeader",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0f3460"),
        spaceBefore=20,
        spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="SubSection",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#16213e"),
        spaceBefore=12,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="BodyText2",
        parent=styles["Normal"],
        fontSize=10,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
        leading=14,
    ))
    return styles


def _fig_to_image(fig, width=450, height=300):
    img_bytes = fig.to_image(format="png", width=width, height=height, scale=2)
    buf = io.BytesIO(img_bytes)
    return Image(buf, width=width * 0.75, height=height * 0.75)


def _make_table(headers: list, rows: list, col_widths=None) -> Table:
    data = [headers] + rows
    style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3460")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f0f0f0"), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])
    t = Table(data, colWidths=col_widths)
    t.setStyle(style)
    return t


def generate_pdf(hotel_name: str, df_feedback: pd.DataFrame, df_analysis: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=1 * inch, bottomMargin=0.75 * inch)
    styles = _get_styles()
    story = []

    # --- 1. PORTADA ---
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph("Informe de Experiencia del Huésped", styles["TitleCover"]))
    story.append(Spacer(1, 0.3 * inch))
    story.append(HRFlowable(width="60%", thickness=2, color=colors.HexColor("#0f3460")))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(hotel_name or "Hotel", styles["SubtitleCover"]))
    story.append(Spacer(1, 0.2 * inch))

    total_records = len(df_analysis)
    web_count = len(df_analysis[df_analysis["source_type"] == "WEB"])
    survey_count = len(df_analysis[df_analysis["source_type"] == "SURVEY"])
    story.append(Paragraph(
        f"Registros analizados: {total_records} ({web_count} reseñas web + {survey_count} encuestas)",
        styles["SubtitleCover"],
    ))

    if not df_analysis.empty:
        dates = pd.to_datetime(df_analysis["date"])
        story.append(Paragraph(
            f"Período: {dates.min().strftime('%d/%m/%Y')} — {dates.max().strftime('%d/%m/%Y')}",
            styles["SubtitleCover"],
        ))

    story.append(PageBreak())

    # --- 2. RESUMEN EJECUTIVO ---
    story.append(Paragraph("1. Resumen Ejecutivo", styles["SectionHeader"]))
    story.append(Paragraph(
        "Vista comparativa de los indicadores clave de rendimiento (KPIs) del hotel, "
        "calculados a partir de las fuentes de datos disponibles.",
        styles["BodyText2"],
    ))

    merged = df_analysis.copy()
    if "Llegada" not in merged.columns and not df_feedback.empty:
        survey_fb = df_feedback[df_feedback["source_type"] == "SURVEY"]
        if "Llegada" in survey_fb.columns:
            llegada_map = dict(zip(survey_fb["id"], survey_fb["Llegada"]))
        else:
            llegada_map = {}
        merged["Llegada"] = merged["unified_id"].map(llegada_map)

    if "NPS" not in merged.columns and not df_feedback.empty:
        survey_fb = df_feedback[df_feedback["source_type"] == "SURVEY"]
        if "NPS" in survey_fb.columns:
            nps_map = dict(zip(survey_fb["id"], survey_fb["NPS"]))
        else:
            nps_map = {}
        merged["NPS"] = merged["unified_id"].map(nps_map)

    if "CSAT" not in merged.columns and not df_feedback.empty:
        survey_fb = df_feedback[df_feedback["source_type"] == "SURVEY"]
        if "CSAT" in survey_fb.columns:
            csat_map = dict(zip(survey_fb["id"], survey_fb["CSAT"]))
        else:
            csat_map = {}
        merged["CSAT"] = merged["unified_id"].map(csat_map)

    web_avg = kpis.calc_web_avg_rating(merged)
    nps_val = kpis.calc_nps(merged)
    csat_val = kpis.calc_csat(merged)
    ces_val = kpis.calc_ces(merged)
    arrival_val = kpis.calc_arrival_satisfaction(merged)
    inconsistency_val = kpis.calc_inconsistency_rate(df_analysis)

    kpi_table = _make_table(
        ["KPI", "Valor", "Fuente"],
        [
            ["Calificación Promedio Web", f"{web_avg:.2f}" if web_avg else "N/A", "Reseñas Web"],
            ["NPS", f"{nps_val:.1f}" if nps_val is not None else "N/A", "Encuestas"],
            ["CSAT (%)", f"{csat_val:.1f}%" if csat_val is not None else "N/A", "Encuestas"],
            ["CES (1-5)", f"{ces_val:.2f}" if ces_val else "N/A", "Combinado"],
            ["Sat. Llegada (%)", f"{arrival_val:.1f}%" if arrival_val is not None else "N/A", "Encuestas"],
            ["Tasa Inconsistencias", f"{inconsistency_val:.1f}%", "Combinado"],
        ],
        col_widths=[2.5 * inch, 1.5 * inch, 1.5 * inch],
    )
    story.append(kpi_table)
    story.append(Spacer(1, 0.3 * inch))

    # Gráfica sentimiento general
    sent_dist = kpis.sentiment_distribution(df_analysis)
    if not sent_dist.empty:
        color_map = {"Positivo": "#2ecc71", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
        fig_sent = px.pie(
            sent_dist, values="count", names="sentiment",
            color="sentiment", color_discrete_map=color_map,
            title="Distribución General de Sentimiento",
        )
        fig_sent.update_layout(template="plotly_white", font=dict(size=11))
        try:
            story.append(_fig_to_image(fig_sent))
        except Exception:
            story.append(Paragraph("[Gráfica de sentimiento no disponible]", styles["BodyText2"]))

    story.append(PageBreak())

    # --- 3. BLOQUE REPUTACIÓN WEB ---
    story.append(Paragraph("2. Reputación Web — Análisis Detallado", styles["SectionHeader"]))

    web_data = df_analysis[df_analysis["source_type"] == "WEB"]
    if not web_data.empty:
        web_sent = kpis.sentiment_distribution(df_analysis, "WEB")
        web_topic = kpis.topic_distribution(df_analysis, "WEB")

        story.append(Paragraph("Distribución de sentimiento en plataformas públicas:", styles["BodyText2"]))
        if not web_sent.empty:
            rows_s = [[r["sentiment"], str(r["count"]), f"{r['percentage']}%"] for _, r in web_sent.iterrows()]
            story.append(_make_table(["Sentimiento", "Cantidad", "Porcentaje"], rows_s,
                                     col_widths=[2 * inch, 1.5 * inch, 1.5 * inch]))
            story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("Tópicos más mencionados:", styles["SubSection"]))
        if not web_topic.empty:
            fig_topic = px.bar(
                web_topic, x="topic", y="count", color="topic",
                title="Tópicos — Reseñas Web",
                labels={"topic": "Tópico", "count": "Menciones"},
            )
            fig_topic.update_layout(template="plotly_white", showlegend=False)
            try:
                story.append(_fig_to_image(fig_topic))
            except Exception:
                rows_t = [[r["topic"], str(r["count"]), f"{r['percentage']}%"] for _, r in web_topic.iterrows()]
                story.append(_make_table(["Tópico", "Cantidad", "Porcentaje"], rows_t))
    else:
        story.append(Paragraph("No hay datos de reseñas web procesados.", styles["BodyText2"]))

    story.append(PageBreak())

    # --- 4. BLOQUE OPERACIÓN INTERNA ---
    story.append(Paragraph("3. Operación Interna — Encuestas", styles["SectionHeader"]))

    survey_data = df_analysis[df_analysis["source_type"] == "SURVEY"]
    if not survey_data.empty:
        survey_sent = kpis.sentiment_distribution(df_analysis, "SURVEY")
        survey_topic = kpis.topic_distribution(df_analysis, "SURVEY")

        story.append(Paragraph("Distribución de sentimiento en encuestas internas:", styles["BodyText2"]))
        if not survey_sent.empty:
            rows_s = [[r["sentiment"], str(r["count"]), f"{r['percentage']}%"] for _, r in survey_sent.iterrows()]
            story.append(_make_table(["Sentimiento", "Cantidad", "Porcentaje"], rows_s,
                                     col_widths=[2 * inch, 1.5 * inch, 1.5 * inch]))
            story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("Tópicos más mencionados:", styles["SubSection"]))
        if not survey_topic.empty:
            fig_topic_s = px.bar(
                survey_topic, x="topic", y="count", color="topic",
                title="Tópicos — Encuestas Internas",
                labels={"topic": "Tópico", "count": "Menciones"},
            )
            fig_topic_s.update_layout(template="plotly_white", showlegend=False)
            try:
                story.append(_fig_to_image(fig_topic_s))
            except Exception:
                rows_t = [[r["topic"], str(r["count"]), f"{r['percentage']}%"] for _, r in survey_topic.iterrows()]
                story.append(_make_table(["Tópico", "Cantidad", "Porcentaje"], rows_t))

        # KPIs internos
        story.append(Paragraph("Indicadores de operación:", styles["SubSection"]))
        kpi_rows = []
        if nps_val is not None:
            kpi_rows.append(["NPS", f"{nps_val:.1f}"])
        if csat_val is not None:
            kpi_rows.append(["CSAT (%)", f"{csat_val:.1f}%"])
        if arrival_val is not None:
            kpi_rows.append(["Sat. Llegada (%)", f"{arrival_val:.1f}%"])
        if kpi_rows:
            story.append(_make_table(["Indicador", "Valor"], kpi_rows,
                                     col_widths=[2.5 * inch, 2 * inch]))
    else:
        story.append(Paragraph("No hay datos de encuestas procesados.", styles["BodyText2"]))

    story.append(PageBreak())

    # --- 5. DIAGNÓSTICO DE BRECHAS Y RECOMENDACIONES ---
    story.append(Paragraph("4. Diagnóstico de Brechas y Recomendaciones", styles["SectionHeader"]))

    gap_df = kpis.gap_analysis(df_analysis)
    if not gap_df.empty:
        story.append(Paragraph("Análisis comparativo WEB vs. Encuestas por tópico:", styles["SubSection"]))
        gap_rows = []
        for _, r in gap_df.iterrows():
            gap_rows.append([
                r["topic"], r["source_type"],
                f"{r['pct_positivo']:.1f}%", f"{r['pct_negativo']:.1f}%",
                str(r["total"]),
            ])
        story.append(_make_table(
            ["Tópico", "Fuente", "% Positivo", "% Negativo", "Total"],
            gap_rows,
            col_widths=[1.3 * inch, 1 * inch, 1.1 * inch, 1.1 * inch, 0.8 * inch],
        ))
        story.append(Spacer(1, 0.2 * inch))

        # Gráfica de brechas
        try:
            fig_gap = px.bar(
                gap_df, x="topic", y="pct_negativo", color="source_type",
                barmode="group", title="Brecha de Negatividad: WEB vs. Encuestas",
                labels={"topic": "Tópico", "pct_negativo": "% Negativo", "source_type": "Fuente"},
                color_discrete_map={"WEB": "#3498db", "SURVEY": "#e67e22"},
            )
            fig_gap.update_layout(template="plotly_white")
            story.append(_fig_to_image(fig_gap, width=500, height=320))
        except Exception:
            pass

    story.append(Spacer(1, 0.3 * inch))

    # Insights y Brechas
    story.append(Paragraph("Insights Automáticos:", styles["SubSection"]))
    insights = _generate_insights(df_analysis, gap_df, merged)
    for ins in insights:
        story.append(Paragraph(f"• {ins}", styles["BodyText2"]))

    story.append(Spacer(1, 0.3 * inch))

    # Recomendaciones estratégicas
    story.append(Paragraph("Recomendaciones Estratégicas:", styles["SubSection"]))
    recommendations = _generate_recommendations(df_analysis, gap_df, merged)
    for i, rec in enumerate(recommendations, 1):
        story.append(Paragraph(f"<b>{i}. {rec['title']}</b>", styles["BodyText2"]))
        story.append(Paragraph(rec["detail"], styles["BodyText2"]))
        story.append(Spacer(1, 0.1 * inch))

    doc.build(story)
    return buf.getvalue()


def _generate_insights(df_analysis: pd.DataFrame, gap_df: pd.DataFrame, merged: pd.DataFrame) -> list[str]:
    insights = []

    total = len(df_analysis)
    if total == 0:
        return ["No hay datos suficientes para generar insights."]

    pos_pct = len(df_analysis[df_analysis["sentiment"] == "Positivo"]) / total * 100
    neg_pct = len(df_analysis[df_analysis["sentiment"] == "Negativo"]) / total * 100
    insights.append(
        f"El sentimiento general es {pos_pct:.0f}% positivo y {neg_pct:.0f}% negativo sobre {total} registros."
    )

    # Comparar WEB vs SURVEY
    web = df_analysis[df_analysis["source_type"] == "WEB"]
    survey = df_analysis[df_analysis["source_type"] == "SURVEY"]
    if not web.empty and not survey.empty:
        web_neg = len(web[web["sentiment"] == "Negativo"]) / len(web) * 100
        survey_neg = len(survey[survey["sentiment"] == "Negativo"]) / len(survey) * 100
        if web_neg > survey_neg + 10:
            insights.append(
                f"La percepción pública (web) es significativamente más negativa ({web_neg:.0f}%) "
                f"que la interna ({survey_neg:.0f}%). Existe una brecha de imagen."
            )
        elif survey_neg > web_neg + 10:
            insights.append(
                f"Las encuestas internas muestran más negatividad ({survey_neg:.0f}%) "
                f"que las reseñas públicas ({web_neg:.0f}%). Posibles problemas operativos no visibles externamente."
            )
        else:
            insights.append("La percepción pública y la interna están relativamente alineadas.")

    # Tópico más negativo
    neg_data = df_analysis[df_analysis["sentiment"] == "Negativo"]
    if not neg_data.empty:
        worst_topic = neg_data["topic"].value_counts().index[0]
        insights.append(f"El tópico con mayor concentración de comentarios negativos es '{worst_topic}'.")

    # Inconsistencias
    incon = len(df_analysis[df_analysis["inconsistency_flag"] == 1])
    if incon > 0:
        insights.append(
            f"Se detectaron {incon} inconsistencias entre calificación numérica y sentimiento textual "
            f"({incon/total*100:.1f}% del total)."
        )

    return insights


def _generate_recommendations(df_analysis: pd.DataFrame, gap_df: pd.DataFrame, merged: pd.DataFrame) -> list[dict]:
    recs = []
    neg_data = df_analysis[df_analysis["sentiment"] == "Negativo"]

    if not neg_data.empty:
        topic_counts = neg_data["topic"].value_counts()
        worst = topic_counts.index[0] if len(topic_counts) > 0 else None
        second = topic_counts.index[1] if len(topic_counts) > 1 else None

        if worst:
            recs.append({
                "title": f"Priorizar mejora en '{worst}'",
                "detail": (
                    f"Este tópico concentra el mayor número de quejas ({topic_counts.iloc[0]} menciones negativas). "
                    f"Se recomienda implementar un plan de acción correctivo inmediato con revisión mensual de indicadores."
                ),
            })
        if second:
            recs.append({
                "title": f"Plan preventivo para '{second}'",
                "detail": (
                    f"El segundo tópico con más quejas ({topic_counts.iloc[1]} menciones). "
                    f"Se sugiere capacitación del personal y revisión de protocolos asociados a esta área."
                ),
            })

    web = df_analysis[df_analysis["source_type"] == "WEB"]
    survey = df_analysis[df_analysis["source_type"] == "SURVEY"]
    if not web.empty and not survey.empty:
        web_neg_pct = len(web[web["sentiment"] == "Negativo"]) / len(web) * 100
        survey_neg_pct = len(survey[survey["sentiment"] == "Negativo"]) / len(survey) * 100
        if abs(web_neg_pct - survey_neg_pct) > 10:
            recs.append({
                "title": "Cerrar brecha entre percepción pública e interna",
                "detail": (
                    f"La diferencia de negatividad entre fuentes públicas ({web_neg_pct:.0f}%) e internas "
                    f"({survey_neg_pct:.0f}%) indica una desconexión. Se recomienda alinear los estándares de servicio "
                    f"con las expectativas expresadas en las reseñas públicas."
                ),
            })

    incon = len(df_analysis[df_analysis["inconsistency_flag"] == 1])
    if incon > 0:
        recs.append({
            "title": "Investigar inconsistencias calificación-sentimiento",
            "detail": (
                f"Se identificaron {incon} registros donde la calificación numérica no coincide con el sentimiento "
                f"del texto. Esto puede indicar problemas en la captura de datos, fatiga del encuestado, o "
                f"experiencias mixtas que requieren análisis cualitativo más profundo."
            ),
        })

    if len(recs) < 4:
        recs.append({
            "title": "Monitoreo continuo de feedback",
            "detail": (
                "Implementar un ciclo de revisión quincenal de las métricas de sentimiento y tópicos. "
                "Esto permite detectar tendencias emergentes antes de que se conviertan en problemas sistémicos "
                "y evaluar el impacto de las acciones correctivas implementadas."
            ),
        })

    return recs[:4]
