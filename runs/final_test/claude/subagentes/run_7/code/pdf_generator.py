"""
Modulo de generacion de reportes PDF profesionales para analisis de feedback hotelero.

Genera un informe PDF completo con portada, resumen ejecutivo, analisis de
reputacion web, operacion interna, diagnostico de brechas y recomendaciones.
Utiliza ReportLab para la composicion del documento y matplotlib para la
generacion de graficos embebidos como imagenes PNG.
"""

import os
import shutil
import tempfile
from datetime import datetime
from io import BytesIO

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Constantes de color
# ---------------------------------------------------------------------------
COLOR_POSITIVO = "#2ecc71"
COLOR_NEUTRAL = "#f39c12"
COLOR_NEGATIVO = "#e74c3c"
COLOR_DARK_BLUE = "#2c3e50"
COLOR_LIGHT_GRAY = "#ecf0f1"
COLOR_WEB = "#3498db"
COLOR_SURVEY = "#9b59b6"

# Colores ReportLab
RL_DARK_BLUE = colors.HexColor(COLOR_DARK_BLUE)
RL_LIGHT_GRAY = colors.HexColor(COLOR_LIGHT_GRAY)
RL_WHITE = colors.white

# Usar backend no interactivo de matplotlib
matplotlib.use("Agg")


# ---------------------------------------------------------------------------
# Estilos del documento
# ---------------------------------------------------------------------------
def _get_custom_styles():
    """Genera los estilos personalizados para el documento PDF.

    Returns:
        Diccionario con estilos ParagraphStyle configurados para el informe.
    """
    styles = getSampleStyleSheet()

    custom_styles = {
        "CoverTitle": ParagraphStyle(
            "CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=28,
            leading=34,
            alignment=1,
            textColor=RL_DARK_BLUE,
            spaceAfter=12,
        ),
        "CoverSubtitle": ParagraphStyle(
            "CoverSubtitle",
            parent=styles["Title"],
            fontName="Helvetica",
            fontSize=16,
            leading=20,
            alignment=1,
            textColor=colors.HexColor("#7f8c8d"),
            spaceAfter=6,
        ),
        "CoverDate": ParagraphStyle(
            "CoverDate",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=14,
            alignment=1,
            textColor=colors.HexColor("#95a5a6"),
            spaceAfter=30,
        ),
        "SectionTitle": ParagraphStyle(
            "SectionTitle",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=RL_DARK_BLUE,
            spaceBefore=20,
            spaceAfter=12,
        ),
        "BodyText": ParagraphStyle(
            "BodyText",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=14,
            spaceAfter=8,
        ),
        "BulletText": ParagraphStyle(
            "BulletText",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=14,
            leftIndent=20,
            spaceAfter=6,
            bulletIndent=10,
        ),
        "SmallNote": ParagraphStyle(
            "SmallNote",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=11,
            textColor=colors.HexColor("#7f8c8d"),
        ),
    }

    return custom_styles


# ---------------------------------------------------------------------------
# Generacion de graficos con matplotlib
# ---------------------------------------------------------------------------
def _create_temp_charts(analysis_df, kpis, gap_data, temp_dir):
    """Crea graficos matplotlib guardados como PNG en el directorio temporal.

    Genera cuatro graficos: distribucion de sentimiento, distribucion de
    topicos, comparacion WEB vs SURVEY y evolucion temporal del volumen.

    Args:
        analysis_df: DataFrame con columnas 'sentiment', 'topic',
            'source_type' y 'date'.
        kpis: Diccionario de KPIs (no utilizado directamente en graficos,
            reservado para posibles anotaciones futuras).
        gap_data: Diccionario de analisis de brechas con estructura
            {"Positivo": {"WEB": %, "SURVEY": %}, ...}.
        temp_dir: Ruta al directorio temporal donde se guardan los PNG.

    Returns:
        Diccionario que mapea nombre del grafico a la ruta del archivo PNG.
        Las claves posibles son: 'sentiment', 'topic', 'gap', 'temporal'.
    """
    chart_paths = {}

    # Configuracion general de matplotlib
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            plt.style.use("ggplot")

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
    })

    sentiment_colors = {
        "Positivo": COLOR_POSITIVO,
        "Neutral": COLOR_NEUTRAL,
        "Negativo": COLOR_NEGATIVO,
    }

    # ------------------------------------------------------------------
    # 1. Grafico de distribucion de sentimiento
    # ------------------------------------------------------------------
    try:
        if not analysis_df.empty and "sentiment" in analysis_df.columns:
            sent_counts = analysis_df["sentiment"].value_counts()
            sentiments = ["Positivo", "Neutral", "Negativo"]
            values = [sent_counts.get(s, 0) for s in sentiments]
            bar_colors = [sentiment_colors[s] for s in sentiments]

            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(sentiments, values, color=bar_colors, edgecolor="white",
                          linewidth=0.8)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        str(val), ha="center", va="bottom", fontweight="bold",
                        fontsize=11)
            ax.set_title("Distribucion de Sentimiento General", fontweight="bold")
            ax.set_ylabel("Cantidad de registros")
            ax.set_xlabel("")
            fig.tight_layout()
            path = os.path.join(temp_dir, "sentiment_chart.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            chart_paths["sentiment"] = path
    except Exception:
        pass

    # ------------------------------------------------------------------
    # 2. Grafico de distribucion de topicos
    # ------------------------------------------------------------------
    try:
        if not analysis_df.empty and "topic" in analysis_df.columns:
            topic_counts = analysis_df["topic"].value_counts().sort_values(
                ascending=True
            )

            fig, ax = plt.subplots(figsize=(7, 4))
            bar_colors_topic = [colors.HexColor(COLOR_WEB).hexval()
                                if i % 2 == 0 else colors.HexColor(COLOR_SURVEY).hexval()
                                for i in range(len(topic_counts))]
            # Usar colores uniformes y profesionales
            bar_colors_topic = [COLOR_WEB] * len(topic_counts)
            ax.barh(topic_counts.index, topic_counts.values, color=bar_colors_topic,
                    edgecolor="white", linewidth=0.8)
            for i, (val, name) in enumerate(
                zip(topic_counts.values, topic_counts.index)
            ):
                ax.text(val + 0.3, i, str(val), va="center", fontweight="bold",
                        fontsize=10)
            ax.set_title("Distribucion de Topicos Mencionados", fontweight="bold")
            ax.set_xlabel("Cantidad de menciones")
            fig.tight_layout()
            path = os.path.join(temp_dir, "topic_chart.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            chart_paths["topic"] = path
    except Exception:
        pass

    # ------------------------------------------------------------------
    # 3. Grafico de brechas WEB vs SURVEY
    # ------------------------------------------------------------------
    try:
        if gap_data:
            sentiments = ["Positivo", "Neutral", "Negativo"]
            web_vals = [gap_data.get(s, {}).get("WEB", 0) for s in sentiments]
            survey_vals = [gap_data.get(s, {}).get("SURVEY", 0) for s in sentiments]

            x = range(len(sentiments))
            width = 0.35

            fig, ax = plt.subplots(figsize=(7, 4))
            bars_web = ax.bar([i - width / 2 for i in x], web_vals, width,
                              label="WEB", color=COLOR_WEB, edgecolor="white",
                              linewidth=0.8)
            bars_survey = ax.bar([i + width / 2 for i in x], survey_vals, width,
                                 label="Encuestas", color=COLOR_SURVEY,
                                 edgecolor="white", linewidth=0.8)

            for bar in bars_web:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                            f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
            for bar in bars_survey:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                            f"{h:.1f}%", ha="center", va="bottom", fontsize=9)

            ax.set_title("Comparacion de Sentimiento: WEB vs Encuestas",
                         fontweight="bold")
            ax.set_ylabel("Porcentaje (%)")
            ax.set_xticks(list(x))
            ax.set_xticklabels(sentiments)
            ax.legend()
            fig.tight_layout()
            path = os.path.join(temp_dir, "gap_chart.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            chart_paths["gap"] = path
    except Exception:
        pass

    # ------------------------------------------------------------------
    # 4. Grafico de evolucion temporal
    # ------------------------------------------------------------------
    try:
        if (
            not analysis_df.empty
            and "date" in analysis_df.columns
            and "source_type" in analysis_df.columns
        ):
            df_temp = analysis_df.copy()
            df_temp["date"] = pd.to_datetime(df_temp["date"], errors="coerce")
            df_temp = df_temp.dropna(subset=["date"])

            if not df_temp.empty:
                temporal = (
                    df_temp.groupby([df_temp["date"].dt.date, "source_type"])
                    .size()
                    .reset_index(name="count")
                )
                temporal.columns = ["date", "source_type", "count"]

                fig, ax = plt.subplots(figsize=(7, 4))
                source_colors = {"WEB": COLOR_WEB, "SURVEY": COLOR_SURVEY}

                for source in temporal["source_type"].unique():
                    data = temporal[temporal["source_type"] == source].sort_values(
                        "date"
                    )
                    label = "WEB" if source == "WEB" else "Encuestas"
                    ax.plot(
                        data["date"],
                        data["count"],
                        marker="o",
                        label=label,
                        color=source_colors.get(source, COLOR_WEB),
                        linewidth=2,
                        markersize=5,
                    )

                ax.set_title("Evolucion Temporal del Volumen de Feedback",
                             fontweight="bold")
                ax.set_ylabel("Cantidad de registros")
                ax.set_xlabel("Fecha")
                plt.xticks(rotation=45)
                ax.legend()
                fig.tight_layout()
                path = os.path.join(temp_dir, "temporal_chart.png")
                fig.savefig(path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                chart_paths["temporal"] = path
    except Exception:
        pass

    return chart_paths


# ---------------------------------------------------------------------------
# Tabla de KPIs
# ---------------------------------------------------------------------------
def _build_kpi_table(kpis):
    """Construye una tabla ReportLab con los KPIs del hotel.

    La tabla incluye encabezado con fondo azul oscuro y filas con colores
    alternados para facilitar la lectura.

    Args:
        kpis: Diccionario con claves 'sat_llegada', 'nps', 'csat', 'ces'
            e 'inconsistency_rate'.

    Returns:
        Objeto Table de ReportLab con los datos formateados y estilizados.
    """
    data = [
        ["Indicador (KPI)", "Valor"],
        ["Satisfaccion en Llegada", f"{kpis.get('sat_llegada', 0.0)}%"],
        ["Net Promoter Score (NPS)", f"{kpis.get('nps', 0.0)}"],
        ["CSAT (Customer Satisfaction)", f"{kpis.get('csat', 0.0)}%"],
        ["CES (Customer Effort Score)", f"{kpis.get('ces', 0.0)}"],
        ["Tasa de Inconsistencias", f"{kpis.get('inconsistency_rate', 0.0)}%"],
    ]

    table = Table(data, colWidths=[3.5 * inch, 2 * inch])

    style = TableStyle([
        # Encabezado
        ("BACKGROUND", (0, 0), (-1, 0), RL_DARK_BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), RL_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 11),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
        ("TOPPADDING", (0, 0), (-1, 0), 10),
        # Cuerpo
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 10),
        ("ALIGN", (1, 1), (1, -1), "CENTER"),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
        ("TOPPADDING", (0, 1), (-1, -1), 6),
        # Bordes
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
        # Filas alternadas
        ("BACKGROUND", (0, 1), (-1, 1), RL_LIGHT_GRAY),
        ("BACKGROUND", (0, 3), (-1, 3), RL_LIGHT_GRAY),
        ("BACKGROUND", (0, 5), (-1, 5), RL_LIGHT_GRAY),
    ])

    table.setStyle(style)
    return table


# ---------------------------------------------------------------------------
# Recomendaciones estrategicas
# ---------------------------------------------------------------------------
def _build_recommendations(insights, gap_data):
    """Genera recomendaciones estrategicas en espanol basadas en los insights y brechas.

    Produce exactamente 4 recomendaciones que abordan diferentes aspectos
    de la operacion hotelera: reputacion digital, operacion interna,
    consistencia y seguimiento.

    Args:
        insights: Lista de cadenas de texto con insights generados por el
            modulo de KPIs.
        gap_data: Diccionario de analisis de brechas con estructura
            {"Positivo": {"WEB": %, "SURVEY": %}, ...}.

    Returns:
        Lista de objetos Paragraph de ReportLab con las recomendaciones
        formateadas como viñetas.
    """
    styles = _get_custom_styles()
    recommendations = []

    # Analizar los datos de brecha para personalizar recomendaciones
    gap_positivo_web = gap_data.get("Positivo", {}).get("WEB", 0) if gap_data else 0
    gap_positivo_survey = (
        gap_data.get("Positivo", {}).get("SURVEY", 0) if gap_data else 0
    )
    gap_negativo_web = gap_data.get("Negativo", {}).get("WEB", 0) if gap_data else 0
    gap_negativo_survey = (
        gap_data.get("Negativo", {}).get("SURVEY", 0) if gap_data else 0
    )

    # Recomendacion 1: Reputacion digital
    if gap_negativo_web > 20:
        rec1 = (
            "<b>1. Gestion de Reputacion Digital:</b> Se detecta un "
            f"{gap_negativo_web:.1f}% de sentimiento negativo en resenas web. "
            "Se recomienda implementar un protocolo de respuesta a resenas "
            "negativas dentro de las primeras 24 horas, ofreciendo disculpas "
            "concretas y soluciones verificables para cada caso reportado."
        )
    else:
        rec1 = (
            "<b>1. Gestion de Reputacion Digital:</b> Mantener la estrategia "
            "actual de monitoreo de resenas web y fortalecer la solicitud "
            "proactiva de resenas a huespedes satisfechos para consolidar "
            "la percepcion positiva en plataformas publicas."
        )

    # Recomendacion 2: Operacion interna
    if gap_negativo_survey > 15:
        rec2 = (
            "<b>2. Mejora de Operacion Interna:</b> Las encuestas internas "
            f"revelan un {gap_negativo_survey:.1f}% de sentimiento negativo. "
            "Se recomienda implementar reuniones diarias de briefing con el "
            "personal para abordar los puntos de dolor mas frecuentes "
            "identificados en el feedback de huespedes."
        )
    else:
        rec2 = (
            "<b>2. Mejora de Operacion Interna:</b> Continuar con los "
            "programas de capacitacion del personal y establecer un sistema "
            "de reconocimiento para empleados mencionados positivamente en "
            "el feedback de huespedes."
        )

    # Recomendacion 3: Reduccion de brechas
    diferencia = abs(gap_positivo_web - gap_positivo_survey)
    if diferencia > 10:
        rec3 = (
            "<b>3. Reduccion de Brechas:</b> Existe una diferencia de "
            f"{diferencia:.1f} puntos porcentuales entre la percepcion web "
            "y las encuestas internas. Se recomienda unificar los criterios "
            "de evaluacion y asegurar que la experiencia del huesped sea "
            "consistente independientemente del canal de retroalimentacion."
        )
    else:
        rec3 = (
            "<b>3. Reduccion de Brechas:</b> La consistencia entre canales "
            "es adecuada. Se recomienda mantener el monitoreo continuo y "
            "establecer alertas automaticas cuando la diferencia entre "
            "fuentes supere los 10 puntos porcentuales."
        )

    # Recomendacion 4: Plan de seguimiento
    rec4 = (
        "<b>4. Plan de Seguimiento:</b> Establecer un ciclo mensual de "
        "revision de estos indicadores con el equipo directivo. Definir "
        "metas trimestrales de mejora para NPS y CSAT, y asignar "
        "responsables por area para la implementacion de acciones "
        "correctivas derivadas de este analisis."
    )

    for rec_text in [rec1, rec2, rec3, rec4]:
        recommendations.append(
            Paragraph(rec_text, styles["BulletText"])
        )
        recommendations.append(Spacer(1, 6))

    return recommendations


# ---------------------------------------------------------------------------
# Funcion auxiliar para linea decorativa
# ---------------------------------------------------------------------------
def _build_separator_line():
    """Crea una tabla de una sola celda que funciona como linea separadora.

    Returns:
        Objeto Table de ReportLab que renderiza como una linea horizontal
        azul oscura de ancho completo.
    """
    line_data = [["" ]]
    line_table = Table(line_data, colWidths=[6.5 * inch], rowHeights=[2])
    line_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), RL_DARK_BLUE),
        ("LINEBELOW", (0, 0), (-1, -1), 2, RL_DARK_BLUE),
    ]))
    return line_table


# ---------------------------------------------------------------------------
# Generacion del PDF completo
# ---------------------------------------------------------------------------
def generate_pdf(hotel_name, analysis_df, kpis, gap_data, insights, surveys_df=None):
    """Genera el informe PDF completo y lo retorna como bytes.

    Construye un documento PDF profesional con portada, resumen ejecutivo,
    analisis de reputacion web, analisis de operacion interna, diagnostico
    de brechas y recomendaciones estrategicas. Los graficos se generan con
    matplotlib y se embeben como imagenes PNG.

    Args:
        hotel_name: Nombre del hotel para la portada del informe.
        analysis_df: DataFrame con los resultados del analisis NLP. Columnas
            esperadas: 'sentiment', 'topic', 'source_type', 'date',
            'inconsistency_flag'.
        kpis: Diccionario de KPIs con claves 'sat_llegada', 'nps', 'csat',
            'ces' e 'inconsistency_rate'.
        gap_data: Diccionario de brechas con estructura
            {"Positivo": {"WEB": %, "SURVEY": %}, ...}.
        insights: Lista de cadenas de texto con insights en espanol.
        surveys_df: DataFrame opcional de encuestas con columnas 'NPS',
            'CSAT', 'Llegada'. Si es None se omiten detalles de encuesta.

    Returns:
        Bytes del documento PDF generado, listos para escritura en archivo
        o descarga directa.
    """
    # Asegurar que analysis_df sea un DataFrame valido
    if analysis_df is None:
        analysis_df = pd.DataFrame()
    if kpis is None:
        kpis = {}
    if gap_data is None:
        gap_data = {}
    if insights is None:
        insights = []

    # Crear directorio temporal para graficos
    temp_dir = tempfile.mkdtemp()

    try:
        # Generar graficos
        chart_paths = _create_temp_charts(analysis_df, kpis, gap_data, temp_dir)

        # Buffer para el PDF
        buffer = BytesIO()

        # Crear documento
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=72,
        )

        # Obtener estilos
        styles = _get_custom_styles()

        # Elementos del documento
        elements = []

        # ==================================================================
        # SECCION 1: PORTADA PROFESIONAL
        # ==================================================================
        elements.append(Spacer(1, 2 * inch))
        elements.append(Paragraph(hotel_name, styles["CoverTitle"]))
        elements.append(Spacer(1, 0.3 * inch))
        elements.append(
            Paragraph(
                "Informe de Analisis de Feedback",
                styles["CoverSubtitle"],
            )
        )
        elements.append(Spacer(1, 0.2 * inch))
        elements.append(_build_separator_line())
        elements.append(Spacer(1, 0.3 * inch))

        fecha_generacion = datetime.now().strftime("%d de %B de %Y")
        # Traducir meses al espanol
        meses = {
            "January": "enero", "February": "febrero", "March": "marzo",
            "April": "abril", "May": "mayo", "June": "junio",
            "July": "julio", "August": "agosto", "September": "septiembre",
            "October": "octubre", "November": "noviembre", "December": "diciembre",
        }
        for en, es in meses.items():
            fecha_generacion = fecha_generacion.replace(en, es)

        elements.append(
            Paragraph(
                f"Generado el {fecha_generacion}",
                styles["CoverDate"],
            )
        )
        elements.append(PageBreak())

        # ==================================================================
        # SECCION 2: RESUMEN EJECUTIVO
        # ==================================================================
        elements.append(
            Paragraph("Resumen Ejecutivo", styles["SectionTitle"])
        )
        elements.append(Spacer(1, 0.15 * inch))

        if kpis:
            elements.append(_build_kpi_table(kpis))
            elements.append(Spacer(1, 0.3 * inch))

            # Parrafo resumen
            nps_val = kpis.get("nps", 0)
            csat_val = kpis.get("csat", 0)
            summary_text = (
                f"El hotel {hotel_name} presenta un Net Promoter Score (NPS) de "
                f"<b>{nps_val}</b> y un indice de satisfaccion del cliente (CSAT) de "
                f"<b>{csat_val}%</b>. La tasa de inconsistencias entre calificaciones "
                f"numericas y comentarios textuales es del "
                f"<b>{kpis.get('inconsistency_rate', 0)}%</b>, lo que "
            )
            if kpis.get("inconsistency_rate", 0) <= 10:
                summary_text += (
                    "refleja una alta coherencia en las respuestas de los huespedes."
                )
            else:
                summary_text += (
                    "indica areas de atencion donde la percepcion del huesped "
                    "no se alinea completamente con sus valoraciones numericas."
                )
            elements.append(Paragraph(summary_text, styles["BodyText"]))
        else:
            elements.append(
                Paragraph(
                    "Sin datos disponibles para el calculo de KPIs.",
                    styles["BodyText"],
                )
            )

        elements.append(Spacer(1, 0.2 * inch))

        # Incluir insights como resumen
        if insights:
            elements.append(
                Paragraph("Hallazgos Principales:", styles["BodyText"])
            )
            for insight_text in insights:
                elements.append(
                    Paragraph(
                        f"• {insight_text}",
                        styles["BulletText"],
                    )
                )
            elements.append(Spacer(1, 0.1 * inch))

        elements.append(PageBreak())

        # ==================================================================
        # SECCION 3: REPUTACION WEB
        # ==================================================================
        elements.append(
            Paragraph("Analisis de Reputacion Web", styles["SectionTitle"])
        )
        elements.append(Spacer(1, 0.15 * inch))

        if not analysis_df.empty and "source_type" in analysis_df.columns:
            web_df = analysis_df[analysis_df["source_type"] == "WEB"]
            total_web = len(web_df)
            elements.append(
                Paragraph(
                    f"Se analizaron <b>{total_web}</b> resenas provenientes de "
                    "plataformas web (TripAdvisor, Booking, Google, etc.).",
                    styles["BodyText"],
                )
            )
        else:
            elements.append(
                Paragraph(
                    "Sin datos disponibles de resenas web.",
                    styles["BodyText"],
                )
            )

        elements.append(Spacer(1, 0.15 * inch))

        # Grafico de sentimiento
        if "sentiment" in chart_paths:
            elements.append(
                Image(chart_paths["sentiment"], width=5.5 * inch, height=3.2 * inch)
            )
            elements.append(Spacer(1, 0.2 * inch))

        # Grafico de topicos
        if "topic" in chart_paths:
            elements.append(
                Image(chart_paths["topic"], width=5.5 * inch, height=3.2 * inch)
            )
            elements.append(Spacer(1, 0.2 * inch))

        # Texto de analisis web
        if not analysis_df.empty and "sentiment" in analysis_df.columns:
            web_only = analysis_df[
                analysis_df.get("source_type", pd.Series()) == "WEB"
            ] if "source_type" in analysis_df.columns else analysis_df

            if not web_only.empty:
                sent_dist = web_only["sentiment"].value_counts()
                total = len(web_only)
                pos_pct = round(sent_dist.get("Positivo", 0) / total * 100, 1)
                neg_pct = round(sent_dist.get("Negativo", 0) / total * 100, 1)

                elements.append(
                    Paragraph(
                        f"Del total de resenas web analizadas, el <b>{pos_pct}%</b> "
                        f"presenta sentimiento positivo y el <b>{neg_pct}%</b> "
                        "sentimiento negativo. ",
                        styles["BodyText"],
                    )
                )

                if "topic" in web_only.columns and not web_only.empty:
                    top_topic = web_only["topic"].value_counts().index[0]
                    elements.append(
                        Paragraph(
                            f"El topico mas mencionado en resenas web es "
                            f"<b>{top_topic}</b>.",
                            styles["BodyText"],
                        )
                    )

        elements.append(PageBreak())

        # ==================================================================
        # SECCION 4: OPERACION INTERNA (ENCUESTAS)
        # ==================================================================
        elements.append(
            Paragraph("Analisis de Operacion Interna", styles["SectionTitle"])
        )
        elements.append(Spacer(1, 0.15 * inch))

        if surveys_df is not None and not surveys_df.empty:
            total_surveys = len(surveys_df)
            elements.append(
                Paragraph(
                    f"Se procesaron <b>{total_surveys}</b> encuestas internas de "
                    "satisfaccion del huesped.",
                    styles["BodyText"],
                )
            )
            elements.append(Spacer(1, 0.15 * inch))

            # Tabla de KPIs de encuestas
            survey_kpi_data = [
                ["Indicador de Encuesta", "Valor"],
                [
                    "Satisfaccion en Llegada",
                    f"{kpis.get('sat_llegada', 0.0)}%",
                ],
                ["NPS", f"{kpis.get('nps', 0.0)}"],
                ["CSAT", f"{kpis.get('csat', 0.0)}%"],
                ["CES (Esfuerzo del Cliente)", f"{kpis.get('ces', 0.0)}"],
            ]

            survey_table = Table(
                survey_kpi_data, colWidths=[3.5 * inch, 2 * inch]
            )
            survey_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), RL_DARK_BLUE),
                ("TEXTCOLOR", (0, 0), (-1, 0), RL_WHITE),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 11),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 10),
                ("ALIGN", (1, 1), (1, -1), "CENTER"),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
                ("TOPPADDING", (0, 1), (-1, -1), 6),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
                ("BACKGROUND", (0, 1), (-1, 1), RL_LIGHT_GRAY),
                ("BACKGROUND", (0, 3), (-1, 3), RL_LIGHT_GRAY),
            ]))
            elements.append(survey_table)
            elements.append(Spacer(1, 0.2 * inch))

            # Analisis textual de encuestas
            nps_val = kpis.get("nps", 0)
            if nps_val >= 50:
                nps_interp = "excelente"
            elif nps_val >= 0:
                nps_interp = "moderado"
            else:
                nps_interp = "bajo, requiriendo atencion inmediata"

            elements.append(
                Paragraph(
                    f"El NPS de <b>{nps_val}</b> se clasifica como {nps_interp}. "
                    f"El CSAT de <b>{kpis.get('csat', 0)}%</b> complementa esta "
                    "vision con la satisfaccion declarada directamente por los "
                    "huespedes en las encuestas de salida.",
                    styles["BodyText"],
                )
            )
        else:
            elements.append(
                Paragraph(
                    "Sin datos disponibles de encuestas internas. No se han "
                    "cargado encuestas o el archivo de datos no contiene registros.",
                    styles["BodyText"],
                )
            )

        # Sentimiento en encuestas
        if (
            not analysis_df.empty
            and "source_type" in analysis_df.columns
            and "sentiment" in analysis_df.columns
        ):
            survey_analysis = analysis_df[analysis_df["source_type"] == "SURVEY"]
            if not survey_analysis.empty:
                survey_sent = survey_analysis["sentiment"].value_counts()
                total_s = len(survey_analysis)
                pos_s = round(survey_sent.get("Positivo", 0) / total_s * 100, 1)
                neg_s = round(survey_sent.get("Negativo", 0) / total_s * 100, 1)
                elements.append(Spacer(1, 0.1 * inch))
                elements.append(
                    Paragraph(
                        f"En las encuestas procesadas mediante NLP, el "
                        f"<b>{pos_s}%</b> muestra sentimiento positivo y el "
                        f"<b>{neg_s}%</b> sentimiento negativo.",
                        styles["BodyText"],
                    )
                )

        elements.append(PageBreak())

        # ==================================================================
        # SECCION 5: DIAGNOSTICO DE BRECHAS Y RECOMENDACIONES
        # ==================================================================
        elements.append(
            Paragraph(
                "Diagnostico de Brechas y Recomendaciones",
                styles["SectionTitle"],
            )
        )
        elements.append(Spacer(1, 0.15 * inch))

        elements.append(
            Paragraph(
                "A continuacion se presenta la comparacion entre la percepcion "
                "reflejada en plataformas web publicas y las encuestas internas, "
                "junto con la evolucion temporal del volumen de feedback.",
                styles["BodyText"],
            )
        )
        elements.append(Spacer(1, 0.15 * inch))

        # Grafico de brechas
        if "gap" in chart_paths:
            elements.append(
                Image(chart_paths["gap"], width=5.5 * inch, height=3.2 * inch)
            )
            elements.append(Spacer(1, 0.2 * inch))

        # Texto de analisis de brechas
        if gap_data:
            pos_web = gap_data.get("Positivo", {}).get("WEB", 0)
            pos_survey = gap_data.get("Positivo", {}).get("SURVEY", 0)
            diff = round(abs(pos_web - pos_survey), 1)

            if diff > 0:
                if pos_web > pos_survey:
                    gap_text = (
                        f"Se observa una brecha de <b>{diff} puntos porcentuales</b> "
                        "en sentimiento positivo a favor de las resenas web. Esto "
                        "sugiere que los huespedes tienden a expresarse de forma "
                        "mas favorable en plataformas publicas."
                    )
                else:
                    gap_text = (
                        f"Se observa una brecha de <b>{diff} puntos porcentuales</b> "
                        "en sentimiento positivo a favor de las encuestas internas. "
                        "Los huespedes son mas criticos en sus resenas publicas."
                    )
                elements.append(Paragraph(gap_text, styles["BodyText"]))
            else:
                elements.append(
                    Paragraph(
                        "No se observan brechas significativas entre los canales "
                        "de retroalimentacion analizados.",
                        styles["BodyText"],
                    )
                )
        else:
            elements.append(
                Paragraph(
                    "Sin datos disponibles para el analisis de brechas.",
                    styles["BodyText"],
                )
            )

        elements.append(Spacer(1, 0.2 * inch))

        # Grafico temporal
        if "temporal" in chart_paths:
            elements.append(
                Image(
                    chart_paths["temporal"], width=5.5 * inch, height=3.2 * inch
                )
            )
            elements.append(Spacer(1, 0.3 * inch))

        # Recomendaciones estrategicas
        elements.append(
            Paragraph("Recomendaciones Estrategicas", styles["SectionTitle"])
        )
        elements.append(Spacer(1, 0.1 * inch))

        recommendations = _build_recommendations(insights, gap_data)
        elements.extend(recommendations)

        elements.append(Spacer(1, 0.3 * inch))
        elements.append(_build_separator_line())
        elements.append(Spacer(1, 0.1 * inch))
        elements.append(
            Paragraph(
                "Fin del informe. Documento generado automaticamente por el "
                "sistema de analisis de feedback hotelero.",
                styles["SmallNote"],
            )
        )

        # Construir el PDF
        doc.build(elements)

        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes

    finally:
        # Limpiar archivos temporales
        shutil.rmtree(temp_dir, ignore_errors=True)
