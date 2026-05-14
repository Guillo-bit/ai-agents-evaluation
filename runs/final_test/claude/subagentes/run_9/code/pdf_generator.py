"""
Modulo para la generacion de reportes PDF profesionales de analisis de feedback hotelero.
Utiliza ReportLab para la composicion del documento y Plotly/Kaleido para graficos.
Todo el contenido del PDF se genera en espanol.
"""

import os
import io
import datetime
from typing import Dict, List, Optional, Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
)
from reportlab.graphics.shapes import Drawing, Line

try:
    import plotly.graph_objects as go
except ImportError:
    go = None


class PDFGenerator:
    """Genera un reporte PDF profesional con el analisis de feedback de un hotel."""

    # Colores corporativos
    DARK_BLUE = colors.HexColor("#1a237e")
    LIGHT_BLUE = colors.HexColor("#e8eaf6")
    DARK_GRAY = colors.HexColor("#424242")
    MEDIUM_GRAY = colors.HexColor("#757575")
    LIGHT_GRAY = colors.HexColor("#f5f5f5")
    WHITE = colors.white
    ROW_ALT_1 = colors.HexColor("#ffffff")
    ROW_ALT_2 = colors.HexColor("#f0f0f8")

    MESES_ES = [
        "enero", "febrero", "marzo", "abril", "mayo", "junio",
        "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
    ]

    def __init__(self, hotel_name: str, output_path: str = "reporte_hotel.pdf"):
        """
        Inicializa el generador de PDF.

        Args:
            hotel_name: Nombre del hotel para el reporte.
            output_path: Ruta de salida del archivo PDF.
        """
        self.hotel_name = hotel_name
        self.output_path = output_path
        self.styles = self._create_styles()
        self._temp_files: List[str] = []

    # ------------------------------------------------------------------
    # Estilos
    # ------------------------------------------------------------------

    def _create_styles(self) -> Dict[str, ParagraphStyle]:
        """Crea y devuelve un diccionario de estilos personalizados para el PDF."""
        base = getSampleStyleSheet()

        styles: Dict[str, ParagraphStyle] = {}

        styles["Title"] = ParagraphStyle(
            "CustomTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1a237e"),
            spaceAfter=12,
        )

        styles["Heading1"] = ParagraphStyle(
            "CustomHeading1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#1a237e"),
            spaceBefore=18,
            spaceAfter=10,
        )

        styles["Heading2"] = ParagraphStyle(
            "CustomHeading2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=self.DARK_GRAY,
            spaceBefore=14,
            spaceAfter=8,
        )

        styles["Body"] = ParagraphStyle(
            "CustomBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#212121"),
            spaceAfter=8,
        )

        styles["Small"] = ParagraphStyle(
            "CustomSmall",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=self.MEDIUM_GRAY,
            spaceAfter=4,
        )

        return styles

    # ------------------------------------------------------------------
    # Utilidades internas
    # ------------------------------------------------------------------

    @staticmethod
    def _fecha_espanol() -> str:
        """Devuelve la fecha actual formateada en espanol (ej. '8 de mayo de 2026')."""
        hoy = datetime.date.today()
        mes = PDFGenerator.MESES_ES[hoy.month - 1]
        return f"{hoy.day} de {mes} de {hoy.year}"

    def _hr_line(self) -> Drawing:
        """Devuelve una linea horizontal decorativa."""
        d = Drawing(450, 2)
        d.add(Line(0, 1, 450, 1, strokeColor=self.DARK_BLUE, strokeWidth=1.5))
        return d

    def _make_table(self, data: List[List[Any]], col_widths: Optional[List[float]] = None) -> Table:
        """
        Crea una tabla con estilo profesional.

        Args:
            data: Lista bidimensional con los datos (primera fila = encabezados).
            col_widths: Anchos opcionales para cada columna.

        Returns:
            Objeto Table de ReportLab con estilo aplicado.
        """
        table = Table(data, colWidths=col_widths, repeatRows=1)

        style_commands = [
            # Encabezado
            ("BACKGROUND", (0, 0), (-1, 0), self.DARK_BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), self.WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 10),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
            # Cuerpo
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
            ("TOPPADDING", (0, 1), (-1, -1), 6),
            # Bordes
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
            ("LINEBELOW", (0, 0), (-1, 0), 1.5, self.DARK_BLUE),
            # Alineacion
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]

        # Colores alternos en filas de datos
        for i in range(1, len(data)):
            bg = self.ROW_ALT_1 if i % 2 == 1 else self.ROW_ALT_2
            style_commands.append(("BACKGROUND", (0, i), (-1, i), bg))

        table.setStyle(TableStyle(style_commands))
        return table

    # ------------------------------------------------------------------
    # Secciones del reporte
    # ------------------------------------------------------------------

    def _add_cover_page(self, elements: List) -> None:
        """Agrega la pagina de portada al reporte."""
        elements.append(Spacer(1, 2 * inch))

        elements.append(Paragraph(self.hotel_name, self.styles["Title"]))
        elements.append(Spacer(1, 0.3 * inch))

        subtitle_style = ParagraphStyle(
            "Subtitle",
            parent=self.styles["Heading1"],
            fontSize=18,
            alignment=TA_CENTER,
            textColor=self.DARK_GRAY,
        )
        elements.append(
            Paragraph("Informe de Análisis de Feedback", subtitle_style)
        )
        elements.append(Spacer(1, 0.5 * inch))

        date_style = ParagraphStyle(
            "DateStyle",
            parent=self.styles["Body"],
            fontSize=12,
            alignment=TA_CENTER,
            textColor=self.MEDIUM_GRAY,
        )
        elements.append(Paragraph(self._fecha_espanol(), date_style))
        elements.append(Spacer(1, 0.4 * inch))

        elements.append(self._hr_line())
        elements.append(Spacer(1, 0.5 * inch))

        footer_style = ParagraphStyle(
            "CoverFooter",
            parent=self.styles["Small"],
            fontSize=9,
            alignment=TA_CENTER,
        )
        elements.append(
            Paragraph(
                "Generado automáticamente por el Sistema de Análisis de Feedback Hotelero",
                footer_style,
            )
        )

        elements.append(PageBreak())

    def _add_executive_summary(
        self, elements: List, kpis: Dict[str, Any], gap_analysis: Dict[str, Any]
    ) -> None:
        """
        Agrega la seccion de Resumen Ejecutivo.

        Args:
            kpis: Diccionario con los KPIs calculados.
            gap_analysis: Diccionario con los resultados del analisis de brechas.
        """
        elements.append(Paragraph("Resumen Ejecutivo", self.styles["Heading1"]))
        elements.append(Spacer(1, 0.15 * inch))

        elements.append(
            Paragraph(
                "El presente informe consolida los principales indicadores de satisfacción "
                "y calidad del servicio obtenidos a partir del análisis de reseñas web "
                "y encuestas internas. A continuación se presentan los KPIs clave del período "
                "evaluado.",
                self.styles["Body"],
            )
        )
        elements.append(Spacer(1, 0.15 * inch))

        # Tabla de KPIs
        elements.append(Paragraph("Indicadores Clave de Rendimiento (KPIs)", self.styles["Heading2"]))

        csat = kpis.get("csat", 0)
        ces = kpis.get("ces", 0)
        nps = kpis.get("nps", 0)
        arrival_sat = kpis.get("arrival_satisfaction", 0)
        inconsistency = kpis.get("inconsistency_rate", 0)

        kpi_data = [
            ["KPI", "Valor"],
            ["CSAT (Customer Satisfaction Score)", f"{csat:.1f}%"],
            ["CES (Customer Effort Score)", f"{ces:.2f}"],
            ["NPS (Net Promoter Score)", f"{nps:.1f}"],
            ["Satisfacción de Llegada", f"{arrival_sat:.1f}%"],
            ["Tasa de Inconsistencias", f"{inconsistency:.1f}%"],
        ]

        kpi_table = self._make_table(kpi_data, col_widths=[3.5 * inch, 2 * inch])
        elements.append(kpi_table)
        elements.append(Spacer(1, 0.25 * inch))

        # Resumen del gap analysis
        elements.append(Paragraph("Síntesis del Análisis de Brechas", self.styles["Heading2"]))

        gaps = gap_analysis.get("gaps", [])
        if gaps:
            resumen_items = []
            for gap_item in gaps:
                metric = gap_item.get("metric", "Métrica")
                diff = gap_item.get("difference", 0)
                direction = "superior" if diff > 0 else "inferior"
                resumen_items.append(
                    f"&bull; <b>{metric}</b>: diferencia de {abs(diff):.1f} puntos porcentuales "
                    f"({direction} en canal web)."
                )
            elements.append(Paragraph("<br/>".join(resumen_items), self.styles["Body"]))
        else:
            elements.append(
                Paragraph(
                    "No se detectaron brechas significativas entre los canales web y las encuestas internas.",
                    self.styles["Body"],
                )
            )

        elements.append(Spacer(1, 0.15 * inch))

    def _add_web_reputation_block(
        self,
        elements: List,
        web_sentiment: Dict[str, Any],
        web_topics: Dict[str, Any],
        sentiment_chart_path: Optional[str] = None,
        topics_chart_path: Optional[str] = None,
    ) -> None:
        """
        Agrega el bloque granular de Reputacion Web.

        Args:
            web_sentiment: Distribucion de sentimientos en resenas web.
            web_topics: Distribucion de topicos en resenas web.
            sentiment_chart_path: Ruta a imagen PNG del grafico de sentimiento.
            topics_chart_path: Ruta a imagen PNG del grafico de topicos.
        """
        elements.append(
            Paragraph("Bloque Granular - Reputación Web", self.styles["Heading1"])
        )
        elements.append(Spacer(1, 0.1 * inch))

        elements.append(
            Paragraph(
                "Esta sección presenta el análisis detallado de las reseñas "
                "publicadas en plataformas web (TripAdvisor, Google Reviews, Booking, etc.).",
                self.styles["Body"],
            )
        )
        elements.append(Spacer(1, 0.1 * inch))

        # Tabla de sentimiento web
        elements.append(Paragraph("Distribución de Sentimiento - Reseñas Web", self.styles["Heading2"]))

        sent_data = [["Sentimiento", "Cantidad", "Porcentaje"]]
        total_sent = sum(web_sentiment.values()) if web_sentiment else 1
        for sentiment, count in web_sentiment.items():
            pct = (count / total_sent) * 100 if total_sent > 0 else 0
            label = self._translate_sentiment(sentiment)
            sent_data.append([label, str(count), f"{pct:.1f}%"])

        sent_table = self._make_table(sent_data, col_widths=[2.5 * inch, 1.5 * inch, 1.5 * inch])
        elements.append(sent_table)
        elements.append(Spacer(1, 0.15 * inch))

        # Grafico de sentimiento
        if sentiment_chart_path and os.path.exists(sentiment_chart_path):
            elements.append(Image(sentiment_chart_path, width=5 * inch, height=3 * inch))
            elements.append(Spacer(1, 0.15 * inch))

        # Tabla de topicos web
        elements.append(Paragraph("Distribución de Tópicos - Reseñas Web", self.styles["Heading2"]))

        topic_data = [["Tópico", "Cantidad", "Porcentaje"]]
        total_topics = sum(web_topics.values()) if web_topics else 1
        for topic, count in web_topics.items():
            pct = (count / total_topics) * 100 if total_topics > 0 else 0
            topic_data.append([topic, str(count), f"{pct:.1f}%"])

        topic_table = self._make_table(topic_data, col_widths=[2.5 * inch, 1.5 * inch, 1.5 * inch])
        elements.append(topic_table)
        elements.append(Spacer(1, 0.15 * inch))

        # Grafico de topicos
        if topics_chart_path and os.path.exists(topics_chart_path):
            elements.append(Image(topics_chart_path, width=5 * inch, height=3 * inch))
            elements.append(Spacer(1, 0.15 * inch))

        # Texto interpretativo
        interpretation = self._generate_web_interpretation(web_sentiment, web_topics)
        elements.append(Paragraph("Interpretación", self.styles["Heading2"]))
        elements.append(Paragraph(interpretation, self.styles["Body"]))
        elements.append(Spacer(1, 0.15 * inch))

    def _add_internal_operations_block(
        self,
        elements: List,
        survey_sentiment: Dict[str, Any],
        survey_topics: Dict[str, Any],
        sentiment_chart_path: Optional[str] = None,
        topics_chart_path: Optional[str] = None,
    ) -> None:
        """
        Agrega el bloque granular de Operacion Interna (Encuestas).

        Args:
            survey_sentiment: Distribucion de sentimientos en encuestas.
            survey_topics: Distribucion de topicos en encuestas.
            sentiment_chart_path: Ruta a imagen PNG del grafico de sentimiento.
            topics_chart_path: Ruta a imagen PNG del grafico de topicos.
        """
        elements.append(
            Paragraph(
                "Bloque Granular - Operación Interna (Encuestas)",
                self.styles["Heading1"],
            )
        )
        elements.append(Spacer(1, 0.1 * inch))

        elements.append(
            Paragraph(
                "Esta sección presenta el análisis detallado de las encuestas internas "
                "de satisfacción completadas por los huéspedes durante su estadía.",
                self.styles["Body"],
            )
        )
        elements.append(Spacer(1, 0.1 * inch))

        # Tabla de sentimiento encuestas
        elements.append(
            Paragraph("Distribución de Sentimiento - Encuestas", self.styles["Heading2"])
        )

        sent_data = [["Sentimiento", "Cantidad", "Porcentaje"]]
        total_sent = sum(survey_sentiment.values()) if survey_sentiment else 1
        for sentiment, count in survey_sentiment.items():
            pct = (count / total_sent) * 100 if total_sent > 0 else 0
            label = self._translate_sentiment(sentiment)
            sent_data.append([label, str(count), f"{pct:.1f}%"])

        sent_table = self._make_table(sent_data, col_widths=[2.5 * inch, 1.5 * inch, 1.5 * inch])
        elements.append(sent_table)
        elements.append(Spacer(1, 0.15 * inch))

        # Grafico de sentimiento
        if sentiment_chart_path and os.path.exists(sentiment_chart_path):
            elements.append(Image(sentiment_chart_path, width=5 * inch, height=3 * inch))
            elements.append(Spacer(1, 0.15 * inch))

        # Tabla de topicos encuestas
        elements.append(
            Paragraph("Distribución de Tópicos - Encuestas", self.styles["Heading2"])
        )

        topic_data = [["Tópico", "Cantidad", "Porcentaje"]]
        total_topics = sum(survey_topics.values()) if survey_topics else 1
        for topic, count in survey_topics.items():
            pct = (count / total_topics) * 100 if total_topics > 0 else 0
            topic_data.append([topic, str(count), f"{pct:.1f}%"])

        topic_table = self._make_table(topic_data, col_widths=[2.5 * inch, 1.5 * inch, 1.5 * inch])
        elements.append(topic_table)
        elements.append(Spacer(1, 0.15 * inch))

        # Grafico de topicos
        if topics_chart_path and os.path.exists(topics_chart_path):
            elements.append(Image(topics_chart_path, width=5 * inch, height=3 * inch))
            elements.append(Spacer(1, 0.15 * inch))

        # Texto interpretativo
        interpretation = self._generate_survey_interpretation(survey_sentiment, survey_topics)
        elements.append(Paragraph("Interpretación", self.styles["Heading2"]))
        elements.append(Paragraph(interpretation, self.styles["Body"]))
        elements.append(Spacer(1, 0.15 * inch))

    def _add_gap_analysis_block(self, elements: List, gap_data: Dict[str, Any]) -> None:
        """
        Agrega la seccion de Diagnostico de Brechas (Gap Analysis).

        Args:
            gap_data: Diccionario con datos comparativos entre canales web y encuestas.
        """
        elements.append(
            Paragraph("Diagnóstico de Brechas (Gap Analysis)", self.styles["Heading1"])
        )
        elements.append(Spacer(1, 0.1 * inch))

        elements.append(
            Paragraph(
                "A continuación se presenta la comparación directa entre los resultados "
                "obtenidos del canal web y las encuestas internas, con el objetivo de identificar "
                "discrepancias significativas que requieran atención.",
                self.styles["Body"],
            )
        )
        elements.append(Spacer(1, 0.15 * inch))

        # Tabla comparativa WEB vs SURVEY
        elements.append(
            Paragraph("Comparación de Sentimiento: WEB vs Encuestas", self.styles["Heading2"])
        )

        web_sent = gap_data.get("web_sentiment_pct", {})
        survey_sent = gap_data.get("survey_sentiment_pct", {})

        comp_data = [["Sentimiento", "Web (%)", "Encuestas (%)", "Diferencia (pp)"]]
        all_sentiments = sorted(
            set(list(web_sent.keys()) + list(survey_sent.keys()))
        )
        for sent in all_sentiments:
            w = web_sent.get(sent, 0)
            s = survey_sent.get(sent, 0)
            diff = w - s
            label = self._translate_sentiment(sent)
            comp_data.append([label, f"{w:.1f}", f"{s:.1f}", f"{diff:+.1f}"])

        comp_table = self._make_table(
            comp_data, col_widths=[2 * inch, 1.3 * inch, 1.5 * inch, 1.5 * inch]
        )
        elements.append(comp_table)
        elements.append(Spacer(1, 0.2 * inch))

        # Brechas identificadas
        gaps = gap_data.get("gaps", [])
        if gaps:
            elements.append(
                Paragraph("Brechas Identificadas", self.styles["Heading2"])
            )
            for gap_item in gaps:
                metric = gap_item.get("metric", "")
                diff = gap_item.get("difference", 0)
                desc = gap_item.get("description", "")
                gap_text = (
                    f"&bull; <b>{metric}</b>: diferencia de {abs(diff):.1f} pp. {desc}"
                )
                elements.append(Paragraph(gap_text, self.styles["Body"]))
            elements.append(Spacer(1, 0.15 * inch))

        # Recomendaciones estrategicas
        elements.append(
            Paragraph("Recomendaciones Estratégicas", self.styles["Heading1"])
        )
        elements.append(Spacer(1, 0.1 * inch))

        recommendations = self._generate_recommendations(gap_data)
        for i, rec in enumerate(recommendations, 1):
            title = rec["title"]
            body = rec["body"]
            elements.append(
                Paragraph(f"{i}. <b>{title}</b>", self.styles["Body"])
            )
            elements.append(Paragraph(body, self.styles["Body"]))
            elements.append(Spacer(1, 0.1 * inch))

    # ------------------------------------------------------------------
    # Graficos Plotly
    # ------------------------------------------------------------------

    def _save_plotly_chart(self, fig, filename: str) -> Optional[str]:
        """
        Guarda una figura de Plotly como imagen PNG.

        Args:
            fig: Objeto plotly.graph_objects.Figure.
            filename: Nombre del archivo de salida (sin ruta).

        Returns:
            Ruta absoluta al archivo generado, o None si falla.
        """
        try:
            output_dir = os.path.dirname(os.path.abspath(self.output_path))
            filepath = os.path.join(output_dir, filename)
            fig.write_image(filepath, format="png", width=800, height=480, engine="kaleido")
            self._temp_files.append(filepath)
            return filepath
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Metodo principal de generacion
    # ------------------------------------------------------------------

    def generate_report(
        self,
        kpis: Dict[str, Any],
        gap_data: Dict[str, Any],
        web_sentiment: Dict[str, Any],
        web_topics: Dict[str, Any],
        survey_sentiment: Dict[str, Any],
        survey_topics: Dict[str, Any],
        charts: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Genera el reporte PDF completo.

        Args:
            kpis: Diccionario con los KPIs del hotel.
            gap_data: Datos del analisis de brechas.
            web_sentiment: Distribucion de sentimiento web.
            web_topics: Distribucion de topicos web.
            survey_sentiment: Distribucion de sentimiento encuestas.
            survey_topics: Distribucion de topicos encuestas.
            charts: Diccionario opcional con figuras Plotly. Claves esperadas:
                     "web_sentiment_fig", "web_topics_fig",
                     "survey_sentiment_fig", "survey_topics_fig".

        Returns:
            Ruta al archivo PDF generado.
        """
        charts = charts or {}

        # Guardar graficos como imagenes PNG
        web_sentiment_path = None
        web_topics_path = None
        survey_sentiment_path = None
        survey_topics_path = None

        if "web_sentiment_fig" in charts and charts["web_sentiment_fig"] is not None:
            web_sentiment_path = self._save_plotly_chart(
                charts["web_sentiment_fig"], "chart_web_sentiment.png"
            )
        if "web_topics_fig" in charts and charts["web_topics_fig"] is not None:
            web_topics_path = self._save_plotly_chart(
                charts["web_topics_fig"], "chart_web_topics.png"
            )
        if "survey_sentiment_fig" in charts and charts["survey_sentiment_fig"] is not None:
            survey_sentiment_path = self._save_plotly_chart(
                charts["survey_sentiment_fig"], "chart_survey_sentiment.png"
            )
        if "survey_topics_fig" in charts and charts["survey_topics_fig"] is not None:
            survey_topics_path = self._save_plotly_chart(
                charts["survey_topics_fig"], "chart_survey_topics.png"
            )

        # Construir el documento
        doc = SimpleDocTemplate(
            self.output_path,
            pagesize=letter,
            topMargin=0.75 * inch,
            bottomMargin=0.75 * inch,
            leftMargin=0.85 * inch,
            rightMargin=0.85 * inch,
            title=f"Reporte de Feedback - {self.hotel_name}",
            author="Sistema de Análisis de Feedback Hotelero",
        )

        elements: List = []

        # 1. Portada
        self._add_cover_page(elements)

        # 2. Resumen ejecutivo
        self._add_executive_summary(elements, kpis, gap_data)
        elements.append(PageBreak())

        # 3. Bloque web
        self._add_web_reputation_block(
            elements,
            web_sentiment,
            web_topics,
            sentiment_chart_path=web_sentiment_path,
            topics_chart_path=web_topics_path,
        )
        elements.append(PageBreak())

        # 4. Bloque encuestas
        self._add_internal_operations_block(
            elements,
            survey_sentiment,
            survey_topics,
            sentiment_chart_path=survey_sentiment_path,
            topics_chart_path=survey_topics_path,
        )
        elements.append(PageBreak())

        # 5. Gap analysis y recomendaciones
        self._add_gap_analysis_block(elements, gap_data)

        # Construir PDF
        doc.build(elements)

        # Limpiar archivos temporales de graficos
        for temp in self._temp_files:
            try:
                if os.path.exists(temp):
                    os.remove(temp)
            except OSError:
                pass
        self._temp_files.clear()

        return self.output_path

    # ------------------------------------------------------------------
    # Funciones auxiliares de texto
    # ------------------------------------------------------------------

    @staticmethod
    def _translate_sentiment(sentiment: str) -> str:
        """Traduce etiquetas de sentimiento al espanol."""
        translations = {
            "positive": "Positivo",
            "negative": "Negativo",
            "neutral": "Neutral",
            "Positive": "Positivo",
            "Negative": "Negativo",
            "Neutral": "Neutral",
            "POSITIVE": "Positivo",
            "NEGATIVE": "Negativo",
            "NEUTRAL": "Neutral",
            "positivo": "Positivo",
            "negativo": "Negativo",
            "neutral": "Neutral",
        }
        return translations.get(sentiment, sentiment)

    @staticmethod
    def _generate_web_interpretation(
        web_sentiment: Dict[str, Any], web_topics: Dict[str, Any]
    ) -> str:
        """Genera un parrafo interpretativo para la seccion de reputacion web."""
        total = sum(web_sentiment.values()) if web_sentiment else 0
        if total == 0:
            return "No se dispone de datos suficientes para generar una interpretación."

        # Sentimiento dominante
        dominant = max(web_sentiment, key=web_sentiment.get)
        dominant_pct = (web_sentiment[dominant] / total) * 100

        # Topico mas mencionado
        top_topic = max(web_topics, key=web_topics.get) if web_topics else "N/A"
        top_topic_count = web_topics.get(top_topic, 0) if web_topics else 0

        dominant_es = PDFGenerator._translate_sentiment(dominant).lower()

        interpretation = (
            f"El análisis de las reseñas web revela que el sentimiento predominante "
            f"es <b>{dominant_es}</b>, representando el {dominant_pct:.1f}% del total de "
            f"reseñas analizadas ({total} reseñas). "
            f"El tópico más frecuentemente mencionado es <b>{top_topic}</b> "
            f"con {top_topic_count} menciones. "
        )

        # Agregar contexto segun sentimiento
        neg_count = 0
        for key in web_sentiment:
            if key.lower() in ("negative", "negativo"):
                neg_count = web_sentiment[key]
                break
        neg_pct = (neg_count / total) * 100 if total > 0 else 0

        if neg_pct > 30:
            interpretation += (
                "Se observa un nivel preocupante de reseñas negativas que requiere "
                "atención inmediata por parte de la gerencia."
            )
        elif neg_pct > 15:
            interpretation += (
                "Existe un porcentaje moderado de reseñas negativas que debería "
                "monitorearse de cerca."
            )
        else:
            interpretation += (
                "La percepción general en plataformas web es favorable, lo cual "
                "contribuye positivamente a la reputación digital del hotel."
            )

        return interpretation

    @staticmethod
    def _generate_survey_interpretation(
        survey_sentiment: Dict[str, Any], survey_topics: Dict[str, Any]
    ) -> str:
        """Genera un parrafo interpretativo para la seccion de encuestas internas."""
        total = sum(survey_sentiment.values()) if survey_sentiment else 0
        if total == 0:
            return "No se dispone de datos suficientes para generar una interpretación."

        dominant = max(survey_sentiment, key=survey_sentiment.get)
        dominant_pct = (survey_sentiment[dominant] / total) * 100

        top_topic = max(survey_topics, key=survey_topics.get) if survey_topics else "N/A"
        top_topic_count = survey_topics.get(top_topic, 0) if survey_topics else 0

        dominant_es = PDFGenerator._translate_sentiment(dominant).lower()

        interpretation = (
            f"Las encuestas internas muestran un sentimiento mayoritariamente "
            f"<b>{dominant_es}</b>, con un {dominant_pct:.1f}% del total de "
            f"respuestas ({total} encuestas analizadas). "
            f"El área más mencionada por los huéspedes es <b>{top_topic}</b> "
            f"con {top_topic_count} referencias. "
        )

        pos_count = 0
        for key in survey_sentiment:
            if key.lower() in ("positive", "positivo"):
                pos_count = survey_sentiment[key]
                break
        pos_pct = (pos_count / total) * 100 if total > 0 else 0

        if pos_pct > 70:
            interpretation += (
                "Los resultados internos reflejan un alto nivel de satisfacción entre "
                "los huéspedes encuestados directamente."
            )
        elif pos_pct > 50:
            interpretation += (
                "La satisfacción interna es aceptable, aunque existen oportunidades claras "
                "de mejora en los aspectos señalados."
            )
        else:
            interpretation += (
                "Los niveles de satisfacción interna requieren atención prioritaria, "
                "ya que menos de la mitad de los huéspedes reporta una experiencia positiva."
            )

        return interpretation

    def _generate_recommendations(self, gap_data: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        Genera recomendaciones estrategicas basadas en el analisis de brechas.

        Args:
            gap_data: Diccionario con datos comparativos.

        Returns:
            Lista de diccionarios con 'title' y 'body' por cada recomendacion.
        """
        recommendations = []

        web_sent = gap_data.get("web_sentiment_pct", {})
        survey_sent = gap_data.get("survey_sentiment_pct", {})
        gaps = gap_data.get("gaps", [])
        topics = gap_data.get("dominant_topics", {})

        # --- Recomendacion 1: Reputacion digital ---
        web_neg = 0
        survey_neg = 0
        for key in web_sent:
            if key.lower() in ("negative", "negativo"):
                web_neg = web_sent[key]
                break
        for key in survey_sent:
            if key.lower() in ("negative", "negativo"):
                survey_neg = survey_sent[key]
                break

        if web_neg > survey_neg:
            recommendations.append({
                "title": "Monitoreo Activo de Plataformas de Reputación Digital",
                "body": (
                    "El sentimiento negativo es significativamente mayor en las reseñas web "
                    "que en las encuestas internas. Esto sugiere que los huéspedes insatisfechos "
                    "tienden a expresar su descontento públicamente en lugar de comunicarlo "
                    "directamente al hotel. Se recomienda implementar un sistema de monitoreo "
                    "en tiempo real de plataformas como TripAdvisor, Google Reviews y Booking, "
                    "con protocolos de respuesta rápida ante reseñas negativas."
                ),
            })
        else:
            recommendations.append({
                "title": "Fortalecimiento de la Presencia Digital",
                "body": (
                    "La reputación web se mantiene en línea o por encima de los resultados "
                    "internos. Se recomienda aprovechar esta fortaleza mediante campañas de "
                    "incentivo para que los huéspedes satisfechos publiquen reseñas en "
                    "plataformas clave. Mantener un plan de respuesta a comentarios que refuerce "
                    "la imagen positiva del establecimiento."
                ),
            })

        # --- Recomendacion 2: Capacitacion de personal ---
        staff_related = False
        cleaning_related = False
        web_topics = topics.get("web", {})
        survey_topics = topics.get("survey", {})
        all_topics_combined = {**web_topics, **survey_topics}

        for topic_key in all_topics_combined:
            topic_lower = topic_key.lower()
            if any(kw in topic_lower for kw in ["staff", "personal", "servicio", "atención", "atencion"]):
                staff_related = True
            if any(kw in topic_lower for kw in ["limpieza", "cleaning", "clean", "housekeeping", "habitación"]):
                cleaning_related = True

        if staff_related or cleaning_related:
            focus_areas = []
            if staff_related:
                focus_areas.append("atención al cliente")
            if cleaning_related:
                focus_areas.append("limpieza y mantenimiento de habitaciones")
            areas_text = " y ".join(focus_areas)
            recommendations.append({
                "title": "Programa de Capacitación Focalizada del Personal",
                "body": (
                    f"Los tópicos más mencionados por los huéspedes incluyen áreas "
                    f"relacionadas con {areas_text}. Se recomienda diseñar e implementar un "
                    f"programa de capacitación trimestral dirigido al personal operativo, con "
                    f"énfasis en estándares de servicio, protocolos de limpieza y técnicas "
                    f"de comunicación efectiva con el huésped."
                ),
            })
        else:
            recommendations.append({
                "title": "Desarrollo Continuo del Equipo Operativo",
                "body": (
                    "Aunque no se detectaron menciones críticas frecuentes sobre el personal, "
                    "se recomienda mantener un programa de formación continua que refuerce las "
                    "competencias del equipo. Esto incluye talleres de servicio al cliente, "
                    "gestión de quejas y resolución de conflictos. La capacitación "
                    "preventiva es clave para sostener estándares altos de satisfacción."
                ),
            })

        # --- Recomendacion 3: Procesos de validacion ---
        inconsistency_high = False
        for gap_item in gaps:
            diff = abs(gap_item.get("difference", 0))
            if diff > 15:
                inconsistency_high = True
                break

        if inconsistency_high:
            recommendations.append({
                "title": "Revisión de Procesos de Validación y Consistencia",
                "body": (
                    "Se detectaron brechas superiores a 15 puntos porcentuales entre los canales "
                    "de retroalimentación, lo que indica posibles inconsistencias en la "
                    "recopilación o interpretación de datos. Se recomienda auditar los "
                    "instrumentos de encuesta interna para asegurar que las preguntas sean claras "
                    "y comparables con las métricas web. Adicionalmente, implementar controles "
                    "de calidad que validen la coherencia de los datos recopilados."
                ),
            })
        else:
            recommendations.append({
                "title": "Mantenimiento de la Coherencia entre Canales de Feedback",
                "body": (
                    "Las brechas entre canales se mantienen dentro de rangos aceptables. "
                    "Se recomienda continuar con los procesos actuales de recopilación de datos "
                    "y realizar auditorías semestrales para garantizar la consistencia. "
                    "Documentar los criterios de evaluación para que sean uniformes en todos "
                    "los puntos de contacto con el huésped."
                ),
            })

        # --- Recomendacion 4: Monitoreo continuo ---
        recommendations.append({
            "title": "Implementación de un Sistema de Monitoreo Continuo de Feedback",
            "body": (
                "Se recomienda establecer un tablero de control (dashboard) integrado que "
                "consolide en tiempo real las métricas de satisfacción provenientes "
                "de todos los canales: reseñas web, encuestas internas y redes sociales. "
                "Este sistema debe generar alertas automáticas cuando los indicadores clave "
                "(CSAT, NPS, CES) presenten variaciones significativas, permitiendo una "
                "respuesta ágil ante tendencias negativas. La revisión periódica "
                "de estos datos por parte del comité de calidad asegurará la mejora "
                "continua de la experiencia del huésped."
            ),
        })

        return recommendations
