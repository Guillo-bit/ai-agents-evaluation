"""Generacion de reportes PDF profesionales con ReportLab."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FUENTES_ORDEN = ["WEB", "SURVEY"]
SENTIMIENTOS_ORDEN = ["Positivo", "Neutral", "Negativo"]
TOPICOS_ORDEN = [
    "Staff",
    "Limpieza",
    "Comida",
    "Precio",
    "Instalaciones",
    "Check-in/out",
]


def generar_reporte_pdf(nombre_hotel: str, analitica: dict[str, Any]) -> bytes:
    """Construye y retorna un PDF en memoria con la estructura obligatoria."""
    nombre = (nombre_hotel or "").strip() or "Hotel sin nombre"
    data = analitica or {}

    kpis_por_fuente_df = _asegurar_dataframe(
        data.get("kpis_por_fuente_df"),
        [
            "source_type",
            "total_registros",
            "sat_llegada",
            "nps",
            "csat",
            "ces",
            "tasa_inconsistencias",
        ],
    )
    sentimiento_df = _asegurar_dataframe(
        data.get("sentimiento_df"),
        ["source_type", "sentiment", "conteo", "porcentaje"],
    )
    topicos_df = _asegurar_dataframe(
        data.get("topicos_df"),
        ["source_type", "topic", "conteo", "porcentaje"],
    )
    temporal_df = _asegurar_dataframe(
        data.get("temporal_df"),
        ["date", "source_type", "volumen"],
    )
    kpis_generales = data.get("kpis_generales") if isinstance(data.get("kpis_generales"), dict) else {}
    gap_analysis = str(data.get("gap_analysis") or "No disponible.")
    insights = _asegurar_lista_texto(data.get("insights"))
    recomendaciones = _asegurar_recomendaciones(data.get("recomendaciones"))

    buffer = io.BytesIO()
    documento = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=2.0 * cm,
        title=f"Informe Hotelero - {nombre}",
        author="Sistema de Analitica Hotelera",
    )

    estilos = _crear_estilos()
    historia: list[Any] = []

    _agregar_portada(historia, estilos, nombre)
    historia.append(PageBreak())

    _agregar_resumen_ejecutivo(historia, estilos, kpis_por_fuente_df, kpis_generales)
    historia.append(PageBreak())

    _agregar_bloque_reputacion_web(historia, estilos, sentimiento_df, topicos_df)
    historia.append(PageBreak())

    _agregar_bloque_operacion_interna(
        historia,
        estilos,
        kpis_por_fuente_df,
        sentimiento_df,
        topicos_df,
        temporal_df,
    )
    historia.append(PageBreak())

    _agregar_bloque_diagnostico(
        historia,
        estilos,
        gap_analysis,
        insights,
        recomendaciones,
    )

    documento.build(
        historia,
        onFirstPage=lambda canvas, doc: _dibujar_pie(canvas, doc, nombre),
        onLaterPages=lambda canvas, doc: _dibujar_pie(canvas, doc, nombre),
    )

    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def _agregar_portada(historia: list[Any], estilos: StyleSheet1, nombre_hotel: str) -> None:
    fecha = datetime.now().strftime("%d/%m/%Y")
    historia.append(Spacer(1, 3.3 * cm))
    historia.append(Paragraph("Informe Integral de Experiencia Hotelera", estilos["titulo_portada"]))
    historia.append(Spacer(1, 0.35 * cm))
    historia.append(Paragraph(nombre_hotel, estilos["subtitulo_portada"]))
    historia.append(Spacer(1, 0.8 * cm))
    historia.append(
        Table(
            [[f"Fecha de emision: {fecha}", "Version de analisis: v1.0"]],
            colWidths=[8.3 * cm, 7.7 * cm],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), HexColor("#EFF3F8")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), HexColor("#25364A")),
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 10),
                    ("BOX", (0, 0), (-1, -1), 0.6, HexColor("#C8D0DB")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            ),
        )
    )
    historia.append(Spacer(1, 1.2 * cm))
    historia.append(
        Paragraph(
            "Documento ejecutivo para consolidar reputacion publica y operacion interna, "
            "incluyendo analisis de brechas y recomendaciones estrategicas.",
            estilos["texto_cuerpo"],
        )
    )
    historia.append(Spacer(1, 1.6 * cm))
    historia.append(
        Table(
            [["Confidencial - Uso interno"]],
            colWidths=[16 * cm],
            rowHeights=[0.8 * cm],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), HexColor("#1E3144")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 11),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            ),
        )
    )


def _agregar_resumen_ejecutivo(
    historia: list[Any],
    estilos: StyleSheet1,
    kpis_por_fuente_df: pd.DataFrame,
    kpis_generales: dict[str, Any],
) -> None:
    historia.append(Paragraph("2. Resumen Ejecutivo General", estilos["titulo_bloque"]))
    historia.append(Spacer(1, 0.2 * cm))
    historia.append(
        Paragraph(
            "Comparativa de KPIs clave entre reseñas web (voz publica) y encuestas internas "
            "(voz privada).",
            estilos["texto_cuerpo"],
        )
    )
    historia.append(Spacer(1, 0.35 * cm))

    tabla = _tabla_comparativa_kpis(kpis_por_fuente_df)
    historia.append(tabla)
    historia.append(Spacer(1, 0.45 * cm))

    resumen = (
        f"Total analizado: {int(kpis_generales.get('total_registros', 0))} registros | "
        f"NPS global: {_fmt_num(kpis_generales.get('nps'))} | "
        f"CSAT global: {_fmt_num(kpis_generales.get('csat'))}% | "
        f"Tasa de inconsistencias: {_fmt_num(kpis_generales.get('tasa_inconsistencias'))}%"
    )
    historia.append(Paragraph(resumen, estilos["texto_resaltado"]))


def _agregar_bloque_reputacion_web(
    historia: list[Any],
    estilos: StyleSheet1,
    sentimiento_df: pd.DataFrame,
    topicos_df: pd.DataFrame,
) -> None:
    historia.append(Paragraph("3. Bloque Reputacion Web", estilos["titulo_bloque"]))
    historia.append(Spacer(1, 0.2 * cm))

    negativo_web = _extraer_porcentaje(sentimiento_df, "WEB", "sentiment", "Negativo")
    topico_web = _topico_principal(topicos_df, "WEB")
    texto = (
        "La reputacion publica refleja la experiencia visible por potenciales clientes. "
        f"Negatividad WEB: {_fmt_num(negativo_web)}%. "
        f"Topico dominante WEB: {topico_web or 'No disponible'}."
    )
    historia.append(Paragraph(texto, estilos["texto_cuerpo"]))
    historia.append(Spacer(1, 0.35 * cm))

    historia.append(_grafica_sentimientos(sentimiento_df))
    historia.append(Spacer(1, 0.3 * cm))
    historia.append(_tabla_topicos_por_fuente(topicos_df, "WEB", "Topicos mas frecuentes en WEB"))


def _agregar_bloque_operacion_interna(
    historia: list[Any],
    estilos: StyleSheet1,
    kpis_por_fuente_df: pd.DataFrame,
    sentimiento_df: pd.DataFrame,
    topicos_df: pd.DataFrame,
    temporal_df: pd.DataFrame,
) -> None:
    historia.append(Paragraph("4. Bloque Operacion Interna", estilos["titulo_bloque"]))
    historia.append(Spacer(1, 0.2 * cm))

    sat_llegada = _extraer_kpi(kpis_por_fuente_df, "SURVEY", "sat_llegada")
    nps_survey = _extraer_kpi(kpis_por_fuente_df, "SURVEY", "nps")
    texto = (
        "Este bloque consolida la voz interna de los huespedes en encuestas privadas. "
        f"Sat. Llegada: {_fmt_num(sat_llegada)}% | NPS: {_fmt_num(nps_survey)}."
    )
    historia.append(Paragraph(texto, estilos["texto_cuerpo"]))
    historia.append(Spacer(1, 0.35 * cm))

    historia.append(_grafica_topicos(topicos_df))
    historia.append(Spacer(1, 0.3 * cm))
    historia.append(_tabla_sentimientos_por_fuente(sentimiento_df, "SURVEY", "Sentimientos en SURVEY"))

    if not temporal_df.empty:
        historia.append(Spacer(1, 0.25 * cm))
        historia.append(
            Paragraph(
                "Volumen temporal disponible para seguimiento operacional diario.",
                estilos["nota"],
            )
        )


def _agregar_bloque_diagnostico(
    historia: list[Any],
    estilos: StyleSheet1,
    gap_analysis: str,
    insights: list[str],
    recomendaciones: list[str],
) -> None:
    historia.append(
        Paragraph("5. Diagnostico de Brechas y Recomendaciones", estilos["titulo_bloque"])
    )
    historia.append(Spacer(1, 0.2 * cm))

    historia.append(Paragraph("<b>Gap analysis</b>", estilos["subtitulo_bloque"]))
    historia.append(Paragraph(gap_analysis, estilos["texto_cuerpo"]))
    historia.append(Spacer(1, 0.25 * cm))

    historia.append(Paragraph("<b>Insights automaticos</b>", estilos["subtitulo_bloque"]))
    for insight in insights[:5]:
        historia.append(Paragraph(f"- {insight}", estilos["texto_cuerpo"]))
    historia.append(Spacer(1, 0.25 * cm))

    historia.append(
        Paragraph("<b>Recomendaciones estrategicas (4)</b>", estilos["subtitulo_bloque"])
    )
    for indice, recomendacion in enumerate(recomendaciones[:4], start=1):
        historia.append(Paragraph(f"{indice}. {recomendacion}", estilos["texto_cuerpo"]))


def _tabla_comparativa_kpis(kpis_por_fuente_df: pd.DataFrame) -> Table:
    encabezado = [
        "Fuente",
        "Registros",
        "Sat. Llegada (%)",
        "NPS",
        "CSAT (%)",
        "CES",
        "Inconsistencias (%)",
    ]

    filas = [encabezado]
    for fuente in FUENTES_ORDEN:
        etiqueta = "Resenas Web" if fuente == "WEB" else "Encuestas"
        filas.append(
            [
                etiqueta,
                _fmt_int(_extraer_kpi(kpis_por_fuente_df, fuente, "total_registros")),
                _fmt_num(_extraer_kpi(kpis_por_fuente_df, fuente, "sat_llegada")),
                _fmt_num(_extraer_kpi(kpis_por_fuente_df, fuente, "nps")),
                _fmt_num(_extraer_kpi(kpis_por_fuente_df, fuente, "csat")),
                _fmt_num(_extraer_kpi(kpis_por_fuente_df, fuente, "ces")),
                _fmt_num(_extraer_kpi(kpis_por_fuente_df, fuente, "tasa_inconsistencias")),
            ]
        )

    tabla = Table(
        filas,
        colWidths=[3.0 * cm, 2.1 * cm, 2.5 * cm, 1.8 * cm, 2.1 * cm, 1.6 * cm, 2.9 * cm],
    )
    tabla.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HexColor("#1F3A56")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#C4CDD8")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#F7F9FC"), colors.white]),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tabla


def _tabla_topicos_por_fuente(topicos_df: pd.DataFrame, fuente: str, titulo: str) -> Table:
    subset = topicos_df.loc[topicos_df["source_type"] == fuente].copy()
    subset = subset.sort_values(by=["conteo", "topic"], ascending=[False, True]).head(4)

    filas = [[titulo, "Conteo", "Peso (%)"]]
    if subset.empty:
        filas.append(["Sin datos", "0", "0.0"])
    else:
        for _, fila in subset.iterrows():
            filas.append(
                [
                    str(fila.get("topic", "N/A")),
                    _fmt_int(fila.get("conteo")),
                    _fmt_num(fila.get("porcentaje")),
                ]
            )

    tabla = Table(filas, colWidths=[8.4 * cm, 3.0 * cm, 3.2 * cm])
    tabla.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HexColor("#E8EDF5")),
                ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#1E3144")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#C4CDD8")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tabla


def _tabla_sentimientos_por_fuente(
    sentimiento_df: pd.DataFrame,
    fuente: str,
    titulo: str,
) -> Table:
    subset = sentimiento_df.loc[sentimiento_df["source_type"] == fuente].copy()
    subset = subset.sort_values(by=["conteo", "sentiment"], ascending=[False, True])

    filas = [[titulo, "Conteo", "Peso (%)"]]
    if subset.empty:
        filas.append(["Sin datos", "0", "0.0"])
    else:
        for _, fila in subset.iterrows():
            filas.append(
                [
                    str(fila.get("sentiment", "N/A")),
                    _fmt_int(fila.get("conteo")),
                    _fmt_num(fila.get("porcentaje")),
                ]
            )

    tabla = Table(filas, colWidths=[8.4 * cm, 3.0 * cm, 3.2 * cm])
    tabla.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HexColor("#E8EDF5")),
                ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#1E3144")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#C4CDD8")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tabla


def _grafica_sentimientos(sentimiento_df: pd.DataFrame) -> Drawing:
    series = []
    for fuente in FUENTES_ORDEN:
        valores = [
            _extraer_conteo(sentimiento_df, fuente, "sentiment", sentimiento)
            for sentimiento in SENTIMIENTOS_ORDEN
        ]
        series.append(valores)

    return _grafica_barras_agrupadas(
        titulo="Distribucion de sentimientos por fuente",
        categorias=SENTIMIENTOS_ORDEN,
        series=series,
        etiquetas_series=["WEB", "SURVEY"],
        colores_series=["#1F77B4", "#FF7F0E"],
    )


def _grafica_topicos(topicos_df: pd.DataFrame) -> Drawing:
    series = []
    for fuente in FUENTES_ORDEN:
        valores = [_extraer_conteo(topicos_df, fuente, "topic", topico) for topico in TOPICOS_ORDEN]
        series.append(valores)

    return _grafica_barras_agrupadas(
        titulo="Distribucion de topicos por fuente",
        categorias=TOPICOS_ORDEN,
        series=series,
        etiquetas_series=["WEB", "SURVEY"],
        colores_series=["#2A9D8F", "#E76F51"],
    )


def _grafica_barras_agrupadas(
    titulo: str,
    categorias: list[str],
    series: list[list[float]],
    etiquetas_series: list[str],
    colores_series: list[str],
) -> Drawing:
    dibujo = Drawing(16.0 * cm, 8.5 * cm)
    dibujo.add(String(8, 8.0 * cm, titulo, fontName="Helvetica-Bold", fontSize=11))

    barras = VerticalBarChart()
    barras.x = 1.1 * cm
    barras.y = 1.2 * cm
    barras.height = 5.4 * cm
    barras.width = 12.8 * cm
    barras.data = [tuple(float(max(valor, 0.0)) for valor in serie) for serie in series]
    barras.categoryAxis.categoryNames = categorias
    barras.categoryAxis.labels.boxAnchor = "ne"
    barras.categoryAxis.labels.angle = 30
    barras.categoryAxis.labels.dy = -6
    barras.categoryAxis.labels.fontName = "Helvetica"
    barras.categoryAxis.labels.fontSize = 8
    barras.groupSpacing = 10
    barras.barSpacing = 2
    barras.valueAxis.valueMin = 0

    max_valor = max([1.0] + [max(serie) if serie else 0.0 for serie in series])
    barras.valueAxis.valueMax = float(max_valor + max(1.0, np.ceil(max_valor * 0.15)))
    barras.valueAxis.valueStep = float(max(1, int(np.ceil(max_valor / 5))))

    for indice, color in enumerate(colores_series):
        if indice < len(barras.bars):
            barras.bars[indice].fillColor = HexColor(color)
            barras.bars[indice].strokeColor = HexColor(color)

    dibujo.add(barras)

    base_x = 13.7 * cm
    base_y = 6.6 * cm
    for indice, etiqueta in enumerate(etiquetas_series):
        offset = indice * 0.6 * cm
        color = HexColor(colores_series[indice % len(colores_series)])
        dibujo.add(Rect(base_x, base_y - offset, 0.35 * cm, 0.25 * cm, fillColor=color, strokeColor=color))
        dibujo.add(
            String(
                base_x + 0.45 * cm,
                base_y - offset + 0.02 * cm,
                etiqueta,
                fontName="Helvetica",
                fontSize=8.5,
            )
        )

    return dibujo


def _crear_estilos() -> StyleSheet1:
    estilos = getSampleStyleSheet()
    estilos.add(
        ParagraphStyle(
            name="titulo_portada",
            parent=estilos["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=28,
            textColor=HexColor("#1E3144"),
            alignment=1,
        )
    )
    estilos.add(
        ParagraphStyle(
            name="subtitulo_portada",
            parent=estilos["Normal"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=HexColor("#2D4A67"),
            alignment=1,
        )
    )
    estilos.add(
        ParagraphStyle(
            name="titulo_bloque",
            parent=estilos["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=19,
            textColor=HexColor("#1E3144"),
            spaceAfter=6,
        )
    )
    estilos.add(
        ParagraphStyle(
            name="subtitulo_bloque",
            parent=estilos["Normal"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=HexColor("#2D4A67"),
        )
    )
    estilos.add(
        ParagraphStyle(
            name="texto_cuerpo",
            parent=estilos["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=HexColor("#25364A"),
        )
    )
    estilos.add(
        ParagraphStyle(
            name="texto_resaltado",
            parent=estilos["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            textColor=HexColor("#1E3144"),
        )
    )
    estilos.add(
        ParagraphStyle(
            name="nota",
            parent=estilos["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=12,
            textColor=HexColor("#4D5D6C"),
        )
    )
    return estilos


def _dibujar_pie(canvas: Any, doc: Any, nombre_hotel: str) -> None:
    canvas.saveState()
    canvas.setStrokeColor(HexColor("#D2DAE3"))
    canvas.line(doc.leftMargin, 1.5 * cm, A4[0] - doc.rightMargin, 1.5 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(HexColor("#516273"))
    canvas.drawString(doc.leftMargin, 1.05 * cm, f"Informe de experiencia - {nombre_hotel}")
    canvas.drawRightString(A4[0] - doc.rightMargin, 1.05 * cm, f"Pagina {doc.page}")
    canvas.restoreState()


def _asegurar_dataframe(objeto: Any, columnas: list[str]) -> pd.DataFrame:
    if isinstance(objeto, pd.DataFrame):
        df = objeto.copy()
    elif isinstance(objeto, list):
        df = pd.DataFrame(objeto)
    else:
        df = pd.DataFrame(columns=columnas)

    for columna in columnas:
        if columna not in df.columns:
            df[columna] = np.nan
    return df


def _asegurar_lista_texto(objeto: Any) -> list[str]:
    if isinstance(objeto, list):
        return [str(item) for item in objeto if str(item).strip()]
    if objeto is None:
        return ["No disponible."]
    return [str(objeto)]


def _asegurar_recomendaciones(objeto: Any) -> list[str]:
    base = _asegurar_lista_texto(objeto)
    recomendaciones = base[:4]
    while len(recomendaciones) < 4:
        recomendaciones.append(
            "Mantener seguimiento mensual de brechas para ajustar la priorizacion operativa."
        )
    return recomendaciones


def _extraer_kpi(kpis_por_fuente_df: pd.DataFrame, fuente: str, columna: str) -> float:
    if kpis_por_fuente_df.empty or columna not in kpis_por_fuente_df.columns:
        return np.nan
    fila = kpis_por_fuente_df.loc[kpis_por_fuente_df["source_type"] == fuente, columna]
    if fila.empty:
        return np.nan
    valor = pd.to_numeric(fila.iloc[0], errors="coerce")
    return float(valor) if pd.notna(valor) else np.nan


def _extraer_porcentaje(
    df: pd.DataFrame,
    fuente: str,
    columna_clase: str,
    clase_objetivo: str,
) -> float:
    if df.empty or "porcentaje" not in df.columns:
        return np.nan
    mascara = (df["source_type"] == fuente) & (df[columna_clase] == clase_objetivo)
    fila = df.loc[mascara, "porcentaje"]
    if fila.empty:
        return np.nan
    valor = pd.to_numeric(fila.iloc[0], errors="coerce")
    return float(valor) if pd.notna(valor) else np.nan


def _extraer_conteo(
    df: pd.DataFrame,
    fuente: str,
    columna_clase: str,
    clase_objetivo: str,
) -> float:
    if df.empty or "conteo" not in df.columns:
        return 0.0
    mascara = (df["source_type"] == fuente) & (df[columna_clase] == clase_objetivo)
    fila = df.loc[mascara, "conteo"]
    if fila.empty:
        return 0.0
    valor = pd.to_numeric(fila.iloc[0], errors="coerce")
    return float(valor) if pd.notna(valor) else 0.0


def _topico_principal(topicos_df: pd.DataFrame, fuente: str) -> str:
    if topicos_df.empty:
        return ""
    subset = topicos_df.loc[topicos_df["source_type"] == fuente].copy()
    if subset.empty:
        return ""
    subset = subset.sort_values(by=["conteo", "topic"], ascending=[False, True])
    if pd.isna(subset.iloc[0].get("conteo")) or float(subset.iloc[0]["conteo"]) <= 0:
        return ""
    return str(subset.iloc[0]["topic"])


def _fmt_num(valor: Any, decimales: int = 1) -> str:
    valor_num = pd.to_numeric(valor, errors="coerce")
    if pd.isna(valor_num):
        return "N/A"
    return f"{float(valor_num):.{decimales}f}"


def _fmt_int(valor: Any) -> str:
    valor_num = pd.to_numeric(valor, errors="coerce")
    if pd.isna(valor_num):
        return "0"
    return str(int(round(float(valor_num))))


__all__ = ["generar_reporte_pdf"]
