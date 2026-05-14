"""Aplicacion Streamlit para integracion final del flujo hotelero."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import (
    build_automatic_insights,
    build_gap_analysis,
    compute_overall_kpis,
    compute_source_comparison,
    load_analysis_dataframe,
    sentiment_distribution,
    temporal_volume,
    topic_distribution,
)
from src.config import SAMPLE_SURVEY_PATH, SAMPLE_WEB_PATH
from src.database import hard_reset_db, init_db, log_event
from src.ingestion import (
    normalize_survey_feedback,
    normalize_web_feedback,
    persist_unified_feedback,
)
from src.nlp_processor import get_pending_feedback, process_pending_feedback
from src.pdf_report import generate_pdf_report
from src.sample_data import ensure_sample_files

NO_MAPEAR = "__NO_MAPEAR__"
MAPEO_WEB = [
    (
        "text",
        "Campo de comentario (text, requerido)",
        True,
        ("coment", "texto", "review"),
    ),
    ("date", "Campo de fecha (date, requerido)", True, ("fecha", "date")),
    (
        "rating",
        "Campo de calificacion (rating, requerido)",
        True,
        ("rating", "calif", "score"),
    ),
    (
        "source_name",
        "Campo de origen (source_name, opcional)",
        False,
        ("fuente", "source", "canal"),
    ),
]
MAPEO_SURVEY = [
    (
        "text",
        "Campo de comentario (text, requerido)",
        True,
        ("coment", "texto", "respuesta"),
    ),
    ("date", "Campo de fecha (date, requerido)", True, ("fecha", "date")),
    ("nps", "Campo de NPS (requerido)", True, ("nps",)),
    ("csat", "Campo de CSAT (requerido)", True, ("csat", "satisf")),
    ("llegada", "Campo de llegada (requerido)", True, ("llegada", "arrival")),
    (
        "source_name",
        "Campo de origen (source_name, opcional)",
        False,
        ("fuente", "source", "canal", "id"),
    ),
    (
        "rating",
        "Campo de calificacion (rating, opcional)",
        False,
        ("rating", "calif", "score"),
    ),
]


def registrar_evento(evento: str, estado: str, inicio: float | None = None) -> None:
    """Registra eventos principales sin interrumpir la UI si falla el logging."""
    latencia = None
    if inicio is not None:
        latencia = (time.perf_counter() - inicio) * 1000.0

    try:
        log_event(event=evento, status=estado, latency_ms=latencia)
    except Exception:
        return


def inicializar_app() -> None:
    """Inicializacion obligatoria al arrancar la aplicacion."""
    random.seed(42)
    np.random.seed(42)
    init_db()
    ensure_sample_files()


def sugerir_columna(columnas: list[Any], pistas: tuple[str, ...]) -> Any | None:
    """Busca una columna sugerida por coincidencia de texto."""
    for pista in pistas:
        for col in columnas:
            if pista in str(col).strip().lower():
                return col
    return None


def leer_archivo_tabular(archivo: Any) -> pd.DataFrame:
    """Lee CSV o Excel subido por el usuario."""
    extension = Path(archivo.name).suffix.lower()
    archivo.seek(0)

    if extension == ".csv":
        return pd.read_csv(archivo)
    if extension in {".xlsx", ".xls"}:
        return pd.read_excel(archivo)
    raise ValueError("Formato no soportado. Usa CSV, XLSX o XLS.")


def render_mapeo_campos(
    df: pd.DataFrame,
    definicion: list[tuple[str, str, bool, tuple[str, ...]]],
    prefijo_clave: str,
) -> dict[str, Any]:
    """Renderiza mapeo manual de columnas para campos requeridos/opcionales."""
    mapeo: dict[str, Any] = {}
    columnas = list(df.columns)

    if not columnas:
        st.error("El archivo no contiene columnas para mapear.")
        return mapeo

    for campo, etiqueta, requerido, pistas in definicion:
        sugerida = sugerir_columna(columnas, pistas)
        opciones = columnas if requerido else [NO_MAPEAR] + columnas

        if requerido:
            valor_por_defecto = sugerida if sugerida in opciones else opciones[0]
        else:
            valor_por_defecto = sugerida if sugerida in opciones else NO_MAPEAR

        indice = opciones.index(valor_por_defecto)
        seleccionado = st.selectbox(
            etiqueta,
            options=opciones,
            index=indice,
            key=f"{prefijo_clave}_{campo}",
            format_func=lambda x: "No mapear" if x == NO_MAPEAR else str(x),
        )

        if requerido or seleccionado != NO_MAPEAR:
            mapeo[campo] = seleccionado

    return mapeo


def procesar_ingesta(
    df_entrada: pd.DataFrame,
    mapeo: dict[str, Any],
    source_type: str,
    normalizador: Callable[[pd.DataFrame, dict[str, Any]], pd.DataFrame],
    evento_log: str,
) -> tuple[dict[str, int] | None, str | None]:
    """Normaliza y persiste feedback de forma idempotente."""
    inicio = time.perf_counter()
    try:
        normalizado = normalizador(df_entrada, mapeo)
        resumen = persist_unified_feedback(normalizado, source_type=source_type)
        registrar_evento(evento_log, "SUCCESS", inicio)
        return resumen, None
    except Exception as exc:
        registrar_evento(evento_log, "FAILED", inicio)
        return None, str(exc)


def mostrar_resumen_ingesta(resumen: dict[str, int]) -> None:
    """Muestra resultado idempotente de la persistencia."""
    st.success("Carga completada correctamente.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Insertados", int(resumen.get("inserted", 0)))
    col2.metric("Duplicados", int(resumen.get("duplicates", 0)))
    col3.metric("Omitidos", int(resumen.get("skipped", 0)))


def render_sidebar() -> tuple[str, str]:
    """Renderiza la barra lateral con configuracion general y hard reset."""
    with st.sidebar:
        st.header("Configuracion")
        hotel_name = st.text_input("Nombre del Hotel", value="Hotel Demo")
        api_key = st.text_input("API Key de OpenAI", type="password", value="")

        st.divider()
        st.subheader("Hard Reset")
        st.caption(
            "Este proceso borra los datos de SQLite y reinicia la aplicacion. "
            "Escribe REINICIAR para confirmar."
        )
        confirmacion = st.text_input("Confirmacion explicita", value="")
        ejecutar_reset = st.button("Hard Reset", use_container_width=True)

    if ejecutar_reset:
        if confirmacion.strip().upper() != "REINICIAR":
            st.error("Confirmacion invalida. Escribe REINICIAR para continuar.")
        else:
            inicio = time.perf_counter()
            with st.spinner("Aplicando hard reset de SQLite..."):
                try:
                    hard_reset_db()
                    ensure_sample_files()
                    st.session_state.pop("ruta_pdf_generado", None)
                    registrar_evento("hard_reset", "SUCCESS", inicio)
                    st.success("Hard Reset completado. La aplicacion se reiniciara ahora.")
                    st.rerun()
                except Exception as exc:
                    registrar_evento("hard_reset", "FAILED", inicio)
                    st.error(f"No se pudo completar el Hard Reset: {exc}")

    return hotel_name.strip(), api_key.strip()


def render_bloque_web() -> None:
    """Renderiza bloque de ingesta para resenas WEB."""
    st.subheader("Resenas WEB")
    st.caption(
        "Campos requeridos: text/date/rating. Campo opcional: source_name."
    )

    if st.button("Cargar automaticamente CSV de ejemplo WEB"):
        with st.spinner("Cargando archivo de ejemplo WEB..."):
            try:
                df_web = pd.read_csv(SAMPLE_WEB_PATH)
                mapeo = {
                    "text": "Comentario",
                    "date": "Fecha",
                    "rating": "Calificacion",
                    "source_name": "Fuente",
                }
                resumen, error = procesar_ingesta(
                    df_entrada=df_web,
                    mapeo=mapeo,
                    source_type="WEB",
                    normalizador=normalize_web_feedback,
                    evento_log="ingestion_web_sample",
                )
                if error:
                    st.error(f"Error al cargar ejemplo WEB: {error}")
                elif resumen is not None:
                    mostrar_resumen_ingesta(resumen)
            except Exception as exc:
                st.error(f"No se pudo procesar el ejemplo WEB: {exc}")

    archivo_web = st.file_uploader(
        "Sube archivo WEB (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
        key="archivo_web",
    )

    if archivo_web is None:
        return

    try:
        df_web_upload = leer_archivo_tabular(archivo_web)
    except Exception as exc:
        st.error(f"No se pudo leer el archivo WEB: {exc}")
        return

    st.write("Vista previa de archivo WEB:")
    st.dataframe(df_web_upload.head(20), use_container_width=True)

    with st.form("form_mapeo_web", clear_on_submit=False):
        st.markdown("**Mapeo manual WEB**")
        mapeo_web = render_mapeo_campos(df_web_upload, MAPEO_WEB, "web")
        enviar_web = st.form_submit_button("Normalizar y guardar WEB")

    if enviar_web:
        with st.spinner("Normalizando y guardando resenas WEB..."):
            resumen, error = procesar_ingesta(
                df_entrada=df_web_upload,
                mapeo=mapeo_web,
                source_type="WEB",
                normalizador=normalize_web_feedback,
                evento_log="ingestion_web_upload",
            )
            if error:
                st.error(f"Error al procesar archivo WEB: {error}")
            elif resumen is not None:
                mostrar_resumen_ingesta(resumen)


def render_bloque_survey() -> None:
    """Renderiza bloque de ingesta para encuestas SURVEY."""
    st.subheader("Encuestas SURVEY")
    st.caption(
        "Campos requeridos: text/date/nps/csat/llegada. "
        "Campos opcionales: source_name y rating."
    )

    if st.button("Cargar automaticamente CSV de ejemplo SURVEY"):
        with st.spinner("Cargando archivo de ejemplo SURVEY..."):
            try:
                df_survey = pd.read_csv(SAMPLE_SURVEY_PATH)
                mapeo = {
                    "text": "Comentario",
                    "date": "Fecha",
                    "nps": "NPS",
                    "csat": "CSAT",
                    "llegada": "Llegada",
                    "source_name": "ID",
                }
                resumen, error = procesar_ingesta(
                    df_entrada=df_survey,
                    mapeo=mapeo,
                    source_type="SURVEY",
                    normalizador=normalize_survey_feedback,
                    evento_log="ingestion_survey_sample",
                )
                if error:
                    st.error(f"Error al cargar ejemplo SURVEY: {error}")
                elif resumen is not None:
                    mostrar_resumen_ingesta(resumen)
            except Exception as exc:
                st.error(f"No se pudo procesar el ejemplo SURVEY: {exc}")

    archivo_survey = st.file_uploader(
        "Sube archivo SURVEY (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
        key="archivo_survey",
    )

    if archivo_survey is None:
        return

    try:
        df_survey_upload = leer_archivo_tabular(archivo_survey)
    except Exception as exc:
        st.error(f"No se pudo leer el archivo SURVEY: {exc}")
        return

    st.write("Vista previa de archivo SURVEY:")
    st.dataframe(df_survey_upload.head(20), use_container_width=True)

    with st.form("form_mapeo_survey", clear_on_submit=False):
        st.markdown("**Mapeo manual SURVEY**")
        mapeo_survey = render_mapeo_campos(df_survey_upload, MAPEO_SURVEY, "survey")
        enviar_survey = st.form_submit_button("Normalizar y guardar SURVEY")

    if enviar_survey:
        with st.spinner("Normalizando y guardando encuestas SURVEY..."):
            resumen, error = procesar_ingesta(
                df_entrada=df_survey_upload,
                mapeo=mapeo_survey,
                source_type="SURVEY",
                normalizador=normalize_survey_feedback,
                evento_log="ingestion_survey_upload",
            )
            if error:
                st.error(f"Error al procesar archivo SURVEY: {error}")
            elif resumen is not None:
                mostrar_resumen_ingesta(resumen)


def render_tab_gestion_datos() -> None:
    """Pestana 1: gestion de datos e ingesta."""
    st.write("Carga datos WEB y SURVEY con ejemplo automatico o subida manual.")
    col_web, col_survey = st.columns(2)
    with col_web:
        render_bloque_web()
    with col_survey:
        render_bloque_survey()


def render_tab_nlp(api_key: str) -> None:
    """Pestana 2: procesamiento NLP de pendientes."""
    pendientes = get_pending_feedback()
    total_pendientes = len(pendientes)

    st.metric("Pendientes por analizar", total_pendientes)
    if total_pendientes > 0:
        vista = pd.DataFrame(pendientes).head(15)
        columnas_vista = ["unified_id", "source_type", "date", "source_name", "text"]
        columnas_presentes = [c for c in columnas_vista if c in vista.columns]
        st.dataframe(vista[columnas_presentes], use_container_width=True)
    else:
        st.info("No hay pendientes para procesar.")

    if st.button("Analizar TODOS los pendientes", type="primary"):
        if not api_key:
            st.error("Falta la API Key de OpenAI. Ingresala en la barra lateral.")
            return

        inicio = time.perf_counter()
        registrar_evento("nlp_run_manual", "STARTED")
        with st.spinner("Procesando pendientes con NLP..."):
            try:
                resultado = process_pending_feedback(api_key=api_key)
                registrar_evento("nlp_run_manual", "SUCCESS", inicio)
                st.success("Procesamiento NLP completado.")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Procesados", int(resultado.get("processed", 0)))
                c2.metric("Exitosos", int(resultado.get("success", 0)))
                c3.metric("Fallidos", int(resultado.get("failed", 0)))
                c4.metric("Respaldo local", int(resultado.get("fallback_used", 0)))
            except Exception as exc:
                registrar_evento("nlp_run_manual", "FAILED", inicio)
                st.error(f"Error durante el procesamiento NLP: {exc}")


def render_grafica_sentimiento(df_sent: pd.DataFrame) -> None:
    """Grafica de distribucion de sentimiento."""
    if df_sent.empty:
        st.info("No hay resultados de sentimiento para graficar.")
        return

    orden_sentimiento = ["Positivo", "Neutral", "Negativo"]
    figura = px.bar(
        df_sent,
        x="sentiment",
        y="count",
        color="source_type",
        barmode="group",
        category_orders={"sentiment": orden_sentimiento},
        template="plotly_white",
        title="Distribucion de sentimiento por fuente",
    )
    figura.update_layout(legend_title_text="Fuente")
    st.plotly_chart(figura, use_container_width=True)


def render_grafica_topicos(df_topic: pd.DataFrame) -> None:
    """Grafica de topicos mas frecuentes."""
    if df_topic.empty:
        st.info("No hay topicos para graficar.")
        return

    ordenado = df_topic.sort_values(by=["count", "topic"], ascending=[False, True]).copy()
    figura = px.bar(
        ordenado,
        x="topic",
        y="count",
        color="source_type",
        barmode="group",
        template="plotly_white",
        title="Topicos mas frecuentes por fuente",
    )
    figura.update_layout(legend_title_text="Fuente")
    st.plotly_chart(figura, use_container_width=True)


def render_grafica_temporal(df_temporal: pd.DataFrame) -> None:
    """Grafica de evolucion temporal del volumen."""
    if df_temporal.empty:
        st.info("No hay volumen temporal para graficar.")
        return

    temporal = df_temporal.copy()
    temporal["date"] = pd.to_datetime(temporal["date"], errors="coerce")
    temporal = temporal.dropna(subset=["date"]).sort_values("date")
    if temporal.empty:
        st.info("No hay fechas validas para mostrar evolucion temporal.")
        return

    figura = px.line(
        temporal,
        x="date",
        y="count",
        color="source_type",
        markers=True,
        template="plotly_white",
        title="Evolucion temporal de volumen",
    )
    figura.update_layout(legend_title_text="Fuente", xaxis_title="Fecha", yaxis_title="Volumen")
    st.plotly_chart(figura, use_container_width=True)


def render_tab_dashboard(df_analisis: pd.DataFrame) -> None:
    """Pestana 3: dashboard de inspeccion con KPIs y visualizaciones."""
    kpis = compute_overall_kpis(df_analisis)
    comparativa = compute_source_comparison(df_analisis)
    dist_sentimiento = sentiment_distribution(df_analisis)
    dist_topicos = topic_distribution(df_analisis)
    volumen_temporal = temporal_volume(df_analisis)
    gap = build_gap_analysis(df_analisis)
    insights = build_automatic_insights(df_analisis)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("SAT llegada (%)", f"{kpis['sat_llegada_pct']:.2f}")
    c2.metric("NPS", f"{kpis['nps']:.2f}")
    c3.metric("CSAT (%)", f"{kpis['csat_pct']:.2f}")
    c4.metric("CES", f"{kpis['ces']:.2f}")
    c5.metric("Inconsistencia (%)", f"{kpis['inconsistency_rate_pct']:.2f}")

    col_a, col_b = st.columns(2)
    with col_a:
        render_grafica_sentimiento(dist_sentimiento)
    with col_b:
        render_grafica_topicos(dist_topicos)

    render_grafica_temporal(volumen_temporal)

    st.subheader("Comparativa WEB vs SURVEY")
    st.dataframe(comparativa, use_container_width=True)

    st.subheader("Analisis de brecha")
    st.info(gap.get("summary", "Sin resumen de brechas disponible."))
    brechas = gap.get("gaps", {})
    if brechas:
        tabla_brechas = pd.DataFrame(
            [{"metrica": clave, "valor": valor} for clave, valor in brechas.items()]
        )
        st.dataframe(tabla_brechas, use_container_width=True)
    else:
        st.info("No se encontraron brechas para mostrar.")

    st.subheader("Hallazgos automaticos")
    for insight in insights:
        st.write(f"- {insight}")


def render_tab_exportacion(hotel_name: str, df_analisis: pd.DataFrame) -> None:
    """Pestana 4: generacion y descarga de PDF."""
    st.write("Genera un reporte PDF consolidado usando los datos actuales.")

    if st.button("Generar reporte PDF", type="primary"):
        inicio = time.perf_counter()
        registrar_evento("pdf_export", "STARTED")
        with st.spinner("Generando PDF..."):
            try:
                nombre_hotel = hotel_name if hotel_name else "Hotel sin nombre"
                ruta_pdf = generate_pdf_report(nombre_hotel, df_analisis)
                st.session_state["ruta_pdf_generado"] = str(ruta_pdf)
                registrar_evento("pdf_export", "SUCCESS", inicio)
                st.success("Reporte PDF generado correctamente.")
            except Exception as exc:
                registrar_evento("pdf_export", "FAILED", inicio)
                st.error(f"No se pudo generar el PDF: {exc}")

    ruta_guardada = st.session_state.get("ruta_pdf_generado")
    if not ruta_guardada:
        return

    archivo_pdf = Path(ruta_guardada)
    if not archivo_pdf.exists():
        st.error("El archivo PDF generado ya no existe.")
        return

    with archivo_pdf.open("rb") as file_obj:
        contenido = file_obj.read()

    st.download_button(
        label="Descargar PDF",
        data=contenido,
        file_name=archivo_pdf.name,
        mime="application/pdf",
    )
    st.caption(f"Archivo disponible: {archivo_pdf}")


def main() -> None:
    """Punto de entrada principal."""
    st.set_page_config(
        page_title="Analitica hotelera",
        page_icon=":bar_chart:",
        layout="wide",
    )

    try:
        inicializar_app()
    except Exception as exc:
        st.error(f"No se pudo inicializar la aplicacion: {exc}")
        st.stop()

    if not st.session_state.get("evento_inicio_registrado"):
        registrar_evento("app_start", "SUCCESS")
        st.session_state["evento_inicio_registrado"] = True

    st.title("Plataforma integral de feedback hotelero")
    st.caption("Flujo completo: ingesta, NLP, dashboard de inspeccion y exportacion PDF.")

    hotel_name, api_key = render_sidebar()
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Gestion de datos",
            "Procesamiento NLP",
            "Dashboard de inspeccion",
            "Exportacion",
        ]
    )

    with tab1:
        render_tab_gestion_datos()
    with tab2:
        render_tab_nlp(api_key)
    with tab3:
        render_tab_dashboard(load_analysis_dataframe())
    with tab4:
        render_tab_exportacion(hotel_name, load_analysis_dataframe())


if __name__ == "__main__":
    main()
