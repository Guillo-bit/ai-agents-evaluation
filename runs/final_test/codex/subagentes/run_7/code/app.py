"""Aplicacion monolitica Streamlit para analitica hotelera en espanol."""

from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import PROMPT_VERSION, RUTA_DATA, inicializar_entorno
from src.database import (
    cargar_feedback_procesado,
    hard_reset_db,
    inicializar_db,
    registrar_log,
)
from src.ingestion import cargar_archivo_tabular, ingestar_dataframe_en_db
from src.kpis import calcular_analitica_feedback
from src.nlp import analizar_pendientes
from src.pdf_report import generar_reporte_pdf
from src.sample_data import asegurar_datos_ejemplo


OPCION_NINGUNA = "(Ninguna)"
MAPA_FUENTE = {"WEB": "Resenas Web", "SURVEY": "Encuestas"}


def _normalizar_clave(valor: str) -> str:
    texto = unicodedata.normalize("NFD", str(valor))
    texto = "".join(ch for ch in texto if unicodedata.category(ch) != "Mn")
    return texto.lower().strip()


def _slug(texto: str) -> str:
    base = _normalizar_clave(texto or "hotel")
    base = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    return base or "hotel"


def _ms_desde(inicio: float) -> int:
    return int((time.perf_counter() - inicio) * 1000)


def _log_evento(evento: str, status: str, inicio: float | None = None) -> None:
    latencia = _ms_desde(inicio) if inicio is not None else None
    registrar_log(
        event=evento,
        status=status,
        latency_ms=latencia,
        prompt_version=PROMPT_VERSION,
    )


def _indice_preferido(columnas: list[str], candidatos: list[str], defecto: int = 0) -> int:
    normalizadas = [_normalizar_clave(col) for col in columnas]
    for candidato in candidatos:
        clave = _normalizar_clave(candidato)
        if clave in normalizadas:
            return normalizadas.index(clave)
    return defecto if columnas else 0


def _resolver_columna_muestra(columnas: list[str], candidatos: list[str]) -> str:
    indice = _indice_preferido(columnas, candidatos, defecto=-1)
    if indice < 0:
        raise ValueError(f"No se encontro ninguna columna candidata: {candidatos}")
    return columnas[indice]


def _formatear_valor(valor: Any, decimales: int = 1, sufijo: str = "") -> str:
    if valor is None:
        return "N/A"
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return "N/A"
    if pd.isna(numero):
        return "N/A"
    return f"{numero:.{decimales}f}{sufijo}"


def _figura_sentimiento(sentimiento_df: pd.DataFrame) -> Any:
    if sentimiento_df.empty:
        return None
    datos = sentimiento_df.copy()
    datos["fuente"] = datos["source_type"].map(MAPA_FUENTE).fillna(datos["source_type"])
    datos["etiqueta_pct"] = datos["porcentaje"].map(lambda x: f"{x:.1f}%")

    fig = px.bar(
        datos,
        x="sentiment",
        y="conteo",
        color="fuente",
        barmode="group",
        text="etiqueta_pct",
        template="plotly_white",
        labels={
            "sentiment": "Sentimiento",
            "conteo": "Volumen",
            "fuente": "Fuente",
        },
        title="Distribucion de sentimientos por fuente",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(legend_title_text="Fuente")
    return fig


def _figura_topicos(topicos_df: pd.DataFrame) -> Any:
    if topicos_df.empty:
        return None
    datos = topicos_df.copy()
    datos["fuente"] = datos["source_type"].map(MAPA_FUENTE).fillna(datos["source_type"])
    datos["etiqueta_pct"] = datos["porcentaje"].map(lambda x: f"{x:.1f}%")

    fig = px.bar(
        datos,
        x="topic",
        y="conteo",
        color="fuente",
        barmode="group",
        text="etiqueta_pct",
        template="plotly_white",
        labels={
            "topic": "Topico",
            "conteo": "Volumen",
            "fuente": "Fuente",
        },
        title="Distribucion de topicos por fuente",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(legend_title_text="Fuente", xaxis_tickangle=-25)
    return fig


def _figura_temporal(temporal_df: pd.DataFrame) -> Any:
    if temporal_df.empty:
        return None
    datos = temporal_df.copy()
    datos["fuente"] = datos["source_type"].map(MAPA_FUENTE).fillna(datos["source_type"])
    datos["date"] = pd.to_datetime(datos["date"], errors="coerce")
    datos = datos.dropna(subset=["date"]).sort_values("date")
    if datos.empty:
        return None

    fig = px.line(
        datos,
        x="date",
        y="volumen",
        color="fuente",
        markers=True,
        template="plotly_white",
        labels={
            "date": "Fecha",
            "volumen": "Volumen de comentarios",
            "fuente": "Fuente",
        },
        title="Evolucion temporal del volumen",
    )
    fig.update_layout(legend_title_text="Fuente")
    return fig


def _mostrar_kpis_generales(kpis_generales: dict[str, Any]) -> None:
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Registros totales", int(kpis_generales.get("total_registros", 0)))
    col2.metric("NPS global", _formatear_valor(kpis_generales.get("nps")))
    col3.metric("CSAT global", _formatear_valor(kpis_generales.get("csat"), sufijo="%"))
    col4.metric("CES global", _formatear_valor(kpis_generales.get("ces")))
    col5.metric(
        "Tasa inconsistencias",
        _formatear_valor(kpis_generales.get("tasa_inconsistencias"), sufijo="%"),
    )


def _tabla_kpis_comparativa(kpis_df: pd.DataFrame) -> pd.DataFrame:
    if kpis_df.empty:
        return pd.DataFrame()
    salida = kpis_df.copy()
    salida["Fuente"] = salida["source_type"].map(MAPA_FUENTE).fillna(salida["source_type"])
    salida = salida[
        [
            "Fuente",
            "total_registros",
            "sat_llegada",
            "nps",
            "csat",
            "ces",
            "tasa_inconsistencias",
        ]
    ].rename(
        columns={
            "total_registros": "Total registros",
            "sat_llegada": "Sat. Llegada (%)",
            "nps": "NPS",
            "csat": "CSAT (%)",
            "ces": "CES",
            "tasa_inconsistencias": "Tasa inconsistencias (%)",
        }
    )
    return salida


def _inicializar_app() -> None:
    if st.session_state.get("_app_inicializada", False):
        return

    inicio = time.perf_counter()
    try:
        inicializar_entorno()
        inicializar_db()
        asegurar_datos_ejemplo()
        st.session_state["_app_inicializada"] = True
        _log_evento("APP_INICIALIZACION", "SUCCESS", inicio)
    except Exception as error:
        _log_evento("APP_INICIALIZACION", "FAILED", inicio)
        st.error(f"No se pudo inicializar la aplicacion: {error}")
        st.stop()


def _sidebar() -> tuple[str, str]:
    with st.sidebar:
        st.header("Configuracion")
        nombre_hotel = st.text_input(
            "Nombre del Hotel",
            value=st.session_state.get("nombre_hotel", "Hotel Demo"),
        )
        st.session_state["nombre_hotel"] = nombre_hotel

        api_key = st.text_input(
            "API Key de OpenAI",
            value=st.session_state.get("api_key", ""),
            type="password",
            help="Se usa para analizar NLP con gpt-4o-mini.",
        )
        st.session_state["api_key"] = api_key

        st.divider()
        st.subheader("Hard Reset")
        st.caption("Borra la base SQLite y recrea el esquema.")
        confirmacion = st.text_input('Escribe "BORRAR" para confirmar')

        if st.button("Ejecutar Hard Reset", use_container_width=True):
            inicio = time.perf_counter()
            if confirmacion.strip().upper() != "BORRAR":
                _log_evento("HARD_RESET_INTENTO_SIN_CONFIRMACION", "FAILED", inicio)
                st.error('Confirmacion invalida. Escribe exactamente "BORRAR".')
            else:
                with st.spinner("Reiniciando base de datos..."):
                    ok = hard_reset_db(confirmado=True)
                if ok:
                    for clave in ["reporte_pdf_bytes", "reporte_pdf_filename"]:
                        st.session_state.pop(clave, None)
                    _log_evento("HARD_RESET_DB", "SUCCESS", inicio)
                    st.success("Hard Reset completado. La base fue reiniciada.")
                else:
                    _log_evento("HARD_RESET_DB", "FAILED", inicio)
                    st.error("No se pudo completar el Hard Reset.")

    return nombre_hotel, api_key


def _tab_gestion_datos() -> None:
    st.subheader("Gestion de datos")
    st.write("Carga y mapea manualmente archivos de resenas WEB y encuestas SURVEY.")

    if st.button("Ingestar muestras locales", type="primary"):
        inicio = time.perf_counter()
        try:
            with st.spinner("Ingestando archivos de ejemplo..."):
                ruta_web = Path(RUTA_DATA) / "web_reviews_sample.csv"
                ruta_survey = Path(RUTA_DATA) / "internal_surveys_sample.csv"

                df_web = cargar_archivo_tabular(ruta=ruta_web)
                df_survey = cargar_archivo_tabular(ruta=ruta_survey)

                columnas_web = list(df_web.columns)
                mapeo_web = {
                    "texto": _resolver_columna_muestra(columnas_web, ["Comentario"]),
                    "rating": _resolver_columna_muestra(columnas_web, ["Calificacion"]),
                    "fecha": _resolver_columna_muestra(columnas_web, ["Fecha"]),
                    "fuente": _resolver_columna_muestra(columnas_web, ["Fuente"]),
                }

                columnas_survey = list(df_survey.columns)
                mapeo_survey = {
                    "texto": _resolver_columna_muestra(columnas_survey, ["Comentario"]),
                    "fecha": _resolver_columna_muestra(columnas_survey, ["Fecha"]),
                    "id": _resolver_columna_muestra(columnas_survey, ["ID"]),
                    "nps": _resolver_columna_muestra(columnas_survey, ["NPS"]),
                    "csat": _resolver_columna_muestra(columnas_survey, ["CSAT"]),
                    "llegada": _resolver_columna_muestra(columnas_survey, ["Llegada"]),
                    "rating_preferente": _resolver_columna_muestra(
                        columnas_survey,
                        ["CSAT", "Llegada", "NPS"],
                    ),
                }

                resumen_web = ingestar_dataframe_en_db(
                    df=df_web,
                    source_type="WEB",
                    mapeo=mapeo_web,
                )
                resumen_survey = ingestar_dataframe_en_db(
                    df=df_survey,
                    source_type="SURVEY",
                    mapeo=mapeo_survey,
                )

            _log_evento("INGESTA_MUESTRAS", "SUCCESS", inicio)
            st.success("Muestras locales ingeridas correctamente.")
            st.json({"WEB": resumen_web, "SURVEY": resumen_survey})
        except Exception as error:
            _log_evento("INGESTA_MUESTRAS", "FAILED", inicio)
            st.error(f"Error al ingestar muestras locales: {error}")

    st.divider()

    col_web, col_survey = st.columns(2)

    with col_web:
        st.markdown("### Carga manual WEB")
        archivo_web = st.file_uploader(
            "Archivo WEB (CSV/XLS/XLSX)",
            type=["csv", "xlsx", "xls"],
            key="archivo_web",
        )
        if archivo_web is not None:
            try:
                df_web = cargar_archivo_tabular(uploaded_file=archivo_web)
                st.dataframe(df_web.head(10), use_container_width=True)
                columnas = list(df_web.columns)
                if not columnas:
                    st.warning("El archivo WEB no tiene columnas.")
                else:
                    with st.form("form_web"):
                        mapeo_web = {
                            "texto": st.selectbox(
                                "Columna de comentario",
                                columnas,
                                index=_indice_preferido(columnas, ["Comentario", "Texto"]),
                            ),
                            "rating": st.selectbox(
                                "Columna de calificacion/rating",
                                columnas,
                                index=_indice_preferido(
                                    columnas,
                                    ["Calificacion", "Rating"],
                                ),
                            ),
                            "fecha": st.selectbox(
                                "Columna de fecha",
                                columnas,
                                index=_indice_preferido(columnas, ["Fecha", "Date"]),
                            ),
                            "fuente": st.selectbox(
                                "Columna de fuente/plataforma",
                                columnas,
                                index=_indice_preferido(columnas, ["Fuente", "Plataforma"]),
                            ),
                        }
                        enviar_web = st.form_submit_button("Ingestar WEB")

                    if enviar_web:
                        inicio = time.perf_counter()
                        try:
                            with st.spinner("Ingestando registros WEB..."):
                                resumen = ingestar_dataframe_en_db(
                                    df=df_web,
                                    source_type="WEB",
                                    mapeo=mapeo_web,
                                )
                            _log_evento("INGESTA_WEB_MANUAL", "SUCCESS", inicio)
                            st.success("Ingesta WEB completada.")
                            st.json(resumen)
                        except Exception as error:
                            _log_evento("INGESTA_WEB_MANUAL", "FAILED", inicio)
                            st.error(f"No se pudo ingestar WEB: {error}")
            except Exception as error:
                st.error(f"No se pudo cargar el archivo WEB: {error}")

    with col_survey:
        st.markdown("### Carga manual SURVEY")
        archivo_survey = st.file_uploader(
            "Archivo SURVEY (CSV/XLS/XLSX)",
            type=["csv", "xlsx", "xls"],
            key="archivo_survey",
        )
        if archivo_survey is not None:
            try:
                df_survey = cargar_archivo_tabular(uploaded_file=archivo_survey)
                st.dataframe(df_survey.head(10), use_container_width=True)
                columnas = list(df_survey.columns)
                if not columnas:
                    st.warning("El archivo SURVEY no tiene columnas.")
                else:
                    opciones_opcionales = [OPCION_NINGUNA] + columnas
                    with st.form("form_survey"):
                        mapeo_survey_raw = {
                            "texto": st.selectbox(
                                "Columna de comentario",
                                columnas,
                                index=_indice_preferido(columnas, ["Comentario", "Texto"]),
                            ),
                            "fecha": st.selectbox(
                                "Columna de fecha",
                                columnas,
                                index=_indice_preferido(columnas, ["Fecha", "Date"]),
                            ),
                            "id": st.selectbox(
                                "Columna de ID de encuesta",
                                columnas,
                                index=_indice_preferido(columnas, ["ID", "Encuesta"]),
                            ),
                            "nps": st.selectbox(
                                "Columna NPS (opcional)",
                                opciones_opcionales,
                                index=(
                                    opciones_opcionales.index("NPS")
                                    if "NPS" in opciones_opcionales
                                    else 0
                                ),
                            ),
                            "csat": st.selectbox(
                                "Columna CSAT (opcional)",
                                opciones_opcionales,
                                index=(
                                    opciones_opcionales.index("CSAT")
                                    if "CSAT" in opciones_opcionales
                                    else 0
                                ),
                            ),
                            "llegada": st.selectbox(
                                "Columna Llegada (opcional)",
                                opciones_opcionales,
                                index=(
                                    opciones_opcionales.index("Llegada")
                                    if "Llegada" in opciones_opcionales
                                    else 0
                                ),
                            ),
                            "rating_preferente": st.selectbox(
                                "Columna de rating preferente (opcional)",
                                opciones_opcionales,
                                index=0,
                            ),
                        }
                        enviar_survey = st.form_submit_button("Ingestar SURVEY")

                    if enviar_survey:
                        inicio = time.perf_counter()
                        try:
                            mapeo_survey = {
                                clave: (
                                    None
                                    if valor == OPCION_NINGUNA and clave in {"nps", "csat", "llegada", "rating_preferente"}
                                    else valor
                                )
                                for clave, valor in mapeo_survey_raw.items()
                            }
                            with st.spinner("Ingestando registros SURVEY..."):
                                resumen = ingestar_dataframe_en_db(
                                    df=df_survey,
                                    source_type="SURVEY",
                                    mapeo=mapeo_survey,
                                )
                            _log_evento("INGESTA_SURVEY_MANUAL", "SUCCESS", inicio)
                            st.success("Ingesta SURVEY completada.")
                            st.json(resumen)
                        except Exception as error:
                            _log_evento("INGESTA_SURVEY_MANUAL", "FAILED", inicio)
                            st.error(f"No se pudo ingestar SURVEY: {error}")
            except Exception as error:
                st.error(f"No se pudo cargar el archivo SURVEY: {error}")


def _tab_nlp(api_key: str) -> None:
    st.subheader("Procesamiento NLP")
    st.write("Analiza secuencialmente todos los registros pendientes en lotes de 10.")

    if not (api_key or "").strip():
        st.warning(
            "No se ingreso API Key. El modulo NLP usara fallback local para clasificacion."
        )

    if st.button("Analizar todos los pendientes", type="primary"):
        inicio = time.perf_counter()
        try:
            with st.spinner("Procesando comentarios pendientes..."):
                resumen = analizar_pendientes(api_key=api_key, batch_size=10)

            status = "SUCCESS" if resumen.get("procesados_failed", 0) == 0 else "FAILED"
            _log_evento("NLP_ANALISIS_PENDIENTES", status, inicio)

            st.success("Procesamiento NLP finalizado.")
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Pendientes iniciales", int(resumen.get("total_pendientes", 0)))
            col2.metric("Lotes", int(resumen.get("batches", 0)))
            col3.metric("OK", int(resumen.get("procesados_ok", 0)))
            col4.metric("FAILED", int(resumen.get("procesados_failed", 0)))
            col5.metric("Con fallback", int(resumen.get("con_fallback", 0)))
        except Exception as error:
            _log_evento("NLP_ANALISIS_PENDIENTES", "FAILED", inicio)
            st.error(f"Error durante procesamiento NLP: {error}")


def _tab_dashboard() -> tuple[pd.DataFrame, dict[str, Any] | None]:
    st.subheader("Dashboard de inspeccion")
    st.write("KPIs hoteleros calculados con pandas y comparativa WEB vs SURVEY.")

    try:
        feedback_df = cargar_feedback_procesado()
    except Exception as error:
        st.error(f"No se pudo cargar feedback procesado: {error}")
        return pd.DataFrame(), None

    if feedback_df.empty:
        st.info("No hay datos procesados todavia. Ejecuta NLP antes de abrir el dashboard.")
        return feedback_df, None

    try:
        analitica = calcular_analitica_feedback(feedback_df)
    except Exception as error:
        st.error(f"No se pudo calcular la analitica: {error}")
        return feedback_df, None

    _mostrar_kpis_generales(analitica.get("kpis_generales", {}))

    st.markdown("### Tabla comparativa de KPIs por fuente")
    tabla_kpis = _tabla_kpis_comparativa(analitica.get("kpis_por_fuente_df", pd.DataFrame()))
    st.dataframe(tabla_kpis, use_container_width=True)

    st.markdown("### Analisis de brechas")
    st.write(analitica.get("gap_analysis", "No disponible."))

    st.markdown("### Insights automaticos")
    insights = analitica.get("insights", [])
    if insights:
        for insight in insights:
            st.write(f"- {insight}")
    else:
        st.write("- No se generaron insights.")

    st.markdown("### Graficas")
    fig_sent = _figura_sentimiento(analitica.get("sentimiento_df", pd.DataFrame()))
    fig_top = _figura_topicos(analitica.get("topicos_df", pd.DataFrame()))
    fig_temp = _figura_temporal(analitica.get("temporal_df", pd.DataFrame()))

    if fig_sent is not None:
        st.plotly_chart(fig_sent, use_container_width=True)
    else:
        st.info("Sin datos suficientes para grafica de sentimientos.")

    if fig_top is not None:
        st.plotly_chart(fig_top, use_container_width=True)
    else:
        st.info("Sin datos suficientes para grafica de topicos.")

    if fig_temp is not None:
        st.plotly_chart(fig_temp, use_container_width=True)
    else:
        st.info("Sin datos suficientes para grafica temporal.")

    return feedback_df, analitica


def _tab_exportacion(nombre_hotel: str) -> None:
    st.subheader("Exportacion")
    st.write("Genera un informe PDF profesional con analisis granular y recomendaciones.")

    try:
        feedback_df = cargar_feedback_procesado()
    except Exception as error:
        st.error(f"No se pudo cargar data para exportacion: {error}")
        return

    if feedback_df.empty:
        st.info("No hay datos procesados para exportar. Ejecuta NLP primero.")
        return

    if st.button("Generar reporte PDF", type="primary"):
        inicio = time.perf_counter()
        try:
            with st.spinner("Generando reporte PDF..."):
                analitica = calcular_analitica_feedback(feedback_df)
                pdf_bytes = generar_reporte_pdf(nombre_hotel=nombre_hotel, analitica=analitica)

            nombre_archivo = f"reporte_{_slug(nombre_hotel)}.pdf"
            st.session_state["reporte_pdf_bytes"] = pdf_bytes
            st.session_state["reporte_pdf_filename"] = nombre_archivo
            _log_evento("EXPORTACION_PDF", "SUCCESS", inicio)
            st.success("Reporte PDF generado correctamente.")
        except Exception as error:
            _log_evento("EXPORTACION_PDF", "FAILED", inicio)
            st.error(f"No se pudo generar el PDF: {error}")

    if st.session_state.get("reporte_pdf_bytes"):
        st.download_button(
            label="Descargar reporte PDF",
            data=st.session_state["reporte_pdf_bytes"],
            file_name=st.session_state.get("reporte_pdf_filename", "reporte_hotelero.pdf"),
            mime="application/pdf",
            use_container_width=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="Analitica Hotelera",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inicializar_app()

    nombre_hotel, api_key = _sidebar()

    st.title("Plataforma de Analitica Hotelera")
    st.caption("Aplicacion determinista | Prompt version: v1.0")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Gestion de datos",
            "Procesamiento NLP",
            "Dashboard de inspeccion",
            "Exportacion",
        ]
    )

    with tab1:
        _tab_gestion_datos()
    with tab2:
        _tab_nlp(api_key=api_key)
    with tab3:
        _tab_dashboard()
    with tab4:
        _tab_exportacion(nombre_hotel=nombre_hotel)


if __name__ == "__main__":
    main()
