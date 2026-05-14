"""
Aplicacion principal de Streamlit para el Sistema de Analisis de Feedback Hotelero.
Integra todos los modulos: base de datos, generacion de datos, procesamiento NLP,
calculo de KPIs, visualizacion en dashboard y exportacion a PDF.
"""

import streamlit as st
import pandas as pd
import numpy as np
import random
import os
from datetime import datetime

random.seed(42)
np.random.seed(42)

# Configuracion de pagina (debe ser la primera llamada de Streamlit)
st.set_page_config(
    page_title="Analisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
)

# Importar modulos locales
from database import (
    init_db,
    get_connection,
    insert_unified_feedback,
    get_pending_records,
    get_all_feedback_with_analysis,
    get_all_logs,
    hard_reset,
    insert_log,
    DB_NAME,
)
from data_generator import generate_sample_data
from nlp_processor import process_all_pending
from kpi_calculator import (
    calculate_all_kpis,
    get_sentiment_distribution,
    get_topic_distribution,
    get_temporal_evolution,
    get_gap_analysis,
    generate_insights,
)
from dashboard import (
    plot_sentiment_distribution,
    plot_topic_distribution,
    plot_sentiment_by_topic,
    plot_temporal_evolution,
    plot_gap_analysis,
    plot_confidence_distribution,
    plot_kpi_gauges,
)
from pdf_generator import generate_pdf


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------
def load_file(uploaded_file) -> pd.DataFrame:
    """Lee un archivo CSV o Excel cargado por el usuario y retorna un DataFrame.

    Args:
        uploaded_file: Objeto UploadedFile de Streamlit.

    Returns:
        DataFrame con el contenido del archivo.
    """
    filename = uploaded_file.name.lower()
    if filename.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    elif filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    else:
        st.error("Formato de archivo no soportado. Use CSV o Excel.")
        return pd.DataFrame()


def map_and_insert(df, column_mapping, source_type, conn) -> int:
    """Mapea columnas del DataFrame de origen a la estructura unificada e inserta en la BD.

    Args:
        df: DataFrame con los datos originales.
        column_mapping: Diccionario que mapea campos destino a columnas origen.
            Claves esperadas: 'text', 'rating', 'date', 'source_name'.
        source_type: Tipo de fuente ('WEB' o 'SURVEY').
        conn: Conexion activa a la base de datos SQLite.

    Returns:
        Cantidad de registros insertados.
    """
    records = []
    for _, row in df.iterrows():
        record = {
            "text": str(row.get(column_mapping.get("text", ""), "")),
            "rating": row.get(column_mapping.get("rating", ""), None),
            "date": str(row.get(column_mapping.get("date", ""), "")),
            "source_name": str(row.get(column_mapping.get("source_name", ""), "")),
            "source_type": source_type,
        }
        # Intentar convertir rating a float
        try:
            record["rating"] = float(record["rating"]) if record["rating"] is not None else None
        except (ValueError, TypeError):
            record["rating"] = None
        records.append(record)

    inserted = insert_unified_feedback(conn, records)
    return inserted


# ---------------------------------------------------------------------------
# Inicializacion al inicio
# ---------------------------------------------------------------------------
# Generar datos de ejemplo si no existen
generate_sample_data()

# Inicializar la base de datos
conn = init_db()
conn.close()


# ---------------------------------------------------------------------------
# Barra lateral (Sidebar)
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Configuracion")

hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.divider()

# Boton de Hard Reset con confirmacion
if st.sidebar.button("Hard Reset", type="secondary"):
    st.session_state["confirm_reset"] = True

if st.session_state.get("confirm_reset", False):
    st.sidebar.warning("Esta accion eliminara TODOS los datos de la base de datos.")
    confirm = st.sidebar.checkbox("Confirmo que deseo eliminar todos los datos")
    if confirm:
        hard_reset()
        st.session_state["confirm_reset"] = False
        st.sidebar.success("Base de datos reiniciada correctamente.")
        st.rerun()

# Informacion sobre datos de ejemplo
if os.path.exists("data/web_reviews_sample.csv") and os.path.exists("data/internal_surveys_sample.csv"):
    st.sidebar.info("Los archivos de datos de ejemplo estan disponibles en la carpeta 'data/'.")
else:
    st.sidebar.warning("Los archivos de datos de ejemplo no se encontraron.")


# ---------------------------------------------------------------------------
# Area principal
# ---------------------------------------------------------------------------
st.title("🏨 Sistema de Analisis de Feedback Hotelero")

# Pestanas principales
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Gestion de Datos",
    "🤖 Procesamiento NLP",
    "📈 Dashboard",
    "📄 Exportacion",
])


# =====================================================================
# TAB 1: Gestion de Datos
# =====================================================================
with tab1:
    st.header("Gestion de Datos")

    col_web, col_survey = st.columns(2)

    # ----- Columna izquierda: Resenas Web -----
    with col_web:
        st.subheader("Resenas Web")

        uploaded_web = st.file_uploader(
            "Cargar archivo de resenas web",
            type=["csv", "xlsx", "xls"],
            key="upload_web",
        )

        if uploaded_web is not None:
            df_web = load_file(uploaded_web)
            if not df_web.empty:
                st.write("Vista previa de los datos:")
                st.dataframe(df_web.head(10), use_container_width=True)

                st.write("**Mapeo de columnas:**")
                web_cols = df_web.columns.tolist()
                web_mapping = {
                    "text": st.selectbox("Columna de texto (resenas)", web_cols, key="web_text"),
                    "rating": st.selectbox("Columna de calificacion", web_cols, key="web_rating"),
                    "date": st.selectbox("Columna de fecha", web_cols, key="web_date"),
                    "source_name": st.selectbox("Columna de fuente", web_cols, key="web_source"),
                }

                if st.button("Cargar Resenas Web", key="btn_load_web"):
                    with st.spinner("Cargando resenas web..."):
                        conn = get_connection()
                        inserted = map_and_insert(df_web, web_mapping, "WEB", conn)
                        conn.close()
                    st.success(f"Se insertaron {inserted} resenas web en la base de datos.")

        # Boton para cargar datos de ejemplo (web)
        if st.button("Cargar Datos de Ejemplo (Web)", key="btn_sample_web"):
            sample_web_path = "data/web_reviews_sample.csv"
            if os.path.exists(sample_web_path):
                with st.spinner("Cargando datos de ejemplo de resenas web..."):
                    df_sample_web = pd.read_csv(sample_web_path)
                    sample_web_mapping = {
                        "text": "Comentario",
                        "rating": "Calificación",
                        "date": "Fecha",
                        "source_name": "Fuente",
                    }
                    conn = get_connection()
                    inserted = map_and_insert(df_sample_web, sample_web_mapping, "WEB", conn)
                    conn.close()
                st.success(f"Se insertaron {inserted} resenas web de ejemplo.")
            else:
                st.error("No se encontro el archivo de ejemplo: data/web_reviews_sample.csv")

    # ----- Columna derecha: Encuestas Internas -----
    with col_survey:
        st.subheader("Encuestas Internas")

        uploaded_survey = st.file_uploader(
            "Cargar archivo de encuestas",
            type=["csv", "xlsx", "xls"],
            key="upload_survey",
        )

        if uploaded_survey is not None:
            df_survey = load_file(uploaded_survey)
            if not df_survey.empty:
                st.write("Vista previa de los datos:")
                st.dataframe(df_survey.head(10), use_container_width=True)

                st.write("**Mapeo de columnas:**")
                survey_cols = df_survey.columns.tolist()
                survey_mapping = {
                    "text": st.selectbox("Columna de texto (encuestas)", survey_cols, key="survey_text"),
                    "rating": st.selectbox("Columna de calificacion (encuestas)", survey_cols, key="survey_rating"),
                    "date": st.selectbox("Columna de fecha (encuestas)", survey_cols, key="survey_date"),
                    "source_name": st.selectbox("Columna de identificador", survey_cols, key="survey_source"),
                }

                if st.button("Cargar Encuestas", key="btn_load_survey"):
                    with st.spinner("Cargando encuestas..."):
                        conn = get_connection()
                        inserted = map_and_insert(df_survey, survey_mapping, "SURVEY", conn)
                        conn.close()
                    st.success(f"Se insertaron {inserted} encuestas en la base de datos.")

        # Boton para cargar datos de ejemplo (encuestas)
        if st.button("Cargar Datos de Ejemplo (Encuestas)", key="btn_sample_survey"):
            sample_survey_path = "data/internal_surveys_sample.csv"
            if os.path.exists(sample_survey_path):
                with st.spinner("Cargando datos de ejemplo de encuestas..."):
                    df_sample_survey = pd.read_csv(sample_survey_path)
                    sample_survey_mapping = {
                        "text": "Comentario",
                        "rating": "CSAT",
                        "date": "Fecha",
                        "source_name": "ID_Encuesta",
                    }
                    conn = get_connection()
                    inserted = map_and_insert(df_sample_survey, sample_survey_mapping, "SURVEY", conn)
                    conn.close()
                st.success(f"Se insertaron {inserted} encuestas de ejemplo.")
            else:
                st.error("No se encontro el archivo de ejemplo: data/internal_surveys_sample.csv")

    # ----- Estadisticas de la base de datos -----
    st.divider()
    st.subheader("Estado de la Base de Datos")

    conn = get_connection()
    try:
        total_records = pd.read_sql_query("SELECT COUNT(*) as total FROM unified_feedback", conn).iloc[0]["total"]
        pending_df = get_pending_records(conn)
        pending_count = len(pending_df)
        analyzed_count = total_records - pending_count
    except Exception:
        total_records = 0
        pending_count = 0
        analyzed_count = 0
    finally:
        conn.close()

    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.metric("Total de registros", total_records)
    with col_stat2:
        st.metric("Pendientes de analisis", pending_count)
    with col_stat3:
        st.metric("Registros analizados", analyzed_count)


# =====================================================================
# TAB 2: Procesamiento NLP
# =====================================================================
with tab2:
    st.header("Procesamiento NLP")

    conn = get_connection()
    pending_df = get_pending_records(conn)
    conn.close()

    pending_count_nlp = len(pending_df)
    st.info(f"Registros pendientes de analisis: **{pending_count_nlp}**")

    if not api_key:
        st.warning("Ingrese su API Key de OpenAI en la barra lateral para habilitar el procesamiento.")

    if st.button("Analizar Registros Pendientes", key="btn_analyze", disabled=(not api_key)):
        if pending_count_nlp == 0:
            st.info("No hay registros pendientes de analisis.")
        else:
            progress_bar = st.progress(0)
            status_text = st.empty()

            def update_progress(processed, total):
                """Callback para actualizar la barra de progreso."""
                progress = processed / total if total > 0 else 0
                progress_bar.progress(progress)
                status_text.text(f"Procesados {processed} de {total} registros...")

            with st.spinner("Procesando con gpt-4o-mini..."):
                results = process_all_pending(
                    api_key=api_key,
                    db_path=DB_NAME,
                    progress_callback=update_progress,
                )

            progress_bar.progress(1.0)
            status_text.text("Procesamiento completado.")

            st.write("**Resultados del procesamiento:**")
            col_r1, col_r2, col_r3 = st.columns(3)
            with col_r1:
                st.metric("Total procesados", results.get("total", 0))
            with col_r2:
                st.metric("Exitosos", results.get("success", 0))
            with col_r3:
                st.metric("Fallidos", results.get("failed", 0))

            if results.get("failed", 0) == 0 and results.get("total", 0) > 0:
                st.success("Todos los registros fueron procesados exitosamente.")
            elif results.get("failed", 0) > 0:
                st.error(f"Se encontraron {results['failed']} errores durante el procesamiento.")
            else:
                st.info("No habia registros pendientes para procesar.")

    # Mostrar tabla de logs
    st.divider()
    st.subheader("Registro de Actividad (Logs)")

    conn = get_connection()
    logs_df = get_all_logs(conn)
    conn.close()

    if logs_df.empty:
        st.info("No hay registros de actividad todavia.")
    else:
        st.dataframe(logs_df, use_container_width=True)


# =====================================================================
# TAB 3: Dashboard
# =====================================================================
with tab3:
    st.header("Dashboard de Analisis")

    conn = get_connection()
    analysis_df = get_all_feedback_with_analysis(conn)
    conn.close()

    # Filtrar solo registros que tienen analisis completado
    if not analysis_df.empty and "sentiment" in analysis_df.columns:
        analysis_with_results = analysis_df.dropna(subset=["sentiment"])
    else:
        analysis_with_results = pd.DataFrame()

    if analysis_with_results.empty:
        st.info("No hay datos analizados para mostrar. Cargue datos y ejecute el procesamiento NLP primero.")
    else:
        # Cargar encuestas para calcular KPIs
        surveys_path = "data/internal_surveys_sample.csv"
        if os.path.exists(surveys_path):
            surveys_df = pd.read_csv(surveys_path)
        else:
            surveys_df = pd.DataFrame()

        # Calcular KPIs
        kpis = calculate_all_kpis(analysis_with_results, surveys_df)

        # ----- Fila 1: KPI Gauges (ancho completo) -----
        st.subheader("Indicadores Clave de Rendimiento (KPIs)")
        fig_kpis = plot_kpi_gauges(kpis)
        st.plotly_chart(fig_kpis, use_container_width=True)

        # ----- Fila 2: Distribucion de sentimiento y topicos -----
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            fig_sentiment = plot_sentiment_distribution(analysis_with_results)
            st.plotly_chart(fig_sentiment, use_container_width=True)
        with col_d2:
            fig_topic = plot_topic_distribution(analysis_with_results)
            st.plotly_chart(fig_topic, use_container_width=True)

        # ----- Fila 3: Sentimiento por topico y confianza -----
        col_d3, col_d4 = st.columns(2)
        with col_d3:
            fig_sent_topic = plot_sentiment_by_topic(analysis_with_results)
            st.plotly_chart(fig_sent_topic, use_container_width=True)
        with col_d4:
            fig_confidence = plot_confidence_distribution(analysis_with_results)
            st.plotly_chart(fig_confidence, use_container_width=True)

        # ----- Fila 4: Evolucion temporal (ancho completo) -----
        st.subheader("Evolucion Temporal")
        fig_temporal = plot_temporal_evolution(analysis_with_results)
        st.plotly_chart(fig_temporal, use_container_width=True)

        # ----- Fila 5: Analisis de brechas e insights -----
        st.subheader("Analisis de Brechas (Web vs. Encuestas)")
        gap_data = get_gap_analysis(analysis_with_results)
        fig_gap = plot_gap_analysis(gap_data)
        st.plotly_chart(fig_gap, use_container_width=True)

        # Insights
        insights = generate_insights(kpis, gap_data)
        st.subheader("Insights Automaticos")
        for insight in insights:
            st.info(insight)

        # ----- Fila 6: Vistas especificas WEB vs SURVEY -----
        st.subheader("Comparacion por Fuente")
        col_w, col_s = st.columns(2)
        with col_w:
            st.write("**Sentimiento - Resenas Web**")
            fig_web_sent = plot_sentiment_distribution(analysis_with_results, source_type="WEB")
            st.plotly_chart(fig_web_sent, use_container_width=True)
        with col_s:
            st.write("**Sentimiento - Encuestas Internas**")
            fig_survey_sent = plot_sentiment_distribution(analysis_with_results, source_type="SURVEY")
            st.plotly_chart(fig_survey_sent, use_container_width=True)


# =====================================================================
# TAB 4: Exportacion
# =====================================================================
with tab4:
    st.header("Exportacion de Informe PDF")

    conn = get_connection()
    analysis_df_export = get_all_feedback_with_analysis(conn)
    conn.close()

    # Filtrar registros con analisis
    if not analysis_df_export.empty and "sentiment" in analysis_df_export.columns:
        analysis_export_ready = analysis_df_export.dropna(subset=["sentiment"])
    else:
        analysis_export_ready = pd.DataFrame()

    if analysis_export_ready.empty:
        st.warning("No hay datos analizados para exportar. Cargue datos y ejecute el procesamiento NLP primero.")
    else:
        st.write("Se generara un informe PDF con el analisis completo del feedback hotelero.")

        # Vista previa de datos
        st.subheader("Vista previa de los datos analizados")
        st.dataframe(analysis_export_ready.head(20), use_container_width=True)

        st.write(f"**Total de registros analizados:** {len(analysis_export_ready)}")

        # Nombre del hotel para el informe
        pdf_hotel_name = st.text_input(
            "Nombre del hotel para el informe",
            value=hotel_name,
            key="pdf_hotel_name",
        )

        if st.button("Generar Informe PDF", key="btn_generate_pdf"):
            with st.spinner("Generando informe PDF..."):
                # Cargar encuestas
                surveys_path = "data/internal_surveys_sample.csv"
                if os.path.exists(surveys_path):
                    surveys_df_pdf = pd.read_csv(surveys_path)
                else:
                    surveys_df_pdf = None

                # Calcular KPIs, brechas e insights
                kpis_pdf = calculate_all_kpis(
                    analysis_export_ready,
                    surveys_df_pdf if surveys_df_pdf is not None else pd.DataFrame(),
                )
                gap_data_pdf = get_gap_analysis(analysis_export_ready)
                insights_pdf = generate_insights(kpis_pdf, gap_data_pdf)

                # Generar PDF
                pdf_bytes = generate_pdf(
                    hotel_name=pdf_hotel_name,
                    analysis_df=analysis_export_ready,
                    kpis=kpis_pdf,
                    gap_data=gap_data_pdf,
                    insights=insights_pdf,
                    surveys_df=surveys_df_pdf,
                )

            # Nombre del archivo con fecha
            fecha_str = datetime.now().strftime("%Y%m%d")
            filename = f"informe_hotel_{pdf_hotel_name.replace(' ', '_')}_{fecha_str}.pdf"

            st.success("Informe PDF generado exitosamente.")

            st.download_button(
                label="Descargar Informe PDF",
                data=pdf_bytes,
                file_name=filename,
                mime="application/pdf",
                key="btn_download_pdf",
            )
