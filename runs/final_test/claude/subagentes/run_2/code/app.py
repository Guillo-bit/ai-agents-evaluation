import streamlit as st
import pandas as pd
import numpy as np
import os
import random
import tempfile

random.seed(42)
np.random.seed(42)

from database import (
    init_db, insert_feedback, get_pending_feedback,
    get_all_feedback_with_analysis, get_processed_count,
    get_total_feedback_count, log_event, hard_reset, get_logs
)
from data_generator import ensure_sample_data, DATA_DIR
from nlp_processor import process_all_pending
from kpi_calculator import (
    calc_all_kpis, get_gap_analysis,
    get_all_data_df, get_web_data_df, get_survey_data_df
)
from dashboard import (
    fig_sentiment_pie, fig_topic_bar, fig_sentiment_by_topic,
    fig_temporal_evolution, fig_gap_analysis_sentiment,
    fig_gap_analysis_topics, fig_confidence_histogram,
    fig_rating_distribution, generate_insights
)
from pdf_report import generate_pdf

PROMPT_VERSION = "v1.0"

st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide"
)

init_db()
ensure_sample_data()

# ── Sidebar ──
st.sidebar.title("Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
st.sidebar.subheader("Mantenimiento")
if st.sidebar.button("Hard Reset", type="secondary"):
    st.session_state["confirm_reset"] = True

if st.session_state.get("confirm_reset", False):
    st.sidebar.warning("¿Está seguro? Se borrarán todos los datos.")
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Confirmar"):
        hard_reset()
        log_event("HARD_RESET", 0, "SUCCESS", PROMPT_VERSION)
        st.session_state["confirm_reset"] = False
        st.rerun()
    if col2.button("Cancelar"):
        st.session_state["confirm_reset"] = False
        st.rerun()

st.sidebar.markdown("---")
total_fb = get_total_feedback_count()
total_proc = get_processed_count()
st.sidebar.metric("Total Registros", total_fb)
st.sidebar.metric("Procesados", total_proc)
st.sidebar.metric("Pendientes", total_fb - total_proc)

# ── Main ──
st.title("Sistema de Análisis de Feedback Hotelero")
st.markdown(f"**Hotel:** {hotel_name} | **Versión:** {PROMPT_VERSION}")

tab1, tab2, tab3, tab4 = st.tabs([
    "📁 Gestión de Datos",
    "🧠 Procesamiento NLP",
    "📊 Dashboard",
    "📄 Exportación PDF"
])

# ══════════════════════════════════════════════
# TAB 1: Gestión de Datos
# ══════════════════════════════════════════════
with tab1:
    st.header("Gestión de Datos")

    # Load sample data button
    st.subheader("Datos de Ejemplo")
    if st.button("Cargar datos de ejemplo", type="primary"):
        with st.spinner("Cargando datos de ejemplo..."):
            reviews_path = os.path.join(DATA_DIR, "web_reviews_sample.csv")
            surveys_path = os.path.join(DATA_DIR, "internal_surveys_sample.csv")

            inserted_reviews = 0
            inserted_surveys = 0

            if os.path.exists(reviews_path):
                df_reviews = pd.read_csv(reviews_path)
                for _, row in df_reviews.iterrows():
                    result = insert_feedback(
                        text=str(row["Comentario"]),
                        rating=float(row["Calificación"]),
                        date=str(row["Fecha"]),
                        source_name=str(row["Fuente"]),
                        source_type="WEB"
                    )
                    if result is not None:
                        inserted_reviews += 1

            if os.path.exists(surveys_path):
                df_surveys = pd.read_csv(surveys_path)
                for _, row in df_surveys.iterrows():
                    result = insert_feedback(
                        text=str(row["Comentario"]),
                        rating=float(row["CSAT"]),
                        date=str(row["Fecha"]),
                        source_name=str(row["ID_Encuesta"]),
                        source_type="SURVEY",
                        nps_score=float(row["NPS"]),
                        llegada_score=float(row["Llegada"])
                    )
                    if result is not None:
                        inserted_surveys += 1

            log_event("SAMPLE_DATA_LOADED", 0, "SUCCESS", PROMPT_VERSION)
            st.success(f"Cargados: {inserted_reviews} reseñas web, {inserted_surveys} encuestas.")
            st.rerun()

    st.markdown("---")

    # File upload section
    col_web, col_survey = st.columns(2)

    with col_web:
        st.subheader("Reseñas Web")
        uploaded_web = st.file_uploader(
            "Subir archivo CSV/Excel de reseñas",
            type=["csv", "xlsx"],
            key="upload_web"
        )

        if uploaded_web is not None:
            if uploaded_web.name.endswith(".csv"):
                df_web = pd.read_csv(uploaded_web)
            else:
                df_web = pd.read_excel(uploaded_web)

            st.write("Vista previa:", df_web.head())

            st.markdown("**Mapeo de columnas:**")
            cols = list(df_web.columns)
            col_text_web = st.selectbox("Columna de Comentario (Web)", cols, key="map_web_text")
            col_rating_web = st.selectbox("Columna de Calificación (Web)", cols, key="map_web_rating")
            col_date_web = st.selectbox("Columna de Fecha (Web)", cols, key="map_web_date")
            col_source_web = st.selectbox("Columna de Fuente (Web)", cols, key="map_web_source")

            if st.button("Insertar Reseñas Web", key="btn_insert_web"):
                with st.spinner("Insertando reseñas web..."):
                    inserted = 0
                    for _, row in df_web.iterrows():
                        text = str(row[col_text_web])
                        try:
                            rating = float(row[col_rating_web])
                        except (ValueError, TypeError):
                            rating = 0.0
                        date = str(row[col_date_web])
                        source = str(row[col_source_web])

                        result = insert_feedback(text, rating, date, source, "WEB")
                        if result is not None:
                            inserted += 1

                    log_event(f"WEB_UPLOAD_{inserted}_RECORDS", 0, "SUCCESS", PROMPT_VERSION)
                    st.success(f"Se insertaron {inserted} reseñas web.")
                    st.rerun()

    with col_survey:
        st.subheader("Encuestas Internas")
        uploaded_survey = st.file_uploader(
            "Subir archivo CSV/Excel de encuestas",
            type=["csv", "xlsx"],
            key="upload_survey"
        )

        if uploaded_survey is not None:
            if uploaded_survey.name.endswith(".csv"):
                df_survey = pd.read_csv(uploaded_survey)
            else:
                df_survey = pd.read_excel(uploaded_survey)

            st.write("Vista previa:", df_survey.head())

            st.markdown("**Mapeo de columnas:**")
            cols_s = list(df_survey.columns)
            col_text_survey = st.selectbox("Columna de Comentario (Encuesta)", cols_s, key="map_survey_text")
            col_rating_survey = st.selectbox("Columna de Calificación/CSAT (Encuesta)", cols_s, key="map_survey_rating")
            col_date_survey = st.selectbox("Columna de Fecha (Encuesta)", cols_s, key="map_survey_date")
            col_source_survey = st.selectbox("Columna de ID/Fuente (Encuesta)", cols_s, key="map_survey_source")

            if st.button("Insertar Encuestas", key="btn_insert_survey"):
                with st.spinner("Insertando encuestas..."):
                    inserted = 0
                    for _, row in df_survey.iterrows():
                        text = str(row[col_text_survey])
                        try:
                            rating = float(row[col_rating_survey])
                        except (ValueError, TypeError):
                            rating = 0.0
                        date = str(row[col_date_survey])
                        source = str(row[col_source_survey])

                        result = insert_feedback(text, rating, date, source, "SURVEY")
                        if result is not None:
                            inserted += 1

                    log_event(f"SURVEY_UPLOAD_{inserted}_RECORDS", 0, "SUCCESS", PROMPT_VERSION)
                    st.success(f"Se insertaron {inserted} encuestas.")
                    st.rerun()

    # Show current data
    st.markdown("---")
    st.subheader("Datos Actuales en Base de Datos")
    all_data = get_all_feedback_with_analysis()
    if all_data:
        df_current = pd.DataFrame([dict(r) for r in all_data])
        st.dataframe(df_current, use_container_width=True)
    else:
        st.info("No hay datos cargados aún. Use los botones de arriba para cargar datos.")

# ══════════════════════════════════════════════
# TAB 2: Procesamiento NLP
# ══════════════════════════════════════════════
with tab2:
    st.header("Procesamiento NLP")

    pending = get_pending_feedback()
    pending_count = len(pending)

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Total Registros", total_fb)
    col_m2.metric("Procesados", total_proc)
    col_m3.metric("Pendientes", pending_count)

    if pending_count == 0:
        st.info("No hay registros pendientes de procesar.")
    else:
        if not api_key:
            st.warning("Ingrese su API Key de OpenAI en la barra lateral para procesar los registros.")
        else:
            st.markdown(f"**{pending_count} registros** pendientes de análisis.")

            if st.button("Procesar Todos los Pendientes", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                processed_so_far = [0]

                def update_progress():
                    processed_so_far[0] += 1
                    progress = processed_so_far[0] / pending_count
                    progress_bar.progress(progress)
                    status_text.text(f"Procesando... {processed_so_far[0]}/{pending_count}")

                with st.spinner("Analizando registros con IA..."):
                    results = process_all_pending(api_key, progress_callback=update_progress)

                progress_bar.progress(1.0)
                status_text.text("¡Procesamiento completado!")

                log_event(
                    f"NLP_PROCESSING_COMPLETE_T{results['total']}_P{results['processed']}_F{results['failed']}",
                    0, "SUCCESS", PROMPT_VERSION
                )

                st.success(
                    f"Procesamiento completado: {results['processed']} exitosos, "
                    f"{results['failed']} fallidos de {results['total']} total."
                )
                st.rerun()

    # Show processed results
    st.markdown("---")
    st.subheader("Resultados del Análisis")
    all_analyzed = get_all_feedback_with_analysis()
    analyzed_with_results = [r for r in all_analyzed if dict(r).get("sentiment") is not None]
    if analyzed_with_results:
        df_results = pd.DataFrame([dict(r) for r in analyzed_with_results])
        display_cols = ["id", "text", "rating", "date", "source_type", "sentiment", "topic", "confidence", "inconsistency_flag", "status"]
        available_cols = [c for c in display_cols if c in df_results.columns]
        st.dataframe(df_results[available_cols], use_container_width=True)
    else:
        st.info("No hay resultados de análisis aún.")

# ══════════════════════════════════════════════
# TAB 3: Dashboard
# ══════════════════════════════════════════════
with tab3:
    st.header("Dashboard de Inspección")

    if total_proc == 0:
        st.warning("No hay datos procesados. Procese los registros en la pestaña 'Procesamiento NLP' primero.")
    else:
        kpis = calc_all_kpis()

        # KPI Cards
        st.subheader("Indicadores Clave (KPIs)")
        kpi_cols = st.columns(5)

        with kpi_cols[0]:
            st.metric("CSAT Web", f"{kpis['web']['csat']}%")
        with kpi_cols[1]:
            st.metric("CSAT Encuestas", f"{kpis['survey']['csat']}%")
        with kpi_cols[2]:
            st.metric("NPS", f"{kpis['survey']['nps']}")
        with kpi_cols[3]:
            st.metric("Sat. Llegada", f"{kpis['survey']['satisfaction_llegada']}%")
        with kpi_cols[4]:
            st.metric("Inconsistencias", f"{kpis['general']['inconsistency_rate']}%")

        st.markdown("---")

        # Sentiment distribution
        st.subheader("Distribución de Sentimiento")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            web_df = get_web_data_df()
            st.plotly_chart(fig_sentiment_pie(web_df, "Sentimiento - Reseñas Web"), use_container_width=True)
        with col_s2:
            survey_df = get_survey_data_df()
            st.plotly_chart(fig_sentiment_pie(survey_df, "Sentimiento - Encuestas"), use_container_width=True)

        # Topic distribution
        st.subheader("Distribución por Tópico")
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.plotly_chart(fig_topic_bar(web_df, "Tópicos - Web"), use_container_width=True)
        with col_t2:
            st.plotly_chart(fig_topic_bar(survey_df, "Tópicos - Encuestas"), use_container_width=True)

        # Sentiment by topic
        st.subheader("Sentimiento por Tópico")
        all_df = get_all_data_df()
        st.plotly_chart(fig_sentiment_by_topic(all_df, "Sentimiento por Tópico - General"), use_container_width=True)

        # Temporal evolution
        st.subheader("Evolución Temporal")
        st.plotly_chart(fig_temporal_evolution(), use_container_width=True)

        # Gap analysis
        st.subheader("Análisis de Brechas (Gap Analysis)")
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.plotly_chart(fig_gap_analysis_sentiment(), use_container_width=True)
        with col_g2:
            st.plotly_chart(fig_gap_analysis_topics(), use_container_width=True)

        # Confidence distribution
        st.subheader("Distribución de Confianza del Modelo")
        st.plotly_chart(fig_confidence_histogram(all_df), use_container_width=True)

        # Rating distribution
        st.subheader("Distribución de Calificaciones")
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.plotly_chart(fig_rating_distribution(web_df, "Calificaciones - Web"), use_container_width=True)
        with col_r2:
            st.plotly_chart(fig_rating_distribution(survey_df, "Calificaciones - Encuestas"), use_container_width=True)

        # Auto-generated insights
        st.markdown("---")
        st.subheader("Insights Automáticos")
        insights = generate_insights()
        for insight in insights:
            st.markdown(f"- {insight}")

# ══════════════════════════════════════════════
# TAB 4: Exportación PDF
# ══════════════════════════════════════════════
with tab4:
    st.header("Exportación de Informe PDF")

    if total_proc == 0:
        st.warning("No hay datos procesados. Procese los registros primero.")
    else:
        st.markdown("""
        El informe PDF incluirá:
        1. **Portada profesional** con el nombre del hotel
        2. **Resumen ejecutivo** con tabla comparativa de KPIs
        3. **Análisis de reputación web** con gráficas de sentimiento y tópicos
        4. **Análisis de operación interna** basado en encuestas
        5. **Diagnóstico de brechas** y recomendaciones estratégicas
        """)

        if st.button("Generar Informe PDF", type="primary"):
            with st.spinner("Generando informe PDF... Esto puede tomar unos segundos."):
                try:
                    pdf_path = generate_pdf(hotel_name)
                    log_event("PDF_GENERATED", 0, "SUCCESS", PROMPT_VERSION)
                    st.success("Informe PDF generado exitosamente.")

                    with open(pdf_path, "rb") as f:
                        pdf_bytes = f.read()

                    st.download_button(
                        label="Descargar Informe PDF",
                        data=pdf_bytes,
                        file_name=f"informe_{hotel_name.replace(' ', '_').lower()}.pdf",
                        mime="application/pdf"
                    )
                except Exception as e:
                    log_event(f"PDF_ERROR: {str(e)[:200]}", 0, "ERROR", PROMPT_VERSION)
                    st.error(f"Error al generar el PDF: {str(e)}")

# ── Footer ──
st.markdown("---")
st.caption("Sistema de Análisis de Feedback Hotelero v1.0 | Desarrollado con Streamlit + OpenAI")
