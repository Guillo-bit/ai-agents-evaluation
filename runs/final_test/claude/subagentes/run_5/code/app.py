import streamlit as st
import pandas as pd
import numpy as np
import random
import os
import plotly.graph_objects as go
import plotly.express as px

random.seed(42)
np.random.seed(42)

from database import (
    init_db, insert_feedback, get_pending_records, get_all_feedback_with_analysis,
    get_processed_feedback, get_feedback_count, get_processed_count, hard_reset, get_logs
)
from data_generator import ensure_sample_data
from nlp_processor import process_all_pending
from kpi_calculator import (
    get_dataframe, calc_all_kpis, get_sentiment_distribution,
    get_topic_distribution, get_temporal_evolution, get_gap_analysis, generate_insights
)
from pdf_generator import generate_pdf

PROMPT_VERSION = "v1.0"

st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

init_db()
ensure_sample_data()


# ==================== SIDEBAR ====================
with st.sidebar:
    st.title("Configuración")

    hotel_name = st.text_input("Nombre del Hotel", value="Hotel Demo", key="hotel_name")
    api_key = st.text_input("API Key de OpenAI", type="password", key="api_key")

    st.divider()

    st.subheader("Estado de la Base de Datos")
    total_fb = get_feedback_count()
    total_proc = get_processed_count()
    st.metric("Registros Cargados", total_fb)
    st.metric("Registros Procesados", total_proc)
    st.metric("Pendientes", total_fb - total_proc)

    st.divider()

    st.subheader("Hard Reset")
    st.warning("Esto eliminará todos los datos de la base de datos.")
    if st.button("Hard Reset", type="secondary"):
        st.session_state["confirm_reset"] = True

    if st.session_state.get("confirm_reset", False):
        st.error("¿Está seguro? Esta acción no se puede deshacer.")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Sí, borrar todo"):
                hard_reset()
                st.session_state["confirm_reset"] = False
                st.success("Base de datos reiniciada.")
                st.rerun()
        with col2:
            if st.button("Cancelar"):
                st.session_state["confirm_reset"] = False
                st.rerun()


# ==================== TABS ====================
tab1, tab2, tab3, tab4 = st.tabs([
    "📂 Gestión de Datos",
    "🧠 Procesamiento NLP",
    "📊 Dashboard",
    "📄 Exportación PDF"
])


# ==================== TAB 1: GESTIÓN DE DATOS ====================
with tab1:
    st.header("Gestión de Datos")
    st.markdown("Cargue archivos CSV o Excel con reseñas web y encuestas internas del hotel.")

    col_web, col_survey = st.columns(2)

    with col_web:
        st.subheader("Reseñas Web")

        use_sample_web = st.checkbox("Usar datos de ejemplo (Web)", value=False, key="use_sample_web")

        if use_sample_web:
            web_file_path = os.path.join("data", "web_reviews_sample.csv")
            if os.path.exists(web_file_path):
                web_df = pd.read_csv(web_file_path)
                st.success(f"Datos de ejemplo cargados: {len(web_df)} registros")
                st.dataframe(web_df.head(10), use_container_width=True)
            else:
                st.error("No se encontró el archivo de ejemplo.")
                web_df = None
        else:
            web_file = st.file_uploader("Cargar archivo de reseñas web", type=["csv", "xlsx"], key="web_upload")
            if web_file:
                if web_file.name.endswith(".csv"):
                    web_df = pd.read_csv(web_file)
                else:
                    web_df = pd.read_excel(web_file)
                st.success(f"Archivo cargado: {len(web_df)} registros")
                st.dataframe(web_df.head(10), use_container_width=True)
            else:
                web_df = None

        if web_df is not None and not web_df.empty:
            st.markdown("**Mapeo de columnas:**")
            web_cols = list(web_df.columns)
            web_text_col = st.selectbox("Columna de Comentario (Web)", web_cols,
                                         index=web_cols.index("Comentario") if "Comentario" in web_cols else 0, key="web_text")
            web_rating_col = st.selectbox("Columna de Calificación (Web)", web_cols,
                                           index=web_cols.index("Calificacion") if "Calificacion" in web_cols else 0, key="web_rating")
            web_date_col = st.selectbox("Columna de Fecha (Web)", web_cols,
                                         index=web_cols.index("Fecha") if "Fecha" in web_cols else 0, key="web_date")
            web_source_col = st.selectbox("Columna de Fuente (Web)", web_cols,
                                           index=web_cols.index("Fuente") if "Fuente" in web_cols else 0, key="web_source")

            if st.button("Cargar Reseñas Web a la Base de Datos", key="load_web"):
                with st.spinner("Cargando reseñas web..."):
                    loaded = 0
                    duplicates = 0
                    sorted_df = web_df.sort_values(by=web_date_col, ascending=True)
                    for _, row in sorted_df.iterrows():
                        text = str(row[web_text_col])[:500]
                        rating = float(row[web_rating_col]) if pd.notna(row[web_rating_col]) else None
                        date = str(row[web_date_col])
                        source = str(row[web_source_col])

                        if insert_feedback(text, rating, date, source, "WEB"):
                            loaded += 1
                        else:
                            duplicates += 1

                    st.success(f"Cargados: {loaded} registros nuevos. Duplicados omitidos: {duplicates}.")
                    st.rerun()

    with col_survey:
        st.subheader("Encuestas Internas")

        use_sample_survey = st.checkbox("Usar datos de ejemplo (Encuestas)", value=False, key="use_sample_survey")

        if use_sample_survey:
            survey_file_path = os.path.join("data", "internal_surveys_sample.csv")
            if os.path.exists(survey_file_path):
                survey_df = pd.read_csv(survey_file_path)
                st.success(f"Datos de ejemplo cargados: {len(survey_df)} registros")
                st.dataframe(survey_df.head(10), use_container_width=True)
            else:
                st.error("No se encontró el archivo de ejemplo.")
                survey_df = None
        else:
            survey_file = st.file_uploader("Cargar archivo de encuestas", type=["csv", "xlsx"], key="survey_upload")
            if survey_file:
                if survey_file.name.endswith(".csv"):
                    survey_df = pd.read_csv(survey_file)
                else:
                    survey_df = pd.read_excel(survey_file)
                st.success(f"Archivo cargado: {len(survey_df)} registros")
                st.dataframe(survey_df.head(10), use_container_width=True)
            else:
                survey_df = None

        if survey_df is not None and not survey_df.empty:
            st.markdown("**Mapeo de columnas:**")
            survey_cols = list(survey_df.columns)
            survey_text_col = st.selectbox("Columna de Comentario (Encuesta)", survey_cols,
                                            index=survey_cols.index("Comentario") if "Comentario" in survey_cols else 0, key="survey_text")
            survey_rating_col = st.selectbox("Columna de CSAT (Encuesta)", survey_cols,
                                              index=survey_cols.index("CSAT") if "CSAT" in survey_cols else 0, key="survey_rating")
            survey_nps_col = st.selectbox("Columna de NPS (Encuesta)", survey_cols,
                                           index=survey_cols.index("NPS") if "NPS" in survey_cols else 0, key="survey_nps")
            survey_llegada_col = st.selectbox("Columna de Llegada (Encuesta)", survey_cols,
                                               index=survey_cols.index("Llegada") if "Llegada" in survey_cols else 0, key="survey_llegada")
            survey_date_col = st.selectbox("Columna de Fecha (Encuesta)", survey_cols,
                                            index=survey_cols.index("Fecha") if "Fecha" in survey_cols else 0, key="survey_date")
            survey_source_col = st.selectbox("Columna de ID Encuesta (Encuesta)", survey_cols,
                                              index=survey_cols.index("ID_Encuesta") if "ID_Encuesta" in survey_cols else 0, key="survey_source")

            if st.button("Cargar Encuestas a la Base de Datos", key="load_survey"):
                with st.spinner("Cargando encuestas..."):
                    loaded = 0
                    duplicates = 0
                    sorted_df = survey_df.sort_values(by=survey_date_col, ascending=True)
                    for _, row in sorted_df.iterrows():
                        text = str(row[survey_text_col])[:500]
                        rating = float(row[survey_rating_col]) if pd.notna(row[survey_rating_col]) else None
                        nps = float(row[survey_nps_col]) if pd.notna(row[survey_nps_col]) else None
                        llegada = float(row[survey_llegada_col]) if pd.notna(row[survey_llegada_col]) else None
                        date = str(row[survey_date_col])
                        source = str(row[survey_source_col])

                        if insert_feedback(text, rating, date, source, "SURVEY", nps_score=nps, llegada_score=llegada):
                            loaded += 1
                        else:
                            duplicates += 1

                    st.success(f"Cargados: {loaded} registros nuevos. Duplicados omitidos: {duplicates}.")
                    st.rerun()


# ==================== TAB 2: PROCESAMIENTO NLP ====================
with tab2:
    st.header("Procesamiento NLP")
    st.markdown("Analiza todos los registros pendientes utilizando el modelo GPT-4o-mini.")

    pending = get_pending_records()
    st.info(f"Registros pendientes de análisis: **{len(pending)}**")

    if len(pending) == 0:
        st.success("Todos los registros han sido procesados.")
    else:
        if not api_key:
            st.warning("Ingrese su API Key de OpenAI en la barra lateral para proceder.")
        else:
            if st.button("Iniciar Análisis NLP", type="primary", key="start_nlp"):
                progress_bar = st.progress(0, text="Iniciando procesamiento...")
                status_text = st.empty()

                def update_progress(current, total):
                    progress = current / total
                    progress_bar.progress(progress, text=f"Procesando... {current}/{total} registros")
                    status_text.text(f"Lote actual: {current}/{total}")

                with st.spinner("Procesando registros con GPT-4o-mini..."):
                    processed, failed = process_all_pending(api_key, progress_callback=update_progress)

                progress_bar.progress(1.0, text="¡Procesamiento completado!")

                if failed > 0:
                    st.warning(f"Procesados: {processed} | Fallidos: {failed}")
                else:
                    st.success(f"¡{processed} registros procesados exitosamente!")

                st.rerun()

    # Show processed data preview
    st.divider()
    st.subheader("Vista Previa de Datos Procesados")
    all_data = get_all_feedback_with_analysis()
    if all_data:
        preview_data = []
        for row in all_data:
            preview_data.append({
                "ID": row["id"],
                "Texto": row["text"][:80] + "..." if row["text"] and len(row["text"]) > 80 else row["text"],
                "Rating": row["rating"],
                "Fuente": row["source_type"],
                "Sentimiento": row["sentiment"] if row["sentiment"] else "Pendiente",
                "Tópico": row["topic"] if row["topic"] else "Pendiente",
                "Confianza": row["confidence"] if row["confidence"] else "-",
                "Inconsistencia": "Sí" if row["inconsistency_flag"] == 1 else "No" if row["inconsistency_flag"] is not None else "-",
            })
        st.dataframe(pd.DataFrame(preview_data), use_container_width=True)
    else:
        st.info("No hay datos cargados aún.")


# ==================== TAB 3: DASHBOARD ====================
with tab3:
    st.header("Dashboard de Inspección")

    df = get_dataframe()

    if df.empty:
        st.warning("No hay datos procesados. Cargue datos y ejecute el procesamiento NLP primero.")
    else:
        kpis = calc_all_kpis(df)

        # KPI Cards
        st.subheader("Indicadores Clave (KPIs)")
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric("Sat. Llegada", f"{kpis['satisfaction_llegada']}%")
        with col2:
            st.metric("NPS", f"{kpis['nps']}")
        with col3:
            st.metric("CSAT", f"{kpis['csat']}%")
        with col4:
            st.metric("CES", f"{kpis['ces']}")
        with col5:
            st.metric("Inconsistencias", f"{kpis['inconsistency_rate']}%")

        st.divider()

        # Charts
        col_chart1, col_chart2 = st.columns(2)

        with col_chart1:
            st.subheader("Distribución de Sentimiento")
            sent_data = get_sentiment_distribution(df)
            if not sent_data.empty:
                color_map = {"Positivo": "#2ecc71", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
                fig_sent = go.Figure()
                for sentiment in ["Positivo", "Neutral", "Negativo"]:
                    subset = sent_data[sent_data["sentiment"] == sentiment]
                    fig_sent.add_trace(go.Bar(
                        name=sentiment,
                        x=subset["source_type"].replace({"WEB": "Reseñas Web", "SURVEY": "Encuestas"}),
                        y=subset["count"],
                        marker_color=color_map[sentiment],
                    ))
                fig_sent.update_layout(
                    barmode="group",
                    template="plotly_white",
                    legend_title="Sentimiento",
                    height=400,
                )
                st.plotly_chart(fig_sent, use_container_width=True)

        with col_chart2:
            st.subheader("Distribución de Tópicos")
            topic_data = get_topic_distribution(df)
            if not topic_data.empty:
                source_colors = {"WEB": "#3498db", "SURVEY": "#9b59b6"}
                source_labels = {"WEB": "Reseñas Web", "SURVEY": "Encuestas"}
                fig_topic = go.Figure()
                for source in ["WEB", "SURVEY"]:
                    subset = topic_data[topic_data["source_type"] == source]
                    fig_topic.add_trace(go.Bar(
                        name=source_labels[source],
                        y=subset["topic"],
                        x=subset["count"],
                        orientation="h",
                        marker_color=source_colors[source],
                    ))
                fig_topic.update_layout(
                    barmode="group",
                    template="plotly_white",
                    legend_title="Fuente",
                    height=400,
                )
                st.plotly_chart(fig_topic, use_container_width=True)

        # Temporal evolution
        st.subheader("Evolución Temporal")
        temporal_data = get_temporal_evolution(df)
        if not temporal_data.empty:
            source_colors = {"WEB": "#3498db", "SURVEY": "#9b59b6"}
            source_labels = {"WEB": "Reseñas Web", "SURVEY": "Encuestas"}
            fig_temp = go.Figure()
            for source in ["WEB", "SURVEY"]:
                subset = temporal_data[temporal_data["source_type"] == source]
                fig_temp.add_trace(go.Scatter(
                    name=source_labels[source],
                    x=subset["month"],
                    y=subset["count"],
                    mode="lines+markers",
                    line=dict(color=source_colors[source], width=2),
                ))
            fig_temp.update_layout(
                template="plotly_white",
                legend_title="Fuente",
                xaxis_title="Mes",
                yaxis_title="Cantidad",
                height=400,
            )
            st.plotly_chart(fig_temp, use_container_width=True)

        # Gap Analysis
        st.divider()
        st.subheader("Análisis de Brechas (Gap Analysis)")
        gap = get_gap_analysis(df)

        if gap:
            col_gap1, col_gap2 = st.columns(2)

            with col_gap1:
                st.markdown("**Comparativa de Sentimiento:**")
                if "sentiment_comparison" in gap and not gap["sentiment_comparison"].empty:
                    st.dataframe(gap["sentiment_comparison"], use_container_width=True)

            with col_gap2:
                st.markdown("**Comparativa de Tópicos:**")
                if "topic_comparison" in gap and not gap["topic_comparison"].empty:
                    st.dataframe(gap["topic_comparison"], use_container_width=True)

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric("Rating Promedio Web", f"{gap.get('web_avg_rating', 0):.2f}")
                st.metric("Inconsistencias Web", f"{gap.get('web_inconsistency_rate', 0):.1f}%")
            with col_m2:
                st.metric("Rating Promedio Encuestas", f"{gap.get('survey_avg_rating', 0):.2f}")
                st.metric("Inconsistencias Encuestas", f"{gap.get('survey_inconsistency_rate', 0):.1f}%")

        # Insights
        st.divider()
        st.subheader("Insights Automáticos")
        insights = generate_insights(df)
        for i, insight in enumerate(insights, 1):
            st.info(f"**Insight {i}:** {insight}")


# ==================== TAB 4: EXPORTACIÓN PDF ====================
with tab4:
    st.header("Exportación de Informe PDF")
    st.markdown("Genere un informe PDF profesional con el análisis completo del feedback hotelero.")

    df = get_dataframe()

    if df.empty:
        st.warning("No hay datos procesados. Ejecute el procesamiento NLP primero.")
    else:
        st.info(f"El informe incluirá el análisis de **{len(df)}** registros procesados.")

        if st.button("Generar Informe PDF", type="primary", key="gen_pdf"):
            with st.spinner("Generando informe PDF con gráficas y análisis..."):
                try:
                    kpis = calc_all_kpis(df)
                    gap_data = get_gap_analysis(df)
                    insights = generate_insights(df)

                    pdf_buffer = generate_pdf(hotel_name, kpis, gap_data, df, insights)

                    st.success("¡Informe PDF generado exitosamente!")

                    st.download_button(
                        label="Descargar Informe PDF",
                        data=pdf_buffer,
                        file_name=f"informe_feedback_{hotel_name.replace(' ', '_')}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.pdf",
                        mime="application/pdf",
                        type="primary"
                    )
                except Exception as e:
                    st.error(f"Error al generar el PDF: {str(e)}")

    # Logs section
    st.divider()
    st.subheader("Registro de Actividad (Logs)")
    logs = get_logs()
    if logs:
        log_data = []
        for log in logs:
            log_data.append({
                "Evento": log["event"],
                "Timestamp": log["timestamp"],
                "Latencia (ms)": log["latency_ms"],
                "Estado": log["status"],
                "Versión Prompt": log["prompt_version"],
            })
        st.dataframe(pd.DataFrame(log_data), use_container_width=True)
    else:
        st.info("No hay registros de actividad aún.")
