"""Aplicación principal Streamlit — Sistema de Análisis de Feedback Hotelero."""

import random
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

random.seed(42)
np.random.seed(42)

import database as db
import sample_data
import nlp_engine
import kpis
import pdf_report

PROMPT_VERSION = "v1.0"

# ---------------------------------------------------------------------------
# Inicialización
# ---------------------------------------------------------------------------
db.init_db()
sample_data.ensure_sample_data()

st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuración")
    hotel_name = st.text_input("Nombre del Hotel", value="Hotel Demo")
    api_key = st.text_input("API Key de OpenAI", type="password")
    st.divider()
    st.subheader("Mantenimiento")
    if st.button("Hard Reset", type="secondary"):
        st.session_state["confirm_reset"] = True

    if st.session_state.get("confirm_reset"):
        st.warning("¿Está seguro? Se borrarán todos los datos procesados.")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Confirmar"):
                db.hard_reset()
                st.session_state["confirm_reset"] = False
                st.success("Base de datos reiniciada.")
                st.rerun()
        with col2:
            if st.button("Cancelar"):
                st.session_state["confirm_reset"] = False
                st.rerun()

# ---------------------------------------------------------------------------
# Pestañas
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📁 Gestión de Datos",
    "🧠 Procesamiento NLP",
    "📊 Dashboard",
    "📄 Exportación PDF",
])

# ======================== TAB 1: Gestión de Datos ==========================
with tab1:
    st.header("Gestión de Datos")
    st.markdown("Cargue reseñas web y/o encuestas internas desde archivos CSV o Excel.")

    col_web, col_survey = st.columns(2)

    # --- Reseñas Web ---
    with col_web:
        st.subheader("Reseñas Web")

        use_sample_web = st.checkbox("Usar datos de ejemplo (Web)", value=False)

        if use_sample_web:
            web_df = pd.read_csv(sample_data.WEB_REVIEWS_PATH)
            st.dataframe(web_df, use_container_width=True, height=300)
        else:
            web_file = st.file_uploader("Subir archivo CSV/Excel de reseñas", type=["csv", "xlsx"], key="web_upload")
            web_df = None
            if web_file:
                if web_file.name.endswith(".csv"):
                    web_df = pd.read_csv(web_file)
                else:
                    web_df = pd.read_excel(web_file)
                st.dataframe(web_df, use_container_width=True, height=300)

        if use_sample_web or (not use_sample_web and web_df is not None):
            if web_df is not None:
                st.markdown("**Mapeo de columnas (Reseñas Web):**")
                web_cols = list(web_df.columns)
                col_text_web = st.selectbox("Columna de Comentario", web_cols, key="web_text",
                                            index=web_cols.index("Comentario") if "Comentario" in web_cols else 0)
                col_rating_web = st.selectbox("Columna de Calificación", web_cols, key="web_rating",
                                              index=web_cols.index("Calificacion") if "Calificacion" in web_cols else 0)
                col_date_web = st.selectbox("Columna de Fecha", web_cols, key="web_date",
                                            index=web_cols.index("Fecha") if "Fecha" in web_cols else 0)
                col_source_web = st.selectbox("Columna de Fuente", web_cols, key="web_source",
                                              index=web_cols.index("Fuente") if "Fuente" in web_cols else 0)

                if st.button("Cargar Reseñas Web a BD", type="primary"):
                    rows = []
                    for _, row in web_df.iterrows():
                        rows.append({
                            "text": str(row[col_text_web])[:500],
                            "rating": float(row[col_rating_web]) if pd.notna(row[col_rating_web]) else None,
                            "date": str(row[col_date_web]),
                            "source_name": str(row[col_source_web]),
                            "source_type": "WEB",
                        })
                    rows.sort(key=lambda x: x["date"])
                    inserted = db.insert_feedback(rows)
                    st.success(f"Se insertaron {inserted} reseñas web (duplicados ignorados).")
                    db.log_event("web_data_loaded", 0, "SUCCESS", PROMPT_VERSION)

    # --- Encuestas ---
    with col_survey:
        st.subheader("Encuestas Internas")

        use_sample_survey = st.checkbox("Usar datos de ejemplo (Encuestas)", value=False)

        if use_sample_survey:
            survey_df = pd.read_csv(sample_data.SURVEYS_PATH)
            st.dataframe(survey_df, use_container_width=True, height=300)
        else:
            survey_file = st.file_uploader("Subir archivo CSV/Excel de encuestas", type=["csv", "xlsx"], key="survey_upload")
            survey_df = None
            if survey_file:
                if survey_file.name.endswith(".csv"):
                    survey_df = pd.read_csv(survey_file)
                else:
                    survey_df = pd.read_excel(survey_file)
                st.dataframe(survey_df, use_container_width=True, height=300)

        if use_sample_survey or (not use_sample_survey and survey_df is not None):
            if survey_df is not None:
                st.markdown("**Mapeo de columnas (Encuestas):**")
                survey_cols = list(survey_df.columns)
                col_text_survey = st.selectbox("Columna de Comentario", survey_cols, key="survey_text",
                                               index=survey_cols.index("Comentario") if "Comentario" in survey_cols else 0)
                col_rating_survey = st.selectbox("Columna de Calificación (CSAT)", survey_cols, key="survey_rating",
                                                 index=survey_cols.index("CSAT") if "CSAT" in survey_cols else 0)
                col_date_survey = st.selectbox("Columna de Fecha", survey_cols, key="survey_date",
                                               index=survey_cols.index("Fecha") if "Fecha" in survey_cols else 0)
                col_source_survey = st.selectbox("Columna de ID/Fuente", survey_cols, key="survey_source",
                                                 index=survey_cols.index("ID_Encuesta") if "ID_Encuesta" in survey_cols else 0)
                none_option = ["(Ninguna)"] + survey_cols
                col_nps_survey = st.selectbox("Columna de NPS (0-10)", none_option, key="survey_nps",
                                              index=none_option.index("NPS") if "NPS" in none_option else 0)
                col_arrival_survey = st.selectbox("Columna de Llegada (1-5)", none_option, key="survey_arrival",
                                                  index=none_option.index("Llegada") if "Llegada" in none_option else 0)

                if st.button("Cargar Encuestas a BD", type="primary"):
                    rows = []
                    for _, row in survey_df.iterrows():
                        nps_val = None
                        if col_nps_survey != "(Ninguna)" and pd.notna(row.get(col_nps_survey)):
                            nps_val = float(row[col_nps_survey])
                        arrival_val = None
                        if col_arrival_survey != "(Ninguna)" and pd.notna(row.get(col_arrival_survey)):
                            arrival_val = float(row[col_arrival_survey])
                        rows.append({
                            "text": str(row[col_text_survey])[:500],
                            "rating": float(row[col_rating_survey]) if pd.notna(row[col_rating_survey]) else None,
                            "date": str(row[col_date_survey]),
                            "source_name": str(row[col_source_survey]),
                            "source_type": "SURVEY",
                            "nps_score": nps_val,
                            "arrival_rating": arrival_val,
                        })
                    rows.sort(key=lambda x: x["date"])
                    inserted = db.insert_feedback(rows)
                    st.success(f"Se insertaron {inserted} encuestas (duplicados ignorados).")
                    db.log_event("survey_data_loaded", 0, "SUCCESS", PROMPT_VERSION)

    # --- Estado actual de la BD ---
    st.divider()
    st.subheader("Estado actual de la base de datos")
    all_feedback = db.fetch_feedback_only()
    if all_feedback:
        fb_df = pd.DataFrame(all_feedback)
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Total registros", len(fb_df))
        col_b.metric("Reseñas Web", len(fb_df[fb_df["source_type"] == "WEB"]))
        col_c.metric("Encuestas", len(fb_df[fb_df["source_type"] == "SURVEY"]))
        st.dataframe(fb_df[["id", "text", "rating", "date", "source_name", "source_type"]], use_container_width=True, height=200)
    else:
        st.info("No hay datos cargados aún. Use las opciones anteriores para cargar datos.")


# ======================== TAB 2: Procesamiento NLP =========================
with tab2:
    st.header("Procesamiento NLP")

    pending = db.get_pending_feedback()
    st.metric("Registros pendientes de análisis", len(pending))

    if not api_key:
        st.warning("Ingrese su API Key de OpenAI en la barra lateral para procesar.")

    if st.button("Analizar TODOS los registros pendientes", type="primary", disabled=not api_key or len(pending) == 0):
        progress_bar = st.progress(0, text="Iniciando procesamiento...")

        def update_progress(current, total):
            pct = current / total
            progress_bar.progress(pct, text=f"Procesados {current} de {total} registros...")

        with st.spinner("Procesando registros con gpt-4o-mini..."):
            result = nlp_engine.run_nlp_pipeline(api_key, progress_callback=update_progress)

        progress_bar.progress(1.0, text="¡Procesamiento completado!")
        st.success(
            f"Procesamiento finalizado: {result['total_processed']} registros. "
            f"Exitosos: {result['success_count']}, Fallidos: {result['failed_count']}."
        )

    st.divider()
    st.subheader("Resultados del análisis")
    analyzed = db.fetch_all_feedback_with_analysis()
    analyzed_with_results = [r for r in analyzed if r.get("sentiment") is not None]
    if analyzed_with_results:
        an_df = pd.DataFrame(analyzed_with_results)
        st.dataframe(
            an_df[["id", "text", "rating", "source_type", "sentiment", "topic", "confidence", "inconsistency_flag", "status"]],
            use_container_width=True,
            height=400,
        )
    else:
        st.info("No hay registros analizados aún.")


# ======================== TAB 3: Dashboard =================================
with tab3:
    st.header("Dashboard de Inspección")

    all_kpis = kpis.compute_all_kpis()
    df_analysis = kpis.get_analysis_dataframe()

    if not all_kpis:
        st.info("No hay datos procesados para mostrar. Ejecute el análisis NLP primero.")
    else:
        # --- KPIs principales ---
        st.subheader("KPIs Principales")
        general = all_kpis["general"]
        survey_kpis = all_kpis["survey"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("CSAT Global", f"{general['csat_global']}%" if general['csat_global'] is not None else "N/A")
        k2.metric("CES Global", f"{general['ces_global']}" if general['ces_global'] is not None else "N/A")
        k3.metric("NPS (Encuestas)", f"{survey_kpis['nps']}" if survey_kpis.get('nps') is not None else "N/A")
        k4.metric("Sat. Llegada", f"{survey_kpis['sat_llegada']}%" if survey_kpis.get('sat_llegada') is not None else "N/A")
        k5.metric("Inconsistencias", f"{general['tasa_inconsistencias']}%" if general['tasa_inconsistencias'] is not None else "N/A")

        st.divider()

        # --- Gráficas ---
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Distribución de Sentimiento")
            sent_dist = kpis.get_sentiment_distribution(df_analysis)
            if not sent_dist.empty:
                fig_sent = px.bar(
                    sent_dist, x="sentiment", y="count", color="source_type",
                    barmode="group",
                    labels={"sentiment": "Sentimiento", "count": "Cantidad", "source_type": "Fuente"},
                    color_discrete_map={"WEB": "#1a237e", "SURVEY": "#4caf50"},
                    template="plotly_white",
                )
                st.plotly_chart(fig_sent, use_container_width=True)

        with col_right:
            st.subheader("Distribución de Tópicos")
            topic_dist = kpis.get_topic_distribution(df_analysis)
            if not topic_dist.empty:
                fig_topic = px.bar(
                    topic_dist, x="topic", y="count", color="source_type",
                    barmode="group",
                    labels={"topic": "Tópico", "count": "Cantidad", "source_type": "Fuente"},
                    color_discrete_map={"WEB": "#1a237e", "SURVEY": "#4caf50"},
                    template="plotly_white",
                )
                st.plotly_chart(fig_topic, use_container_width=True)

        # --- Evolución temporal ---
        st.subheader("Evolución Temporal del Volumen de Feedback")
        temporal = kpis.get_temporal_volume(df_analysis)
        if not temporal.empty:
            fig_temp = px.line(
                temporal, x="month", y="count", color="source_type",
                markers=True,
                labels={"month": "Mes", "count": "Cantidad", "source_type": "Fuente"},
                color_discrete_map={"WEB": "#1a237e", "SURVEY": "#4caf50"},
                template="plotly_white",
            )
            st.plotly_chart(fig_temp, use_container_width=True)

        # --- Gap Analysis e Insights ---
        st.divider()
        st.subheader("Gap Analysis: Web vs. Encuestas")
        gaps = kpis.generate_gap_analysis(all_kpis)
        for g in gaps:
            st.markdown(f"- {g}")

        st.subheader("Recomendaciones Estratégicas")
        recs = kpis.generate_recommendations(all_kpis, df_analysis)
        for r in recs:
            st.markdown(f"- {r}")


# ======================== TAB 4: Exportación PDF ===========================
with tab4:
    st.header("Exportación de Informe PDF")
    st.markdown(
        "Genere un informe profesional en PDF con portada, KPIs comparativos, "
        "análisis granular por fuente, gráficas y recomendaciones estratégicas."
    )

    analyzed_data = db.fetch_all_feedback_with_analysis()
    has_analysis = any(r.get("sentiment") is not None for r in analyzed_data)

    if not has_analysis:
        st.warning("No hay datos analizados. Ejecute el procesamiento NLP primero.")
    else:
        if st.button("Generar Informe PDF", type="primary"):
            with st.spinner("Generando informe PDF..."):
                try:
                    pdf_bytes = pdf_report.generate_pdf(hotel_name)
                    st.success("Informe generado exitosamente.")
                    st.download_button(
                        label="Descargar Informe PDF",
                        data=pdf_bytes,
                        file_name=f"informe_{hotel_name.replace(' ', '_').lower()}.pdf",
                        mime="application/pdf",
                    )
                except Exception as e:
                    st.error(f"Error al generar el PDF: {e}")
