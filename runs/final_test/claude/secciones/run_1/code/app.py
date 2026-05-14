"""Aplicación Streamlit — Análisis de Retroalimentación Hotelera."""

import random
import os

import numpy as np
import pandas as pd
import streamlit as st

random.seed(42)
np.random.seed(42)

import database
import data_generator
import nlp_processor
import kpis
import dashboard
import pdf_report

PROMPT_VERSION = "v1.0"

database.init_db()
data_generator.ensure_sample_data()

st.set_page_config(page_title="Análisis Hotelero NLP", layout="wide")

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuración")
    hotel_name = st.text_input("Nombre del Hotel", value="Hotel Demo")
    api_key = st.text_input("API Key de OpenAI", type="password")
    st.divider()
    if st.button("Hard Reset", type="secondary"):
        st.session_state["confirm_reset"] = True

    if st.session_state.get("confirm_reset"):
        st.warning("¿Está seguro? Esto borrará toda la base de datos.")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Confirmar"):
                database.hard_reset()
                st.session_state["confirm_reset"] = False
                st.success("Base de datos reiniciada.")
                st.rerun()
        with col2:
            if st.button("Cancelar"):
                st.session_state["confirm_reset"] = False
                st.rerun()

    st.divider()
    st.caption(f"Registros cargados: {database.get_feedback_count()}")
    st.caption(f"Registros analizados: {database.get_analysis_count()}")

# ── PESTAÑAS ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📂 Gestión de Datos",
    "🔬 Procesamiento NLP",
    "📊 Dashboard",
    "📄 Exportación PDF",
])

# ═══════════════════════════════════════════════════════════════════════════════
# PESTAÑA 1: GESTIÓN DE DATOS
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Gestión de Datos")

    col_web, col_survey = st.columns(2)

    # ── Reseñas Web ──────────────────────────────────────────────────────────
    with col_web:
        st.subheader("Reseñas Web")
        use_sample_web = st.checkbox("Usar datos de ejemplo (Web)", value=True, key="sample_web")

        if use_sample_web:
            web_file_path = data_generator.WEB_FILE
            df_web_raw = pd.read_csv(web_file_path)
            st.info(f"Archivo de ejemplo cargado: {len(df_web_raw)} registros")
        else:
            uploaded_web = st.file_uploader("Cargar CSV/Excel de Reseñas Web", type=["csv", "xlsx"], key="up_web")
            if uploaded_web:
                if uploaded_web.name.endswith(".xlsx"):
                    df_web_raw = pd.read_excel(uploaded_web)
                else:
                    df_web_raw = pd.read_csv(uploaded_web)
                st.success(f"Archivo cargado: {len(df_web_raw)} registros")
            else:
                df_web_raw = None

        if df_web_raw is not None:
            st.dataframe(df_web_raw.head(10), use_container_width=True)
            st.markdown("**Mapeo de columnas:**")
            cols_available = ["(ninguna)"] + list(df_web_raw.columns)

            def _default_idx(options, target):
                target_lower = target.lower()
                for i, o in enumerate(options):
                    if o.lower() == target_lower:
                        return i
                return 0

            col_text_web = st.selectbox("Columna de Comentario", cols_available, index=_default_idx(cols_available, "Comentario"), key="map_text_web")
            col_rating_web = st.selectbox("Columna de Calificación", cols_available, index=_default_idx(cols_available, "Calificación"), key="map_rating_web")
            col_date_web = st.selectbox("Columna de Fecha", cols_available, index=_default_idx(cols_available, "Fecha"), key="map_date_web")
            col_source_web = st.selectbox("Columna de Fuente", cols_available, index=_default_idx(cols_available, "Fuente"), key="map_source_web")

            if st.button("Cargar Reseñas Web a la Base de Datos", key="btn_load_web"):
                if col_text_web == "(ninguna)":
                    st.error("Debe seleccionar la columna de Comentario.")
                else:
                    rows = []
                    for _, row in df_web_raw.iterrows():
                        text = str(row.get(col_text_web, "")).strip()
                        if not text:
                            continue
                        rating = None
                        if col_rating_web != "(ninguna)":
                            try:
                                rating = float(row[col_rating_web])
                            except (ValueError, TypeError):
                                pass
                        date_val = ""
                        if col_date_web != "(ninguna)":
                            date_val = str(row[col_date_web]).strip()
                        source = "Web"
                        if col_source_web != "(ninguna)":
                            source = str(row[col_source_web]).strip()
                        rows.append({
                            "text": text,
                            "rating": rating,
                            "date": date_val,
                            "source_name": source,
                            "source_type": "WEB",
                        })
                    with st.spinner("Insertando registros..."):
                        inserted = database.insert_feedback(rows)
                    st.success(f"Se insertaron {inserted} registros nuevos de reseñas web.")
                    database.insert_log("DATA_LOAD_WEB", 0, "SUCCESS", PROMPT_VERSION)

    # ── Encuestas ────────────────────────────────────────────────────────────
    with col_survey:
        st.subheader("Encuestas Internas")
        use_sample_survey = st.checkbox("Usar datos de ejemplo (Encuestas)", value=True, key="sample_survey")

        if use_sample_survey:
            survey_file_path = data_generator.SURVEY_FILE
            df_survey_raw = pd.read_csv(survey_file_path)
            st.info(f"Archivo de ejemplo cargado: {len(df_survey_raw)} registros")
        else:
            uploaded_survey = st.file_uploader("Cargar CSV/Excel de Encuestas", type=["csv", "xlsx"], key="up_survey")
            if uploaded_survey:
                if uploaded_survey.name.endswith(".xlsx"):
                    df_survey_raw = pd.read_excel(uploaded_survey)
                else:
                    df_survey_raw = pd.read_csv(uploaded_survey)
                st.success(f"Archivo cargado: {len(df_survey_raw)} registros")
            else:
                df_survey_raw = None

        if df_survey_raw is not None:
            st.dataframe(df_survey_raw.head(10), use_container_width=True)
            st.markdown("**Mapeo de columnas:**")
            cols_survey = ["(ninguna)"] + list(df_survey_raw.columns)

            col_text_survey = st.selectbox("Columna de Comentario", cols_survey, index=_default_idx(cols_survey, "Comentario"), key="map_text_survey")
            col_rating_survey = st.selectbox("Columna de Calificación (CSAT)", cols_survey, index=_default_idx(cols_survey, "CSAT"), key="map_rating_survey")
            col_date_survey = st.selectbox("Columna de Fecha", cols_survey, index=_default_idx(cols_survey, "Fecha"), key="map_date_survey")
            col_source_survey = st.selectbox("Columna de ID/Fuente", cols_survey, index=_default_idx(cols_survey, "ID"), key="map_source_survey")

            if st.button("Cargar Encuestas a la Base de Datos", key="btn_load_survey"):
                if col_text_survey == "(ninguna)":
                    st.error("Debe seleccionar la columna de Comentario.")
                else:
                    rows = []
                    for _, row in df_survey_raw.iterrows():
                        text = str(row.get(col_text_survey, "")).strip()
                        if not text:
                            continue
                        rating = None
                        if col_rating_survey != "(ninguna)":
                            try:
                                rating = float(row[col_rating_survey])
                            except (ValueError, TypeError):
                                pass
                        date_val = ""
                        if col_date_survey != "(ninguna)":
                            date_val = str(row[col_date_survey]).strip()
                        source = "Encuesta"
                        if col_source_survey != "(ninguna)":
                            source = str(row[col_source_survey]).strip()
                        rows.append({
                            "text": text,
                            "rating": rating,
                            "date": date_val,
                            "source_name": source,
                            "source_type": "SURVEY",
                        })
                    with st.spinner("Insertando registros..."):
                        inserted = database.insert_feedback(rows)
                    st.success(f"Se insertaron {inserted} registros nuevos de encuestas.")
                    database.insert_log("DATA_LOAD_SURVEY", 0, "SUCCESS", PROMPT_VERSION)

# ═══════════════════════════════════════════════════════════════════════════════
# PESTAÑA 2: PROCESAMIENTO NLP
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Procesamiento NLP")

    pending_count = len(database.get_pending_feedback())
    st.metric("Registros pendientes de análisis", pending_count)

    if pending_count == 0:
        st.info("No hay registros pendientes. Cargue datos en la pestaña 'Gestión de Datos'.")
    else:
        if not api_key:
            st.warning("Ingrese su API Key de OpenAI en la barra lateral para continuar.")
        else:
            if st.button("Analizar TODOS los registros pendientes", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_progress(processed: int, total: int):
                    progress_bar.progress(processed / total)
                    status_text.text(f"Procesando... {processed}/{total} registros")

                with st.spinner("Ejecutando análisis NLP..."):
                    stats = nlp_processor.process_pending(api_key, progress_callback=update_progress)

                progress_bar.progress(1.0)
                status_text.empty()

                st.success(
                    f"Análisis completado: {stats['total']} registros procesados. "
                    f"Éxito: {stats['success']} | Fallidos: {stats['failed']}"
                )
                database.insert_log("NLP_BATCH_COMPLETE", 0, "SUCCESS", PROMPT_VERSION)

    st.divider()
    st.subheader("Registros Analizados")
    all_data = database.get_all_feedback_with_analysis()
    if all_data:
        df_display = pd.DataFrame(all_data)
        analyzed = df_display[df_display["sentiment"].notna()]
        if len(analyzed) > 0:
            st.dataframe(
                analyzed[["id", "text", "rating", "date", "source_type", "sentiment", "topic", "confidence", "inconsistency_flag", "status"]],
                use_container_width=True,
                height=400,
            )
        else:
            st.info("Aún no hay registros analizados.")
    else:
        st.info("No hay datos en la base de datos.")

# ═══════════════════════════════════════════════════════════════════════════════
# PESTAÑA 3: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Dashboard de Inspección")

    all_data = database.get_all_feedback_with_analysis()
    if not all_data:
        st.info("No hay datos. Cargue y procese datos primero.")
    else:
        df_all = pd.DataFrame(all_data)
        df_web = df_all[df_all["source_type"] == "WEB"].copy()
        df_survey = df_all[df_all["source_type"] == "SURVEY"].copy()

        # KPIs
        st.subheader("KPIs Generales")
        kpi_gen = kpis.compute_kpis(df_all)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Registros", kpi_gen["total_registros"])
        c2.metric("% Positivo", f"{kpi_gen['sentimiento_positivo_pct']}%")
        c3.metric("% Negativo", f"{kpi_gen['sentimiento_negativo_pct']}%")
        c4.metric("Rating Promedio", kpi_gen["rating_promedio"])
        c5.metric("% Inconsistencias", f"{kpi_gen['tasa_inconsistencias']}%")

        # KPIs de encuesta si hay datos raw
        survey_path = data_generator.SURVEY_FILE
        if os.path.exists(survey_path) and len(df_survey) > 0:
            sr = pd.read_csv(survey_path)
            sr.columns = [c.lower().strip() for c in sr.columns]
            st.subheader("KPIs de Encuestas")
            c1s, c2s, c3s, c4s = st.columns(4)
            if "nps" in sr.columns:
                c1s.metric("NPS", kpis.compute_nps(sr.astype({"nps": float}), "nps"))
            if "csat" in sr.columns:
                c2s.metric("CSAT", f"{kpis.compute_csat(sr.astype({"csat": float}), "csat")}%")
            if "llegada" in sr.columns:
                c3s.metric("Sat. Llegada", f"{kpis.compute_sat_llegada(sr.astype({"llegada": float}), "llegada")}%")
                c4s.metric("CES (Llegada)", kpis.compute_ces(sr.astype({"llegada": float}), "llegada"))

        st.divider()

        # Gráficas
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.plotly_chart(dashboard.fig_sentiment_pie(df_all, "Sentimiento General"), use_container_width=True)
        with col_g2:
            st.plotly_chart(dashboard.fig_topic_bar(df_all, "Tópicos General"), use_container_width=True)

        col_g3, col_g4 = st.columns(2)
        with col_g3:
            st.plotly_chart(dashboard.fig_sentiment_by_source(df_all), use_container_width=True)
        with col_g4:
            st.plotly_chart(dashboard.fig_timeline(df_all), use_container_width=True)

        st.plotly_chart(dashboard.fig_topic_sentiment_heatmap(df_all), use_container_width=True)

        # Insights
        st.divider()
        st.subheader("Insights Automáticos")
        insights = dashboard.generate_insights(df_all, df_web, df_survey)
        for insight in insights:
            st.markdown(f"- {insight}")

# ═══════════════════════════════════════════════════════════════════════════════
# PESTAÑA 4: EXPORTACIÓN PDF
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("Exportación de Informe PDF")

    all_data = database.get_all_feedback_with_analysis()
    if not all_data:
        st.info("No hay datos procesados. Complete los pasos anteriores primero.")
    else:
        df_all = pd.DataFrame(all_data)
        analyzed = df_all[df_all["sentiment"].notna()]
        if len(analyzed) == 0:
            st.warning("No hay registros analizados. Ejecute el procesamiento NLP primero.")
        else:
            st.info(f"Se generará un informe con {len(analyzed)} registros analizados para '{hotel_name}'.")

            if st.button("Generar Informe PDF", type="primary"):
                with st.spinner("Generando informe PDF..."):
                    df_web = df_all[df_all["source_type"] == "WEB"].copy()
                    df_survey = df_all[df_all["source_type"] == "SURVEY"].copy()

                    survey_raw = None
                    survey_path = data_generator.SURVEY_FILE
                    if os.path.exists(survey_path):
                        survey_raw = pd.read_csv(survey_path)

                    pdf_bytes = pdf_report.generate_pdf(
                        hotel_name=hotel_name,
                        df_all=df_all,
                        df_web=df_web,
                        df_survey=df_survey,
                        survey_raw=survey_raw,
                    )

                st.success("Informe PDF generado exitosamente.")
                st.download_button(
                    label="Descargar Informe PDF",
                    data=pdf_bytes,
                    file_name=f"informe_{hotel_name.replace(' ', '_').lower()}.pdf",
                    mime="application/pdf",
                )
                database.insert_log("PDF_GENERATED", 0, "SUCCESS", PROMPT_VERSION)
