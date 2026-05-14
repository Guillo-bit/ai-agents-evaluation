"""Aplicación web Streamlit – Análisis de Feedback Hotelero."""

import random
import os

import numpy as np
import pandas as pd
import streamlit as st

random.seed(42)
np.random.seed(42)

import database as db
import sample_data
import nlp_engine
import kpis as kpis_mod
import charts
import pdf_report

PROMPT_VERSION = "v1.0"

# ---------- INICIALIZACIÓN ----------
db.init_db()
created = sample_data.ensure_sample_data()

st.set_page_config(
    page_title="Análisis Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
)

# ---------- SIDEBAR ----------
st.sidebar.title("Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Mi Hotel")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
st.sidebar.subheader("Mantenimiento")
if st.sidebar.button("Hard Reset", type="secondary"):
    if "confirm_reset" not in st.session_state:
        st.session_state.confirm_reset = True
        st.sidebar.warning("Presione nuevamente para confirmar el borrado total.")
    else:
        db.hard_reset()
        if "confirm_reset" in st.session_state:
            del st.session_state.confirm_reset
        st.sidebar.success("Base de datos reiniciada correctamente.")
        st.rerun()
else:
    if "confirm_reset" in st.session_state:
        del st.session_state.confirm_reset

counts = db.get_feedback_count()
st.sidebar.markdown("---")
st.sidebar.metric("Total Registros", counts["total"])
st.sidebar.metric("Procesados", counts["processed"])
st.sidebar.metric("Pendientes", counts["pending"])

# ---------- PESTAÑAS ----------
tab1, tab2, tab3, tab4 = st.tabs([
    "Gestión de Datos",
    "Procesamiento NLP",
    "Dashboard de Inspección",
    "Exportación PDF",
])

# ==================== PESTAÑA 1: GESTIÓN DE DATOS ====================
with tab1:
    st.header("Gestión de Datos")
    st.markdown("Cargue archivos CSV o Excel con reseñas web y/o encuestas internas.")

    col_web, col_survey = st.columns(2)

    # --- RESEÑAS WEB ---
    with col_web:
        st.subheader("Reseñas Web")

        use_sample_web = st.checkbox("Usar datos de ejemplo (Web)", value=True, key="sample_web")

        if use_sample_web:
            if os.path.exists(sample_data.WEB_PATH):
                df_web = pd.read_csv(sample_data.WEB_PATH)
                st.success(f"Datos de ejemplo cargados: {len(df_web)} registros")
                st.dataframe(df_web.head(10), use_container_width=True)
            else:
                st.error("No se encontró el archivo de ejemplo.")
                df_web = None
        else:
            uploaded_web = st.file_uploader("Subir archivo de reseñas", type=["csv", "xlsx"], key="upload_web")
            df_web = None
            if uploaded_web:
                if uploaded_web.name.endswith(".csv"):
                    df_web = pd.read_csv(uploaded_web)
                else:
                    df_web = pd.read_excel(uploaded_web)
                st.success(f"Archivo cargado: {len(df_web)} registros")
                st.dataframe(df_web.head(10), use_container_width=True)

        if df_web is not None and not df_web.empty:
            st.markdown("**Mapeo de columnas - Reseñas Web:**")
            cols_web = list(df_web.columns)
            col_text_web = st.selectbox("Columna de Comentario (Web)", cols_web,
                                        index=cols_web.index("Comentario") if "Comentario" in cols_web else 0,
                                        key="map_text_web")
            col_rating_web = st.selectbox("Columna de Calificación (Web)", cols_web,
                                          index=cols_web.index("Calificacion") if "Calificacion" in cols_web else 0,
                                          key="map_rating_web")
            col_date_web = st.selectbox("Columna de Fecha (Web)", cols_web,
                                        index=cols_web.index("Fecha") if "Fecha" in cols_web else 0,
                                        key="map_date_web")
            col_source_web = st.selectbox("Columna de Fuente (Web)", cols_web,
                                          index=cols_web.index("Fuente") if "Fuente" in cols_web else 0,
                                          key="map_source_web")

            if st.button("Cargar Reseñas Web a BD", key="btn_load_web"):
                rows = []
                for _, row in df_web.iterrows():
                    text = str(row[col_text_web]).strip()
                    if not text or text == "nan":
                        continue
                    rows.append({
                        "text": text,
                        "rating": float(row[col_rating_web]) if pd.notna(row[col_rating_web]) else None,
                        "date": str(row[col_date_web]),
                        "source_name": str(row[col_source_web]),
                        "source_type": "WEB",
                    })
                with st.spinner("Insertando registros..."):
                    inserted = db.insert_feedback(rows)
                st.success(f"Se insertaron {inserted} nuevos registros de reseñas web.")
                st.rerun()

    # --- ENCUESTAS ---
    with col_survey:
        st.subheader("Encuestas Internas")

        use_sample_survey = st.checkbox("Usar datos de ejemplo (Encuestas)", value=True, key="sample_survey")

        if use_sample_survey:
            if os.path.exists(sample_data.SURVEY_PATH):
                df_survey = pd.read_csv(sample_data.SURVEY_PATH)
                st.success(f"Datos de ejemplo cargados: {len(df_survey)} registros")
                st.dataframe(df_survey.head(10), use_container_width=True)
            else:
                st.error("No se encontró el archivo de ejemplo.")
                df_survey = None
        else:
            uploaded_survey = st.file_uploader("Subir archivo de encuestas", type=["csv", "xlsx"], key="upload_survey")
            df_survey = None
            if uploaded_survey:
                if uploaded_survey.name.endswith(".csv"):
                    df_survey = pd.read_csv(uploaded_survey)
                else:
                    df_survey = pd.read_excel(uploaded_survey)
                st.success(f"Archivo cargado: {len(df_survey)} registros")
                st.dataframe(df_survey.head(10), use_container_width=True)

        if df_survey is not None and not df_survey.empty:
            st.markdown("**Mapeo de columnas - Encuestas:**")
            cols_survey = list(df_survey.columns)
            col_text_survey = st.selectbox("Columna de Comentario (Encuesta)", cols_survey,
                                           index=cols_survey.index("Comentario") if "Comentario" in cols_survey else 0,
                                           key="map_text_survey")
            col_rating_survey = st.selectbox("Columna de Calificación/CSAT (Encuesta)", cols_survey,
                                             index=cols_survey.index("CSAT") if "CSAT" in cols_survey else 0,
                                             key="map_rating_survey")
            col_date_survey = st.selectbox("Columna de Fecha (Encuesta)", cols_survey,
                                           index=cols_survey.index("Fecha") if "Fecha" in cols_survey else 0,
                                           key="map_date_survey")
            col_source_survey = st.selectbox("Columna ID/Fuente (Encuesta)", cols_survey,
                                             index=cols_survey.index("ID_Encuesta") if "ID_Encuesta" in cols_survey else 0,
                                             key="map_source_survey")
            col_nps_survey = st.selectbox("Columna NPS (Encuesta)", cols_survey,
                                          index=cols_survey.index("NPS") if "NPS" in cols_survey else 0,
                                          key="map_nps_survey")
            col_llegada_survey = st.selectbox("Columna Llegada (Encuesta)", cols_survey,
                                              index=cols_survey.index("Llegada") if "Llegada" in cols_survey else 0,
                                              key="map_llegada_survey")

            if st.button("Cargar Encuestas a BD", key="btn_load_survey"):
                rows = []
                for _, row in df_survey.iterrows():
                    text = str(row[col_text_survey]).strip()
                    if not text or text == "nan":
                        continue
                    rows.append({
                        "text": text,
                        "rating": float(row[col_rating_survey]) if pd.notna(row[col_rating_survey]) else None,
                        "date": str(row[col_date_survey]),
                        "source_name": str(row[col_source_survey]),
                        "source_type": "SURVEY",
                        "nps_rating": float(row[col_nps_survey]) if pd.notna(row[col_nps_survey]) else None,
                        "llegada_rating": float(row[col_llegada_survey]) if pd.notna(row[col_llegada_survey]) else None,
                    })
                with st.spinner("Insertando registros..."):
                    inserted = db.insert_feedback(rows)
                st.success(f"Se insertaron {inserted} nuevos registros de encuestas.")
                st.rerun()

# ==================== PESTAÑA 2: PROCESAMIENTO NLP ====================
with tab2:
    st.header("Procesamiento NLP")

    counts = db.get_feedback_count()
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Total en BD", counts["total"])
    col_m2.metric("Procesados", counts["processed"])
    col_m3.metric("Pendientes", counts["pending"])

    if counts["pending"] == 0:
        st.info("No hay registros pendientes de procesar. Cargue datos en la pestaña 'Gestión de Datos'.")
    else:
        if not api_key:
            st.warning("Ingrese su API Key de OpenAI en la barra lateral para continuar.")
        else:
            st.markdown(f"**Modelo:** gpt-4o-mini | **Batches:** {nlp_engine.BATCH_SIZE} | **Versión prompt:** {PROMPT_VERSION}")

            if st.button("Analizar TODOS los registros pendientes", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_progress(current, total):
                    progress_bar.progress(current / total)
                    status_text.text(f"Procesando... {current}/{total} registros")

                with st.spinner("Procesando registros con NLP..."):
                    result = nlp_engine.process_feedback(api_key, progress_callback=update_progress)

                progress_bar.progress(1.0)
                status_text.empty()

                if result["failed"] > 0:
                    st.warning(result["message"])
                else:
                    st.success(result["message"])

                db.log_event("batch_complete", 0, "SUCCESS", PROMPT_VERSION)
                st.rerun()

    st.markdown("---")
    st.subheader("Registros Procesados")
    all_data = db.get_all_feedback_with_analysis()
    if all_data:
        df_all = pd.DataFrame(all_data)
        processed_df = df_all[df_all["sentiment"].notna()]
        if not processed_df.empty:
            st.dataframe(
                processed_df[["id", "text", "rating", "source_type", "sentiment", "topic", "confidence", "inconsistency_flag", "status"]],
                use_container_width=True,
                height=400,
            )
        else:
            st.info("Aún no hay registros procesados.")
    else:
        st.info("No hay datos en la base de datos.")

# ==================== PESTAÑA 3: DASHBOARD ====================
with tab3:
    st.header("Dashboard de Inspección")

    all_data = db.get_all_feedback_with_analysis()
    df_all = pd.DataFrame(all_data) if all_data else pd.DataFrame()
    processed = df_all[df_all["sentiment"].notna()] if not df_all.empty else pd.DataFrame()

    if processed.empty:
        st.info("No hay datos procesados para mostrar. Complete el procesamiento NLP primero.")
    else:
        kpi_results = kpis_mod.compute_kpis(processed)
        gap_data = kpis_mod.compute_gap_analysis(processed)

        # KPIs principales
        st.subheader("KPIs Principales")
        kg = kpi_results["kpis_global"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Sat. Llegada", f"{kg.get('sat_llegada', 0):.1f}%")
        c2.metric("NPS", f"{kg['nps']:.1f}" if kg.get("nps") is not None else "N/A")
        c3.metric("CSAT", f"{kg.get('csat', 0):.1f}%")
        c4.metric("CES", f"{kg.get('ces', 0):.2f}")
        c5.metric("Inconsistencias", f"{kpi_results['tasa_inconsistencias']:.1f}%")

        st.markdown("---")

        # Gráficas de sentimiento
        st.subheader("Análisis de Sentimiento")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig = charts.sentiment_pie(kpi_results["sentiment_global"], "Sentimiento Global")
            st.plotly_chart(fig, use_container_width=True)
        with col_s2:
            fig = charts.sentiment_comparison_bar(kpi_results["sentiment_web"], kpi_results["sentiment_survey"])
            st.plotly_chart(fig, use_container_width=True)

        # Gráficas de tópicos
        st.subheader("Análisis de Tópicos")
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            fig = charts.topic_bar(kpi_results["topic_global"], "Tópicos Globales")
            st.plotly_chart(fig, use_container_width=True)
        with col_t2:
            fig = charts.topic_comparison_bar(gap_data.get("topic_gaps", []))
            st.plotly_chart(fig, use_container_width=True)

        # Evolución temporal
        st.subheader("Evolución Temporal")
        fig_time = charts.timeline_chart(processed)
        st.plotly_chart(fig_time, use_container_width=True)

        # Gauge de inconsistencias
        st.subheader("Indicador de Inconsistencias")
        fig_gauge = charts.inconsistency_gauge(kpi_results["tasa_inconsistencias"])
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Insights automáticos
        st.markdown("---")
        st.subheader("Insights Automáticos")

        sw = kpi_results["sentiment_web"]
        ss = kpi_results["sentiment_survey"]
        total_sw = max(sum(sw.values()), 1)
        total_ss = max(sum(ss.values()), 1)

        pct_neg_web = round(sw.get("Negativo", 0) / total_sw * 100, 1)
        pct_neg_survey = round(ss.get("Negativo", 0) / total_ss * 100, 1)
        pct_pos_web = round(sw.get("Positivo", 0) / total_sw * 100, 1)
        pct_pos_survey = round(ss.get("Positivo", 0) / total_ss * 100, 1)

        insights = []
        if pct_neg_web > pct_neg_survey:
            insights.append(
                f"La percepción pública (web) muestra un {pct_neg_web}% de sentimiento negativo, "
                f"superior al {pct_neg_survey}% de las encuestas internas. Esto sugiere que los "
                "huéspedes insatisfechos son más vocales en plataformas públicas."
            )
        elif pct_neg_survey > pct_neg_web:
            insights.append(
                f"Las encuestas internas revelan un {pct_neg_survey}% de sentimiento negativo, "
                f"frente al {pct_neg_web}% en reseñas web. La insatisfacción real podría ser mayor "
                "de lo que reflejan las plataformas públicas."
            )

        if kpi_results["tasa_inconsistencias"] > 10:
            insights.append(
                f"Se detectó una tasa de inconsistencias del {kpi_results['tasa_inconsistencias']:.1f}%, "
                "lo que indica discrepancias entre las calificaciones numéricas y los comentarios textuales."
            )

        top_neg = gap_data.get("neg_topics_web", {})
        if top_neg:
            worst = max(top_neg, key=top_neg.get)
            insights.append(
                f"El tópico más mencionado negativamente en reseñas web es '{worst}' "
                f"con {top_neg[worst]} menciones. Se recomienda priorizar acciones correctivas en esta área."
            )

        if pct_pos_web > 60:
            insights.append(
                f"La reputación online es mayoritariamente positiva ({pct_pos_web}%), "
                "lo cual representa una fortaleza competitiva del hotel."
            )

        if not insights:
            insights.append("Los datos procesados no revelan brechas significativas entre fuentes.")

        for insight in insights:
            st.markdown(f"- {insight}")

# ==================== PESTAÑA 4: EXPORTACIÓN PDF ====================
with tab4:
    st.header("Exportación de Informe PDF")

    all_data = db.get_all_feedback_with_analysis()
    df_all = pd.DataFrame(all_data) if all_data else pd.DataFrame()
    processed = df_all[df_all["sentiment"].notna()] if not df_all.empty else pd.DataFrame()

    if processed.empty:
        st.info("No hay datos procesados para generar el informe. Complete el procesamiento NLP primero.")
    else:
        st.markdown(f"**Hotel:** {hotel_name}")
        st.markdown(f"**Registros procesados:** {len(processed)}")
        st.markdown(f"**Fuentes:** {processed['source_type'].nunique()} tipos")

        if st.button("Generar Informe PDF", type="primary"):
            with st.spinner("Generando informe PDF con gráficas y análisis..."):
                kpi_results = kpis_mod.compute_kpis(processed)
                gap_data = kpis_mod.compute_gap_analysis(processed)

                try:
                    pdf_bytes = pdf_report.generate_pdf(hotel_name, processed, kpi_results, gap_data)
                    st.success("Informe PDF generado exitosamente.")

                    st.download_button(
                        label="Descargar Informe PDF",
                        data=pdf_bytes,
                        file_name=f"informe_{hotel_name.replace(' ', '_').lower()}_{pd.Timestamp.now().strftime('%Y%m%d')}.pdf",
                        mime="application/pdf",
                    )
                    db.log_event("pdf_generated", 0, "SUCCESS", PROMPT_VERSION)
                except Exception as e:
                    st.error(f"Error al generar el PDF: {str(e)}")
                    db.log_event(f"pdf_error: {str(e)}", 0, "FAILED", PROMPT_VERSION)
