"""Aplicación principal Streamlit — Sistema de Análisis de Feedback Hotelero."""

import os
import random
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from openai import OpenAI

from database import (
    get_connection, init_tables, insert_feedback, get_pending_records,
    insert_analysis, log_event, hard_reset, get_all_feedback_with_analysis,
    count_feedback, count_processed,
)
from kpis import (
    compute_kpis, compute_kpis_from_surveys, topic_distribution,
    sentiment_distribution, temporal_volume,
)
from nlp_processor import process_batch, compute_inconsistency, PROMPT_VERSION
from pdf_report import generate_pdf
from sample_data import ensure_sample_data, WEB_REVIEWS_PATH, SURVEYS_PATH

# Determinismo
random.seed(42)
np.random.seed(42)

st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
)

# Asegurar datos de ejemplo
ensure_sample_data()


# ─────────────────────────── SIDEBAR ───────────────────────────

st.sidebar.title("Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Mi Hotel")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
if st.sidebar.button("Hard Reset", type="secondary"):
    st.session_state["confirm_reset"] = True

if st.session_state.get("confirm_reset"):
    st.sidebar.warning("¿Está seguro? Se borrarán todos los datos procesados.")
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Sí, borrar"):
        hard_reset()
        st.session_state["confirm_reset"] = False
        for key in list(st.session_state.keys()):
            if key.startswith("df_") or key.startswith("mapped_"):
                del st.session_state[key]
        st.rerun()
    if col2.button("Cancelar"):
        st.session_state["confirm_reset"] = False
        st.rerun()


# ─────────────────────────── INIT DB ───────────────────────────

conn = get_connection()
init_tables(conn)


# ─────────────────────────── PESTAÑAS ───────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Gestión de Datos",
    "🧠 Procesamiento NLP",
    "📊 Dashboard de Inspección",
    "📄 Exportación PDF",
])


# ═══════════════════════════════════════════════════════════════
# PESTAÑA 1: GESTIÓN DE DATOS
# ═══════════════════════════════════════════════════════════════

with tab1:
    st.header("Gestión de Datos")

    st.subheader("Reseñas Web")
    st.caption("Cargue un archivo CSV o Excel con reseñas web, o use los datos de ejemplo.")

    use_sample_web = st.checkbox("Usar datos de ejemplo (Reseñas Web)", value=True, key="use_sample_web")
    uploaded_web = None
    if not use_sample_web:
        uploaded_web = st.file_uploader("Cargar archivo de reseñas web", type=["csv", "xlsx"], key="upload_web")

    if use_sample_web:
        df_web = pd.read_csv(WEB_REVIEWS_PATH)
        st.success(f"Datos de ejemplo cargados: {len(df_web)} reseñas web.")
    elif uploaded_web:
        if uploaded_web.name.endswith(".xlsx"):
            df_web = pd.read_excel(uploaded_web)
        else:
            df_web = pd.read_csv(uploaded_web)
        st.success(f"Archivo cargado: {len(df_web)} filas.")
    else:
        df_web = None

    if df_web is not None:
        st.dataframe(df_web.head(10), use_container_width=True)

        st.markdown("**Mapeo de columnas — Reseñas Web:**")
        web_cols = list(df_web.columns)
        col_text_web = st.selectbox("Columna de Comentario (texto)", web_cols,
                                     index=web_cols.index("Comentario") if "Comentario" in web_cols else 0,
                                     key="col_text_web")
        col_rating_web = st.selectbox("Columna de Calificación (numérica)", web_cols,
                                       index=web_cols.index("Calificacion") if "Calificacion" in web_cols else 0,
                                       key="col_rating_web")
        col_date_web = st.selectbox("Columna de Fecha", web_cols,
                                     index=web_cols.index("Fecha") if "Fecha" in web_cols else 0,
                                     key="col_date_web")
        col_source_web = st.selectbox("Columna de Fuente/Plataforma", web_cols,
                                       index=web_cols.index("Fuente") if "Fuente" in web_cols else 0,
                                       key="col_source_web")

        if st.button("Cargar Reseñas Web a la Base de Datos", key="btn_load_web"):
            loaded = 0
            skipped = 0
            with st.spinner("Cargando reseñas web..."):
                for _, row in df_web.iterrows():
                    text = str(row[col_text_web])[:500]
                    rating = float(row[col_rating_web]) if pd.notna(row[col_rating_web]) else None
                    date = str(row[col_date_web])
                    source = str(row[col_source_web])
                    ok = insert_feedback(conn, text, rating, date, source, "WEB")
                    if ok:
                        loaded += 1
                    else:
                        skipped += 1
            st.success(f"Reseñas web cargadas: {loaded} nuevas, {skipped} duplicadas.")

    st.markdown("---")

    st.subheader("Encuestas Internas")
    st.caption("Cargue un archivo CSV o Excel con encuestas internas, o use los datos de ejemplo.")

    use_sample_survey = st.checkbox("Usar datos de ejemplo (Encuestas)", value=True, key="use_sample_survey")
    uploaded_survey = None
    if not use_sample_survey:
        uploaded_survey = st.file_uploader("Cargar archivo de encuestas", type=["csv", "xlsx"], key="upload_survey")

    if use_sample_survey:
        df_survey = pd.read_csv(SURVEYS_PATH)
        st.success(f"Datos de ejemplo cargados: {len(df_survey)} encuestas.")
    elif uploaded_survey:
        if uploaded_survey.name.endswith(".xlsx"):
            df_survey = pd.read_excel(uploaded_survey)
        else:
            df_survey = pd.read_csv(uploaded_survey)
        st.success(f"Archivo cargado: {len(df_survey)} filas.")
    else:
        df_survey = None

    if df_survey is not None:
        st.dataframe(df_survey.head(10), use_container_width=True)

        st.markdown("**Mapeo de columnas — Encuestas:**")
        survey_cols = list(df_survey.columns)
        col_text_survey = st.selectbox("Columna de Comentario (texto)", survey_cols,
                                        index=survey_cols.index("Comentario") if "Comentario" in survey_cols else 0,
                                        key="col_text_survey")
        col_rating_survey = st.selectbox("Columna de Calificación (CSAT/numérica)", survey_cols,
                                          index=survey_cols.index("CSAT") if "CSAT" in survey_cols else 0,
                                          key="col_rating_survey")
        col_date_survey = st.selectbox("Columna de Fecha", survey_cols,
                                        index=survey_cols.index("Fecha") if "Fecha" in survey_cols else 0,
                                        key="col_date_survey")
        col_source_survey = st.selectbox("Columna de ID/Fuente", survey_cols,
                                          index=survey_cols.index("ID_Encuesta") if "ID_Encuesta" in survey_cols else 0,
                                          key="col_source_survey")

        if st.button("Cargar Encuestas a la Base de Datos", key="btn_load_survey"):
            loaded = 0
            skipped = 0
            with st.spinner("Cargando encuestas..."):
                for _, row in df_survey.iterrows():
                    text = str(row[col_text_survey])[:500]
                    rating = float(row[col_rating_survey]) if pd.notna(row[col_rating_survey]) else None
                    date = str(row[col_date_survey])
                    source = str(row[col_source_survey])
                    ok = insert_feedback(conn, text, rating, date, source, "SURVEY")
                    if ok:
                        loaded += 1
                    else:
                        skipped += 1
            st.success(f"Encuestas cargadas: {loaded} nuevas, {skipped} duplicadas.")

    st.markdown("---")
    total_fb = count_feedback(conn)
    total_proc = count_processed(conn)
    st.info(f"Base de datos: **{total_fb}** registros totales | **{total_proc}** procesados | **{total_fb - total_proc}** pendientes")


# ═══════════════════════════════════════════════════════════════
# PESTAÑA 2: PROCESAMIENTO NLP
# ═══════════════════════════════════════════════════════════════

with tab2:
    st.header("Procesamiento NLP")

    pending = get_pending_records(conn)
    st.info(f"Registros pendientes de procesar: **{len(pending)}**")

    if len(pending) == 0:
        st.success("Todos los registros han sido procesados.")
    else:
        if not api_key:
            st.warning("Ingrese su API Key de OpenAI en la barra lateral para procesar con el LLM.")

        if st.button("Procesar Todos los Pendientes", key="btn_process", disabled=(len(pending) == 0)):
            if not api_key:
                st.error("Se requiere una API Key de OpenAI.")
            else:
                client = OpenAI(api_key=api_key)
                batch_size = 10
                total_batches = (len(pending) + batch_size - 1) // batch_size
                progress = st.progress(0)
                status_text = st.empty()

                total_success = 0
                total_failed = 0

                for batch_idx in range(total_batches):
                    start_i = batch_idx * batch_size
                    end_i = min(start_i + batch_size, len(pending))
                    batch = pending[start_i:end_i]

                    status_text.text(f"Procesando lote {batch_idx + 1}/{total_batches} ({len(batch)} registros)...")

                    start_time = time.time()
                    try:
                        results = process_batch(client, batch)
                        latency = (time.time() - start_time) * 1000

                        for rec, res in zip(batch, results):
                            rating = rec.get("rating")
                            sentiment = res["sentiment"]
                            source_type = rec["source_type"]
                            inc_flag = compute_inconsistency(rating, sentiment, source_type)

                            insert_analysis(
                                conn, rec["id"], sentiment, res["topic"],
                                res["confidence"], inc_flag, "SUCCESS",
                            )
                            total_success += 1

                        log_event(conn, f"batch_{batch_idx+1}", latency, "SUCCESS", PROMPT_VERSION)
                    except Exception as e:
                        latency = (time.time() - start_time) * 1000
                        for rec in batch:
                            insert_analysis(conn, rec["id"], "Neutral", "Staff", 0.0, 0, "FAILED")
                            total_failed += 1
                        log_event(conn, f"batch_{batch_idx+1}_error", latency, "FAILED", PROMPT_VERSION)
                        st.warning(f"Error en lote {batch_idx + 1}: {e}")

                    progress.progress((batch_idx + 1) / total_batches)

                status_text.empty()
                progress.empty()
                st.success(f"Procesamiento completado: {total_success} exitosos, {total_failed} fallidos.")
                st.rerun()

    st.markdown("---")
    st.subheader("Registros Procesados")
    all_data = get_all_feedback_with_analysis(conn)
    if all_data:
        df_all = pd.DataFrame(all_data)
        processed_df = df_all[df_all["sentiment"].notna()]
        if not processed_df.empty:
            st.dataframe(
                processed_df[["id", "text", "rating", "date", "source_type",
                              "sentiment", "topic", "confidence", "inconsistency_flag", "status"]],
                use_container_width=True,
            )
        else:
            st.info("Aún no hay registros procesados.")
    else:
        st.info("No hay datos en la base.")


# ═══════════════════════════════════════════════════════════════
# PESTAÑA 3: DASHBOARD DE INSPECCIÓN
# ═══════════════════════════════════════════════════════════════

with tab3:
    st.header("Dashboard de Inspección")

    all_data = get_all_feedback_with_analysis(conn)
    if not all_data:
        st.warning("No hay datos. Cargue y procese registros primero.")
    else:
        df_dash = pd.DataFrame(all_data)
        processed = df_dash[df_dash["sentiment"].notna()]

        if processed.empty:
            st.warning("No hay registros procesados aún. Vaya a la pestaña de Procesamiento NLP.")
        else:
            # KPIs resumen
            kpis_web = compute_kpis(df_dash, "WEB")
            kpis_survey = compute_kpis(df_dash, "SURVEY")

            st.subheader("KPIs Generales")
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Total Registros", f"{len(df_dash)}")
            col2.metric("Procesados", f"{len(processed)}")
            col3.metric("% Positivo (Web)", f"{kpis_web['sentimiento_positivo_pct']}%")
            col4.metric("% Positivo (Enc.)", f"{kpis_survey['sentimiento_positivo_pct']}%")
            col5.metric("Inconsistencias", f"{processed['inconsistency_flag'].sum()}")

            st.markdown("---")

            # Gráficas lado a lado
            col_left, col_right = st.columns(2)

            with col_left:
                st.subheader("Reseñas Web")

                # Sentimiento Web
                dist_sent_web = sentiment_distribution(df_dash, "WEB")
                if not dist_sent_web.empty:
                    color_map = {"Positivo": "#43a047", "Neutral": "#fdd835", "Negativo": "#e53935"}
                    fig_sent = go.Figure(data=[go.Pie(
                        labels=dist_sent_web["sentiment"], values=dist_sent_web["count"],
                        marker=dict(colors=[color_map.get(s, "#999") for s in dist_sent_web["sentiment"]]),
                        textinfo="label+percent",
                    )])
                    fig_sent.update_layout(title="Sentimiento - Web", template="plotly_white", height=350)
                    st.plotly_chart(fig_sent, use_container_width=True)

                # Tópicos Web
                dist_topic_web = topic_distribution(df_dash, "WEB")
                if not dist_topic_web.empty:
                    fig_topic = go.Figure(data=[go.Bar(
                        x=dist_topic_web["topic"], y=dist_topic_web["count"],
                        marker_color="#1a237e", text=dist_topic_web["count"], textposition="auto",
                    )])
                    fig_topic.update_layout(title="Tópicos - Web", template="plotly_white", height=350)
                    st.plotly_chart(fig_topic, use_container_width=True)

            with col_right:
                st.subheader("Encuestas Internas")

                # Sentimiento Encuestas
                dist_sent_survey = sentiment_distribution(df_dash, "SURVEY")
                if not dist_sent_survey.empty:
                    fig_sent_s = go.Figure(data=[go.Pie(
                        labels=dist_sent_survey["sentiment"], values=dist_sent_survey["count"],
                        marker=dict(colors=[color_map.get(s, "#999") for s in dist_sent_survey["sentiment"]]),
                        textinfo="label+percent",
                    )])
                    fig_sent_s.update_layout(title="Sentimiento - Encuestas", template="plotly_white", height=350)
                    st.plotly_chart(fig_sent_s, use_container_width=True)

                # Tópicos Encuestas
                dist_topic_survey = topic_distribution(df_dash, "SURVEY")
                if not dist_topic_survey.empty:
                    fig_topic_s = go.Figure(data=[go.Bar(
                        x=dist_topic_survey["topic"], y=dist_topic_survey["count"],
                        marker_color="#455a64", text=dist_topic_survey["count"], textposition="auto",
                    )])
                    fig_topic_s.update_layout(title="Tópicos - Encuestas", template="plotly_white", height=350)
                    st.plotly_chart(fig_topic_s, use_container_width=True)

            st.markdown("---")

            # Evolución temporal
            st.subheader("Evolución Temporal")
            vol = temporal_volume(df_dash)
            if not vol.empty:
                fig_temp = go.Figure()
                for st_type in vol["source_type"].unique():
                    sub = vol[vol["source_type"] == st_type]
                    fig_temp.add_trace(go.Bar(x=sub["month"], y=sub["count"], name=st_type))
                fig_temp.update_layout(
                    title="Volumen por Mes y Fuente", template="plotly_white",
                    barmode="group", height=400,
                )
                st.plotly_chart(fig_temp, use_container_width=True)

            st.markdown("---")

            # Gap Analysis
            st.subheader("Análisis de Brechas (Web vs. Encuestas)")
            gap_data = {
                "Métrica": ["% Positivo", "% Negativo", "% Neutral", "CSAT (%)", "Tasa Inconsistencias (%)"],
                "Reseñas Web": [
                    kpis_web["sentimiento_positivo_pct"],
                    kpis_web["sentimiento_negativo_pct"],
                    kpis_web["sentimiento_neutral_pct"],
                    kpis_web["csat"],
                    kpis_web["tasa_inconsistencias"],
                ],
                "Encuestas": [
                    kpis_survey["sentimiento_positivo_pct"],
                    kpis_survey["sentimiento_negativo_pct"],
                    kpis_survey["sentimiento_neutral_pct"],
                    kpis_survey["csat"],
                    kpis_survey["tasa_inconsistencias"],
                ],
            }
            gap_df = pd.DataFrame(gap_data)
            gap_df["Diferencia (pp)"] = gap_df["Reseñas Web"] - gap_df["Encuestas"]
            st.dataframe(gap_df, use_container_width=True)

            # Insights automáticos
            st.subheader("Insights Automáticos")
            gap_pos = kpis_web["sentimiento_positivo_pct"] - kpis_survey["sentimiento_positivo_pct"]
            if abs(gap_pos) > 10:
                if gap_pos > 0:
                    st.info(
                        f"La percepción pública (web) es **{gap_pos:.1f}pp más positiva** que la interna (encuestas). "
                        "Esto podría indicar que los huéspedes expresan mayor satisfacción en plataformas públicas, "
                        "o que las encuestas internas capturan quejas más detalladas."
                    )
                else:
                    st.info(
                        f"Las encuestas internas son **{abs(gap_pos):.1f}pp más positivas** que las reseñas web. "
                        "Los huéspedes podrían ser más críticos en plataformas públicas, "
                        "o las encuestas capturan a un público más satisfecho."
                    )
            else:
                st.success("La percepción web y la de encuestas internas están alineadas (diferencia < 10pp).")

            top_web = topic_distribution(df_dash, "WEB")
            top_survey = topic_distribution(df_dash, "SURVEY")
            if not top_web.empty and not top_survey.empty:
                top_topic_web = top_web.iloc[0]["topic"]
                top_topic_survey = top_survey.iloc[0]["topic"]
                if top_topic_web != top_topic_survey:
                    st.info(
                        f"El tópico más mencionado en **web** es **{top_topic_web}**, "
                        f"mientras que en **encuestas** es **{top_topic_survey}**. "
                        "Esta diferencia sugiere que las prioridades de los huéspedes varían según el canal."
                    )
                else:
                    st.success(
                        f"El tópico dominante es **{top_topic_web}** tanto en web como en encuestas, "
                        "mostrando consistencia en la retroalimentación."
                    )


# ═══════════════════════════════════════════════════════════════
# PESTAÑA 4: EXPORTACIÓN PDF
# ═══════════════════════════════════════════════════════════════

with tab4:
    st.header("Exportación de Informe PDF")

    all_data = get_all_feedback_with_analysis(conn)
    if not all_data:
        st.warning("No hay datos. Cargue y procese registros primero.")
    else:
        df_export = pd.DataFrame(all_data)
        processed_count = df_export["sentiment"].notna().sum()

        if processed_count == 0:
            st.warning("No hay registros procesados. Ejecute el procesamiento NLP antes de generar el informe.")
        else:
            st.info(f"Se generará el informe con **{processed_count}** registros procesados.")

            # Cargar encuestas raw para KPIs específicos
            if os.path.exists(SURVEYS_PATH):
                df_surveys_raw = pd.read_csv(SURVEYS_PATH)
            else:
                df_surveys_raw = pd.DataFrame()

            if st.button("Generar Informe PDF", key="btn_pdf"):
                with st.spinner("Generando informe PDF..."):
                    try:
                        pdf_bytes = generate_pdf(df_export, df_surveys_raw, hotel_name)
                        st.success("Informe PDF generado exitosamente.")
                        st.download_button(
                            label="Descargar Informe PDF",
                            data=pdf_bytes,
                            file_name=f"informe_{hotel_name.replace(' ', '_').lower()}_{pd.Timestamp.now().strftime('%Y%m%d')}.pdf",
                            mime="application/pdf",
                        )
                    except Exception as e:
                        st.error(f"Error generando el PDF: {e}")

    st.markdown("---")
    st.subheader("Registros del Log")
    logs = conn.execute("SELECT * FROM logs ORDER BY timestamp DESC LIMIT 50").fetchall()
    if logs:
        log_cols = ["ID", "Evento", "Timestamp", "Latencia (ms)", "Estado", "Prompt Version"]
        st.dataframe(pd.DataFrame(logs, columns=log_cols), use_container_width=True)
    else:
        st.info("No hay eventos registrados aún.")
