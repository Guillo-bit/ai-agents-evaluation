"""Aplicación principal Streamlit — Sistema de Análisis de Feedback Hotelero."""

import random
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

import database as db
import sample_data
import nlp_engine
import kpis
import pdf_report

# Determinismo
random.seed(42)
np.random.seed(42)

PROMPT_VERSION = "v1.0"

# --- Configuración de página ---
st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Inicialización ---
db.init_db()
sample_data.ensure_sample_data()


# --- Sidebar ---
st.sidebar.title("Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Mi Hotel")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
if st.sidebar.button("Hard Reset", type="secondary"):
    st.session_state["confirm_reset"] = True

if st.session_state.get("confirm_reset", False):
    st.sidebar.warning("¿Está seguro? Se borrarán todos los datos procesados.")
    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("Confirmar"):
            db.hard_reset()
            st.session_state["confirm_reset"] = False
            st.success("Base de datos reiniciada correctamente.")
            st.rerun()
    with col2:
        if st.button("Cancelar"):
            st.session_state["confirm_reset"] = False
            st.rerun()

st.sidebar.markdown("---")
st.sidebar.info(
    f"Registros cargados: {db.count_feedback()}\n\n"
    f"Registros procesados: {db.count_processed()}"
)

# --- Título principal ---
st.title("Sistema de Análisis de Feedback Hotelero")
st.caption(f"Hotel: {hotel_name} | Versión de prompt: {PROMPT_VERSION}")

# --- Pestañas ---
tab1, tab2, tab3, tab4 = st.tabs([
    "Gestión de Datos",
    "Procesamiento NLP",
    "Dashboard de Inspección",
    "Exportación PDF",
])

# ================================================================
# TAB 1: GESTIÓN DE DATOS
# ================================================================
with tab1:
    st.header("Gestión de Datos")

    col_web, col_survey = st.columns(2)

    # --- Reseñas Web ---
    with col_web:
        st.subheader("Reseñas Web")

        web_source = st.radio(
            "Fuente de datos web:",
            ["Archivo de ejemplo", "Subir archivo"],
            key="web_source",
        )

        if web_source == "Archivo de ejemplo":
            web_path = os.path.join("data", "web_reviews_sample.csv")
            if os.path.exists(web_path):
                df_web = pd.read_csv(web_path)
                st.success(f"Archivo de ejemplo cargado: {len(df_web)} registros")
                st.dataframe(df_web.head(10), use_container_width=True)
            else:
                st.error("Archivo de ejemplo no encontrado.")
                df_web = None
        else:
            uploaded_web = st.file_uploader("Subir CSV/Excel de reseñas web", type=["csv", "xlsx"], key="upload_web")
            if uploaded_web:
                if uploaded_web.name.endswith(".csv"):
                    df_web = pd.read_csv(uploaded_web)
                else:
                    df_web = pd.read_excel(uploaded_web)
                st.success(f"Archivo cargado: {len(df_web)} registros")
                st.dataframe(df_web.head(10), use_container_width=True)
            else:
                df_web = None

        if df_web is not None:
            st.markdown("**Mapeo de columnas:**")
            cols = list(df_web.columns)
            col_text_web = st.selectbox("Columna de texto (comentario):", cols, index=cols.index("Comentario") if "Comentario" in cols else 0, key="col_text_web")
            col_rating_web = st.selectbox("Columna de calificación (1-5):", cols, index=cols.index("Calificación") if "Calificación" in cols else 0, key="col_rating_web")
            col_date_web = st.selectbox("Columna de fecha:", cols, index=cols.index("Fecha") if "Fecha" in cols else 0, key="col_date_web")
            col_source_web = st.selectbox("Columna de fuente:", cols, index=cols.index("Fuente") if "Fuente" in cols else 0, key="col_source_web")

            if st.button("Cargar Reseñas Web a la Base de Datos", key="load_web"):
                loaded = 0
                duplicates = 0
                with st.spinner("Cargando reseñas web..."):
                    df_sorted = df_web.sort_values(by=col_date_web, ascending=True)
                    for _, row in df_sorted.iterrows():
                        text = str(row[col_text_web])[:500]
                        rating = float(row[col_rating_web]) if pd.notna(row[col_rating_web]) else None
                        date = str(row[col_date_web])
                        source_name = str(row[col_source_web])
                        success = db.insert_feedback(text, rating, date, source_name, "WEB")
                        if success:
                            loaded += 1
                        else:
                            duplicates += 1
                st.success(f"Reseñas web cargadas: {loaded} nuevas, {duplicates} duplicadas (omitidas).")

    # --- Encuestas ---
    with col_survey:
        st.subheader("Encuestas Internas")

        survey_source = st.radio(
            "Fuente de datos de encuestas:",
            ["Archivo de ejemplo", "Subir archivo"],
            key="survey_source",
        )

        if survey_source == "Archivo de ejemplo":
            survey_path = os.path.join("data", "internal_surveys_sample.csv")
            if os.path.exists(survey_path):
                df_survey = pd.read_csv(survey_path)
                st.success(f"Archivo de ejemplo cargado: {len(df_survey)} registros")
                st.dataframe(df_survey.head(10), use_container_width=True)
            else:
                st.error("Archivo de ejemplo no encontrado.")
                df_survey = None
        else:
            uploaded_survey = st.file_uploader("Subir CSV/Excel de encuestas", type=["csv", "xlsx"], key="upload_survey")
            if uploaded_survey:
                if uploaded_survey.name.endswith(".csv"):
                    df_survey = pd.read_csv(uploaded_survey)
                else:
                    df_survey = pd.read_excel(uploaded_survey)
                st.success(f"Archivo cargado: {len(df_survey)} registros")
                st.dataframe(df_survey.head(10), use_container_width=True)
            else:
                df_survey = None

        if df_survey is not None:
            st.markdown("**Mapeo de columnas:**")
            cols_s = list(df_survey.columns)
            col_text_survey = st.selectbox("Columna de texto (comentario):", cols_s, index=cols_s.index("Comentario") if "Comentario" in cols_s else 0, key="col_text_survey")
            col_rating_survey = st.selectbox("Columna de calificación (NPS 0-10):", cols_s, index=cols_s.index("NPS") if "NPS" in cols_s else 0, key="col_rating_survey")
            col_date_survey = st.selectbox("Columna de fecha:", cols_s, index=cols_s.index("Fecha") if "Fecha" in cols_s else 0, key="col_date_survey")
            col_source_survey = st.selectbox("Columna de ID encuesta:", cols_s, index=cols_s.index("ID_Encuesta") if "ID_Encuesta" in cols_s else 0, key="col_source_survey")

            if st.button("Cargar Encuestas a la Base de Datos", key="load_survey"):
                loaded = 0
                duplicates = 0
                with st.spinner("Cargando encuestas..."):
                    df_sorted = df_survey.sort_values(by=col_date_survey, ascending=True)
                    for _, row in df_sorted.iterrows():
                        text = str(row[col_text_survey])[:500]
                        rating = float(row[col_rating_survey]) if pd.notna(row[col_rating_survey]) else None
                        date = str(row[col_date_survey])
                        source_name = str(row[col_source_survey])
                        success = db.insert_feedback(text, rating, date, source_name, "SURVEY")
                        if success:
                            loaded += 1
                        else:
                            duplicates += 1
                st.success(f"Encuestas cargadas: {loaded} nuevas, {duplicates} duplicadas (omitidas).")

    # --- Estado actual ---
    st.markdown("---")
    st.subheader("Estado de la Base de Datos")
    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.metric("Total de registros", db.count_feedback())
    with col_info2:
        st.metric("Registros procesados", db.count_processed())
    with col_info3:
        pending = db.count_feedback() - db.count_processed()
        st.metric("Pendientes de procesar", pending)

# ================================================================
# TAB 2: PROCESAMIENTO NLP
# ================================================================
with tab2:
    st.header("Procesamiento NLP")

    pending_count = db.count_feedback() - db.count_processed()

    if pending_count == 0:
        st.info("No hay registros pendientes de procesar. Cargue datos en la pestaña 'Gestión de Datos'.")
    else:
        st.warning(f"Hay **{pending_count}** registros pendientes de procesar.")

        if not api_key:
            st.error("Ingrese la API Key de OpenAI en la barra lateral para continuar.")
        else:
            if st.button("Analizar TODOS los registros pendientes", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_progress(current, total):
                    progress_bar.progress(current / total)
                    status_text.text(f"Procesando registro {current} de {total}...")

                with st.spinner("Procesando con NLP..."):
                    total_processed = nlp_engine.process_all_pending(api_key, update_progress)

                progress_bar.progress(1.0)
                status_text.text("")
                st.success(f"Procesamiento completado: {total_processed} registros analizados.")

                db.insert_log(
                    event="NLP_PROCESS_ALL_COMPLETE",
                    latency_ms=0,
                    status="SUCCESS",
                    prompt_version=PROMPT_VERSION,
                )

    # Mostrar resultados procesados
    st.markdown("---")
    st.subheader("Resultados del Análisis")

    df_analysis = db.get_analysis_dataframe()
    if not df_analysis.empty:
        st.dataframe(
            df_analysis[["text", "source_type", "sentiment", "topic", "confidence", "inconsistency_flag", "status"]],
            use_container_width=True,
        )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.metric("Exitosos", len(df_analysis[df_analysis["status"] == "SUCCESS"]))
        with col_s2:
            st.metric("Fallidos", len(df_analysis[df_analysis["status"] == "FAILED"]))
    else:
        st.info("Aún no hay resultados de análisis.")

    # Logs
    st.markdown("---")
    st.subheader("Registro de Eventos (Logs)")
    df_logs = db.get_logs_dataframe()
    if not df_logs.empty:
        st.dataframe(df_logs.head(50), use_container_width=True)

# ================================================================
# TAB 3: DASHBOARD DE INSPECCIÓN
# ================================================================
with tab3:
    st.header("Dashboard de Inspección")

    df_dash = db.get_analysis_dataframe()

    if df_dash.empty:
        st.info("No hay datos procesados para mostrar. Ejecute el procesamiento NLP primero.")
    else:
        # KPIs Cards
        kpi_data = kpis.compute_kpis()
        survey_path = os.path.join("data", "internal_surveys_sample.csv")

        sat_llegada = kpis.compute_sat_llegada(survey_path) if os.path.exists(survey_path) else None
        nps_csv = kpis.compute_nps_from_csv(survey_path) if os.path.exists(survey_path) else None
        csat_csv = kpis.compute_csat_from_csv(survey_path) if os.path.exists(survey_path) else None

        col_k1, col_k2, col_k3, col_k4, col_k5 = st.columns(5)
        with col_k1:
            nps_val = nps_csv if nps_csv is not None else kpi_data.get("nps", "N/A")
            st.metric("NPS", f"{nps_val}")
        with col_k2:
            csat_val = csat_csv if csat_csv is not None else kpi_data.get("csat", "N/A")
            st.metric("CSAT", f"{csat_val}%")
        with col_k3:
            st.metric("CES", f"{kpi_data.get('ces', 'N/A')}")
        with col_k4:
            st.metric("Sat. Llegada", f"{sat_llegada}%" if sat_llegada else "N/A")
        with col_k5:
            st.metric("Inconsistencias", f"{kpi_data['inconsistency_rate']}%")

        st.markdown("---")

        # Sentimiento General
        col_chart1, col_chart2 = st.columns(2)

        with col_chart1:
            st.subheader("Distribución de Sentimiento")
            sent_data = kpi_data["sentiment_distribution"]
            if sent_data:
                color_map = {"Positivo": "#2ecc71", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
                fig_sent = go.Figure(data=[go.Pie(
                    labels=list(sent_data.keys()),
                    values=list(sent_data.values()),
                    marker=dict(colors=[color_map.get(k, "#95a5a6") for k in sent_data.keys()]),
                    hole=0.4,
                    textinfo="label+percent+value",
                )])
                fig_sent.update_layout(template="plotly_white", height=400)
                st.plotly_chart(fig_sent, use_container_width=True)

        with col_chart2:
            st.subheader("Distribución de Tópicos")
            topic_data = kpi_data["topic_distribution"]
            if topic_data:
                fig_topic = go.Figure(data=[go.Bar(
                    x=list(topic_data.keys()),
                    y=list(topic_data.values()),
                    marker_color="#3498db",
                )])
                fig_topic.update_layout(
                    template="plotly_white",
                    xaxis_title="Tópico",
                    yaxis_title="Cantidad",
                    height=400,
                )
                st.plotly_chart(fig_topic, use_container_width=True)

        st.markdown("---")

        # Comparativa Web vs Encuestas
        st.subheader("Comparativa: Reseñas Web vs. Encuestas")
        col_comp1, col_comp2 = st.columns(2)

        with col_comp1:
            st.markdown("**Sentimiento - Reseñas Web**")
            web_sent = kpi_data.get("web_sentiment", {})
            if web_sent:
                fig_ws = go.Figure(data=[go.Pie(
                    labels=list(web_sent.keys()),
                    values=list(web_sent.values()),
                    marker=dict(colors=[color_map.get(k, "#95a5a6") for k in web_sent.keys()]),
                    hole=0.4,
                    textinfo="label+percent+value",
                )])
                fig_ws.update_layout(template="plotly_white", height=350)
                st.plotly_chart(fig_ws, use_container_width=True)

        with col_comp2:
            st.markdown("**Sentimiento - Encuestas**")
            survey_sent = kpi_data.get("survey_sentiment", {})
            if survey_sent:
                fig_ss = go.Figure(data=[go.Pie(
                    labels=list(survey_sent.keys()),
                    values=list(survey_sent.values()),
                    marker=dict(colors=[color_map.get(k, "#95a5a6") for k in survey_sent.keys()]),
                    hole=0.4,
                    textinfo="label+percent+value",
                )])
                fig_ss.update_layout(template="plotly_white", height=350)
                st.plotly_chart(fig_ss, use_container_width=True)

        st.markdown("---")

        # Evolución temporal
        st.subheader("Evolución Temporal del Volumen de Feedback")
        df_dash["date"] = pd.to_datetime(df_dash["date"])
        grouped = df_dash.groupby([pd.Grouper(key="date", freq="W"), "source_type"]).size().reset_index(name="count")

        fig_temporal = go.Figure()
        for src in ["WEB", "SURVEY"]:
            src_data = grouped[grouped["source_type"] == src]
            fig_temporal.add_trace(go.Scatter(
                x=src_data["date"], y=src_data["count"],
                mode="lines+markers",
                name="Reseñas Web" if src == "WEB" else "Encuestas",
            ))
        fig_temporal.update_layout(
            template="plotly_white",
            xaxis_title="Fecha",
            yaxis_title="Cantidad",
            height=400,
        )
        st.plotly_chart(fig_temporal, use_container_width=True)

        st.markdown("---")

        # Gap Analysis
        st.subheader("Análisis de Brechas (Gap Analysis)")
        gaps = kpis.get_gap_analysis()
        if gaps:
            gap_rows = []
            for topic, info in gaps.items():
                gap_rows.append({
                    "Tópico": topic,
                    "% Negativo Web": info["web_negative_pct"],
                    "% Negativo Encuestas": info["survey_negative_pct"],
                    "Brecha (pp)": info["gap"],
                    "Vol. Web": info["web_count"],
                    "Vol. Encuestas": info["survey_count"],
                })
            df_gaps = pd.DataFrame(gap_rows)
            st.dataframe(df_gaps, use_container_width=True)

            # Gráfica de brechas
            fig_gap = go.Figure()
            topics = list(gaps.keys())
            web_neg = [gaps[t]["web_negative_pct"] for t in topics]
            survey_neg = [gaps[t]["survey_negative_pct"] for t in topics]

            fig_gap.add_trace(go.Bar(name="Web - % Negativo", x=topics, y=web_neg, marker_color="#e74c3c"))
            fig_gap.add_trace(go.Bar(name="Encuestas - % Negativo", x=topics, y=survey_neg, marker_color="#3498db"))
            fig_gap.update_layout(
                barmode="group",
                template="plotly_white",
                xaxis_title="Tópico",
                yaxis_title="% Sentimiento Negativo",
                height=400,
            )
            st.plotly_chart(fig_gap, use_container_width=True)

        # Insights automáticos
        st.markdown("---")
        st.subheader("Insights Automáticos")

        total_reg = kpi_data["total_registros"]
        sent_dist = kpi_data["sentiment_distribution"]
        pos_pct = (sent_dist.get("Positivo", 0) / total_reg * 100) if total_reg > 0 else 0
        neg_pct = (sent_dist.get("Negativo", 0) / total_reg * 100) if total_reg > 0 else 0

        insights = []
        if pos_pct > 50:
            insights.append(f"La mayoría del feedback ({pos_pct:.0f}%) es positivo, indicando una buena percepción general del hotel.")
        elif neg_pct > 40:
            insights.append(f"Se detecta un nivel preocupante de feedback negativo ({neg_pct:.0f}%). Se requiere atención inmediata.")

        if kpi_data["inconsistency_rate"] > 15:
            insights.append(f"La tasa de inconsistencias ({kpi_data['inconsistency_rate']}%) es elevada. Revisar la calidad de los datos de entrada.")

        topic_dist = kpi_data["topic_distribution"]
        if topic_dist:
            top_topic = max(topic_dist, key=topic_dist.get)
            insights.append(f"El tópico más mencionado es '{top_topic}' con {topic_dist[top_topic]} menciones.")

        web_s = kpi_data.get("web_sentiment", {})
        survey_s = kpi_data.get("survey_sentiment", {})
        if web_s and survey_s:
            web_pos_ratio = web_s.get("Positivo", 0) / max(sum(web_s.values()), 1) * 100
            survey_pos_ratio = survey_s.get("Positivo", 0) / max(sum(survey_s.values()), 1) * 100
            diff = abs(web_pos_ratio - survey_pos_ratio)
            if diff > 15:
                source = "web" if web_pos_ratio > survey_pos_ratio else "encuestas internas"
                insights.append(f"Existe una brecha significativa ({diff:.0f} pp) en positividad entre fuentes. Las {source} son más positivas.")

        for insight in insights:
            st.info(insight)

        if not insights:
            st.info("No se detectaron patrones destacables en los datos actuales.")

# ================================================================
# TAB 4: EXPORTACIÓN PDF
# ================================================================
with tab4:
    st.header("Exportación de Informe PDF")

    df_export = db.get_analysis_dataframe()

    if df_export.empty:
        st.info("No hay datos procesados para exportar. Ejecute el procesamiento NLP primero.")
    else:
        st.write(f"Se generará un informe para **{hotel_name}** con {len(df_export)} registros analizados.")

        if st.button("Generar Informe PDF", type="primary"):
            with st.spinner("Generando informe PDF con gráficas..."):
                survey_path = os.path.join("data", "internal_surveys_sample.csv")
                survey_csv = survey_path if os.path.exists(survey_path) else None

                try:
                    pdf_bytes = pdf_report.generate_pdf(hotel_name, survey_csv)
                    st.success("Informe PDF generado exitosamente.")

                    st.download_button(
                        label="Descargar Informe PDF",
                        data=pdf_bytes,
                        file_name=f"informe_{hotel_name.replace(' ', '_')}_{pd.Timestamp.now().strftime('%Y%m%d')}.pdf",
                        mime="application/pdf",
                    )

                    db.insert_log(
                        event="PDF_GENERATED",
                        latency_ms=0,
                        status="SUCCESS",
                        prompt_version=PROMPT_VERSION,
                    )
                except Exception as e:
                    st.error(f"Error al generar el PDF: {str(e)}")
                    db.insert_log(
                        event="PDF_GENERATION_ERROR",
                        latency_ms=0,
                        status="FAILED",
                        prompt_version=PROMPT_VERSION,
                    )
