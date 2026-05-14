import random
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

random.seed(42)
np.random.seed(42)

import database as db
import data_generator
import nlp_processor
import kpi_calculator
import pdf_report

PROMPT_VERSION = "v1.0"

st.set_page_config(
    page_title="Análisis de Experiencia del Huésped",
    page_icon="🏨",
    layout="wide",
)

# --- Inicialización ---
data_generator.ensure_sample_data()
conn = db.get_connection()
db.init_tables(conn)

# --- Sidebar ---
st.sidebar.title("Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Mi Hotel")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
if st.sidebar.button("Hard Reset", type="secondary"):
    st.sidebar.warning("¿Estás seguro? Esto borrará todos los datos procesados.")
    st.session_state["confirm_reset"] = True

if st.session_state.get("confirm_reset"):
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Confirmar"):
        db.hard_reset(conn)
        st.session_state["confirm_reset"] = False
        st.sidebar.success("Base de datos reiniciada correctamente.")
        st.rerun()
    if col2.button("Cancelar"):
        st.session_state["confirm_reset"] = False
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.info(
    f"**Registros cargados:** {db.get_feedback_count(conn)}\n\n"
    f"**Registros procesados:** {db.get_processed_count(conn)}\n\n"
    f"**Prompt version:** {PROMPT_VERSION}"
)

# --- Pestañas ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Gestión de Datos",
    "🧠 Procesamiento NLP",
    "📊 Dashboard",
    "📄 Exportación PDF",
])

# ===================== TAB 1: GESTIÓN DE DATOS =====================
with tab1:
    st.header("Gestión de Datos")
    st.markdown("Carga y mapea reseñas web y encuestas internas.")

    col_web, col_survey = st.columns(2)

    # --- Reseñas Web ---
    with col_web:
        st.subheader("Reseñas Web")

        web_source = st.radio(
            "Fuente de datos (Web):",
            ["Archivo de ejemplo", "Subir archivo"],
            key="web_source",
        )

        web_df = None
        if web_source == "Archivo de ejemplo":
            if os.path.exists(data_generator.WEB_REVIEWS_PATH):
                web_df = pd.read_csv(data_generator.WEB_REVIEWS_PATH)
                st.success(f"Archivo de ejemplo cargado: {len(web_df)} registros.")
        else:
            uploaded_web = st.file_uploader(
                "Subir CSV/Excel de reseñas web",
                type=["csv", "xlsx"],
                key="upload_web",
            )
            if uploaded_web:
                if uploaded_web.name.endswith(".csv"):
                    web_df = pd.read_csv(uploaded_web)
                else:
                    web_df = pd.read_excel(uploaded_web)
                st.success(f"Archivo cargado: {len(web_df)} registros.")

        if web_df is not None:
            st.dataframe(web_df.head(10), use_container_width=True)

            st.markdown("**Mapeo de columnas:**")
            cols = web_df.columns.tolist()
            col_text = st.selectbox("Columna de comentario (Web)", cols,
                                    index=cols.index("Comentario") if "Comentario" in cols else 0,
                                    key="web_text_col")
            col_rating = st.selectbox("Columna de calificación (Web)", cols,
                                      index=cols.index("Calificacion") if "Calificacion" in cols else 0,
                                      key="web_rating_col")
            col_date = st.selectbox("Columna de fecha (Web)", cols,
                                    index=cols.index("Fecha") if "Fecha" in cols else 0,
                                    key="web_date_col")
            col_source = st.selectbox("Columna de fuente (Web)", cols,
                                      index=cols.index("Fuente") if "Fuente" in cols else 0,
                                      key="web_source_col")

            if st.button("Cargar reseñas web a la base de datos", key="load_web"):
                loaded = 0
                duplicates = 0
                with st.spinner("Cargando reseñas web..."):
                    for _, row in web_df.iterrows():
                        text = str(row[col_text])
                        rating = float(row[col_rating]) if pd.notna(row[col_rating]) else 0.0
                        date = str(row[col_date])
                        source_name = str(row[col_source])
                        ok = db.insert_feedback(conn, text, rating, date, source_name, "WEB")
                        if ok:
                            loaded += 1
                        else:
                            duplicates += 1
                st.success(f"Cargados: {loaded} | Duplicados omitidos: {duplicates}")

    # --- Encuestas ---
    with col_survey:
        st.subheader("Encuestas Internas")

        survey_source = st.radio(
            "Fuente de datos (Encuestas):",
            ["Archivo de ejemplo", "Subir archivo"],
            key="survey_source",
        )

        survey_df = None
        if survey_source == "Archivo de ejemplo":
            if os.path.exists(data_generator.SURVEYS_PATH):
                survey_df = pd.read_csv(data_generator.SURVEYS_PATH)
                st.success(f"Archivo de ejemplo cargado: {len(survey_df)} registros.")
        else:
            uploaded_survey = st.file_uploader(
                "Subir CSV/Excel de encuestas",
                type=["csv", "xlsx"],
                key="upload_survey",
            )
            if uploaded_survey:
                if uploaded_survey.name.endswith(".csv"):
                    survey_df = pd.read_csv(uploaded_survey)
                else:
                    survey_df = pd.read_excel(uploaded_survey)
                st.success(f"Archivo cargado: {len(survey_df)} registros.")

        if survey_df is not None:
            st.dataframe(survey_df.head(10), use_container_width=True)

            st.markdown("**Mapeo de columnas:**")
            cols_s = survey_df.columns.tolist()
            col_text_s = st.selectbox("Columna de comentario (Encuestas)", cols_s,
                                      index=cols_s.index("Comentario") if "Comentario" in cols_s else 0,
                                      key="survey_text_col")
            col_rating_s = st.selectbox("Columna de calificación/CSAT (Encuestas)", cols_s,
                                        index=cols_s.index("CSAT") if "CSAT" in cols_s else 0,
                                        key="survey_rating_col")
            col_date_s = st.selectbox("Columna de fecha (Encuestas)", cols_s,
                                      index=cols_s.index("Fecha") if "Fecha" in cols_s else 0,
                                      key="survey_date_col")
            col_source_s = st.selectbox("Columna de identificador (Encuestas)", cols_s,
                                        index=cols_s.index("ID_Encuesta") if "ID_Encuesta" in cols_s else 0,
                                        key="survey_source_col")

            if st.button("Cargar encuestas a la base de datos", key="load_survey"):
                loaded = 0
                duplicates = 0
                with st.spinner("Cargando encuestas..."):
                    for _, row in survey_df.iterrows():
                        text = str(row[col_text_s])
                        rating = float(row[col_rating_s]) if pd.notna(row[col_rating_s]) else 0.0
                        date = str(row[col_date_s])
                        source_name = str(row[col_source_s])
                        ok = db.insert_feedback(conn, text, rating, date, source_name, "SURVEY")
                        if ok:
                            loaded += 1
                        else:
                            duplicates += 1
                st.success(f"Cargados: {loaded} | Duplicados omitidos: {duplicates}")

# ===================== TAB 2: PROCESAMIENTO NLP =====================
with tab2:
    st.header("Procesamiento NLP")

    pending = db.get_pending_records(conn)
    total_feedback = db.get_feedback_count(conn)
    processed = db.get_processed_count(conn)

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Total registros", total_feedback)
    col_m2.metric("Procesados", processed)
    col_m3.metric("Pendientes", len(pending))

    if len(pending) == 0:
        st.info("No hay registros pendientes de procesar. Carga datos en la pestaña 'Gestión de Datos'.")
    else:
        st.dataframe(pending[["id", "text", "source_type", "date"]].head(20), use_container_width=True)

        if not api_key:
            st.warning("Ingresa tu API Key de OpenAI en la barra lateral para procesar.")
        else:
            if st.button("Procesar todos los registros pendientes", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_progress(current, total):
                    progress_bar.progress(current / total)
                    status_text.text(f"Procesando registro {current} de {total}...")

                with st.spinner("Analizando con gpt-4o-mini..."):
                    stats = nlp_processor.process_pending(conn, api_key, progress_callback=update_progress)

                progress_bar.progress(1.0)
                status_text.empty()

                st.success(
                    f"Procesamiento completado.\n\n"
                    f"- Total: {stats['total']}\n"
                    f"- Exitosos: {stats['success']}\n"
                    f"- Fallidos: {stats['failed']}"
                )
                st.rerun()

# ===================== TAB 3: DASHBOARD =====================
with tab3:
    st.header("Dashboard de Inspección")

    analysis_df = db.get_all_analysis(conn)

    if analysis_df.empty:
        st.info("No hay datos procesados aún. Procesa los registros en la pestaña 'Procesamiento NLP'.")
    else:
        kpis = kpi_calculator.calculate_kpis(conn)
        general = kpis.get("general", {})
        web_kpi = kpis.get("web", {})
        survey_kpi = kpis.get("survey", {})
        incons = kpis.get("inconsistencies", {})

        # KPIs globales
        st.subheader("KPIs Globales")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Registros", general.get("total_registros", 0))
        k2.metric("% Positivos", f"{round(general.get('positivos', 0) / max(general.get('total_registros', 1), 1) * 100, 1)}%")
        k3.metric("% Negativos", f"{round(general.get('negativos', 0) / max(general.get('total_registros', 1), 1) * 100, 1)}%")
        k4.metric("Confianza Prom.", general.get("confianza_promedio", 0))
        k5.metric("Inconsistencias", f"{incons.get('tasa', 0)}%")

        # KPIs encuestas
        if survey_kpi:
            st.subheader("KPIs Operativos (Encuestas)")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("NPS", survey_kpi.get("nps", "N/A"))
            s2.metric("CSAT (%)", f"{survey_kpi.get('csat', 'N/A')}%")
            s3.metric("Sat. Llegada (%)", f"{survey_kpi.get('sat_llegada', 'N/A')}%")
            s4.metric("CES", survey_kpi.get("ces", "N/A"))

        st.markdown("---")

        # Gráficas
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            st.subheader("Distribución de Sentimiento")
            sent_data = kpis.get("sentiment_distribution", {})
            fig_sent = px.pie(
                names=list(sent_data.keys()),
                values=list(sent_data.values()),
                color=list(sent_data.keys()),
                color_discrete_map={"Positivo": "#2e7d32", "Neutral": "#f57f17", "Negativo": "#c62828"},
            )
            fig_sent.update_layout(template="plotly_white")
            st.plotly_chart(fig_sent, use_container_width=True)

        with col_g2:
            st.subheader("Distribución de Tópicos")
            topic_data = kpis.get("topic_distribution", {})
            fig_topic = px.bar(
                x=list(topic_data.keys()),
                y=list(topic_data.values()),
                color=list(topic_data.keys()),
                labels={"x": "Tópico", "y": "Cantidad"},
            )
            fig_topic.update_layout(template="plotly_white", showlegend=False)
            st.plotly_chart(fig_topic, use_container_width=True)

        st.markdown("---")

        # Sentimiento por fuente
        st.subheader("Sentimiento por Fuente")
        sent_by_source = kpis.get("sentiment_by_source", pd.DataFrame())
        if not sent_by_source.empty:
            fig_sbs = px.bar(
                sent_by_source, x="source_type", y="count", color="sentiment",
                barmode="group",
                color_discrete_map={"Positivo": "#2e7d32", "Neutral": "#f57f17", "Negativo": "#c62828"},
                labels={"source_type": "Fuente", "count": "Cantidad", "sentiment": "Sentimiento"},
            )
            fig_sbs.update_layout(template="plotly_white")
            st.plotly_chart(fig_sbs, use_container_width=True)

        # Tópicos por fuente (gap analysis visual)
        st.subheader("Comparativa de Tópicos: Web vs. Encuestas")
        topic_by_source = kpis.get("topic_by_source", pd.DataFrame())
        if not topic_by_source.empty:
            fig_tbs = px.bar(
                topic_by_source, x="topic", y="count", color="source_type",
                barmode="group",
                labels={"topic": "Tópico", "count": "Cantidad", "source_type": "Fuente"},
            )
            fig_tbs.update_layout(template="plotly_white")
            st.plotly_chart(fig_tbs, use_container_width=True)

        # Evolución temporal
        st.subheader("Evolución Temporal del Volumen")
        temporal = kpis.get("temporal", pd.DataFrame())
        if not temporal.empty:
            fig_temp = px.line(
                temporal, x="month", y="count", color="sentiment",
                markers=True,
                color_discrete_map={"Positivo": "#2e7d32", "Neutral": "#f57f17", "Negativo": "#c62828"},
                labels={"month": "Mes", "count": "Cantidad", "sentiment": "Sentimiento"},
            )
            fig_temp.update_layout(template="plotly_white")
            st.plotly_chart(fig_temp, use_container_width=True)

        st.markdown("---")

        # Insights automáticos
        st.subheader("Insights Automáticos")

        total_reg = general.get("total_registros", 0)
        pos_pct = round(general.get("positivos", 0) / max(total_reg, 1) * 100, 1)
        neg_pct = round(general.get("negativos", 0) / max(total_reg, 1) * 100, 1)

        web_df = analysis_df[analysis_df["source_type"] == "WEB"]
        survey_df_dash = analysis_df[analysis_df["source_type"] == "SURVEY"]

        insights = []
        insights.append(
            f"Se analizaron **{total_reg}** registros en total. El **{pos_pct}%** refleja un "
            f"sentimiento positivo y el **{neg_pct}%** es negativo."
        )

        if not web_df.empty and not survey_df_dash.empty:
            web_neg = round(len(web_df[web_df["sentiment"] == "Negativo"]) / max(len(web_df), 1) * 100, 1)
            survey_neg = round(len(survey_df_dash[survey_df_dash["sentiment"] == "Negativo"]) / max(len(survey_df_dash), 1) * 100, 1)
            if web_neg > survey_neg:
                insights.append(
                    f"Las reseñas web muestran un **{web_neg}%** de negatividad frente a un **{survey_neg}%** "
                    f"en encuestas. La percepción pública es más negativa que la operación interna."
                )
            elif survey_neg > web_neg:
                insights.append(
                    f"Las encuestas internas muestran un **{survey_neg}%** de negatividad frente a un "
                    f"**{web_neg}%** en web. Los huéspedes expresan más insatisfacción en canales privados."
                )
            else:
                insights.append("La percepción negativa es similar en ambas fuentes.")

        if incons.get("tasa", 0) > 5:
            insights.append(
                f"La tasa de inconsistencias es del **{incons.get('tasa', 0)}%**, lo que indica "
                f"posibles problemas en la recolección de datos o expectativas desalineadas."
            )

        for insight in insights:
            st.markdown(f"- {insight}")

        st.markdown("---")

        # Tabla detallada
        st.subheader("Detalle de Registros Procesados")
        display_cols = ["unified_id", "text", "sentiment", "topic", "confidence",
                        "inconsistency_flag", "status", "source_type", "date"]
        available_cols = [c for c in display_cols if c in analysis_df.columns]
        st.dataframe(analysis_df[available_cols], use_container_width=True)

# ===================== TAB 4: EXPORTACIÓN PDF =====================
with tab4:
    st.header("Exportación de Informe PDF")

    analysis_df_pdf = db.get_all_analysis(conn)

    if analysis_df_pdf.empty:
        st.info("No hay datos procesados. Completa el procesamiento NLP antes de generar el informe.")
    else:
        st.markdown(
            "El informe PDF incluirá:\n"
            "1. **Portada profesional**\n"
            "2. **Resumen ejecutivo** con KPIs comparativos\n"
            "3. **Reputación Web** — análisis de sentimiento y tópicos públicos\n"
            "4. **Operación Interna** — análisis cualitativo de encuestas\n"
            "5. **Diagnóstico de Brechas** — Gap Analysis y recomendaciones estratégicas"
        )

        if st.button("Generar Informe PDF", type="primary"):
            with st.spinner("Generando informe PDF con gráficas y análisis..."):
                kpis_pdf = kpi_calculator.calculate_kpis(conn)
                pdf_bytes = pdf_report.generate_pdf(hotel_name, kpis_pdf, analysis_df_pdf)

            st.success("Informe PDF generado correctamente.")
            st.download_button(
                label="Descargar Informe PDF",
                data=pdf_bytes,
                file_name=f"informe_{hotel_name.replace(' ', '_').lower()}.pdf",
                mime="application/pdf",
            )
