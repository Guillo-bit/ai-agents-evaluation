"""Aplicación principal Streamlit — Análisis de Feedback Hotelero."""

import random
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database
import sample_data
import nlp_processor
import kpis
import pdf_report

# --- Determinismo ---
random.seed(42)
np.random.seed(42)

PROMPT_VERSION = "v1.0"


def _init():
    database.init_db()
    sample_data.generate_sample_data()


def _load_file(uploaded, file_type: str) -> pd.DataFrame | None:
    if uploaded is None:
        return None
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded)
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    else:
        st.error(f"Formato no soportado: {name}. Use CSV o Excel.")
        return None


def _ingest_web_reviews(df: pd.DataFrame, col_map: dict) -> int:
    count = 0
    df = df.sort_values(by=col_map["fecha"]).reset_index(drop=True)
    for _, row in df.iterrows():
        text = str(row[col_map["comentario"]])[:500]
        rating = float(row[col_map["calificacion"]])
        date = str(row[col_map["fecha"]])
        source = str(row[col_map["fuente"]])
        if database.insert_feedback(text, rating, date, source, "WEB"):
            count += 1
    return count


def _ingest_surveys(df: pd.DataFrame, col_map: dict) -> int:
    count = 0
    df = df.sort_values(by=col_map["fecha"]).reset_index(drop=True)
    for _, row in df.iterrows():
        text = str(row[col_map["comentario"]])[:500]
        nps_val = float(row[col_map["nps"]]) if col_map.get("nps") else None
        date = str(row[col_map["fecha"]])
        source_id = str(row[col_map["id"]]) if col_map.get("id") else "SURVEY"
        rating = nps_val if nps_val is not None else 5.0
        if database.insert_feedback(text, rating, date, source_id, "SURVEY"):
            count += 1
    return count


# =============================================
# INTERFAZ STREAMLIT
# =============================================

st.set_page_config(page_title="Análisis Feedback Hotelero", layout="wide")
_init()

# --- Sidebar ---
st.sidebar.title("Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Mi Hotel")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
if st.sidebar.button("Hard Reset", type="secondary"):
    st.sidebar.warning("¿Está seguro? Esto borrará todos los datos procesados.")
    if st.sidebar.button("Confirmar Reset", type="primary"):
        database.hard_reset()
        database.init_db()
        st.sidebar.success("Base de datos reiniciada correctamente.")
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption(f"Versión prompt: {PROMPT_VERSION}")
fb_count = database.get_feedback_count()
proc_count = database.get_processed_count()
st.sidebar.metric("Registros cargados", fb_count)
st.sidebar.metric("Registros procesados", proc_count)

# --- Pestañas principales ---
tab1, tab2, tab3, tab4 = st.tabs([
    "Gestión de Datos",
    "Procesamiento NLP",
    "Dashboard",
    "Exportación PDF",
])

# =============================================
# TAB 1: GESTIÓN DE DATOS
# =============================================
with tab1:
    st.header("Gestión de Datos")
    st.markdown("Cargue y mapee los archivos de reseñas web y encuestas internas.")

    col_left, col_right = st.columns(2)

    # --- Reseñas Web ---
    with col_left:
        st.subheader("Reseñas Web")
        use_sample_web = st.checkbox("Usar datos de ejemplo (web)", value=True, key="sample_web")

        if use_sample_web:
            df_web = pd.read_csv(sample_data.WEB_PATH)
            st.success(f"Datos de ejemplo cargados: {len(df_web)} registros")
            st.dataframe(df_web.head(5), use_container_width=True)
        else:
            uploaded_web = st.file_uploader("Cargar archivo de reseñas", type=["csv", "xlsx"], key="upload_web")
            df_web = _load_file(uploaded_web, "web")
            if df_web is not None:
                st.dataframe(df_web.head(5), use_container_width=True)

        if df_web is not None:
            st.markdown("**Mapeo de columnas:**")
            cols_web = list(df_web.columns)
            map_fuente = st.selectbox("Columna Fuente", cols_web, index=cols_web.index("Fuente") if "Fuente" in cols_web else 0, key="map_fuente")
            map_fecha_web = st.selectbox("Columna Fecha", cols_web, index=cols_web.index("Fecha") if "Fecha" in cols_web else 0, key="map_fecha_web")
            map_calif = st.selectbox("Columna Calificación", cols_web, index=cols_web.index("Calificacion") if "Calificacion" in cols_web else 0, key="map_calif")
            map_comentario_web = st.selectbox("Columna Comentario", cols_web, index=cols_web.index("Comentario") if "Comentario" in cols_web else 0, key="map_com_web")

            if st.button("Cargar Reseñas Web", key="btn_web"):
                with st.spinner("Cargando reseñas web..."):
                    col_map = {"fuente": map_fuente, "fecha": map_fecha_web, "calificacion": map_calif, "comentario": map_comentario_web}
                    inserted = _ingest_web_reviews(df_web, col_map)
                    database.log_event("ingest_web", 0, "SUCCESS", PROMPT_VERSION)
                if inserted > 0:
                    st.success(f"{inserted} reseñas web cargadas correctamente.")
                else:
                    st.info("No se cargaron registros nuevos (posibles duplicados).")
                st.rerun()

    # --- Encuestas ---
    with col_right:
        st.subheader("Encuestas Internas")
        use_sample_survey = st.checkbox("Usar datos de ejemplo (encuestas)", value=True, key="sample_survey")

        if use_sample_survey:
            df_survey = pd.read_csv(sample_data.SURVEY_PATH)
            st.success(f"Datos de ejemplo cargados: {len(df_survey)} registros")
            st.dataframe(df_survey.head(5), use_container_width=True)
        else:
            uploaded_survey = st.file_uploader("Cargar archivo de encuestas", type=["csv", "xlsx"], key="upload_survey")
            df_survey = _load_file(uploaded_survey, "survey")
            if df_survey is not None:
                st.dataframe(df_survey.head(5), use_container_width=True)

        if df_survey is not None:
            st.markdown("**Mapeo de columnas:**")
            cols_survey = list(df_survey.columns)
            map_id = st.selectbox("Columna ID", cols_survey, index=cols_survey.index("ID") if "ID" in cols_survey else 0, key="map_id")
            map_fecha_survey = st.selectbox("Columna Fecha", cols_survey, index=cols_survey.index("Fecha") if "Fecha" in cols_survey else 0, key="map_fecha_survey")
            map_nps = st.selectbox("Columna NPS", cols_survey, index=cols_survey.index("NPS") if "NPS" in cols_survey else 0, key="map_nps")
            map_comentario_survey = st.selectbox("Columna Comentario", cols_survey, index=cols_survey.index("Comentario") if "Comentario" in cols_survey else 0, key="map_com_survey")

            if st.button("Cargar Encuestas", key="btn_survey"):
                with st.spinner("Cargando encuestas..."):
                    col_map = {"id": map_id, "fecha": map_fecha_survey, "nps": map_nps, "comentario": map_comentario_survey}
                    inserted = _ingest_surveys(df_survey, col_map)
                    database.log_event("ingest_survey", 0, "SUCCESS", PROMPT_VERSION)
                if inserted > 0:
                    st.success(f"{inserted} encuestas cargadas correctamente.")
                else:
                    st.info("No se cargaron registros nuevos (posibles duplicados).")
                st.rerun()

# =============================================
# TAB 2: PROCESAMIENTO NLP
# =============================================
with tab2:
    st.header("Procesamiento NLP")

    pending = database.get_pending_feedback()
    st.info(f"Registros pendientes de análisis: **{len(pending)}**")

    if len(pending) == 0:
        st.success("Todos los registros han sido procesados.")
        df_all = kpis.load_full_dataframe()
        if not df_all.empty:
            st.subheader("Vista previa de resultados")
            display_cols = ["id", "text", "rating", "source_type", "sentiment", "topic", "confidence", "inconsistency_flag", "status"]
            available_cols = [c for c in display_cols if c in df_all.columns]
            st.dataframe(df_all[available_cols], use_container_width=True)
    else:
        if not api_key:
            st.warning("Ingrese su API Key de OpenAI en la barra lateral para procesar los registros.")
        else:
            if st.button("Analizar Registros Pendientes", type="primary"):
                progress_bar = st.progress(0, text="Procesando registros...")

                def update_progress(pct):
                    progress_bar.progress(pct, text=f"Procesando... {int(pct * 100)}%")

                with st.spinner("Analizando comentarios con gpt-4o-mini..."):
                    stats = nlp_processor.process_pending(api_key, progress_callback=update_progress)

                progress_bar.progress(1.0, text="Procesamiento completado")
                st.success(
                    f"Procesamiento completado: {stats['success']} exitosos, {stats['failed']} fallidos "
                    f"de {stats['total']} registros."
                )
                st.rerun()

# =============================================
# TAB 3: DASHBOARD
# =============================================
with tab3:
    st.header("Dashboard de Inspección")

    df_full = kpis.load_full_dataframe()
    if df_full.empty or "sentiment" not in df_full.columns or df_full["sentiment"].isna().all():
        st.warning("No hay datos procesados. Cargue datos y ejecute el procesamiento NLP primero.")
    else:
        kpi_data = kpis.get_all_kpis()

        # --- KPIs ---
        st.subheader("Indicadores Clave de Desempeño")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("NPS", f"{kpi_data['nps']:.1f}" if kpi_data["nps"] is not None else "N/A")
        k2.metric("CSAT Global", f"{kpi_data['csat_global']:.1f}%" if kpi_data["csat_global"] is not None else "N/A")
        k3.metric("CES Web", f"{kpi_data['ces_web']:.2f}" if kpi_data["ces_web"] is not None else "N/A")
        k4.metric("Sat. Llegada", f"{kpi_data['sat_llegada']:.1f}%" if kpi_data["sat_llegada"] is not None else "N/A")
        k5.metric("Inconsistencias", f"{kpi_data['inconsistency_rate']:.1f}%" if kpi_data["inconsistency_rate"] is not None else "N/A")

        st.markdown("---")

        # --- Gráficas ---
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Sentimiento por Fuente")
            df_proc = df_full.dropna(subset=["sentiment"])
            if not df_proc.empty:
                fig_sent = px.histogram(
                    df_proc, x="sentiment", color="source_type",
                    barmode="group",
                    labels={"sentiment": "Sentimiento", "source_type": "Fuente", "count": "Cantidad"},
                    color_discrete_map={"WEB": "#1a237e", "SURVEY": "#e65100"},
                    template="plotly_white",
                )
                fig_sent.update_layout(title="Distribución de Sentimiento", bargap=0.2)
                st.plotly_chart(fig_sent, use_container_width=True)

        with col_b:
            st.subheader("Tópicos por Fuente")
            if not df_proc.empty:
                fig_topic = px.histogram(
                    df_proc, x="topic", color="source_type",
                    barmode="group",
                    labels={"topic": "Tópico", "source_type": "Fuente", "count": "Cantidad"},
                    color_discrete_map={"WEB": "#1a237e", "SURVEY": "#e65100"},
                    template="plotly_white",
                )
                fig_topic.update_layout(title="Distribución de Tópicos", bargap=0.2)
                st.plotly_chart(fig_topic, use_container_width=True)

        # --- Evolución Temporal ---
        st.subheader("Evolución Temporal del Volumen")
        temporal = kpis.get_temporal_volume()
        if not temporal.empty:
            fig_temp = px.bar(
                temporal, x="month", y="count", color="source_type",
                barmode="group",
                labels={"month": "Mes", "count": "Cantidad", "source_type": "Fuente"},
                color_discrete_map={"WEB": "#1a237e", "SURVEY": "#e65100"},
                template="plotly_white",
            )
            fig_temp.update_layout(title="Volumen de Feedback por Mes")
            st.plotly_chart(fig_temp, use_container_width=True)

        # --- Gap Analysis ---
        st.subheader("Análisis de Brechas (Gap Analysis)")
        gap_df = kpis.get_gap_analysis()
        if not gap_df.empty:
            col_gap1, col_gap2 = st.columns(2)
            with col_gap1:
                st.dataframe(gap_df.style.format("{:.1f}%"), use_container_width=True)

            with col_gap2:
                gap_reset = gap_df.reset_index()
                gap_melted = gap_reset.melt(id_vars="source_type", var_name="Sentimiento", value_name="Porcentaje")
                fig_gap = px.bar(
                    gap_melted, x="Sentimiento", y="Porcentaje", color="source_type",
                    barmode="group",
                    labels={"source_type": "Fuente"},
                    color_discrete_map={"WEB": "#1a237e", "SURVEY": "#e65100"},
                    template="plotly_white",
                )
                fig_gap.update_layout(title="Comparativa Web vs Encuestas (%)")
                st.plotly_chart(fig_gap, use_container_width=True)

            # Insights automáticos
            st.subheader("Insights Automáticos")
            insights = pdf_report._generate_insights(kpi_data, gap_df)
            for insight in insights:
                st.markdown(f"- {insight}")

# =============================================
# TAB 4: EXPORTACIÓN PDF
# =============================================
with tab4:
    st.header("Exportación de Informe PDF")

    df_check = kpis.load_full_dataframe()
    if df_check.empty or "sentiment" not in df_check.columns or df_check["sentiment"].isna().all():
        st.warning("No hay datos procesados. Complete el procesamiento NLP antes de generar el informe.")
    else:
        st.markdown(
            "El informe PDF incluirá:\n"
            "1. **Portada profesional** con nombre del hotel y fecha\n"
            "2. **Resumen ejecutivo** con tabla comparativa de KPIs\n"
            "3. **Análisis de reputación web** (sentimiento y tópicos)\n"
            "4. **Análisis de operación interna** (encuestas)\n"
            "5. **Diagnóstico de brechas** y recomendaciones estratégicas"
        )

        include_charts = st.checkbox("Incluir gráficas en el PDF", value=False,
                                     help="Requiere kaleido instalado para exportar gráficas como imagen.")

        if st.button("Generar Informe PDF", type="primary"):
            with st.spinner("Generando informe PDF..."):
                chart_figs = None
                if include_charts:
                    try:
                        df_proc = df_check.dropna(subset=["sentiment"])
                        chart_figs = {}

                        df_web_only = df_proc[df_proc["source_type"] == "WEB"]
                        df_survey_only = df_proc[df_proc["source_type"] == "SURVEY"]

                        if not df_web_only.empty:
                            chart_figs["sentiment_web"] = px.pie(
                                df_web_only.groupby("sentiment").size().reset_index(name="count"),
                                names="sentiment", values="count", title="Sentimiento Web",
                                template="plotly_white",
                            )
                            chart_figs["topic_web"] = px.bar(
                                df_web_only.groupby("topic").size().reset_index(name="count"),
                                x="topic", y="count", title="Tópicos Web",
                                template="plotly_white",
                            )
                        if not df_survey_only.empty:
                            chart_figs["sentiment_survey"] = px.pie(
                                df_survey_only.groupby("sentiment").size().reset_index(name="count"),
                                names="sentiment", values="count", title="Sentimiento Encuestas",
                                template="plotly_white",
                            )
                            chart_figs["topic_survey"] = px.bar(
                                df_survey_only.groupby("topic").size().reset_index(name="count"),
                                x="topic", y="count", title="Tópicos Encuestas",
                                template="plotly_white",
                            )

                        gap_df = kpis.get_gap_analysis()
                        if not gap_df.empty:
                            gap_reset = gap_df.reset_index()
                            gap_melted = gap_reset.melt(id_vars="source_type", var_name="Sentimiento", value_name="Porcentaje")
                            chart_figs["gap"] = px.bar(
                                gap_melted, x="Sentimiento", y="Porcentaje", color="source_type",
                                barmode="group", title="Gap Analysis",
                                template="plotly_white",
                            )
                    except Exception as e:
                        st.warning(f"No se pudieron generar gráficas para PDF: {e}")
                        chart_figs = None

                pdf_bytes = pdf_report.generate_pdf(hotel_name, chart_figs)
                database.log_event("pdf_generation", 0, "SUCCESS", PROMPT_VERSION)

            st.success("Informe PDF generado correctamente.")
            st.download_button(
                label="Descargar Informe PDF",
                data=pdf_bytes,
                file_name=f"informe_{hotel_name.replace(' ', '_').lower()}.pdf",
                mime="application/pdf",
            )
