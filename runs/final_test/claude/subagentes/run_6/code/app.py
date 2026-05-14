import streamlit as st
import pandas as pd
import numpy as np
import random
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

from database import (
    init_db, insert_feedback, get_pending_feedback,
    get_all_feedback_with_analysis, get_processed_feedback,
    hard_reset, get_feedback_count, log_event, get_connection
)
from data_generator import ensure_sample_data, WEB_REVIEWS_PATH, SURVEYS_PATH
from nlp_processor import process_all_pending
from kpi_calculator import (
    get_all_kpis, get_processed_dataframe,
    get_sentiment_distribution, get_topic_distribution,
    get_temporal_volume, get_gap_analysis
)
from pdf_generator import generate_pdf

random.seed(42)
np.random.seed(42)

PROMPT_VERSION = "v1.0"

st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
)

init_db()
ensure_sample_data()

# --- Sidebar ---
st.sidebar.title("Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel de Ejemplo")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
if st.sidebar.button("Hard Reset", type="secondary"):
    st.session_state["confirm_reset"] = True

if st.session_state.get("confirm_reset", False):
    st.sidebar.warning("¿Está seguro? Se borrarán todos los datos procesados.")
    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("Confirmar", key="confirm_yes"):
            hard_reset()
            log_event("HARD_RESET", 0, "SUCCESS", PROMPT_VERSION)
            st.session_state["confirm_reset"] = False
            st.success("Base de datos reiniciada correctamente.")
            st.rerun()
    with col2:
        if st.button("Cancelar", key="confirm_no"):
            st.session_state["confirm_reset"] = False
            st.rerun()

total, processed = get_feedback_count()
st.sidebar.markdown("---")
st.sidebar.metric("Registros totales", total)
st.sidebar.metric("Registros procesados", processed)

# --- Main ---
st.title("Sistema de Análisis de Feedback Hotelero")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Gestión de Datos",
    "🧠 Procesamiento NLP",
    "📈 Dashboard",
    "📄 Exportación PDF",
])

# ============================================================
# TAB 1: Gestión de Datos
# ============================================================
with tab1:
    st.header("Gestión de Datos")

    col_web, col_survey = st.columns(2)

    with col_web:
        st.subheader("Reseñas Web")
        uploaded_web = st.file_uploader(
            "Cargar archivo CSV/Excel de reseñas web",
            type=["csv", "xlsx"],
            key="upload_web",
        )

        if uploaded_web is not None:
            if uploaded_web.name.endswith(".csv"):
                df_web = pd.read_csv(uploaded_web)
            else:
                df_web = pd.read_excel(uploaded_web)
            st.dataframe(df_web.head(10), use_container_width=True)

            st.markdown("**Mapeo de columnas:**")
            cols = [""] + list(df_web.columns)
            col_text_web = st.selectbox("Columna de Comentario (Web)", cols, key="map_text_web")
            col_rating_web = st.selectbox("Columna de Calificación (Web)", cols, key="map_rating_web")
            col_date_web = st.selectbox("Columna de Fecha (Web)", cols, key="map_date_web")
            col_source_web = st.selectbox("Columna de Fuente (Web)", cols, key="map_source_web")

            if st.button("Importar Reseñas Web", key="btn_import_web"):
                if not col_text_web:
                    st.error("Debe seleccionar la columna de Comentario.")
                else:
                    imported = 0
                    duplicates = 0
                    with st.spinner("Importando reseñas web..."):
                        for _, row in df_web.iterrows():
                            text = str(row.get(col_text_web, ""))
                            rating = float(row[col_rating_web]) if col_rating_web and col_rating_web in row.index else None
                            date = str(row[col_date_web]) if col_date_web and col_date_web in row.index else ""
                            source = str(row[col_source_web]) if col_source_web and col_source_web in row.index else "Web"
                            result = insert_feedback(text, rating, date, source, "WEB")
                            if result:
                                imported += 1
                            else:
                                duplicates += 1
                    log_event(f"IMPORT_WEB count={imported}", 0, "SUCCESS", PROMPT_VERSION)
                    st.success(f"Importadas: {imported} reseñas. Duplicados omitidos: {duplicates}.")
                    st.rerun()

    with col_survey:
        st.subheader("Encuestas Internas")
        uploaded_survey = st.file_uploader(
            "Cargar archivo CSV/Excel de encuestas",
            type=["csv", "xlsx"],
            key="upload_survey",
        )

        if uploaded_survey is not None:
            if uploaded_survey.name.endswith(".csv"):
                df_survey = pd.read_csv(uploaded_survey)
            else:
                df_survey = pd.read_excel(uploaded_survey)
            st.dataframe(df_survey.head(10), use_container_width=True)

            st.markdown("**Mapeo de columnas:**")
            cols_s = [""] + list(df_survey.columns)
            col_text_survey = st.selectbox("Columna de Comentario (Encuesta)", cols_s, key="map_text_survey")
            col_rating_survey = st.selectbox("Columna de Calificación/NPS (Encuesta)", cols_s, key="map_rating_survey")
            col_date_survey = st.selectbox("Columna de Fecha (Encuesta)", cols_s, key="map_date_survey")
            col_source_survey = st.selectbox("Columna de ID/Fuente (Encuesta)", cols_s, key="map_source_survey")

            if st.button("Importar Encuestas", key="btn_import_survey"):
                if not col_text_survey:
                    st.error("Debe seleccionar la columna de Comentario.")
                else:
                    imported = 0
                    duplicates = 0
                    with st.spinner("Importando encuestas..."):
                        for _, row in df_survey.iterrows():
                            text = str(row.get(col_text_survey, ""))
                            rating = float(row[col_rating_survey]) if col_rating_survey and col_rating_survey in row.index else None
                            date = str(row[col_date_survey]) if col_date_survey and col_date_survey in row.index else ""
                            source = str(row[col_source_survey]) if col_source_survey and col_source_survey in row.index else "Encuesta"
                            result = insert_feedback(text, rating, date, source, "SURVEY")
                            if result:
                                imported += 1
                            else:
                                duplicates += 1
                    log_event(f"IMPORT_SURVEY count={imported}", 0, "SUCCESS", PROMPT_VERSION)
                    st.success(f"Importadas: {imported} encuestas. Duplicados omitidos: {duplicates}.")
                    st.rerun()

    st.markdown("---")
    st.subheader("Datos cargados en el sistema")
    all_data = get_all_feedback_with_analysis()
    if all_data:
        df_display = pd.DataFrame([dict(r) for r in all_data])
        st.dataframe(df_display, use_container_width=True, height=400)
    else:
        st.info("No hay datos cargados. Importe archivos CSV/Excel usando los controles anteriores.")

# ============================================================
# TAB 2: Procesamiento NLP
# ============================================================
with tab2:
    st.header("Procesamiento NLP")

    pending = get_pending_feedback()
    st.info(f"Registros pendientes de procesar: **{len(pending)}**")

    if not api_key:
        st.warning("Ingrese su API Key de OpenAI en la barra lateral para procesar los registros.")

    if st.button("Analizar Registros Pendientes", disabled=(not api_key or len(pending) == 0)):
        records = [dict(r) for r in pending]
        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_progress(current, total):
            progress_bar.progress(current / total)
            status_text.text(f"Procesando registro {current} de {total}...")

        with st.spinner("Procesando con gpt-4o-mini..."):
            start = datetime.now()
            results = process_all_pending(records, api_key, progress_callback=update_progress)
            elapsed = (datetime.now() - start).total_seconds()

        success_count = sum(1 for r in results if r["status"] == "SUCCESS")
        failed_count = sum(1 for r in results if r["status"] == "FAILED")

        progress_bar.progress(1.0)
        status_text.text("Procesamiento completado.")
        st.success(
            f"Procesamiento completado en {elapsed:.1f}s. "
            f"Exitosos: {success_count}. Fallidos: {failed_count}."
        )
        log_event(f"NLP_BATCH_COMPLETE total={len(results)} success={success_count} failed={failed_count}", elapsed * 1000, "SUCCESS", PROMPT_VERSION)
        st.rerun()

    st.markdown("---")
    st.subheader("Resultados del Análisis")
    processed_data = get_processed_feedback()
    if processed_data:
        df_proc = pd.DataFrame([dict(r) for r in processed_data])
        st.dataframe(df_proc, use_container_width=True, height=400)
    else:
        st.info("No hay registros procesados aún.")

# ============================================================
# TAB 3: Dashboard
# ============================================================
with tab3:
    st.header("Dashboard de Inspección")
    df_dash = get_processed_dataframe()

    if df_dash.empty:
        st.info("No hay datos procesados para mostrar. Procese los registros en la pestaña 'Procesamiento NLP'.")
    else:
        kpis = get_all_kpis()
        general = kpis.get("general", {})
        web_kpis = kpis.get("web", {})
        survey_kpis = kpis.get("survey", {})

        st.subheader("KPIs Principales")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Registros", general.get("total_registros", 0))
        k2.metric("CSAT Web", f"{web_kpis.get('csat', 0):.1f}%")
        k3.metric("NPS Encuestas", f"{survey_kpis.get('nps', 0):.1f}")
        k4.metric("CES General", f"{web_kpis.get('ces', 0):.2f}")
        k5.metric("Inconsistencias", f"{general.get('tasa_inconsistencias', 0):.1f}%")

        st.markdown("---")

        col_sent, col_topic = st.columns(2)

        with col_sent:
            st.subheader("Distribución de Sentimiento")
            sent_dist = get_sentiment_distribution(df_dash)
            if not sent_dist.empty:
                color_map = {"Positivo": "#2ecc71", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
                fig_sent = px.bar(
                    sent_dist, x="sentiment", y="count", color="source_type",
                    barmode="group", template="plotly_white",
                    labels={"sentiment": "Sentimiento", "count": "Cantidad", "source_type": "Fuente"},
                    title="Sentimiento por Fuente",
                )
                st.plotly_chart(fig_sent, use_container_width=True)

        with col_topic:
            st.subheader("Distribución de Tópicos")
            topic_dist = get_topic_distribution(df_dash)
            if not topic_dist.empty:
                fig_topic = px.bar(
                    topic_dist, x="topic", y="count", color="source_type",
                    barmode="group", template="plotly_white",
                    labels={"topic": "Tópico", "count": "Cantidad", "source_type": "Fuente"},
                    title="Tópicos por Fuente",
                )
                st.plotly_chart(fig_topic, use_container_width=True)

        st.markdown("---")
        st.subheader("Evolución Temporal del Volumen")
        temporal = get_temporal_volume(df_dash)
        if not temporal.empty:
            fig_temp = px.line(
                temporal, x="month", y="count", color="source_type",
                template="plotly_white", markers=True,
                labels={"month": "Mes", "count": "Cantidad", "source_type": "Fuente"},
                title="Volumen de Feedback por Mes",
            )
            st.plotly_chart(fig_temp, use_container_width=True)

        st.markdown("---")
        st.subheader("Análisis de Brechas (Gap Analysis)")
        gap = get_gap_analysis(df_dash)
        if gap:
            topics = list(gap.keys())
            web_neg = [gap[t]["web_negative_pct"] for t in topics]
            survey_neg = [gap[t]["survey_negative_pct"] for t in topics]

            fig_gap = go.Figure()
            fig_gap.add_trace(go.Bar(name="Web (% Negativo)", x=topics, y=web_neg, marker_color="#e74c3c"))
            fig_gap.add_trace(go.Bar(name="Encuestas (% Negativo)", x=topics, y=survey_neg, marker_color="#3498db"))
            fig_gap.update_layout(
                template="plotly_white", barmode="group",
                title="Brechas: % Sentimiento Negativo por Tópico",
                xaxis_title="Tópico", yaxis_title="% Negativo",
            )
            st.plotly_chart(fig_gap, use_container_width=True)

            gap_df = pd.DataFrame([
                {"Tópico": t, "% Neg. Web": v["web_negative_pct"], "% Neg. Encuestas": v["survey_negative_pct"], "Brecha (pp)": v["gap"]}
                for t, v in gap.items()
            ])
            st.dataframe(gap_df, use_container_width=True)

        st.markdown("---")
        st.subheader("Insights Automáticos")
        if gap:
            df_web = df_dash[df_dash["source_type"] == "WEB"]
            df_survey = df_dash[df_dash["source_type"] == "SURVEY"]

            web_sent = df_web["sentiment"].value_counts(normalize=True) * 100 if not df_web.empty else pd.Series()
            survey_sent = df_survey["sentiment"].value_counts(normalize=True) * 100 if not df_survey.empty else pd.Series()

            web_neg_total = web_sent.get("Negativo", 0)
            survey_neg_total = survey_sent.get("Negativo", 0)
            web_pos_total = web_sent.get("Positivo", 0)
            survey_pos_total = survey_sent.get("Positivo", 0)

            st.markdown(f"""
**Conclusiones del análisis comparativo:**

1. **Percepción general:** Las reseñas web muestran un {web_pos_total:.1f}% de sentimiento positivo,
   mientras que las encuestas internas registran un {survey_pos_total:.1f}%.
   {"La percepción pública es más favorable que la experiencia reportada internamente." if web_pos_total > survey_pos_total else "Las encuestas internas reflejan mayor satisfacción que las reseñas públicas."}

2. **Áreas críticas:** El tópico con mayor brecha entre fuentes requiere atención inmediata,
   ya que indica una desconexión entre la experiencia del huésped y la imagen pública del hotel.

3. **Sentimiento negativo:** Las reseñas web tienen un {web_neg_total:.1f}% de comentarios negativos
   vs. {survey_neg_total:.1f}% en encuestas.
   {"El canal público amplifica las experiencias negativas." if web_neg_total > survey_neg_total else "Las encuestas capturan más insatisfacción que las reseñas públicas."}

4. **Tasa de inconsistencias:** Un {general.get('tasa_inconsistencias', 0):.1f}% de los registros presentan
   discrepancias entre la calificación numérica y el sentimiento del texto, lo que sugiere
   complejidad en la experiencia del huésped o posibles problemas en la recolección de datos.
            """)

# ============================================================
# TAB 4: Exportación PDF
# ============================================================
with tab4:
    st.header("Exportación de Informe PDF")

    df_export = get_processed_dataframe()
    if df_export.empty:
        st.info("No hay datos procesados. Procese los registros antes de generar el informe.")
    else:
        st.markdown(f"""
        **Configuración del informe:**
        - Hotel: **{hotel_name}**
        - Registros procesados: **{len(df_export)}**
        - Fecha de generación: **{datetime.now().strftime('%d/%m/%Y %H:%M')}**
        """)

        if st.button("Generar Informe PDF", type="primary"):
            with st.spinner("Generando informe PDF con gráficas..."):
                try:
                    pdf_buffer = generate_pdf(hotel_name)
                    if pdf_buffer:
                        st.success("Informe PDF generado exitosamente.")
                        log_event("PDF_GENERATED", 0, "SUCCESS", PROMPT_VERSION)
                        st.download_button(
                            label="Descargar Informe PDF",
                            data=pdf_buffer,
                            file_name=f"informe_{hotel_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.pdf",
                            mime="application/pdf",
                        )
                    else:
                        st.error("No se pudo generar el informe. Verifique que existan datos procesados.")
                except Exception as e:
                    st.error(f"Error al generar el PDF: {str(e)}")
                    log_event(f"PDF_ERROR: {str(e)}", 0, "FAILED", PROMPT_VERSION)
