import random
random.seed(42)
import numpy as np
np.random.seed(42)

import streamlit as st
import pandas as pd
import hashlib
import os

import database
import data_generator
import nlp_processor
import kpi_calculator
import dashboard
import pdf_report

PROMPT_VERSION = "v1.0"


def compute_hash(text: str, date: str) -> str:
    return hashlib.md5((text + date).encode()).hexdigest()


def _read_uploaded_file(uploaded_file):
    if uploaded_file.name.endswith(".xlsx"):
        return pd.read_excel(uploaded_file)
    return pd.read_csv(uploaded_file)


def _render_data_tab():
    st.header("Gestión de Datos")

    col_web, col_survey = st.columns(2)

    # --- Web Reviews Column ---
    with col_web:
        st.subheader("Reseñas Web")
        web_file = st.file_uploader(
            "Subir archivo de reseñas web",
            type=["csv", "xlsx"],
            key="web_uploader",
        )
        if web_file is not None:
            try:
                df_web = _read_uploaded_file(web_file)
                st.dataframe(df_web.head(10), use_container_width=True)

                st.markdown("**Mapeo de columnas:**")
                cols = list(df_web.columns)
                map_text = st.selectbox("Comentario (texto)", cols, key="web_text")
                map_rating = st.selectbox("Calificación", cols, key="web_rating")
                map_date = st.selectbox("Fecha", cols, key="web_date")
                map_source = st.selectbox("Fuente", cols, key="web_source")

                if st.button("Cargar datos", key="load_web"):
                    records = []
                    for _, row in df_web.iterrows():
                        text = str(row[map_text])
                        date = str(row[map_date])
                        records.append({
                            "text": text,
                            "rating": float(row[map_rating]) if pd.notna(row[map_rating]) else 0.0,
                            "date": date,
                            "source_name": str(row[map_source]),
                            "source_type": "WEB",
                            "hash": compute_hash(text, date),
                        })
                    inserted = database.insert_feedback(records)
                    st.success(f"Se insertaron {inserted} registros de reseñas web.")
            except Exception as e:
                st.error(f"Error al procesar el archivo: {e}")

    # --- Surveys Column ---
    with col_survey:
        st.subheader("Encuestas Internas")
        survey_file = st.file_uploader(
            "Subir archivo de encuestas",
            type=["csv", "xlsx"],
            key="survey_uploader",
        )
        if survey_file is not None:
            try:
                df_survey = _read_uploaded_file(survey_file)
                st.dataframe(df_survey.head(10), use_container_width=True)

                st.markdown("**Mapeo de columnas:**")
                cols = list(df_survey.columns)
                map_text_s = st.selectbox("Comentario (texto)", cols, key="survey_text")
                map_rating_s = st.selectbox("NPS/CSAT (calificación)", cols, key="survey_rating")
                map_date_s = st.selectbox("Fecha", cols, key="survey_date")
                map_source_s = st.selectbox("ID Encuesta", cols, key="survey_source")

                if st.button("Cargar datos", key="load_survey"):
                    records = []
                    for _, row in df_survey.iterrows():
                        text = str(row[map_text_s])
                        date = str(row[map_date_s])
                        records.append({
                            "text": text,
                            "rating": float(row[map_rating_s]) if pd.notna(row[map_rating_s]) else 0.0,
                            "date": date,
                            "source_name": str(row[map_source_s]),
                            "source_type": "SURVEY",
                            "hash": compute_hash(text, date),
                        })
                    inserted = database.insert_feedback(records)
                    st.success(f"Se insertaron {inserted} registros de encuestas.")
            except Exception as e:
                st.error(f"Error al procesar el archivo: {e}")

    # --- Sample Data ---
    st.markdown("---")
    st.subheader("Datos de ejemplo")
    if st.button("Cargar datos de ejemplo", key="load_sample"):
        try:
            web_path = "data/web_reviews_sample.csv"
            surveys_path = "data/internal_surveys_sample.csv"

            df_web_sample = pd.read_csv(web_path)
            records_web = []
            for _, row in df_web_sample.iterrows():
                text = str(row["Comentario"])
                date = str(row["Fecha"])
                records_web.append({
                    "text": text,
                    "rating": float(row["Calificacion"]),
                    "date": date,
                    "source_name": str(row["Fuente"]),
                    "source_type": "WEB",
                    "hash": compute_hash(text, date),
                })
            inserted_web = database.insert_feedback(records_web)

            df_survey_sample = pd.read_csv(surveys_path)
            records_survey = []
            for _, row in df_survey_sample.iterrows():
                text = str(row["Comentario"])
                date = str(row["Fecha"])
                records_survey.append({
                    "text": text,
                    "rating": float(row["NPS"]),
                    "date": date,
                    "source_name": str(row["ID_Encuesta"]),
                    "source_type": "SURVEY",
                    "hash": compute_hash(text, date),
                })
            inserted_survey = database.insert_feedback(records_survey)

            st.success(
                f"Datos de ejemplo cargados: {inserted_web} reseñas web y "
                f"{inserted_survey} encuestas insertadas."
            )
        except Exception as e:
            st.error(f"Error al cargar datos de ejemplo: {e}")

    # --- Database Status ---
    st.markdown("---")
    st.subheader("Estado de la base de datos")
    try:
        df_all = database.get_all_feedback_with_analysis()
        total = len(df_all)
        pending = database.count_pending()
        col_a, col_b = st.columns(2)
        col_a.metric("Total de registros", total)
        col_b.metric("Registros pendientes", pending)
    except Exception as e:
        st.error(f"Error al consultar la base de datos: {e}")


def _render_nlp_tab(api_key):
    st.header("Procesamiento NLP")

    pending = database.count_pending()
    st.info(f"Registros pendientes de procesar: {pending}")

    if not api_key:
        st.warning("Ingrese su API Key de OpenAI en la barra lateral.")

    if st.button("Procesar todos los registros pendientes", key="process_nlp"):
        if not api_key:
            st.error("Se requiere una API Key de OpenAI para procesar.")
            return

        if pending == 0:
            st.info("No hay registros pendientes de procesar.")
            return

        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_progress(processed, total):
            if total > 0:
                progress_bar.progress(processed / total)
                status_text.text(f"Procesando: {processed}/{total} registros...")

        try:
            with st.spinner("Procesando registros con NLP..."):
                results = nlp_processor.process_all_pending(
                    api_key, progress_callback=update_progress
                )
            progress_bar.progress(1.0)
            status_text.text("Procesamiento completado.")

            st.success(
                f"Procesamiento finalizado. Total: {results['total']}, "
                f"Exitosos: {results['success']}, Fallidos: {results['failed']}"
            )

            try:
                database.log_event(
                    event="nlp_processing_complete",
                    latency_ms=0,
                    status="OK",
                    prompt_version=PROMPT_VERSION,
                )
            except Exception:
                pass

        except Exception as e:
            st.error(f"Error durante el procesamiento: {e}")

    st.markdown("---")
    st.subheader("Registros procesados")
    try:
        df_all = database.get_all_feedback_with_analysis()
        df_processed = df_all[df_all["status"].notna()]
        if df_processed.empty:
            st.info("Aún no hay registros procesados.")
        else:
            st.dataframe(df_processed, use_container_width=True)
    except Exception as e:
        st.error(f"Error al obtener registros procesados: {e}")


def _render_dashboard_tab():
    st.header("Dashboard de Inspección")

    try:
        df_all = database.get_all_feedback_with_analysis()
        df = df_all[df_all["sentiment"].notna()].copy()
    except Exception as e:
        st.error(f"Error al obtener datos: {e}")
        return

    if df.empty:
        st.warning("No hay datos procesados disponibles. Procese los registros en la pestaña de NLP primero.")
        return

    # KPIs
    kpis = kpi_calculator.calculate_kpis(df)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("NPS", kpis["nps"])
    col2.metric("CSAT (%)", f"{kpis['csat']:.1f}")
    col3.metric("Sat. Llegada (%)", f"{kpis['sat_llegada']:.1f}")
    col4.metric("CES", f"{kpis['ces']:.2f}")
    col5.metric("Tasa Inconsistencias (%)", f"{kpis['inconsistency_rate']:.1f}")

    st.markdown("---")

    # Charts row 1
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_sent = dashboard.fig_sentiment_by_source(df)
        st.plotly_chart(fig_sent, use_container_width=True)
    with chart_col2:
        fig_topics = dashboard.fig_topics_by_source(df)
        st.plotly_chart(fig_topics, use_container_width=True)

    # Gap analysis chart
    fig_gap = dashboard.fig_gap_analysis(df)
    st.plotly_chart(fig_gap, use_container_width=True)

    # Charts row 2
    chart_col3, chart_col4 = st.columns(2)
    with chart_col3:
        fig_temporal = dashboard.fig_temporal_volume(df)
        st.plotly_chart(fig_temporal, use_container_width=True)
    with chart_col4:
        fig_incons = dashboard.fig_inconsistencies(df)
        st.plotly_chart(fig_incons, use_container_width=True)

    # Confidence distribution
    fig_conf = dashboard.fig_confidence_distribution(df)
    st.plotly_chart(fig_conf, use_container_width=True)

    # Gap Analysis tables
    st.markdown("---")
    st.subheader("Análisis de Brechas (Gap Analysis)")
    gap = kpi_calculator.get_gap_analysis(df)

    sentiment_gap = gap.get("sentiment_gap", {})
    if sentiment_gap:
        st.markdown("**Brecha de Sentimiento**")
        gap_sent_data = []
        for sent, vals in sentiment_gap.items():
            gap_sent_data.append({
                "Sentimiento": sent,
                "Web (%)": vals.get("WEB", 0),
                "Encuestas (%)": vals.get("SURVEY", 0),
                "Brecha (pp)": vals.get("gap", 0),
            })
        st.dataframe(pd.DataFrame(gap_sent_data), use_container_width=True)

    topic_gap = gap.get("topic_gap", {})
    if topic_gap:
        st.markdown("**Brecha de Tópicos**")
        gap_topic_data = []
        for topic, vals in topic_gap.items():
            gap_topic_data.append({
                "Tópico": topic,
                "Web (%)": vals.get("WEB", 0),
                "Encuestas (%)": vals.get("SURVEY", 0),
                "Brecha (pp)": vals.get("gap", 0),
            })
        st.dataframe(pd.DataFrame(gap_topic_data), use_container_width=True)

    # Auto-generated insights
    st.markdown("---")
    st.subheader("Insights Automáticos")

    sentiment_counts = kpis.get("sentiment_counts", {})
    web_sent = sentiment_counts.get("WEB", {})
    survey_sent = sentiment_counts.get("SURVEY", {})
    total_web = sum(web_sent.values()) if web_sent else 0
    total_survey = sum(survey_sent.values()) if survey_sent else 0

    insights = []

    if total_web > 0 and total_survey > 0:
        web_neg_pct = web_sent.get("Negativo", 0) / total_web * 100
        survey_neg_pct = survey_sent.get("Negativo", 0) / total_survey * 100
        web_pos_pct = web_sent.get("Positivo", 0) / total_web * 100
        survey_pos_pct = survey_sent.get("Positivo", 0) / total_survey * 100

        neg_diff = abs(web_neg_pct - survey_neg_pct)
        if neg_diff > 5:
            higher = "reseñas web" if web_neg_pct > survey_neg_pct else "encuestas internas"
            insights.append(
                f"Existe una brecha significativa de {neg_diff:.1f} pp en sentimiento negativo, "
                f"siendo mayor en las {higher}."
            )
        else:
            insights.append(
                "La distribución de sentimiento negativo es relativamente consistente entre ambos canales."
            )

        pos_diff = abs(web_pos_pct - survey_pos_pct)
        if pos_diff > 5:
            higher = "reseñas web" if web_pos_pct > survey_pos_pct else "encuestas internas"
            insights.append(
                f"El sentimiento positivo es {pos_diff:.1f} pp mayor en las {higher}."
            )

    topic_counts = kpis.get("topic_counts", {})
    all_topics = {}
    for src_topics in topic_counts.values():
        for topic, count in src_topics.items():
            all_topics[topic] = all_topics.get(topic, 0) + count
    if all_topics:
        dominant_topic = max(all_topics, key=all_topics.get)
        insights.append(f"El tópico dominante en el feedback general es '{dominant_topic}'.")

    if topic_gap:
        biggest_gap_topic = max(topic_gap, key=lambda t: abs(topic_gap[t].get("gap", 0)))
        biggest_gap_val = topic_gap[biggest_gap_topic].get("gap", 0)
        if abs(biggest_gap_val) > 3:
            insights.append(
                f"La mayor brecha por tópico se encuentra en '{biggest_gap_topic}' "
                f"con {biggest_gap_val:+.1f} pp entre Web y Encuestas."
            )

    inconsistency_rate = kpis.get("inconsistency_rate", 0)
    if inconsistency_rate > 10:
        insights.append(
            f"La tasa de inconsistencias es del {inconsistency_rate:.1f}%, lo que sugiere "
            "desalineación frecuente entre calificaciones numéricas y el contenido textual."
        )
    elif inconsistency_rate > 0:
        insights.append(
            f"Se detectaron inconsistencias en el {inconsistency_rate:.1f}% de los registros, "
            "un nivel moderado que merece seguimiento."
        )
    else:
        insights.append("No se detectaron inconsistencias entre calificaciones y texto.")

    for insight in insights:
        st.markdown(f"- {insight}")


def _render_pdf_tab(hotel_name):
    st.header("Exportación de Informe PDF")

    try:
        df_all = database.get_all_feedback_with_analysis()
        df = df_all[df_all["sentiment"].notna()].copy()
    except Exception as e:
        st.error(f"Error al obtener datos: {e}")
        return

    if df.empty:
        st.warning("No hay datos procesados disponibles para generar el informe.")
        return

    st.info(f"Se generará un informe con {len(df)} registros procesados para '{hotel_name}'.")

    if st.button("Generar Informe PDF", key="generate_pdf"):
        try:
            with st.spinner("Generando informe PDF..."):
                kpis = kpi_calculator.calculate_kpis(df)
                gap = kpi_calculator.get_gap_analysis(df)

                figures = {
                    "sentiment_by_source": dashboard.fig_sentiment_by_source(df),
                    "topics_by_source": dashboard.fig_topics_by_source(df),
                    "gap_analysis": dashboard.fig_gap_analysis(df),
                    "temporal_volume": dashboard.fig_temporal_volume(df),
                    "inconsistencies": dashboard.fig_inconsistencies(df),
                    "confidence_distribution": dashboard.fig_confidence_distribution(df),
                }

                pdf_bytes = pdf_report.generate_pdf(
                    hotel_name=hotel_name,
                    kpis=kpis,
                    gap_analysis=gap,
                    df=df,
                    figures=figures,
                )

            st.success("Informe PDF generado correctamente.")
            st.download_button(
                label="Descargar Informe PDF",
                data=pdf_bytes,
                file_name=f"informe_feedback_{hotel_name.replace(' ', '_').lower()}.pdf",
                mime="application/pdf",
            )
        except Exception as e:
            st.error(f"Error al generar el informe PDF: {e}")


def main():
    st.set_page_config(page_title="Análisis de Feedback Hotelero", layout="wide")

    database.init_db()
    data_generator.generate_sample_data()

    # --- SIDEBAR ---
    st.sidebar.title("Configuración")
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Hard Reset", type="secondary"):
        st.session_state["confirm_reset"] = True

    if st.session_state.get("confirm_reset", False):
        st.sidebar.warning("¿Está seguro? Se eliminarán todos los datos procesados.")
        col1, col2 = st.sidebar.columns(2)
        with col1:
            if st.button("Sí, borrar", key="confirm_yes"):
                database.hard_reset()
                st.session_state["confirm_reset"] = False
                st.success("Base de datos reiniciada correctamente.")
                st.rerun()
        with col2:
            if st.button("Cancelar", key="confirm_no"):
                st.session_state["confirm_reset"] = False
                st.rerun()

    # --- TABS ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "📁 Gestión de Datos",
        "🔬 Procesamiento NLP",
        "📊 Dashboard",
        "📄 Exportación PDF",
    ])

    with tab1:
        _render_data_tab()

    with tab2:
        _render_nlp_tab(api_key)

    with tab3:
        _render_dashboard_tab()

    with tab4:
        _render_pdf_tab(hotel_name)


if __name__ == "__main__":
    main()
