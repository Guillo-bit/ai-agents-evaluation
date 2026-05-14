import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import random
import os

random.seed(42)
np.random.seed(42)

from database import (
    get_connection, insert_feedback, get_pending_feedback,
    get_all_feedback_with_analysis, log_event, hard_reset,
    get_feedback_count, get_processed_count
)
from data_generator import generate_sample_data
from nlp_processor import process_all_pending, PROMPT_VERSION
from kpi_calculator import (
    get_all_kpis, get_sentiment_distribution, get_topic_distribution,
    get_temporal_evolution, get_gap_analysis, get_topic_gap_analysis,
    load_dataframe
)
from pdf_generator import generate_pdf

st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
)

generate_sample_data()


def main():
    st.title("Sistema de Análisis de Feedback Hotelero")

    with st.sidebar:
        st.header("Configuración")
        hotel_name = st.text_input("Nombre del Hotel", value="Hotel Demo")
        api_key = st.text_input("API Key de OpenAI", type="password")

        st.divider()
        st.subheader("Mantenimiento")
        if st.button("Hard Reset", type="secondary"):
            st.session_state["confirm_reset"] = True

        if st.session_state.get("confirm_reset", False):
            st.warning("¿Está seguro? Se borrarán todos los datos procesados.")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Confirmar"):
                    conn = get_connection()
                    hard_reset(conn)
                    conn.close()
                    st.session_state["confirm_reset"] = False
                    st.success("Base de datos reiniciada correctamente.")
                    st.rerun()
            with col2:
                if st.button("Cancelar"):
                    st.session_state["confirm_reset"] = False
                    st.rerun()

        st.divider()
        conn = get_connection()
        total_fb = get_feedback_count(conn)
        total_proc = get_processed_count(conn)
        conn.close()
        st.metric("Registros cargados", total_fb)
        st.metric("Registros procesados", total_proc)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Gestión de Datos",
        "Procesamiento NLP",
        "Dashboard",
        "Exportación PDF",
    ])

    with tab1:
        render_data_management_tab()

    with tab2:
        render_nlp_tab(api_key)

    with tab3:
        render_dashboard_tab()

    with tab4:
        render_export_tab(hotel_name)


def render_data_management_tab():
    st.header("Gestión de Datos")

    col_web, col_survey = st.columns(2)

    with col_web:
        st.subheader("Reseñas Web")
        uploaded_web = st.file_uploader(
            "Cargar archivo de reseñas (CSV/Excel)",
            type=["csv", "xlsx"],
            key="web_upload",
        )
        if uploaded_web:
            if uploaded_web.name.endswith(".csv"):
                df_web = pd.read_csv(uploaded_web)
            else:
                df_web = pd.read_excel(uploaded_web)
            st.dataframe(df_web.head(10))
            st.write(f"Total de registros: {len(df_web)}")

            st.subheader("Mapeo de columnas — Reseñas Web")
            cols = list(df_web.columns)
            col_text = st.selectbox("Columna de Comentario (Web)", cols, key="web_text")
            col_rating = st.selectbox("Columna de Calificación (Web)", cols, key="web_rating")
            col_date = st.selectbox("Columna de Fecha (Web)", cols, key="web_date")
            col_source = st.selectbox("Columna de Fuente (Web)", cols, key="web_source")

            if st.button("Cargar Reseñas Web", type="primary"):
                conn = get_connection()
                inserted = 0
                duplicates = 0
                with st.spinner("Cargando reseñas web..."):
                    for _, row in df_web.iterrows():
                        text = str(row[col_text])[:500]
                        try:
                            rating = float(row[col_rating])
                        except (ValueError, TypeError):
                            rating = 0.0
                        date = str(row[col_date])
                        source = str(row[col_source])
                        ok = insert_feedback(conn, text, rating, date, source, "WEB")
                        if ok:
                            inserted += 1
                        else:
                            duplicates += 1
                log_event(conn, f"Carga web: {inserted} nuevos, {duplicates} duplicados", 0, "SUCCESS", PROMPT_VERSION)
                conn.close()
                st.success(f"Cargados: {inserted} registros nuevos. Duplicados omitidos: {duplicates}.")

        use_sample_web = st.checkbox("Usar datos de ejemplo (Reseñas Web)", key="sample_web")
        if use_sample_web:
            sample_path = "data/web_reviews_sample.csv"
            if os.path.exists(sample_path):
                df_sample = pd.read_csv(sample_path)
                st.dataframe(df_sample.head(10))
                if st.button("Cargar Datos de Ejemplo — Web", type="primary"):
                    conn = get_connection()
                    inserted = 0
                    duplicates = 0
                    with st.spinner("Cargando datos de ejemplo..."):
                        for _, row in df_sample.iterrows():
                            text = str(row["Comentario"])[:500]
                            rating = float(row["Calificacion"])
                            date = str(row["Fecha"])
                            source = str(row["Fuente"])
                            ok = insert_feedback(conn, text, rating, date, source, "WEB")
                            if ok:
                                inserted += 1
                            else:
                                duplicates += 1
                    log_event(conn, f"Carga ejemplo web: {inserted} nuevos, {duplicates} duplicados", 0, "SUCCESS", PROMPT_VERSION)
                    conn.close()
                    st.success(f"Cargados: {inserted} registros. Duplicados: {duplicates}.")

    with col_survey:
        st.subheader("Encuestas Internas")
        uploaded_survey = st.file_uploader(
            "Cargar archivo de encuestas (CSV/Excel)",
            type=["csv", "xlsx"],
            key="survey_upload",
        )
        if uploaded_survey:
            if uploaded_survey.name.endswith(".csv"):
                df_survey = pd.read_csv(uploaded_survey)
            else:
                df_survey = pd.read_excel(uploaded_survey)
            st.dataframe(df_survey.head(10))
            st.write(f"Total de registros: {len(df_survey)}")

            st.subheader("Mapeo de columnas — Encuestas")
            cols_s = list(df_survey.columns)
            col_text_s = st.selectbox("Columna de Comentario (Encuesta)", cols_s, key="survey_text")
            col_rating_s = st.selectbox("Columna de Calificación/CSAT (Encuesta)", cols_s, key="survey_rating")
            col_date_s = st.selectbox("Columna de Fecha (Encuesta)", cols_s, key="survey_date")
            col_source_s = st.selectbox("Columna de ID Encuesta (Encuesta)", cols_s, key="survey_source")

            if st.button("Cargar Encuestas", type="primary"):
                conn = get_connection()
                inserted = 0
                duplicates = 0
                with st.spinner("Cargando encuestas..."):
                    for _, row in df_survey.iterrows():
                        text = str(row[col_text_s])[:500]
                        try:
                            rating = float(row[col_rating_s])
                        except (ValueError, TypeError):
                            rating = 0.0
                        date = str(row[col_date_s])
                        source = str(row[col_source_s])
                        ok = insert_feedback(conn, text, rating, date, source, "SURVEY")
                        if ok:
                            inserted += 1
                        else:
                            duplicates += 1
                log_event(conn, f"Carga encuestas: {inserted} nuevos, {duplicates} duplicados", 0, "SUCCESS", PROMPT_VERSION)
                conn.close()
                st.success(f"Cargados: {inserted} registros. Duplicados: {duplicates}.")

        use_sample_survey = st.checkbox("Usar datos de ejemplo (Encuestas)", key="sample_survey")
        if use_sample_survey:
            sample_path = "data/internal_surveys_sample.csv"
            if os.path.exists(sample_path):
                df_sample_s = pd.read_csv(sample_path)
                st.dataframe(df_sample_s.head(10))
                if st.button("Cargar Datos de Ejemplo — Encuestas", type="primary"):
                    conn = get_connection()
                    inserted = 0
                    duplicates = 0
                    with st.spinner("Cargando datos de ejemplo..."):
                        for _, row in df_sample_s.iterrows():
                            text = str(row["Comentario"])[:500]
                            rating = float(row["CSAT"])
                            date = str(row["Fecha"])
                            source = str(row["ID_Encuesta"])
                            ok = insert_feedback(conn, text, rating, date, source, "SURVEY")
                            if ok:
                                inserted += 1
                            else:
                                duplicates += 1
                    log_event(conn, f"Carga ejemplo encuestas: {inserted} nuevos, {duplicates} duplicados", 0, "SUCCESS", PROMPT_VERSION)
                    conn.close()
                    st.success(f"Cargados: {inserted} registros. Duplicados: {duplicates}.")

    st.divider()
    st.subheader("Datos Cargados en el Sistema")
    conn = get_connection()
    all_data = get_all_feedback_with_analysis(conn)
    conn.close()
    if all_data:
        df_all = pd.DataFrame([dict(r) for r in all_data])
        st.dataframe(df_all, use_container_width=True)
    else:
        st.info("No hay datos cargados aún. Use los controles anteriores para cargar datos.")


def render_nlp_tab(api_key: str):
    st.header("Procesamiento NLP")

    conn = get_connection()
    pending = get_pending_feedback(conn)
    total_fb = get_feedback_count(conn)
    total_proc = get_processed_count(conn)
    conn.close()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total de registros", total_fb)
    with col2:
        st.metric("Procesados", total_proc)
    with col3:
        st.metric("Pendientes", len(pending))

    if not pending:
        st.info("No hay registros pendientes de procesar. Cargue datos en la pestaña 'Gestión de Datos'.")
        return

    if not api_key:
        st.warning("Ingrese su API Key de OpenAI en la barra lateral para procesar los registros.")
        return

    st.write(f"Se procesarán **{len(pending)}** registros pendientes en lotes de 10.")

    if st.button("Iniciar Procesamiento NLP", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_progress(current, total):
            progress_bar.progress(current / total)
            status_text.text(f"Procesando registro {current} de {total}...")

        with st.spinner("Analizando registros con gpt-4o-mini..."):
            conn = get_connection()
            results = process_all_pending(api_key, conn, update_progress)
            conn.close()

        progress_bar.progress(1.0)
        status_text.text("Procesamiento completado.")

        st.success(
            f"Procesamiento finalizado. "
            f"Total: {results['total']} | "
            f"Exitosos: {results['success']} | "
            f"Fallidos: {results['failed']}"
        )

        st.rerun()


def render_dashboard_tab():
    st.header("Dashboard de Inspección")

    conn = get_connection()
    total_proc = get_processed_count(conn)

    if total_proc == 0:
        st.info("No hay datos procesados. Ejecute el procesamiento NLP primero.")
        conn.close()
        return

    kpis = get_all_kpis(conn)

    st.subheader("Indicadores Clave (KPIs)")
    kpi_cols = st.columns(5)
    with kpi_cols[0]:
        st.metric("Sat. Llegada", f"{kpis['satisfaccion_llegada']}%")
    with kpi_cols[1]:
        st.metric("NPS", f"{kpis['nps']}")
    with kpi_cols[2]:
        st.metric("CSAT", f"{kpis['csat']}%")
    with kpi_cols[3]:
        st.metric("CES", f"{kpis['ces']}")
    with kpi_cols[4]:
        st.metric("Inconsistencias", f"{kpis['tasa_inconsistencias']}%")

    st.divider()

    col_sent, col_topic = st.columns(2)

    with col_sent:
        st.subheader("Distribución de Sentimiento")
        sent_df = get_sentiment_distribution(conn)
        if not sent_df.empty:
            fig_sent = px.bar(
                sent_df,
                x="sentiment",
                y="count",
                color="source_type",
                barmode="group",
                labels={"sentiment": "Sentimiento", "count": "Cantidad", "source_type": "Fuente"},
                template="plotly_white",
                color_discrete_map={"WEB": "#2E86AB", "SURVEY": "#A23B72"},
            )
            fig_sent.update_layout(title="Sentimiento por Fuente")
            st.plotly_chart(fig_sent, use_container_width=True)

    with col_topic:
        st.subheader("Distribución de Tópicos")
        topic_df = get_topic_distribution(conn)
        if not topic_df.empty:
            fig_topic = px.bar(
                topic_df,
                x="topic",
                y="count",
                color="source_type",
                barmode="group",
                labels={"topic": "Tópico", "count": "Cantidad", "source_type": "Fuente"},
                template="plotly_white",
                color_discrete_map={"WEB": "#2E86AB", "SURVEY": "#A23B72"},
            )
            fig_topic.update_layout(title="Tópicos por Fuente")
            st.plotly_chart(fig_topic, use_container_width=True)

    st.divider()

    st.subheader("Evolución Temporal")
    temp_df = get_temporal_evolution(conn)
    if not temp_df.empty:
        fig_temp = px.line(
            temp_df,
            x="month",
            y="count",
            color="source_type",
            markers=True,
            labels={"month": "Mes", "count": "Volumen", "source_type": "Fuente"},
            template="plotly_white",
            color_discrete_map={"WEB": "#2E86AB", "SURVEY": "#A23B72"},
        )
        fig_temp.update_layout(title="Volumen de Feedback por Mes")
        st.plotly_chart(fig_temp, use_container_width=True)

    st.divider()

    st.subheader("Análisis de Brechas (Gap Analysis)")
    col_gap1, col_gap2 = st.columns(2)

    with col_gap1:
        st.write("**Brechas por Sentimiento**")
        gap_df = get_gap_analysis(conn)
        if not gap_df.empty:
            st.dataframe(gap_df, use_container_width=True)

    with col_gap2:
        st.write("**Brechas por Tópico**")
        topic_gap_df = get_topic_gap_analysis(conn)
        if not topic_gap_df.empty:
            st.dataframe(topic_gap_df, use_container_width=True)

    st.divider()

    st.subheader("Insights Automáticos")
    df = load_dataframe(conn)
    if not df.empty and "sentiment" in df.columns:
        processed = df[df["sentiment"].notna()]
        web = processed[processed["source_type"] == "WEB"]
        survey = processed[processed["source_type"] == "SURVEY"]

        if not web.empty and not survey.empty:
            web_pos = (web["sentiment"] == "Positivo").mean() * 100
            survey_pos = (survey["sentiment"] == "Positivo").mean() * 100
            web_neg = (web["sentiment"] == "Negativo").mean() * 100
            survey_neg = (survey["sentiment"] == "Negativo").mean() * 100

            insights = []
            if web_pos > survey_pos:
                insights.append(
                    f"La percepción pública (web) es más positiva ({web_pos:.1f}%) que la "
                    f"percepción interna ({survey_pos:.1f}%). Esto sugiere que los huéspedes "
                    f"más satisfechos tienden a compartir su experiencia en línea."
                )
            else:
                insights.append(
                    f"La percepción interna (encuestas) es más positiva ({survey_pos:.1f}%) que la "
                    f"pública ({web_pos:.1f}%). Esto podría indicar que los huéspedes insatisfechos "
                    f"son más propensos a publicar reseñas negativas."
                )

            if abs(web_neg - survey_neg) > 10:
                insights.append(
                    f"Existe una brecha significativa de {abs(web_neg - survey_neg):.1f} pp en "
                    f"sentimiento negativo entre fuentes. Se recomienda investigar las causas."
                )

            inconsistency_rate = kpis["tasa_inconsistencias"]
            if inconsistency_rate > 10:
                insights.append(
                    f"La tasa de inconsistencias ({inconsistency_rate}%) es elevada. "
                    f"Se recomienda revisar los instrumentos de recopilación de datos."
                )

            for insight in insights:
                st.info(insight)
        else:
            st.info("Se necesitan datos de ambas fuentes (Web y Encuestas) para generar insights comparativos.")

    conn.close()


def render_export_tab(hotel_name: str):
    st.header("Exportación de Informe PDF")

    conn = get_connection()
    total_proc = get_processed_count(conn)
    conn.close()

    if total_proc == 0:
        st.info("No hay datos procesados. Ejecute el procesamiento NLP primero.")
        return

    st.write(
        "Genere un informe PDF profesional con el análisis completo del feedback hotelero, "
        "incluyendo KPIs, análisis de sentimiento, tópicos, brechas y recomendaciones estratégicas."
    )

    if st.button("Generar Informe PDF", type="primary"):
        with st.spinner("Generando informe PDF..."):
            conn = get_connection()
            pdf_bytes = generate_pdf(hotel_name, conn)
            conn.close()

        st.success("Informe generado exitosamente.")
        st.download_button(
            label="Descargar Informe PDF",
            data=pdf_bytes,
            file_name=f"informe_feedback_{hotel_name.replace(' ', '_').lower()}.pdf",
            mime="application/pdf",
        )


if __name__ == "__main__":
    main()
