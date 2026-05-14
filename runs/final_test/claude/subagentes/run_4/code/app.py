import random
import numpy as np
random.seed(42)
np.random.seed(42)

import streamlit as st
import pandas as pd
import database
import data_generator
import nlp_processor
import kpi_calculator
import dashboard
import pdf_report

st.set_page_config(page_title="Análisis de Feedback Hotelero", layout="wide")

st.sidebar.title("⚙️ Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

if "confirm_reset" not in st.session_state:
    st.session_state["confirm_reset"] = False

if st.sidebar.button("Hard Reset"):
    st.session_state["confirm_reset"] = True

if st.session_state["confirm_reset"]:
    st.sidebar.warning("Se eliminará toda la base de datos. ¿Está seguro?")
    col_yes, col_no = st.sidebar.columns(2)
    if col_yes.button("Sí, eliminar"):
        database.hard_reset()
        st.session_state["confirm_reset"] = False
        for key in ["web_df", "survey_df", "survey_raw"]:
            st.session_state.pop(key, None)
        st.rerun()
    if col_no.button("Cancelar"):
        st.session_state["confirm_reset"] = False
        st.rerun()

data_generator.generate_sample_data()
conn = database.get_connection()
database.init_db(conn)

st.title("Análisis de Feedback Hotelero")

tab1, tab2, tab3, tab4 = st.tabs(["Gestión de Datos", "Procesamiento NLP", "Dashboard", "Exportación PDF"])


def read_uploaded_file(uploaded_file):
    if uploaded_file.name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    return pd.read_csv(uploaded_file)


def find_column(columns, candidates):
    for c in candidates:
        for col in columns:
            if c.lower() in col.lower():
                return col
    return columns[0]


with tab1:
    st.subheader("Reseñas Web")

    web_file = st.file_uploader("Subir archivo CSV o Excel de reseñas web", type=["csv", "xlsx", "xls"], key="web_upload")
    web_df = None

    if web_file is not None:
        try:
            web_df = read_uploaded_file(web_file)
            st.session_state["web_df"] = web_df
        except Exception as e:
            st.error(f"Error al leer el archivo: {e}")
    elif st.button("Cargar datos de ejemplo (Web)"):
        try:
            web_df = pd.read_csv("data/web_reviews_sample.csv")
            st.session_state["web_df"] = web_df
        except Exception as e:
            st.error(f"Error al cargar datos de ejemplo: {e}")

    if "web_df" in st.session_state and web_df is None:
        web_df = st.session_state["web_df"]

    if web_df is not None:
        st.dataframe(web_df.head(10))
        cols = list(web_df.columns)

        text_default = find_column(cols, ["Comentario", "text", "comentario"])
        rating_default = find_column(cols, ["Calificación", "rating", "calificacion"])
        date_default = find_column(cols, ["Fecha", "date", "fecha"])
        source_default = find_column(cols, ["Fuente", "source", "fuente"])

        col_text = st.selectbox("Columna de Texto (Comentario):", cols, index=cols.index(text_default), key="web_col_text")
        col_rating = st.selectbox("Columna de Calificación:", cols, index=cols.index(rating_default), key="web_col_rating")
        col_date = st.selectbox("Columna de Fecha:", cols, index=cols.index(date_default), key="web_col_date")
        col_source = st.selectbox("Columna de Fuente:", cols, index=cols.index(source_default), key="web_col_source")

        if st.button("Guardar Reseñas Web en BD"):
            with st.spinner("Guardando reseñas web..."):
                try:
                    records = []
                    for _, row in web_df.iterrows():
                        records.append({
                            "text": str(row[col_text]),
                            "rating": float(row[col_rating]) if pd.notna(row[col_rating]) else None,
                            "date": str(row[col_date]),
                            "source_name": str(row[col_source]),
                            "source_type": "WEB",
                        })
                    inserted = database.insert_feedback(conn, records)
                    st.success(f"Se insertaron {inserted} reseñas web en la base de datos.")
                except Exception as e:
                    st.error(f"Error al guardar reseñas: {e}")

    st.subheader("Encuestas Internas")

    survey_file = st.file_uploader("Subir archivo CSV o Excel de encuestas internas", type=["csv", "xlsx", "xls"], key="survey_upload")
    survey_df = None

    if survey_file is not None:
        try:
            survey_df = read_uploaded_file(survey_file)
            st.session_state["survey_df"] = survey_df
        except Exception as e:
            st.error(f"Error al leer el archivo: {e}")
    elif st.button("Cargar datos de ejemplo (Encuestas)"):
        try:
            survey_df = pd.read_csv("data/internal_surveys_sample.csv")
            st.session_state["survey_df"] = survey_df
        except Exception as e:
            st.error(f"Error al cargar datos de ejemplo: {e}")

    if "survey_df" in st.session_state and survey_df is None:
        survey_df = st.session_state["survey_df"]

    if survey_df is not None:
        st.dataframe(survey_df.head(10))
        scols = list(survey_df.columns)

        stext_default = find_column(scols, ["Comentario", "text", "comentario"])
        snps_default = find_column(scols, ["NPS", "nps"])
        scsat_default = find_column(scols, ["CSAT", "csat"])
        sllegada_default = find_column(scols, ["Llegada", "llegada", "arrival"])
        sdate_default = find_column(scols, ["Fecha", "date", "fecha"])
        sid_default = find_column(scols, ["ID_Encuesta", "id_encuesta", "id"])

        scol_text = st.selectbox("Columna de Texto (Comentario):", scols, index=scols.index(stext_default), key="survey_col_text")
        scol_nps = st.selectbox("Columna de NPS:", scols, index=scols.index(snps_default), key="survey_col_nps")
        scol_csat = st.selectbox("Columna de CSAT:", scols, index=scols.index(scsat_default), key="survey_col_csat")
        scol_llegada = st.selectbox("Columna de Llegada:", scols, index=scols.index(sllegada_default), key="survey_col_llegada")
        scol_date = st.selectbox("Columna de Fecha:", scols, index=scols.index(sdate_default), key="survey_col_date")
        scol_id = st.selectbox("Columna de ID Encuesta:", scols, index=scols.index(sid_default), key="survey_col_id")

        if st.button("Guardar Encuestas en BD"):
            with st.spinner("Guardando encuestas..."):
                try:
                    records = []
                    for _, row in survey_df.iterrows():
                        records.append({
                            "text": str(row[scol_text]),
                            "rating": float(row[scol_csat]) if pd.notna(row[scol_csat]) else None,
                            "date": str(row[scol_date]),
                            "source_name": str(row[scol_id]),
                            "source_type": "SURVEY",
                        })
                    inserted = database.insert_feedback(conn, records)
                    raw = survey_df.rename(columns={
                        scol_nps: "NPS",
                        scol_csat: "CSAT",
                        scol_llegada: "Llegada",
                        scol_date: "Fecha",
                        scol_id: "ID_Encuesta",
                        scol_text: "Comentario",
                    })
                    st.session_state["survey_raw"] = raw
                    st.success(f"Se insertaron {inserted} encuestas en la base de datos.")
                except Exception as e:
                    st.error(f"Error al guardar encuestas: {e}")

    st.markdown("---")
    total_count = pd.read_sql_query("SELECT COUNT(*) as total FROM unified_feedback", conn).iloc[0]["total"]
    st.info(f"Total de registros en la base de datos: {total_count}")

with tab2:
    pending = database.get_pending_records(conn)
    st.info(f"Registros pendientes de procesar: {len(pending)}")

    if not api_key:
        st.warning("Ingrese su API Key de OpenAI en la barra lateral")

    if st.button("Analizar Todos los Registros Pendientes"):
        if not api_key:
            st.error("Debe ingresar una API Key de OpenAI para procesar los registros.")
        elif len(pending) == 0:
            st.info("No hay registros pendientes de procesar.")
        else:
            with st.spinner("Procesando..."):
                try:
                    pending_sorted = sorted(pending, key=lambda r: r["date"] or "")
                    progress_bar = st.progress(0)
                    results, logs = nlp_processor.process_batch(pending_sorted, api_key)
                    progress_bar.progress(50)
                    database.insert_analysis(conn, results)
                    progress_bar.progress(75)
                    for log in logs:
                        database.log_event(
                            conn,
                            log["event"],
                            log["latency_ms"],
                            log["status"],
                            nlp_processor.PROMPT_VERSION,
                        )
                    progress_bar.progress(100)
                    st.success(f"Se procesaron {len(results)} registros exitosamente.")
                except Exception as e:
                    st.error(f"Error durante el procesamiento: {e}")

    st.subheader("Registros Procesados")
    all_data = database.get_all_feedback_with_analysis(conn)
    processed = all_data[all_data["sentiment"].notna()] if not all_data.empty else all_data
    if processed.empty:
        st.info("No hay registros procesados aún.")
    else:
        st.dataframe(processed)

with tab3:
    df = database.get_all_feedback_with_analysis(conn)
    processed_df = df[df["sentiment"].notna()] if not df.empty else df

    if processed_df.empty:
        st.info("No hay datos procesados para mostrar en el dashboard. Procese los registros en la pestaña 'Procesamiento NLP'.")
    else:
        survey_raw = st.session_state.get("survey_raw")

        kpi_cols = st.columns(5)
        with kpi_cols[0]:
            if survey_raw is not None and "NPS" in survey_raw.columns:
                nps_val = kpi_calculator.calc_nps(survey_raw["NPS"])
            else:
                nps_val = 0.0
            st.metric("NPS", f"{nps_val:.1f}")
        with kpi_cols[1]:
            if survey_raw is not None and "CSAT" in survey_raw.columns:
                csat_val = kpi_calculator.calc_csat(survey_raw["CSAT"])
            else:
                csat_val = 0.0
            st.metric("CSAT (%)", f"{csat_val:.1f}%")
        with kpi_cols[2]:
            if survey_raw is not None and "Llegada" in survey_raw.columns:
                arrival_val = kpi_calculator.calc_arrival_satisfaction(survey_raw["Llegada"])
            else:
                arrival_val = 0.0
            st.metric("Satisfacción Llegada (%)", f"{arrival_val:.1f}%")
        with kpi_cols[3]:
            if survey_raw is not None and "CSAT" in survey_raw.columns:
                ces_val = kpi_calculator.calc_ces(survey_raw["CSAT"])
            else:
                ces_val = 0.0
            st.metric("CES (promedio)", f"{ces_val:.2f}")
        with kpi_cols[4]:
            inconsistency_val = kpi_calculator.calc_inconsistency_rate(processed_df)
            st.metric("Tasa Inconsistencia (%)", f"{inconsistency_val:.1f}%")

        sent_dist = kpi_calculator.calc_sentiment_distribution(processed_df)
        topic_dist = kpi_calculator.calc_topic_distribution(processed_df)

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            if not sent_dist.empty:
                st.plotly_chart(dashboard.fig_sentiment_pie(sent_dist), use_container_width=True)
        with chart_col2:
            if not topic_dist.empty:
                st.plotly_chart(dashboard.fig_topic_bar(topic_dist), use_container_width=True)

        sent_by_source = kpi_calculator.calc_sentiment_by_source(processed_df)
        if not sent_by_source.empty:
            st.plotly_chart(dashboard.fig_sentiment_by_source(sent_by_source), use_container_width=True)

        topic_by_source = kpi_calculator.calc_topic_by_source(processed_df)
        if not topic_by_source.empty:
            st.plotly_chart(dashboard.fig_topic_by_source(topic_by_source), use_container_width=True)

        monthly_vol = kpi_calculator.calc_monthly_volume(processed_df)
        if not monthly_vol.empty:
            st.plotly_chart(dashboard.fig_monthly_volume(monthly_vol), use_container_width=True)

        confidence_data = processed_df[processed_df["confidence"].notna()]
        if not confidence_data.empty:
            st.plotly_chart(dashboard.fig_confidence_histogram(confidence_data), use_container_width=True)

        gap_data = kpi_calculator.generate_gap_analysis(processed_df)
        if gap_data["web_sentiment"] and gap_data["survey_sentiment"]:
            st.plotly_chart(dashboard.fig_gap_comparison(gap_data), use_container_width=True)

        st.subheader("Insights Automáticos")

        if not sent_dist.empty:
            dominant_sentiment = sent_dist.loc[sent_dist["count"].idxmax(), "sentiment"]
            dominant_pct = sent_dist.loc[sent_dist["count"].idxmax(), "percentage"]
            st.write(f"El sentimiento dominante es **{dominant_sentiment}** con un **{dominant_pct:.1f}%** de las opiniones.")

        if not topic_dist.empty:
            top_topic = topic_dist.loc[topic_dist["count"].idxmax(), "topic"]
            top_topic_pct = topic_dist.loc[topic_dist["count"].idxmax(), "percentage"]
            st.write(f"El tópico más mencionado es **{top_topic}** con un **{top_topic_pct:.1f}%** de las menciones.")

        web_data = processed_df[processed_df["source_type"] == "WEB"]
        survey_data = processed_df[processed_df["source_type"] == "SURVEY"]
        if not web_data.empty and not survey_data.empty:
            web_pos = (web_data["sentiment"] == "Positivo").sum() / len(web_data) * 100
            survey_pos = (survey_data["sentiment"] == "Positivo").sum() / len(survey_data) * 100
            st.write(
                f"Comparación Web vs Encuestas: el sentimiento positivo es **{web_pos:.1f}%** en reseñas web "
                f"y **{survey_pos:.1f}%** en encuestas internas."
            )

        if inconsistency_val > 0:
            st.write(
                f"Se detectó una tasa de inconsistencia del **{inconsistency_val:.1f}%**, lo que indica "
                f"que algunos comentarios no coinciden con la calificación numérica otorgada."
            )
        else:
            st.write("No se detectaron inconsistencias entre los comentarios y las calificaciones numéricas.")

with tab4:
    if st.button("Generar Informe PDF"):
        with st.spinner("Generando informe PDF..."):
            try:
                df_export = database.get_all_feedback_with_analysis(conn)
                processed_export = df_export[df_export["sentiment"].notna()] if not df_export.empty else df_export

                if processed_export.empty:
                    st.warning("No hay datos procesados para generar el informe.")
                else:
                    survey_raw_export = st.session_state.get("survey_raw")

                    kpi_data = {}
                    if survey_raw_export is not None and "NPS" in survey_raw_export.columns:
                        kpi_data["nps"] = kpi_calculator.calc_nps(survey_raw_export["NPS"])
                    else:
                        kpi_data["nps"] = 0.0
                    if survey_raw_export is not None and "CSAT" in survey_raw_export.columns:
                        kpi_data["csat"] = kpi_calculator.calc_csat(survey_raw_export["CSAT"])
                    else:
                        kpi_data["csat"] = 0.0
                    if survey_raw_export is not None and "Llegada" in survey_raw_export.columns:
                        kpi_data["arrival_satisfaction"] = kpi_calculator.calc_arrival_satisfaction(survey_raw_export["Llegada"])
                    else:
                        kpi_data["arrival_satisfaction"] = 0.0
                    if survey_raw_export is not None and "CSAT" in survey_raw_export.columns:
                        kpi_data["ces"] = kpi_calculator.calc_ces(survey_raw_export["CSAT"])
                    else:
                        kpi_data["ces"] = 0.0
                    kpi_data["inconsistency_rate"] = kpi_calculator.calc_inconsistency_rate(processed_export)
                    kpi_data["web_count"] = len(processed_export[processed_export["source_type"] == "WEB"])
                    kpi_data["survey_count"] = len(processed_export[processed_export["source_type"] == "SURVEY"])

                    gap_data_export = kpi_calculator.generate_gap_analysis(processed_export)

                    sent_dist_export = kpi_calculator.calc_sentiment_distribution(processed_export)
                    topic_dist_export = kpi_calculator.calc_topic_distribution(processed_export)

                    figures = {}
                    if not sent_dist_export.empty:
                        figures["sentiment_pie"] = dashboard.fig_sentiment_pie(sent_dist_export)
                    if not topic_dist_export.empty:
                        figures["topic_bar"] = dashboard.fig_topic_bar(topic_dist_export)

                    sent_by_source_export = kpi_calculator.calc_sentiment_by_source(processed_export)
                    if not sent_by_source_export.empty:
                        figures["sentiment_by_source"] = dashboard.fig_sentiment_by_source(sent_by_source_export)

                    topic_by_source_export = kpi_calculator.calc_topic_by_source(processed_export)
                    if not topic_by_source_export.empty:
                        figures["topic_by_source"] = dashboard.fig_topic_by_source(topic_by_source_export)

                    monthly_vol_export = kpi_calculator.calc_monthly_volume(processed_export)
                    if not monthly_vol_export.empty:
                        figures["monthly_volume"] = dashboard.fig_monthly_volume(monthly_vol_export)

                    confidence_export = processed_export[processed_export["confidence"].notna()]
                    if not confidence_export.empty:
                        figures["confidence_histogram"] = dashboard.fig_confidence_histogram(confidence_export)

                    if gap_data_export["web_sentiment"] and gap_data_export["survey_sentiment"]:
                        figures["gap_comparison"] = dashboard.fig_gap_comparison(gap_data_export)

                    pdf_bytes = pdf_report.generate_pdf(
                        hotel_name=hotel_name,
                        kpi_data=kpi_data,
                        gap_data=gap_data_export,
                        figures=figures,
                        df=processed_export,
                    )

                    st.download_button(
                        label="Descargar Informe PDF",
                        data=pdf_bytes,
                        file_name=f"informe_{hotel_name.replace(' ', '_').lower()}.pdf",
                        mime="application/pdf",
                    )
                    st.success("Informe PDF generado exitosamente.")
            except Exception as e:
                st.error(f"Error al generar el informe PDF: {e}")
