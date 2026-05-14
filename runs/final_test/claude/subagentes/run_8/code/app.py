import streamlit as st
import pandas as pd
import numpy as np
import random

import database
import data_generator
import nlp_processor
import kpi_calculator
import dashboard
import pdf_generator

# ---------------------------------------------------------------------------
# Semillas para reproducibilidad
# ---------------------------------------------------------------------------
random.seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------------
# Configuracion de pagina
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Analisis de Feedback Hotelero",
    page_icon="\U0001f3e8",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Inicializacion
# ---------------------------------------------------------------------------
database.init_db()
data_generator.ensure_sample_data()


# ---------------------------------------------------------------------------
# Funcion auxiliar: generacion de insights
# ---------------------------------------------------------------------------
def generate_insights(df):
    """Genera una lista de insights automaticos en espanol a partir del DataFrame."""
    insights = []

    if df.empty or "sentiment" not in df.columns:
        return ["No hay datos procesados suficientes para generar insights."]

    # -- Insight 1: comparar sentimiento positivo WEB vs SURVEY --
    web = df[df["source_type"] == "WEB"]
    survey = df[df["source_type"] == "SURVEY"]

    if not web.empty:
        web_pos_pct = round(
            len(web[web["sentiment"] == "Positivo"]) / len(web) * 100, 1
        )
    else:
        web_pos_pct = 0.0

    if not survey.empty:
        survey_pos_pct = round(
            len(survey[survey["sentiment"] == "Positivo"]) / len(survey) * 100, 1
        )
    else:
        survey_pos_pct = 0.0

    insights.append(
        f"La percepcion publica (Web) muestra un {web_pos_pct}% de sentimiento "
        f"positivo vs {survey_pos_pct}% en encuestas internas."
    )

    # -- Insight 2: topico mas mencionado negativamente --
    neg = df[df["sentiment"] == "Negativo"]
    if not neg.empty and "topic" in neg.columns:
        topic_counts = neg["topic"].value_counts()
        if not topic_counts.empty:
            top_neg_topic = topic_counts.index[0]
            insights.append(
                f"El topico mas mencionado negativamente es '{top_neg_topic}'."
            )

    # -- Insight 3: tasa de inconsistencias --
    if "inconsistency_flag" in df.columns:
        inconsistent_count = len(df[df["inconsistency_flag"] == 1])
        insights.append(
            f"Se detectaron {inconsistent_count} registros con inconsistencias "
            "entre calificacion y sentimiento."
        )

    # -- Insight 4: sentimiento negativo comparado --
    if not web.empty:
        web_neg_pct = round(
            len(web[web["sentiment"] == "Negativo"]) / len(web) * 100, 1
        )
    else:
        web_neg_pct = 0.0

    if not survey.empty:
        survey_neg_pct = round(
            len(survey[survey["sentiment"] == "Negativo"]) / len(survey) * 100, 1
        )
    else:
        survey_neg_pct = 0.0

    if web_neg_pct > survey_neg_pct:
        insights.append(
            f"Las resenas web presentan mayor negatividad ({web_neg_pct}%) "
            f"que las encuestas internas ({survey_neg_pct}%)."
        )
    elif survey_neg_pct > web_neg_pct:
        insights.append(
            f"Las encuestas internas presentan mayor negatividad ({survey_neg_pct}%) "
            f"que las resenas web ({web_neg_pct}%)."
        )
    else:
        insights.append(
            f"Ambas fuentes muestran niveles similares de negatividad ({web_neg_pct}%)."
        )

    return insights


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Configuracion")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Ejemplo")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")
st.sidebar.markdown("---")

# Boton de Hard Reset con confirmacion
if st.sidebar.button("\U0001f504 Hard Reset", type="secondary"):
    st.session_state["confirm_reset"] = True

if st.session_state.get("confirm_reset"):
    st.sidebar.warning("¿Esta seguro? Se borraran todos los datos.")
    col1, col2 = st.sidebar.columns(2)
    if col1.button("✅ Confirmar"):
        database.hard_reset()
        st.session_state["confirm_reset"] = False
        st.rerun()
    if col2.button("❌ Cancelar"):
        st.session_state["confirm_reset"] = False
        st.rerun()

# Estadisticas en la barra lateral
feedback_count = database.get_feedback_count()
processed_count = database.get_processed_count()
st.sidebar.markdown("---")
st.sidebar.metric("Total de feedback", feedback_count)
st.sidebar.metric("Procesados", processed_count)

# ---------------------------------------------------------------------------
# Pestanas principales
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "\U0001f4ca Gestion de Datos",
        "\U0001f9e0 Procesamiento NLP",
        "\U0001f4c8 Dashboard",
        "\U0001f4c4 Exportacion PDF",
    ]
)

# ========================== TAB 1 - Gestion de Datos ==========================
with tab1:
    st.header("Gestion de Datos")

    col_web, col_survey = st.columns(2)

    # -- Columna izquierda: Resenas Web --
    with col_web:
        st.subheader("Resenas Web")
        web_file = st.file_uploader(
            "Subir archivo CSV o XLSX", type=["csv", "xlsx"], key="web_upload"
        )

        if web_file is not None:
            if web_file.name.endswith(".csv"):
                web_df = pd.read_csv(web_file)
            else:
                web_df = pd.read_excel(web_file)

            st.write("Vista previa:")
            st.dataframe(web_df.head())

            with st.form("web_mapping_form"):
                st.write("Mapeo de columnas:")
                cols = list(web_df.columns)
                text_col = st.selectbox("Columna de Texto", cols, key="web_text_col")
                rating_col = st.selectbox(
                    "Columna de Calificacion", cols, key="web_rating_col"
                )
                date_col = st.selectbox("Columna de Fecha", cols, key="web_date_col")
                source_col = st.selectbox(
                    "Columna de Fuente", cols, key="web_source_col"
                )
                submit_web = st.form_submit_button("Cargar Resenas Web")

            if submit_web:
                records = []
                for _, row in web_df.iterrows():
                    records.append(
                        {
                            "text": str(row[text_col]),
                            "rating": row[rating_col],
                            "date": str(row[date_col]),
                            "source_name": str(row[source_col]),
                            "source_type": "WEB",
                        }
                    )
                inserted = database.insert_feedback(records)
                st.success(f"Se cargaron {inserted} resenas web exitosamente.")

    # -- Columna derecha: Encuestas Internas --
    with col_survey:
        st.subheader("Encuestas Internas")
        survey_file = st.file_uploader(
            "Subir archivo CSV o XLSX", type=["csv", "xlsx"], key="survey_upload"
        )

        if survey_file is not None:
            if survey_file.name.endswith(".csv"):
                survey_df = pd.read_csv(survey_file)
            else:
                survey_df = pd.read_excel(survey_file)

            st.write("Vista previa:")
            st.dataframe(survey_df.head())

            with st.form("survey_mapping_form"):
                st.write("Mapeo de columnas:")
                cols_s = list(survey_df.columns)
                text_col_s = st.selectbox(
                    "Columna de Texto/Comentario", cols_s, key="survey_text_col"
                )
                rating_col_s = st.selectbox(
                    "Columna de Calificacion/CSAT", cols_s, key="survey_rating_col"
                )
                date_col_s = st.selectbox(
                    "Columna de Fecha", cols_s, key="survey_date_col"
                )
                id_col_s = st.selectbox(
                    "Columna de ID Encuesta", cols_s, key="survey_id_col"
                )
                submit_survey = st.form_submit_button("Cargar Encuestas")

            if submit_survey:
                records = []
                for _, row in survey_df.iterrows():
                    records.append(
                        {
                            "text": str(row[text_col_s]),
                            "rating": row[rating_col_s],
                            "date": str(row[date_col_s]),
                            "source_name": str(row[id_col_s]),
                            "source_type": "SURVEY",
                        }
                    )
                inserted = database.insert_feedback(records)
                st.success(f"Se cargaron {inserted} encuestas exitosamente.")

    # -- Datos de ejemplo --
    st.markdown("---")
    if st.button("Cargar Datos de Ejemplo"):
        # Leer CSVs de ejemplo
        web_sample = pd.read_csv("data/web_reviews_sample.csv")
        survey_sample = pd.read_csv("data/internal_surveys_sample.csv")

        # Mapear resenas web
        web_records = []
        for _, row in web_sample.iterrows():
            web_records.append(
                {
                    "text": str(row["Comentario"]),
                    "rating": row["Calificacion"],
                    "date": str(row["Fecha"]),
                    "source_name": str(row["Fuente"]),
                    "source_type": "WEB",
                }
            )
        web_inserted = database.insert_feedback(web_records)

        # Mapear encuestas internas
        survey_records = []
        for _, row in survey_sample.iterrows():
            survey_records.append(
                {
                    "text": str(row["Comentario"]),
                    "rating": row["CSAT"],
                    "date": str(row["Fecha"]),
                    "source_name": str(row["ID_Encuesta"]),
                    "source_type": "SURVEY",
                }
            )
        survey_inserted = database.insert_feedback(survey_records)

        st.success(
            f"Datos de ejemplo cargados: {web_inserted} resenas web y "
            f"{survey_inserted} encuestas internas."
        )

    # Estadisticas actuales
    st.info(f"Total de registros en la base de datos: {database.get_feedback_count()}")


# ========================== TAB 2 - Procesamiento NLP =========================
with tab2:
    st.header("Procesamiento NLP")

    pending_rows = database.get_pending_feedback()
    pending_count = len(pending_rows)
    current_processed = database.get_processed_count()

    st.metric("Pendientes de procesar", pending_count)
    st.metric("Ya procesados", current_processed)

    if not api_key:
        st.warning("Ingrese su API Key de OpenAI en la barra lateral")

    process_disabled = not api_key or pending_count == 0
    if st.button(
        "\U0001f680 Procesar Todos los Pendientes", disabled=process_disabled
    ):
        with st.spinner("Procesando con gpt-4o-mini..."):
            progress_bar = st.progress(0)

            def progress_callback(processed, total):
                if total > 0:
                    progress_bar.progress(processed / total)

            results = nlp_processor.process_pending(api_key, progress_callback)

        total_proc = results["total_processed"]
        successes = results["success_count"]
        failures = results["failed_count"]

        st.write(f"**Total procesados:** {total_proc}")
        st.write(f"**Exitosos:** {successes}")
        st.write(f"**Fallidos:** {failures}")

        if failures == 0:
            st.success(
                f"Procesamiento completado exitosamente. {successes} registros analizados."
            )
        else:
            st.error(
                f"Procesamiento completado con {failures} errores de {total_proc} registros."
            )

    # Vista previa de resultados procesados
    st.markdown("---")
    st.subheader("Vista previa de resultados procesados")
    df_all = kpi_calculator.load_data()
    if not df_all.empty and "sentiment" in df_all.columns:
        processed_df = df_all[df_all["sentiment"].notna()].tail(20)
        if not processed_df.empty:
            st.dataframe(
                processed_df[
                    [
                        "text",
                        "rating",
                        "source_type",
                        "sentiment",
                        "topic",
                        "confidence",
                        "inconsistency_flag",
                    ]
                ].reset_index(drop=True)
            )
        else:
            st.info("No hay resultados procesados aun.")
    else:
        st.info("No hay resultados procesados aun.")


# ========================== TAB 3 - Dashboard =================================
with tab3:
    st.header("Dashboard de Analisis")

    df_dashboard = kpi_calculator.load_data()

    if df_dashboard.empty or "sentiment" not in df_dashboard.columns or df_dashboard["sentiment"].isna().all():
        st.info("No hay datos procesados. Procese el feedback en la pestana de Procesamiento NLP.")
    else:
        # Filtrar solo registros procesados
        df_proc = df_dashboard[df_dashboard["sentiment"].notna()].copy()

        # KPIs
        kpis = kpi_calculator.get_all_kpis(df_proc)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Sat. Llegada", f"{kpis['sat_llegada']}%")
        k2.metric("NPS", f"{kpis['nps']}")
        k3.metric("CSAT", f"{kpis['csat']}%")
        k4.metric("CES", f"{kpis['ces']}")
        k5.metric("Inconsistencias", f"{kpis['inconsistency_rate']}%")

        # Fila 1: Comparativa de sentimiento (pies lado a lado)
        st.markdown("---")
        st.subheader("Comparativa de Sentimiento")
        col_pie_web, col_pie_survey = st.columns(2)
        with col_pie_web:
            fig_pie_web = dashboard.create_sentiment_pie(
                df_proc, source_type="WEB", title="Sentimiento - Resenas Web"
            )
            st.plotly_chart(fig_pie_web, use_container_width=True)
        with col_pie_survey:
            fig_pie_survey = dashboard.create_sentiment_pie(
                df_proc, source_type="SURVEY", title="Sentimiento - Encuestas"
            )
            st.plotly_chart(fig_pie_survey, use_container_width=True)

        # Fila 2: Distribucion por topico
        st.markdown("---")
        st.subheader("Distribucion por Topico")
        col_topic_web, col_topic_survey = st.columns(2)
        with col_topic_web:
            fig_topic_web = dashboard.create_topic_bar(
                df_proc, source_type="WEB", title="Topicos - Resenas Web"
            )
            st.plotly_chart(fig_topic_web, use_container_width=True)
        with col_topic_survey:
            fig_topic_survey = dashboard.create_topic_bar(
                df_proc, source_type="SURVEY", title="Topicos - Encuestas"
            )
            st.plotly_chart(fig_topic_survey, use_container_width=True)

        # Fila 3: Evolucion temporal
        st.markdown("---")
        st.subheader("Evolucion Temporal")
        fig_temporal = dashboard.create_temporal_chart(df_proc)
        st.plotly_chart(fig_temporal, use_container_width=True)

        # Fila 4: Analisis de brechas
        st.markdown("---")
        st.subheader("Analisis de Brechas")
        fig_gap = dashboard.create_gap_analysis_chart(df_proc)
        st.plotly_chart(fig_gap, use_container_width=True)

        # Insights automaticos
        st.markdown("---")
        st.subheader("\U0001f4a1 Insights Automaticos")
        insights = generate_insights(df_proc)
        for insight in insights:
            st.markdown(f"- {insight}")


# ========================== TAB 4 - Exportacion PDF ===========================
with tab4:
    st.header("Generacion de Reporte PDF")

    st.write(
        "El reporte PDF incluira los KPIs principales, graficos de sentimiento, "
        "distribucion por topicos, evolucion temporal y analisis de brechas."
    )

    if st.button("\U0001f4e5 Generar Reporte PDF"):
        with st.spinner("Generando reporte PDF..."):
            pdf_bytes = pdf_generator.generate_pdf(hotel_name)

        if pdf_bytes:
            st.download_button(
                label="Descargar Reporte PDF",
                data=pdf_bytes,
                file_name=f"reporte_{hotel_name.replace(' ', '_')}.pdf",
                mime="application/pdf",
            )
            st.success("Reporte generado exitosamente")
        else:
            st.error("No se pudo generar el reporte. Verifique que haya datos procesados.")
