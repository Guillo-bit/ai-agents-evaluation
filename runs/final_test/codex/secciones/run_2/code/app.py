"""Aplicación Streamlit monolítica para análisis hotelero de reseñas y encuestas."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from analytics import (
    comparative_kpi_table,
    compute_global_kpis,
    gap_analysis,
    generate_insights,
    load_dataframes,
    sentiment_distribution,
    temporal_volume,
    topic_distribution,
)
from data_setup import SURVEY_SAMPLE_PATH, WEB_SAMPLE_PATH, ensure_sample_files, load_dataframe
from db import (
    DEFAULT_DB_PATH,
    fetch_pending_feedback,
    get_connection,
    hard_reset,
    init_db,
    insert_unified_feedback,
    log_event,
)
from ingest import prepare_survey_records, prepare_web_records, read_uploaded_dataframe
from nlp_processor import process_pending_feedback
from report_generator import generate_pdf_report

PROMPT_VERSION = "v1.0"


random.seed(42)
np.random.seed(42)

st.set_page_config(page_title="Panel Hotelero NLP", page_icon="H", layout="wide")


def _get_connection():
    if "db_conn" not in st.session_state:
        st.session_state.db_conn = get_connection(DEFAULT_DB_PATH)
        init_db(st.session_state.db_conn)
    return st.session_state.db_conn


def _ingest_web_dataframe(conn, df: pd.DataFrame, mapping: dict[str, str]) -> tuple[int, int]:
    records = prepare_web_records(df, mapping)
    return insert_unified_feedback(conn, records)


def _ingest_survey_dataframe(conn, df: pd.DataFrame, mapping: dict[str, str]) -> tuple[int, int]:
    records = prepare_survey_records(df, mapping)
    return insert_unified_feedback(conn, records)


def _render_sidebar(conn) -> tuple[str, str]:
    st.sidebar.header("Configuración")
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Costa Azul")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Mantenimiento")
    confirm_reset = st.sidebar.checkbox("Confirmo que deseo borrar la base SQLite")
    if st.sidebar.button("Hard Reset", type="secondary"):
        if not confirm_reset:
            st.sidebar.error("Debes confirmar antes de ejecutar el Hard Reset.")
        else:
            with st.spinner("Reiniciando base de datos..."):
                hard_reset(conn)
                log_event(conn, "hard_reset", "SUCCESS")
            st.sidebar.success("Base reiniciada correctamente.")

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Versión de prompt: {PROMPT_VERSION}")

    return hotel_name, api_key


def _render_data_management_tab(conn) -> None:
    st.subheader("Gestión de datos")
    st.write("Carga y mapea manualmente reseñas WEB y encuestas. También puedes usar los archivos de ejemplo.")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Reseñas Web")
        if st.button("Cargar reseñas de ejemplo", key="load_web_sample"):
            with st.spinner("Ingestando reseñas de ejemplo..."):
                df_web = load_dataframe(WEB_SAMPLE_PATH)
                mapping = {
                    "source": "Fuente",
                    "date": "Fecha",
                    "rating": "Calificación",
                    "text": "Comentario",
                }
                inserted, duplicated = _ingest_web_dataframe(conn, df_web, mapping)
                log_event(conn, "ingesta_web_sample", "SUCCESS")
            st.success(f"Reseñas ejemplo cargadas. Insertadas: {inserted}. Duplicadas: {duplicated}.")

        web_file = st.file_uploader(
            "Sube CSV/Excel de Reseñas Web",
            type=["csv", "xlsx", "xls"],
            key="web_file_uploader",
        )
        if web_file is not None:
            df_web = read_uploaded_dataframe(web_file.getvalue(), web_file.name)
            st.dataframe(df_web.head(10), use_container_width=True)
            cols = df_web.columns.tolist()

            map_source = st.selectbox("Columna Fuente", cols, key="web_map_source")
            map_date = st.selectbox("Columna Fecha", cols, key="web_map_date")
            map_rating = st.selectbox("Columna Calificación", cols, key="web_map_rating")
            map_text = st.selectbox("Columna Comentario", cols, key="web_map_text")

            if st.button("Ingestar reseñas web", key="ingest_web_manual"):
                with st.spinner("Procesando ingesta WEB..."):
                    mapping = {
                        "source": map_source,
                        "date": map_date,
                        "rating": map_rating,
                        "text": map_text,
                    }
                    inserted, duplicated = _ingest_web_dataframe(conn, df_web, mapping)
                    log_event(conn, "ingesta_web_manual", "SUCCESS")
                st.success(f"Ingesta WEB completada. Insertadas: {inserted}. Duplicadas: {duplicated}.")

    with col_b:
        st.markdown("### Encuestas Internas")
        if st.button("Cargar encuestas de ejemplo", key="load_survey_sample"):
            with st.spinner("Ingestando encuestas de ejemplo..."):
                df_survey = load_dataframe(SURVEY_SAMPLE_PATH)
                mapping = {
                    "id": "ID",
                    "date": "Fecha",
                    "nps": "NPS",
                    "csat": "CSAT",
                    "llegada": "Llegada",
                    "ces": "CES" if "CES" in df_survey.columns else "Llegada",
                    "text": "Comentario",
                }
                inserted, duplicated = _ingest_survey_dataframe(conn, df_survey, mapping)
                log_event(conn, "ingesta_survey_sample", "SUCCESS")
            st.success(f"Encuestas ejemplo cargadas. Insertadas: {inserted}. Duplicadas: {duplicated}.")

        survey_file = st.file_uploader(
            "Sube CSV/Excel de Encuestas",
            type=["csv", "xlsx", "xls"],
            key="survey_file_uploader",
        )
        if survey_file is not None:
            df_survey = read_uploaded_dataframe(survey_file.getvalue(), survey_file.name)
            st.dataframe(df_survey.head(10), use_container_width=True)
            cols = df_survey.columns.tolist()

            map_id = st.selectbox("Columna ID", cols, key="survey_map_id")
            map_date = st.selectbox("Columna Fecha", cols, key="survey_map_date")
            map_nps = st.selectbox("Columna NPS", cols, key="survey_map_nps")
            map_csat = st.selectbox("Columna CSAT", cols, key="survey_map_csat")
            map_llegada = st.selectbox("Columna Llegada", cols, key="survey_map_llegada")
            map_text = st.selectbox("Columna Comentario", cols, key="survey_map_text")
            map_ces_options = ["(Usar Llegada como CES)"] + cols
            map_ces = st.selectbox("Columna CES (opcional)", map_ces_options, key="survey_map_ces")

            if st.button("Ingestar encuestas", key="ingest_survey_manual"):
                with st.spinner("Procesando ingesta SURVEY..."):
                    mapping = {
                        "id": map_id,
                        "date": map_date,
                        "nps": map_nps,
                        "csat": map_csat,
                        "llegada": map_llegada,
                        "text": map_text,
                    }
                    if map_ces != "(Usar Llegada como CES)":
                        mapping["ces"] = map_ces

                    inserted, duplicated = _ingest_survey_dataframe(conn, df_survey, mapping)
                    log_event(conn, "ingesta_survey_manual", "SUCCESS")
                st.success(
                    f"Ingesta SURVEY completada. Insertadas: {inserted}. Duplicadas: {duplicated}."
                )


def _render_nlp_tab(conn, api_key: str) -> None:
    st.subheader("Procesamiento NLP")
    pending = fetch_pending_feedback(conn)
    st.info(f"Registros pendientes de análisis: {len(pending)}")

    if st.button("Analizar TODOS los registros pendientes", type="primary"):
        if not api_key:
            st.error("Debes ingresar la API Key de OpenAI en la barra lateral.")
            return
        if not pending:
            st.warning("No hay registros pendientes.")
            return

        with st.spinner("Procesando NLP en lotes secuenciales de 10..."):
            t0 = time.perf_counter()
            try:
                summary = process_pending_feedback(conn, api_key=api_key)
                latency_ms = int((time.perf_counter() - t0) * 1000)
                log_event(conn, "nlp_full_run", "SUCCESS", latency_ms=latency_ms)
            except Exception as exc:
                latency_ms = int((time.perf_counter() - t0) * 1000)
                log_event(conn, f"nlp_full_run_error:{str(exc)[:120]}", "FAILED", latency_ms=latency_ms)
                st.error(f"Error durante el procesamiento NLP: {exc}")
                return

        st.success(
            "Procesamiento finalizado. "
            f"Pendientes iniciales: {summary['pending']} | "
            f"SUCCESS: {summary['success']} | FAILED: {summary['failed']} | "
            f"Fallback local: {summary['fallback']}"
        )


def _render_dashboard_tab(conn) -> None:
    st.subheader("Dashboard de inspección")
    frames = load_dataframes(conn)
    merged = frames["merged"]

    if merged.empty:
        st.warning("No hay datos cargados todavía.")
        return

    global_kpis = compute_global_kpis(merged)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Registros", int(global_kpis["total_registros"]))
    col2.metric("Procesados OK", int(global_kpis["procesados_ok"]))
    col3.metric("Pendientes", int(global_kpis["pendientes"]))
    col4.metric("Fallidos", int(global_kpis["fallidos"]))
    col5.metric("Inconsistencias (%)", global_kpis["tasa_inconsistencias"])

    st.markdown("### Tabla comparativa WEB vs SURVEY")
    kpi_table = comparative_kpi_table(merged)
    st.dataframe(kpi_table, use_container_width=True)

    st.markdown("### Distribución de sentimientos")
    sent_df = sentiment_distribution(merged)
    if sent_df.empty:
        st.info("No hay sentimientos procesados aún.")
    else:
        fig_sent = px.bar(
            sent_df,
            x="sentiment",
            y="total",
            color="source_type",
            barmode="group",
            template="plotly_white",
            labels={"sentiment": "Sentimiento", "total": "Volumen", "source_type": "Fuente"},
        )
        st.plotly_chart(fig_sent, use_container_width=True)

    st.markdown("### Distribución de tópicos")
    topic_df = topic_distribution(merged)
    if topic_df.empty:
        st.info("No hay tópicos procesados aún.")
    else:
        fig_topic = px.bar(
            topic_df,
            x="topic",
            y="total",
            color="source_type",
            barmode="group",
            template="plotly_white",
            labels={"topic": "Tópico", "total": "Volumen", "source_type": "Fuente"},
        )
        st.plotly_chart(fig_topic, use_container_width=True)

    st.markdown("### Evolución temporal de volumen")
    volume_df = temporal_volume(merged)
    if volume_df.empty:
        st.info("No hay fechas válidas para graficar evolución temporal.")
    else:
        fig_volume = px.line(
            volume_df,
            x="date",
            y="total",
            color="source_type",
            markers=True,
            template="plotly_white",
            labels={"date": "Fecha", "total": "Volumen", "source_type": "Fuente"},
        )
        st.plotly_chart(fig_volume, use_container_width=True)

    st.markdown("### Diagnóstico de brechas")
    gap = gap_analysis(merged)
    for i, b in enumerate(gap["brechas"], start=1):
        st.write(f"{i}. {b}")

    st.markdown("### Insights automáticos")
    for i, insight in enumerate(generate_insights(merged), start=1):
        st.write(f"{i}. {insight}")


def _render_export_tab(conn, hotel_name: str) -> None:
    st.subheader("Exportación")
    frames = load_dataframes(conn)
    merged = frames["merged"]

    if merged.empty:
        st.warning("No hay datos para exportar.")
        return

    if st.button("Generar informe PDF", type="primary"):
        with st.spinner("Construyendo informe PDF profesional..."):
            ts = int(time.time())
            output_path = Path("data") / f"reporte_hotel_{ts}.pdf"
            try:
                pdf_path = generate_pdf_report(hotel_name, merged, output_path)
                log_event(conn, "pdf_generate", "SUCCESS")
                st.session_state["last_pdf_path"] = str(pdf_path)
            except Exception as exc:
                log_event(conn, f"pdf_generate_error:{str(exc)[:120]}", "FAILED")
                st.error(f"No fue posible generar el PDF: {exc}")
                return
        st.success(f"PDF generado: {pdf_path}")

    last_pdf_path = st.session_state.get("last_pdf_path")
    if last_pdf_path and Path(last_pdf_path).exists():
        with open(last_pdf_path, "rb") as f:
            st.download_button(
                label="Descargar último PDF generado",
                data=f.read(),
                file_name=Path(last_pdf_path).name,
                mime="application/pdf",
            )


def main() -> None:
    st.title("Plataforma de Análisis Hotelero con NLP")
    st.caption("Aplicación monolítica en Streamlit | Procesamiento determinista | UI 100% en español")

    conn = _get_connection()
    sample_status = ensure_sample_files()

    hotel_name, api_key = _render_sidebar(conn)
    st.info(
        "Estado de archivos de ejemplo: "
        + " | ".join([f"{Path(k).name}: {v}" for k, v in sample_status.items()])
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1) Gestión de datos",
            "2) Procesamiento NLP",
            "3) Dashboard de inspección",
            "4) Exportación",
        ]
    )

    with tab1:
        _render_data_management_tab(conn)

    with tab2:
        _render_nlp_tab(conn, api_key)

    with tab3:
        _render_dashboard_tab(conn)

    with tab4:
        _render_export_tab(conn, hotel_name)


if __name__ == "__main__":
    main()
