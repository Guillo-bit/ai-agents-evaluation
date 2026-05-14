"""Aplicación Streamlit para análisis hotelero unificado."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from database import DB_PATH, DATA_DIR, get_connection, hard_reset_database, initialize_database, log_event, setup_logging
from ingestion import get_feedback_counts, ingest_surveys, ingest_web_reviews, read_table, read_table_from_path
from kpi import (
    automatic_insights,
    build_comparative_kpi_table,
    calculate_core_kpis,
    fetch_analysis_df,
    gap_analysis_summary,
    sentiment_distribution,
    temporal_volume,
    topic_distribution,
)
from nlp_processor import process_pending_feedback
from pdf_report import generate_pdf_report
from sample_data import SURVEY_FILE, WEB_FILE, ensure_sample_files


random.seed(42)
np.random.seed(42)

st.set_page_config(
    page_title="Analítica Hotelera NLP",
    page_icon="🏨",
    layout="wide",
)


def _default_index(columns: list[str], candidates: list[str]) -> int:
    lowered = [col.lower() for col in columns]
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered.index(candidate.lower())
    return 0


@st.cache_resource
def init_resources():
    setup_logging()
    ensure_sample_files()
    conn = get_connection(DB_PATH)
    initialize_database(conn)
    return conn


def _load_local_table(path: Path) -> pd.DataFrame:
    return read_table_from_path(path)


def _render_sidebar(conn) -> tuple[str, str]:
    st.sidebar.title("Configuración")
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Horizonte")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Hard Reset")
    confirm_reset = st.sidebar.checkbox(
        "Confirmo que quiero borrar la base SQLite y reiniciar",
        value=False,
    )

    if st.sidebar.button("Hard Reset", type="secondary", use_container_width=True):
        if not confirm_reset:
            st.sidebar.error("Debes confirmar antes de ejecutar el Hard Reset.")
        else:
            conn.close()
            hard_reset_database(DB_PATH)
            st.cache_resource.clear()
            st.sidebar.success("Base de datos reiniciada correctamente.")
            st.rerun()

    counts = get_feedback_counts(conn)
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Registros: {counts['total']} | WEB: {counts['web']} | SURVEY: {counts['survey']} | Pendientes NLP: {counts['pending']}"
    )

    return hotel_name, api_key


def _render_reviews_loader(conn) -> None:
    st.markdown("### Reseñas Web")
    uploaded = st.file_uploader(
        "Sube archivo de reseñas (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
        key="reviews_upload",
    )

    df = None
    if uploaded is not None:
        df = read_table(uploaded, uploaded.name)
        st.success(f"Archivo cargado: {uploaded.name}")
    elif st.button("Usar archivo de ejemplo WEB", key="btn_sample_web"):
        df = _load_local_table(WEB_FILE)
        st.info(f"Se usó el archivo local: {WEB_FILE}")

    if df is None:
        return

    st.dataframe(df.head(10), use_container_width=True)
    columns = list(df.columns)

    source_col = st.selectbox(
        "Columna Fuente",
        columns,
        index=_default_index(columns, ["Fuente", "source", "plataforma"]),
        key="web_source",
    )
    date_col = st.selectbox(
        "Columna Fecha",
        columns,
        index=_default_index(columns, ["Fecha", "date"]),
        key="web_date",
    )
    rating_col = st.selectbox(
        "Columna Calificación",
        columns,
        index=_default_index(columns, ["Calificación", "rating", "estrellas"]),
        key="web_rating",
    )
    text_col = st.selectbox(
        "Columna Comentario",
        columns,
        index=_default_index(columns, ["Comentario", "comentarios", "texto"]),
        key="web_text",
    )

    if st.button("Guardar Reseñas Web", type="primary", key="save_web"):
        mapping = {
            "source": source_col,
            "date": date_col,
            "rating": rating_col,
            "text": text_col,
        }

        start = time.perf_counter()
        with st.spinner("Guardando reseñas web en SQLite..."):
            result = ingest_web_reviews(conn, df, mapping)
        latency = int((time.perf_counter() - start) * 1000)
        log_event(conn, "INGEST_WEB", "SUCCESS", latency_ms=latency)

        st.success(
            f"Reseñas procesadas. Insertadas: {result['inserted']} | Omitidas (duplicado/vacío): {result['skipped']}"
        )


def _render_surveys_loader(conn) -> None:
    st.markdown("### Encuestas Internas")
    uploaded = st.file_uploader(
        "Sube archivo de encuestas (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
        key="surveys_upload",
    )

    df = None
    if uploaded is not None:
        df = read_table(uploaded, uploaded.name)
        st.success(f"Archivo cargado: {uploaded.name}")
    elif st.button("Usar archivo de ejemplo SURVEY", key="btn_sample_survey"):
        df = _load_local_table(SURVEY_FILE)
        st.info(f"Se usó el archivo local: {SURVEY_FILE}")

    if df is None:
        return

    st.dataframe(df.head(10), use_container_width=True)
    columns = list(df.columns)

    id_col = st.selectbox(
        "Columna ID de encuesta",
        columns,
        index=_default_index(columns, ["ID", "id", "encuesta"]),
        key="survey_id",
    )
    date_col = st.selectbox(
        "Columna Fecha",
        columns,
        index=_default_index(columns, ["Fecha", "date"]),
        key="survey_date",
    )
    nps_col = st.selectbox(
        "Columna NPS",
        columns,
        index=_default_index(columns, ["NPS", "nps"]),
        key="survey_nps",
    )
    csat_col = st.selectbox(
        "Columna CSAT",
        columns,
        index=_default_index(columns, ["CSAT", "csat"]),
        key="survey_csat",
    )
    arrival_col = st.selectbox(
        "Columna Llegada",
        columns,
        index=_default_index(columns, ["Llegada", "arrival", "checkin"]),
        key="survey_arrival",
    )
    text_col = st.selectbox(
        "Columna Comentario",
        columns,
        index=_default_index(columns, ["Comentario", "texto", "comment"]),
        key="survey_text",
    )

    ces_options = ["(No disponible)"] + columns
    ces_default = _default_index(columns, ["CES", "ces"])
    ces_col = st.selectbox(
        "Columna CES (opcional)",
        ces_options,
        index=ces_default + 1 if columns else 0,
        key="survey_ces",
    )

    if st.button("Guardar Encuestas", type="primary", key="save_survey"):
        mapping = {
            "id": id_col,
            "date": date_col,
            "nps": nps_col,
            "csat": csat_col,
            "arrival": arrival_col,
            "text": text_col,
        }
        if ces_col != "(No disponible)":
            mapping["ces"] = ces_col

        start = time.perf_counter()
        with st.spinner("Guardando encuestas en SQLite..."):
            result = ingest_surveys(conn, df, mapping)
        latency = int((time.perf_counter() - start) * 1000)
        log_event(conn, "INGEST_SURVEY", "SUCCESS", latency_ms=latency)

        st.success(
            f"Encuestas procesadas. Insertadas: {result['inserted']} | Omitidas (duplicado/vacío): {result['skipped']}"
        )


def _render_data_management_tab(conn) -> None:
    st.subheader("Gestión de datos")

    sample_paths = ensure_sample_files()
    st.info(
        "Archivos de ejemplo disponibles: "
        f"{sample_paths['web_reviews']} y {sample_paths['internal_surveys']}"
    )

    col1, col2 = st.columns(2)
    with col1:
        _render_reviews_loader(conn)
    with col2:
        _render_surveys_loader(conn)

    st.markdown("---")
    if st.button("Cargar ambos archivos de ejemplo en la base", key="load_all_samples"):
        with st.spinner("Insertando datos de ejemplo..."):
            web_df = _load_local_table(WEB_FILE)
            survey_df = _load_local_table(SURVEY_FILE)
            web_result = ingest_web_reviews(
                conn,
                web_df,
                {
                    "source": "Fuente",
                    "date": "Fecha",
                    "rating": "Calificación",
                    "text": "Comentario",
                },
            )
            survey_result = ingest_surveys(
                conn,
                survey_df,
                {
                    "id": "ID",
                    "date": "Fecha",
                    "nps": "NPS",
                    "csat": "CSAT",
                    "arrival": "Llegada",
                    "text": "Comentario",
                    "ces": "CES",
                },
            )
        log_event(conn, "INGEST_SAMPLES", "SUCCESS")
        st.success(
            "Carga de muestra completada. "
            f"WEB insertadas={web_result['inserted']} | SURVEY insertadas={survey_result['inserted']}"
        )


def _render_nlp_tab(conn, api_key: str) -> None:
    st.subheader("Procesamiento NLP")
    counts = get_feedback_counts(conn)

    st.write(
        "Configuración experimental fija: modelo `gpt-4o-mini`, `temperature=0`, `top_p=1`, "
        "lotes secuenciales de 10, máximo 500 caracteres por registro."
    )
    st.metric("Pendientes por procesar", counts["pending"])

    if st.button("Analizar TODOS los registros pendientes", type="primary", key="run_nlp"):
        if not api_key:
            st.warning(
                "No se detectó API Key. El sistema usará fallback local para clasificar todos los pendientes."
            )

        start = time.perf_counter()
        with st.spinner("Procesando NLP en lotes secuenciales..."):
            result = process_pending_feedback(conn=conn, api_key=api_key, batch_size=10, max_chars=500)
        latency = int((time.perf_counter() - start) * 1000)

        status = "SUCCESS" if result["failed"] == 0 else "PARTIAL"
        log_event(conn, "RUN_NLP", status, latency_ms=latency)

        st.success(
            "Procesamiento finalizado. "
            f"Total={result['total']} | SUCCESS={result['success']} | FAILED={result['failed']} | Fallback={result['fallback']}"
        )


def _render_dashboard_tab(conn) -> None:
    st.subheader("Dashboard de inspección")
    df = fetch_analysis_df(conn)
    if df.empty:
        st.info("No hay datos cargados. Ve a la pestaña Gestión de datos.")
        return

    kpis = calculate_core_kpis(df)
    comparative = build_comparative_kpi_table(df)
    sent_df = sentiment_distribution(df)
    topic_df = topic_distribution(df)
    temporal_df = temporal_volume(df)
    gap_summary = gap_analysis_summary(df)
    insights = automatic_insights(df)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Sat. Llegada", f"{kpis['sat_llegada']}%")
    m2.metric("NPS", f"{kpis['nps']}")
    m3.metric("CSAT", f"{kpis['csat']}%")
    m4.metric("CES", f"{kpis['ces']}")
    m5.metric("Inconsistencias", f"{kpis['tasa_inconsistencias']}%")

    st.markdown("### Tabla comparativa WEB vs SURVEY")
    st.dataframe(comparative, use_container_width=True)

    chart_col_1, chart_col_2 = st.columns(2)
    with chart_col_1:
        st.markdown("### Sentimiento por fuente")
        if sent_df.empty:
            st.info("Aún no hay análisis NLP exitosos.")
        else:
            fig_sent = px.bar(
                sent_df,
                x="sentiment",
                y="count",
                color="source_type",
                barmode="group",
                template="plotly_white",
                labels={"sentiment": "Sentimiento", "count": "Cantidad", "source_type": "Fuente"},
            )
            st.plotly_chart(fig_sent, use_container_width=True)

    with chart_col_2:
        st.markdown("### Tópicos por fuente")
        if topic_df.empty:
            st.info("Aún no hay análisis NLP exitosos.")
        else:
            fig_topic = px.bar(
                topic_df,
                x="topic",
                y="count",
                color="source_type",
                barmode="group",
                template="plotly_white",
                labels={"topic": "Tópico", "count": "Cantidad", "source_type": "Fuente"},
            )
            st.plotly_chart(fig_topic, use_container_width=True)

    st.markdown("### Evolución temporal de volumen")
    if temporal_df.empty:
        st.info("No hay datos de volumen temporal.")
    else:
        fig_time = px.line(
            temporal_df,
            x="date",
            y="count",
            color="source_type",
            markers=True,
            template="plotly_white",
            labels={"date": "Fecha", "count": "Volumen", "source_type": "Fuente"},
        )
        st.plotly_chart(fig_time, use_container_width=True)

    st.markdown("### Diagnóstico de brechas")
    st.write(gap_summary["diagnostico"])
    st.write(f"Brecha de sentimiento positivo (WEB - SURVEY): {gap_summary['brecha_sentimiento']} puntos")

    st.markdown("### Insights automáticos")
    for insight in insights:
        st.write(f"- {insight}")


def _render_export_tab(conn, hotel_name: str) -> None:
    st.subheader("Exportación")

    df = fetch_analysis_df(conn)
    if df.empty:
        st.info("No hay datos para exportar. Carga y procesa información primero.")
        return

    comparative = build_comparative_kpi_table(df)
    kpis = calculate_core_kpis(df)
    gap_summary = gap_analysis_summary(df)
    insights = automatic_insights(df)
    sent_df = sentiment_distribution(df)
    topic_df = topic_distribution(df)
    temporal_df = temporal_volume(df)

    output_pdf = DATA_DIR / "reporte_hotelero.pdf"

    if st.button("Generar informe PDF", type="primary", key="gen_pdf"):
        start = time.perf_counter()
        with st.spinner("Construyendo informe PDF profesional..."):
            path = generate_pdf_report(
                output_path=output_pdf,
                hotel_name=hotel_name,
                comparative_table=comparative,
                kpis=kpis,
                gap_summary=gap_summary,
                insights=insights,
                sentiment_df=sent_df,
                topic_df=topic_df,
                temporal_df=temporal_df,
            )
        latency = int((time.perf_counter() - start) * 1000)
        log_event(conn, "EXPORT_PDF", "SUCCESS", latency_ms=latency)
        st.success(f"PDF generado en: {path}")

    if output_pdf.exists():
        with open(output_pdf, "rb") as fh:
            st.download_button(
                label="Descargar último PDF generado",
                data=fh.read(),
                file_name=output_pdf.name,
                mime="application/pdf",
                use_container_width=True,
            )


def main() -> None:
    conn = init_resources()

    st.title("Plataforma de Analítica Hotelera")
    st.caption(
        "Monolito Streamlit para ingesta unificada, NLP con LLM, KPIs con pandas, dashboard y PDF."
    )

    hotel_name, api_key = _render_sidebar(conn)

    tab_data, tab_nlp, tab_dashboard, tab_export = st.tabs(
        [
            "1. Gestión de datos",
            "2. Procesamiento NLP",
            "3. Dashboard de inspección",
            "4. Exportación",
        ]
    )

    with tab_data:
        _render_data_management_tab(conn)
    with tab_nlp:
        _render_nlp_tab(conn, api_key)
    with tab_dashboard:
        _render_dashboard_tab(conn)
    with tab_export:
        _render_export_tab(conn, hotel_name)


if __name__ == "__main__":
    main()
