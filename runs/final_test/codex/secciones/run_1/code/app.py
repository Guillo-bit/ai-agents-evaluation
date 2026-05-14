from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from analytics import (
    build_gap_analysis,
    comparative_kpi_table,
    compute_inconsistency_rate,
    compute_sentiment_distribution,
    compute_survey_kpis,
    compute_temporal_volume,
    compute_topic_distribution,
    generate_automatic_insights,
)
from data_setup import (
    SURVEY_MASTER_PATH,
    SURVEY_SAMPLE_PATH,
    WEB_MASTER_PATH,
    WEB_SAMPLE_PATH,
    ensure_sample_files,
    set_deterministic_seeds,
)
from database import (
    PROMPT_VERSION,
    get_feedback_counts,
    get_pending_feedback,
    hard_reset_database,
    init_database,
    insert_unified_feedback,
    load_analysis_dataframe,
    load_logs_dataframe,
    log_event,
)
from ingestion import (
    append_survey_master,
    append_web_master,
    build_survey_records,
    build_web_records,
    load_survey_master,
    read_table_file,
)
from nlp_processor import process_pending_records
from pdf_report import generate_pdf_report


st.set_page_config(
    page_title="Analítica Hotelera NLP",
    page_icon="🏨",
    layout="wide",
)


def bootstrap_environment() -> None:
    random.seed(42)
    np.random.seed(42)
    set_deterministic_seeds()
    init_database()
    created = ensure_sample_files()

    if any(created.values()):
        log_event(
            event=(
                "Inicialización de datos de ejemplo: "
                + ", ".join([f"{k}={v}" for k, v in created.items()])
            ),
            status="SUCCESS",
        )


def _display_sidebar() -> tuple[str, str]:
    st.sidebar.title("Configuración")
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password", help="Clave para usar gpt-4o-mini")

    st.sidebar.caption(f"Versión de prompt: {PROMPT_VERSION}")

    if "confirm_reset" not in st.session_state:
        st.session_state.confirm_reset = False

    if st.sidebar.button("Hard Reset", type="secondary"):
        st.session_state.confirm_reset = True

    if st.session_state.confirm_reset:
        st.sidebar.warning("Confirmar hard reset: se borrará la base SQLite completa.")
        col_confirm, col_cancel = st.sidebar.columns(2)
        if col_confirm.button("Confirmar", type="primary"):
            hard_reset_database()
            st.session_state.confirm_reset = False
            log_event("Hard reset ejecutado", status="SUCCESS")
            st.sidebar.success("Base reiniciada correctamente.")
            time.sleep(0.3)
            st.rerun()
        if col_cancel.button("Cancelar"):
            st.session_state.confirm_reset = False

    counts = get_feedback_counts()
    st.sidebar.markdown("---")
    st.sidebar.write("**Estado de registros**")
    st.sidebar.write(f"Total: {counts['total']}")
    st.sidebar.write(f"Procesados: {counts['processed']}")
    st.sidebar.write(f"Fallidos: {counts['failed']}")
    st.sidebar.write(f"Pendientes: {counts['pending']}")

    return hotel_name, api_key


def _load_sample_preview(path: Path, label: str) -> None:
    if path.exists():
        df = pd.read_csv(path)
        st.caption(f"{label}: `{path}` ({len(df)} filas)")
        st.dataframe(df.head(8), use_container_width=True)


def _process_web_ingestion() -> None:
    st.subheader("Reseñas Web")
    st.write("Carga manual de CSV/Excel y mapeo de columnas para integrar reseñas públicas.")

    with st.expander("Ver archivo de muestra WEB", expanded=False):
        _load_sample_preview(WEB_SAMPLE_PATH, "Muestra WEB")

    uploaded_web = st.file_uploader(
        "Subir archivo de reseñas web (CSV/XLSX)",
        type=["csv", "xlsx", "xls"],
        key="web_upload",
    )

    source_df = None
    source_name = ""
    if uploaded_web is not None:
        source_df = read_table_file(uploaded_web, filename=uploaded_web.name)
        source_name = uploaded_web.name
    elif WEB_SAMPLE_PATH.exists():
        source_df = pd.read_csv(WEB_SAMPLE_PATH)
        source_name = str(WEB_SAMPLE_PATH)

    if source_df is None or source_df.empty:
        st.info("No hay datos WEB disponibles todavía.")
        return

    st.caption(f"Origen actual: {source_name}")
    st.dataframe(source_df.head(10), use_container_width=True)

    columns = list(source_df.columns)
    if not columns:
        st.error("El archivo WEB no contiene columnas para mapear.")
        return

    col1, col2 = st.columns(2)
    with col1:
        map_source = st.selectbox("Columna Fuente", columns, index=0, key="w_source")
        map_author = st.selectbox("Columna Autor", columns, index=min(1, len(columns) - 1), key="w_author")
        map_date = st.selectbox("Columna Fecha", columns, index=min(2, len(columns) - 1), key="w_date")
    with col2:
        map_rating = st.selectbox("Columna Calificación", columns, index=min(3, len(columns) - 1), key="w_rating")
        map_comment = st.selectbox("Columna Comentario", columns, index=min(4, len(columns) - 1), key="w_comment")

    if st.button("Guardar reseñas WEB en SQLite", key="save_web", type="primary"):
        try:
            mapping = {
                "source": map_source,
                "author": map_author,
                "date": map_date,
                "rating": map_rating,
                "comment": map_comment,
            }
            records, mapped = build_web_records(source_df, mapping)
            inserted = insert_unified_feedback(records)
            appended_master = append_web_master(mapped)
            log_event(
                event=(
                    f"Ingesta WEB | candidatos={len(records)} | insertados_sqlite={inserted} "
                    f"| agregados_master={appended_master}"
                ),
                status="SUCCESS",
            )
            st.success(
                f"Ingesta WEB completada. Insertados en SQLite: {inserted}. "
                f"Nuevos en maestro WEB: {appended_master}."
            )
        except Exception as exc:
            log_event(f"Error ingesta WEB: {exc}", status="FAILED")
            st.error(f"Error en ingesta WEB: {exc}")


def _process_survey_ingestion() -> None:
    st.subheader("Encuestas Internas")
    st.write("Carga manual de CSV/Excel y mapeo de columnas para integrar feedback privado.")

    with st.expander("Ver archivo de muestra SURVEY", expanded=False):
        _load_sample_preview(SURVEY_SAMPLE_PATH, "Muestra SURVEY")

    uploaded_survey = st.file_uploader(
        "Subir archivo de encuestas (CSV/XLSX)",
        type=["csv", "xlsx", "xls"],
        key="survey_upload",
    )

    source_df = None
    source_name = ""
    if uploaded_survey is not None:
        source_df = read_table_file(uploaded_survey, filename=uploaded_survey.name)
        source_name = uploaded_survey.name
    elif SURVEY_SAMPLE_PATH.exists():
        source_df = pd.read_csv(SURVEY_SAMPLE_PATH)
        source_name = str(SURVEY_SAMPLE_PATH)

    if source_df is None or source_df.empty:
        st.info("No hay datos SURVEY disponibles todavía.")
        return

    st.caption(f"Origen actual: {source_name}")
    st.dataframe(source_df.head(10), use_container_width=True)

    columns = list(source_df.columns)
    if not columns:
        st.error("El archivo SURVEY no contiene columnas para mapear.")
        return

    col1, col2 = st.columns(2)
    with col1:
        map_id = st.selectbox("Columna ID", columns, index=0, key="s_id")
        map_date = st.selectbox("Columna Fecha", columns, index=min(1, len(columns) - 1), key="s_date")
        map_nps = st.selectbox("Columna NPS", columns, index=min(2, len(columns) - 1), key="s_nps")
    with col2:
        map_csat = st.selectbox("Columna CSAT", columns, index=min(3, len(columns) - 1), key="s_csat")
        map_arrival = st.selectbox("Columna Llegada", columns, index=min(4, len(columns) - 1), key="s_arrival")
        map_comment = st.selectbox("Columna Comentario", columns, index=min(5, len(columns) - 1), key="s_comment")

    if st.button("Guardar encuestas en SQLite", key="save_survey", type="primary"):
        try:
            mapping = {
                "id": map_id,
                "date": map_date,
                "nps": map_nps,
                "csat": map_csat,
                "arrival": map_arrival,
                "comment": map_comment,
            }
            records, mapped = build_survey_records(source_df, mapping)
            inserted = insert_unified_feedback(records)
            appended_master = append_survey_master(mapped)
            log_event(
                event=(
                    f"Ingesta SURVEY | candidatos={len(records)} | insertados_sqlite={inserted} "
                    f"| agregados_master={appended_master}"
                ),
                status="SUCCESS",
            )
            st.success(
                f"Ingesta SURVEY completada. Insertados en SQLite: {inserted}. "
                f"Nuevos en maestro SURVEY: {appended_master}."
            )
        except Exception as exc:
            log_event(f"Error ingesta SURVEY: {exc}", status="FAILED")
            st.error(f"Error en ingesta SURVEY: {exc}")


def _tab_data_management() -> None:
    st.header("Gestión de datos")
    st.caption("Ingesta y mapeo manual para reseñas web y encuestas internas.")

    col_left, col_right = st.columns(2)
    with col_left:
        _process_web_ingestion()
    with col_right:
        _process_survey_ingestion()

    st.markdown("---")
    st.subheader("Archivos maestros actuales")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        if WEB_MASTER_PATH.exists():
            web_master = pd.read_csv(WEB_MASTER_PATH)
            st.write(f"Maestro WEB: {len(web_master)} filas")
            st.dataframe(web_master.tail(8), use_container_width=True)
        else:
            st.info("Sin maestro WEB aún.")

    with col_m2:
        if SURVEY_MASTER_PATH.exists():
            survey_master = pd.read_csv(SURVEY_MASTER_PATH)
            st.write(f"Maestro SURVEY: {len(survey_master)} filas")
            st.dataframe(survey_master.tail(8), use_container_width=True)
        else:
            st.info("Sin maestro SURVEY aún.")


def _tab_nlp_processing(api_key: str) -> None:
    st.header("Procesamiento NLP")
    st.caption("Análisis secuencial de TODOS los registros pendientes usando gpt-4o-mini.")

    pending_df = get_pending_feedback()
    st.write(f"Registros pendientes detectados: **{len(pending_df)}**")
    if not pending_df.empty:
        st.dataframe(pending_df.head(10), use_container_width=True)

    if st.button("Analizar todos los pendientes", type="primary"):
        if pending_df.empty:
            st.info("No hay registros pendientes por procesar.")
            return
        if not api_key:
            st.error("Debes ingresar la API Key de OpenAI en la barra lateral.")
            return

        with st.spinner("Procesando lotes NLP (secuencial, batch=10)..."):
            started = time.perf_counter()
            log_event(f"Inicio NLP | pendientes={len(pending_df)}", status="SUCCESS")
            result = process_pending_records(pending_df, api_key)
            elapsed = int((time.perf_counter() - started) * 1000)
            log_event(
                event=(
                    f"Fin NLP | total={result['total']} | success={result['success']} "
                    f"| failed={result['failed']}"
                ),
                status="SUCCESS" if result["failed"] == 0 else "FAILED",
                latency_ms=elapsed,
            )

        if result["failed"] > 0:
            st.warning(
                f"Proceso finalizado con incidencias. Success: {result['success']} | Failed: {result['failed']}"
            )
        else:
            st.success(f"Procesamiento completado. Registros exitosos: {result['success']}")


def _tab_dashboard() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    st.header("Dashboard de inspección")
    st.caption("KPIs, gráficas e insights automáticos comparando WEB vs SURVEY.")

    analysis_df = load_analysis_dataframe()
    analysis_df["date"] = pd.to_datetime(analysis_df["date"], errors="coerce")
    survey_master = load_survey_master()

    if analysis_df.empty:
        st.info("No hay datos en SQLite todavía. Primero realiza la ingesta.")
        return analysis_df, survey_master, []

    kpis = compute_survey_kpis(survey_master)
    inconsistency_global = compute_inconsistency_rate(analysis_df)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Sat. Llegada", f"{kpis['sat_llegada']:.2f}%")
    m2.metric("NPS", f"{kpis['nps']:.2f}")
    m3.metric("CSAT", f"{kpis['csat']:.2f}%")
    m4.metric("CES (1-5)", f"{kpis['ces']:.2f}")
    m5.metric("Inconsistencias", f"{inconsistency_global:.2f}%")

    comp = comparative_kpi_table(analysis_df, survey_master)
    st.subheader("Resumen comparativo WEB vs SURVEY")
    st.dataframe(comp, use_container_width=True)

    sentiment_dist = compute_sentiment_distribution(analysis_df)
    topic_dist = compute_topic_distribution(analysis_df)
    temporal = compute_temporal_volume(analysis_df)

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Sentimiento por fuente")
        if sentiment_dist.empty:
            st.info("Sin datos de sentimiento aún.")
        else:
            fig_sent = px.bar(
                sentiment_dist,
                x="sentiment",
                y="conteo",
                color="source_type",
                barmode="group",
                template="plotly_white",
                labels={"sentiment": "Sentimiento", "conteo": "Volumen", "source_type": "Fuente"},
            )
            st.plotly_chart(fig_sent, use_container_width=True)

    with c2:
        st.subheader("Tópicos por fuente")
        if topic_dist.empty:
            st.info("Sin datos de tópicos aún.")
        else:
            fig_topic = px.bar(
                topic_dist,
                x="topic",
                y="conteo",
                color="source_type",
                barmode="group",
                template="plotly_white",
                labels={"topic": "Tópico", "conteo": "Volumen", "source_type": "Fuente"},
            )
            fig_topic.update_layout(xaxis_tickangle=-25)
            st.plotly_chart(fig_topic, use_container_width=True)

    st.subheader("Evolución temporal del volumen")
    if temporal.empty:
        st.info("Sin datos temporales todavía.")
    else:
        fig_time = px.line(
            temporal,
            x="fecha",
            y="volumen",
            color="source_type",
            markers=True,
            template="plotly_white",
            labels={"fecha": "Fecha", "volumen": "Volumen", "source_type": "Fuente"},
        )
        st.plotly_chart(fig_time, use_container_width=True)

    gap = build_gap_analysis(analysis_df)
    st.subheader("Análisis de brechas WEB vs SURVEY")
    g1, g2, g3 = st.columns(3)
    g1.metric("Negatividad WEB", f"{gap['neg_web']:.2f}%")
    g2.metric("Negatividad SURVEY", f"{gap['neg_survey']:.2f}%")
    g3.metric("Gap (WEB - SURVEY)", f"{gap['gap_negativo']:.2f} pp")
    st.write(f"Tópico dominante WEB: **{gap['topico_web']}**")
    st.write(f"Tópico dominante SURVEY: **{gap['topico_survey']}**")

    insights = generate_automatic_insights(analysis_df, survey_master)
    st.subheader("Insights automáticos")
    for idx, insight in enumerate(insights, start=1):
        st.write(f"{idx}. {insight}")

    return analysis_df, survey_master, insights


def _tab_export(hotel_name: str, analysis_df: pd.DataFrame, survey_df: pd.DataFrame, insights: list[str]) -> None:
    st.header("Exportación")
    st.caption("Generación de informe PDF profesional con análisis granular y recomendaciones.")

    if analysis_df.empty:
        st.info("No hay análisis disponibles. Ejecuta ingesta y NLP antes de exportar.")
        return

    if st.button("Generar informe PDF", type="primary"):
        with st.spinner("Construyendo PDF profesional..."):
            started = time.perf_counter()
            path = generate_pdf_report(
                hotel_name=hotel_name,
                analysis_df=analysis_df,
                survey_df=survey_df,
                insights=insights,
            )
            elapsed = int((time.perf_counter() - started) * 1000)
            log_event(f"PDF generado: {path}", status="SUCCESS", latency_ms=elapsed)

        st.success(f"Informe generado en: `{path}`")

    pdf_path = Path("data/reporte_hotelero.pdf")
    if pdf_path.exists():
        with pdf_path.open("rb") as handle:
            st.download_button(
                label="Descargar PDF",
                data=handle.read(),
                file_name=pdf_path.name,
                mime="application/pdf",
            )

    with st.expander("Ver logs recientes"):
        logs_df = load_logs_dataframe()
        st.dataframe(logs_df.head(40), use_container_width=True)


def main() -> None:
    bootstrap_environment()

    st.title("Plataforma Hotelera de Analítica NLP")
    st.write("Aplicación monolítica en Streamlit para ingestión, análisis NLP y reporte PDF (100% en español).")

    hotel_name, api_key = _display_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Gestión de datos",
            "Procesamiento NLP",
            "Dashboard de inspección",
            "Exportación",
        ]
    )

    with tab1:
        _tab_data_management()

    with tab2:
        _tab_nlp_processing(api_key=api_key)

    with tab3:
        analysis_df, survey_df, insights = _tab_dashboard()

    with tab4:
        _tab_export(hotel_name=hotel_name, analysis_df=analysis_df, survey_df=survey_df, insights=insights)


if __name__ == "__main__":
    main()
