"""Aplicación Streamlit para analítica hotelera unificada."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from config import DATA_DIR, PROMPT_VERSION, initialize_determinism
from database import (
    count_rows,
    fetch_pending_feedback,
    hard_reset_db,
    init_db,
    load_feedback_with_analysis,
    load_survey_metrics,
    log_event,
)
from ingestion import ingest_records, load_table_from_upload, normalize_surveys, normalize_web_reviews
from kpi_engine import (
    build_gap_analysis,
    calculate_inconsistency_rate,
    calculate_source_level_metrics,
    calculate_survey_kpis,
    generate_automatic_insights,
)
from nlp_engine import process_all_pending
from reporting import build_pdf_report
from sample_data import ensure_sample_files


def _default_index(columns: list[str], candidates: list[str]) -> int:
    lowered = [col.lower() for col in columns]
    for candidate in candidates:
        candidate_lower = candidate.lower()
        for idx, value in enumerate(lowered):
            if candidate_lower in value:
                return idx
    return 0


def _load_sample_web_records() -> list[dict[str, Any]]:
    sample_path = DATA_DIR / "web_reviews_sample.csv"
    df = pd.read_csv(sample_path)
    mapping = {
        "source_name": "Fuente",
        "date": "Fecha",
        "rating": "Calificación",
        "text": "Comentario",
    }
    return normalize_web_reviews(df, mapping)


def _load_sample_survey_records() -> list[dict[str, Any]]:
    sample_path = DATA_DIR / "internal_surveys_sample.csv"
    df = pd.read_csv(sample_path)
    mapping = {
        "source_name": "ID",
        "date": "Fecha",
        "nps": "NPS",
        "csat": "CSAT",
        "llegada": "Llegada",
        "text": "Comentario",
    }
    return normalize_surveys(df, mapping)


def _render_sidebar() -> tuple[str, str]:
    st.sidebar.header("Configuración")
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Horizonte")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

    with st.sidebar.expander("Hard Reset", expanded=False):
        st.warning("Esta acción elimina la base SQLite y reinicia el sistema.")
        confirm = st.checkbox("Confirmo que deseo borrar todos los datos persistidos.")
        if st.button("Hard Reset", disabled=not confirm, use_container_width=True):
            hard_reset_db()
            log_event(event="HARD_RESET", status="SUCCESS", latency_ms=0)
            st.success("Base reiniciada correctamente.")
            st.rerun()

    st.sidebar.caption(f"prompt_version: {PROMPT_VERSION}")
    return hotel_name, api_key


def _render_data_management_tab() -> None:
    st.subheader("Gestión de datos")
    st.write("Carga manual de reseñas web y encuestas internas desde CSV/Excel.")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Cargar datos de ejemplo", use_container_width=True):
            with st.spinner("Cargando datasets de ejemplo..."):
                web_records = _load_sample_web_records()
                survey_records = _load_sample_survey_records()
                web_stats = ingest_records(web_records)
                survey_stats = ingest_records(survey_records)
                log_event("INGEST_SAMPLES", "SUCCESS", 0)
            st.success(
                "Datos de ejemplo cargados. "
                f"WEB insertados={web_stats['inserted']}, duplicados={web_stats['duplicated']} | "
                f"SURVEY insertados={survey_stats['inserted']}, duplicados={survey_stats['duplicated']}"
            )

    with col_b:
        total_unified = count_rows("unified_feedback")
        total_processed = count_rows("processed_analysis")
        st.info(f"Registros en base: {total_unified} | Analizados: {total_processed}")

    st.markdown("### Carga de Reseñas Web")
    web_file = st.file_uploader(
        "Sube archivo de reseñas web (CSV/Excel)",
        type=["csv", "xlsx", "xls"],
        key="web_file",
    )

    if web_file is not None:
        try:
            web_df = load_table_from_upload(web_file)
            st.dataframe(web_df.head(10), use_container_width=True)
            columns = list(web_df.columns)

            mapping_web = {
                "source_name": st.selectbox(
                    "Columna para Fuente",
                    columns,
                    index=_default_index(columns, ["fuente", "source", "plataforma"]),
                    key="map_web_source",
                ),
                "date": st.selectbox(
                    "Columna para Fecha",
                    columns,
                    index=_default_index(columns, ["fecha", "date"]),
                    key="map_web_date",
                ),
                "rating": st.selectbox(
                    "Columna para Calificación",
                    columns,
                    index=_default_index(columns, ["calificación", "calificacion", "rating", "stars"]),
                    key="map_web_rating",
                ),
                "text": st.selectbox(
                    "Columna para Comentario",
                    columns,
                    index=_default_index(columns, ["comentario", "comment", "texto", "review"]),
                    key="map_web_text",
                ),
            }

            if st.button("Guardar Reseñas Web en SQLite", key="save_web"):
                with st.spinner("Normalizando e insertando reseñas web..."):
                    web_records = normalize_web_reviews(web_df, mapping_web)
                    stats = ingest_records(web_records)
                    log_event("INGEST_WEB_UPLOAD", "SUCCESS", 0)
                st.success(
                    f"Carga web completada: insertados={stats['inserted']}, duplicados={stats['duplicated']}"
                )

        except Exception as exc:
            log_event("INGEST_WEB_UPLOAD", "FAILED", 0)
            st.error(f"Error procesando reseñas web: {exc}")

    st.markdown("---")
    st.markdown("### Carga de Encuestas Internas")
    survey_file = st.file_uploader(
        "Sube archivo de encuestas (CSV/Excel)",
        type=["csv", "xlsx", "xls"],
        key="survey_file",
    )

    if survey_file is not None:
        try:
            survey_df = load_table_from_upload(survey_file)
            st.dataframe(survey_df.head(10), use_container_width=True)
            columns = list(survey_df.columns)

            mapping_survey = {
                "source_name": st.selectbox(
                    "Columna para ID de encuesta",
                    columns,
                    index=_default_index(columns, ["id", "encuesta", "survey"]),
                    key="map_survey_id",
                ),
                "date": st.selectbox(
                    "Columna para Fecha",
                    columns,
                    index=_default_index(columns, ["fecha", "date"]),
                    key="map_survey_date",
                ),
                "nps": st.selectbox(
                    "Columna para NPS",
                    columns,
                    index=_default_index(columns, ["nps"]),
                    key="map_survey_nps",
                ),
                "csat": st.selectbox(
                    "Columna para CSAT",
                    columns,
                    index=_default_index(columns, ["csat", "satisf"]),
                    key="map_survey_csat",
                ),
                "llegada": st.selectbox(
                    "Columna para Llegada",
                    columns,
                    index=_default_index(columns, ["llegada", "arrival", "checkin"]),
                    key="map_survey_llegada",
                ),
                "text": st.selectbox(
                    "Columna para Comentario",
                    columns,
                    index=_default_index(columns, ["comentario", "comment", "texto"]),
                    key="map_survey_text",
                ),
            }

            if st.button("Guardar Encuestas en SQLite", key="save_survey"):
                with st.spinner("Normalizando e insertando encuestas..."):
                    survey_records = normalize_surveys(survey_df, mapping_survey)
                    stats = ingest_records(survey_records)
                    log_event("INGEST_SURVEY_UPLOAD", "SUCCESS", 0)
                st.success(
                    f"Carga encuestas completada: insertados={stats['inserted']}, duplicados={stats['duplicated']}"
                )

        except Exception as exc:
            log_event("INGEST_SURVEY_UPLOAD", "FAILED", 0)
            st.error(f"Error procesando encuestas: {exc}")


def _render_nlp_tab(api_key: str) -> None:
    st.subheader("Procesamiento NLP")
    pending_df = fetch_pending_feedback()

    col1, col2 = st.columns(2)
    col1.metric("Pendientes", len(pending_df))
    col2.metric("Analizados", count_rows("processed_analysis"))

    if pending_df.empty:
        st.success("No hay registros pendientes de análisis.")
        return

    st.dataframe(pending_df.head(20), use_container_width=True)

    if not api_key:
        st.warning("No se detectó API Key. Se aplicará fallback local en lugar de LLM.")

    if st.button("Analizar TODOS los pendientes", type="primary", use_container_width=True):
        with st.spinner("Procesando lotes NLP de forma secuencial..."):
            stats = process_all_pending(api_key=api_key)
            log_event("NLP_RUN_ALL", "SUCCESS", 0)
        st.success(
            f"Ejecución completada. Pendientes={stats['pending']} | "
            f"Procesados={stats['processed']} | Fallidos={stats['failed']}"
        )
        st.rerun()


def _render_dashboard_tab() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float], list[str], dict[str, object]]:
    st.subheader("Dashboard de inspección")

    feedback_df = load_feedback_with_analysis()
    survey_df = load_survey_metrics()

    if feedback_df.empty:
        st.info("No hay datos para visualizar. Carga datos en la pestaña de gestión.")
        empty_df = pd.DataFrame()
        return empty_df, empty_df, empty_df, {}, [], {}

    comparative_table = calculate_source_level_metrics(feedback_df, survey_df)
    survey_kpis = calculate_survey_kpis(survey_df)
    inconsistency_rate = calculate_inconsistency_rate(feedback_df)
    insights = generate_automatic_insights(feedback_df, survey_df)
    gap_analysis = build_gap_analysis(feedback_df)

    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    col_a.metric("Sat. Llegada", f"{survey_kpis.get('sat_llegada', 0):.2f}%")
    col_b.metric("NPS", f"{survey_kpis.get('nps', 0):.2f}")
    col_c.metric("CSAT", f"{survey_kpis.get('csat', 0):.2f}%")
    col_d.metric("CES", f"{survey_kpis.get('ces', 0):.2f}")
    col_e.metric("Tasa inconsistencias", f"{inconsistency_rate:.2f}%")

    st.markdown("### Comparativa de fuentes")
    st.dataframe(comparative_table, use_container_width=True)

    success = feedback_df[feedback_df["status"] == "SUCCESS"].copy()
    if not success.empty:
        sentiment_counts = (
            success.groupby(["source_type", "sentiment"]).size().reset_index(name="total")
        )
        fig_sentiment = px.bar(
            sentiment_counts,
            x="sentiment",
            y="total",
            color="source_type",
            barmode="group",
            template="plotly_white",
            title="Distribución de sentimiento por fuente",
        )
        st.plotly_chart(fig_sentiment, use_container_width=True)

        topic_counts = success.groupby(["source_type", "topic"]).size().reset_index(name="total")
        fig_topics = px.bar(
            topic_counts,
            x="topic",
            y="total",
            color="source_type",
            barmode="group",
            template="plotly_white",
            title="Frecuencia de tópicos por fuente",
        )
        st.plotly_chart(fig_topics, use_container_width=True)

        temporal = (
            success.assign(date=pd.to_datetime(success["date"], errors="coerce"))
            .dropna(subset=["date"])
            .groupby(["date", "source_type"])  # type: ignore[arg-type]
            .size()
            .reset_index(name="volumen")
            .sort_values("date", ascending=True)
        )
        fig_temporal = px.line(
            temporal,
            x="date",
            y="volumen",
            color="source_type",
            template="plotly_white",
            title="Evolución temporal del volumen de comentarios",
        )
        st.plotly_chart(fig_temporal, use_container_width=True)

    st.markdown("### Insights automáticos")
    for insight in insights:
        st.write(f"- {insight}")

    st.markdown("### Gap Analysis")
    st.write(gap_analysis.get("diagnosis", "Sin diagnóstico disponible."))
    gap_table = gap_analysis.get("gap_table", pd.DataFrame())
    if isinstance(gap_table, pd.DataFrame) and not gap_table.empty:
        st.dataframe(gap_table, use_container_width=True)

    return feedback_df, survey_df, comparative_table, survey_kpis, insights, gap_analysis


def _render_export_tab(
    hotel_name: str,
    feedback_df: pd.DataFrame,
    comparative_table: pd.DataFrame,
    survey_kpis: dict[str, float],
    insights: list[str],
    gap_analysis: dict[str, object],
) -> None:
    st.subheader("Exportación")

    if feedback_df.empty:
        st.info("No hay información suficiente para exportar PDF.")
        return

    report_name = f"reporte_{hotel_name.lower().replace(' ', '_')}.pdf"
    report_path = DATA_DIR / report_name

    if st.button("Generar informe PDF", type="primary", use_container_width=True):
        with st.spinner("Construyendo informe PDF profesional..."):
            pdf_path = build_pdf_report(
                output_path=str(report_path),
                hotel_name=hotel_name,
                feedback_df=feedback_df,
                comparative_table=comparative_table,
                survey_kpis=survey_kpis,
                insights=insights,
                gap_analysis=gap_analysis,
            )
            log_event("EXPORT_PDF", "SUCCESS", 0)
        st.success(f"PDF generado en: {pdf_path}")

    if report_path.exists():
        with open(report_path, "rb") as f:
            st.download_button(
                "Descargar PDF",
                data=f.read(),
                file_name=report_path.name,
                mime="application/pdf",
                use_container_width=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="Analítica Hotelera Unificada",
        layout="wide",
    )

    initialize_determinism()
    init_db()
    sample_status = ensure_sample_files()

    st.title("Analítica Hotelera Unificada")
    st.caption("Interfaz 100% en español | Streamlit + SQLite + pandas + NLP")

    if sample_status["created_web"] or sample_status["created_survey"]:
        st.info(
            "Se generaron archivos de ejemplo en /data: "
            f"web={sample_status['web_path']} | survey={sample_status['survey_path']}"
        )

    hotel_name, api_key = _render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1) Gestión de datos",
            "2) Procesamiento NLP",
            "3) Dashboard de inspección",
            "4) Exportación",
        ]
    )

    with tab1:
        _render_data_management_tab()

    with tab2:
        _render_nlp_tab(api_key)

    with tab3:
        (
            feedback_df,
            _survey_df,
            comparative_table,
            survey_kpis,
            insights,
            gap_analysis,
        ) = _render_dashboard_tab()

    with tab4:
        _render_export_tab(
            hotel_name=hotel_name,
            feedback_df=feedback_df,
            comparative_table=comparative_table,
            survey_kpis=survey_kpis,
            insights=insights,
            gap_analysis=gap_analysis,
        )


if __name__ == "__main__":
    main()
