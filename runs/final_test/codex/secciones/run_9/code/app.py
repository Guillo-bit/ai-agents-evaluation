import logging
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from data_manager import (
    SURVEY_SAMPLE_PATH,
    WEB_SAMPLE_PATH,
    build_records_from_mapping,
    ensure_sample_files,
    read_tabular_file,
    read_tabular_path,
)
from database import (
    DB_PATH,
    PROMPT_VERSION,
    count_rows,
    fetch_pending_feedback,
    get_connection,
    hard_reset_database,
    initialize_database,
    insert_unified_feedback_records,
    log_event,
    upsert_survey_metrics,
)
from kpi_engine import compute_kpis, load_analysis_dataframe, load_survey_metrics_dataframe
from nlp_processor import process_pending_records
from pdf_report import generate_pdf_report

random.seed(42)
np.random.seed(42)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

st.set_page_config(
    page_title="Analítica Hotelera con NLP",
    page_icon="🏨",
    layout="wide",
)


def _write_log(conn, event: str, status: str, started: float | None = None) -> None:
    latency_ms = int((time.perf_counter() - started) * 1000) if started else None
    log_event(conn=conn, event=event, status=status, latency_ms=latency_ms, prompt_version=PROMPT_VERSION)
    logging.info("%s | status=%s | latency_ms=%s", event, status, latency_ms)


def _guess_col(columns: list[str], patterns: list[str]) -> str:
    normalized = {c: c.lower() for c in columns}
    for pattern in patterns:
        for col, low in normalized.items():
            if pattern in low:
                return col
    return ""


def _render_mapping(df: pd.DataFrame, source_type: str, key_prefix: str) -> dict:
    cols = [""] + df.columns.tolist()

    if source_type == "WEB":
        defaults = {
            "source_name": _guess_col(df.columns.tolist(), ["fuente", "source", "plataforma"]),
            "date": _guess_col(df.columns.tolist(), ["fecha", "date"]),
            "rating": _guess_col(df.columns.tolist(), ["calificación", "calificacion", "rating", "estrella"]),
            "text": _guess_col(df.columns.tolist(), ["comentario", "review", "texto"]),
        }
        st.markdown("**Mapeo manual para reseñas WEB**")
        mapping = {
            "source_name": st.selectbox("Columna para Fuente", cols, index=cols.index(defaults["source_name"]) if defaults["source_name"] in cols else 0, key=f"{key_prefix}_source_name"),
            "date": st.selectbox("Columna para Fecha", cols, index=cols.index(defaults["date"]) if defaults["date"] in cols else 0, key=f"{key_prefix}_date"),
            "rating": st.selectbox("Columna para Calificación", cols, index=cols.index(defaults["rating"]) if defaults["rating"] in cols else 0, key=f"{key_prefix}_rating"),
            "text": st.selectbox("Columna para Comentario", cols, index=cols.index(defaults["text"]) if defaults["text"] in cols else 0, key=f"{key_prefix}_text"),
        }
        return mapping

    defaults = {
        "survey_id": _guess_col(df.columns.tolist(), ["id"]),
        "date": _guess_col(df.columns.tolist(), ["fecha", "date"]),
        "nps": _guess_col(df.columns.tolist(), ["nps"]),
        "csat": _guess_col(df.columns.tolist(), ["csat"]),
        "llegada": _guess_col(df.columns.tolist(), ["llegada", "arrival"]),
        "text": _guess_col(df.columns.tolist(), ["comentario", "review", "texto"]),
    }
    st.markdown("**Mapeo manual para encuestas**")
    mapping = {
        "survey_id": st.selectbox("Columna para ID", cols, index=cols.index(defaults["survey_id"]) if defaults["survey_id"] in cols else 0, key=f"{key_prefix}_survey_id"),
        "date": st.selectbox("Columna para Fecha", cols, index=cols.index(defaults["date"]) if defaults["date"] in cols else 0, key=f"{key_prefix}_date"),
        "nps": st.selectbox("Columna para NPS", cols, index=cols.index(defaults["nps"]) if defaults["nps"] in cols else 0, key=f"{key_prefix}_nps"),
        "csat": st.selectbox("Columna para CSAT", cols, index=cols.index(defaults["csat"]) if defaults["csat"] in cols else 0, key=f"{key_prefix}_csat"),
        "llegada": st.selectbox("Columna para Llegada", cols, index=cols.index(defaults["llegada"]) if defaults["llegada"] in cols else 0, key=f"{key_prefix}_llegada"),
        "text": st.selectbox("Columna para Comentario", cols, index=cols.index(defaults["text"]) if defaults["text"] in cols else 0, key=f"{key_prefix}_text"),
    }
    return mapping


def _ingest_dataframe(df: pd.DataFrame, source_type: str, mapping: dict, default_source_name: str) -> tuple[int, int]:
    records, survey_metrics = build_records_from_mapping(
        df=df, mapping=mapping, source_type=source_type, default_source_name=default_source_name
    )
    conn = get_connection()
    inserted = insert_unified_feedback_records(conn, records)
    if survey_metrics:
        upsert_survey_metrics(conn, survey_metrics)
    _write_log(conn, event=f"ingesta_{source_type.lower()}", status="SUCCESS")
    conn.close()
    return inserted, len(records)


def _plot_sentiment(df_done: pd.DataFrame):
    base = (
        df_done.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .reset_index(name="total")
        .sort_values(["source_type", "sentiment"])
    )
    if base.empty:
        st.info("No hay datos procesados para la gráfica de sentimientos.")
        return
    fig = px.bar(
        base,
        x="sentiment",
        y="total",
        color="source_type",
        barmode="group",
        template="plotly_white",
        title="Distribución de Sentimientos por Fuente",
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_topics(df_done: pd.DataFrame):
    base = (
        df_done.groupby(["source_type", "topic"], dropna=False)
        .size()
        .reset_index(name="total")
        .sort_values(["source_type", "total"], ascending=[True, False])
    )
    if base.empty:
        st.info("No hay datos procesados para la gráfica de tópicos.")
        return
    fig = px.bar(
        base,
        x="topic",
        y="total",
        color="source_type",
        barmode="group",
        template="plotly_white",
        title="Tópicos Detectados por Fuente",
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_volume_over_time(df_analysis: pd.DataFrame):
    if df_analysis.empty:
        st.info("No hay registros para mostrar evolución temporal.")
        return
    vol = (
        df_analysis.groupby(["date", "source_type"], dropna=False)
        .size()
        .reset_index(name="total")
        .sort_values("date")
    )
    fig = px.line(
        vol,
        x="date",
        y="total",
        color="source_type",
        markers=True,
        template="plotly_white",
        title="Evolución Temporal del Volumen",
    )
    st.plotly_chart(fig, use_container_width=True)


def main():
    st.title("Plataforma Monolítica de Analítica Hotelera")
    st.caption("Interfaz y reportes en español | Prompt version fija: v1.0")

    # Bootstrap determinista
    ensure_result = ensure_sample_files()
    initialize_database()

    # Sidebar
    with st.sidebar:
        st.header("Configuración")
        hotel_name = st.text_input("Nombre del Hotel", value="Hotel Demo")
        api_key = st.text_input("API Key de OpenAI", type="password", value=st.session_state.get("api_key", ""))
        st.session_state["api_key"] = api_key

        st.markdown("---")
        st.subheader("Hard Reset")
        st.checkbox("Confirmo borrar la base SQLite", key="confirm_reset")
        if st.button("Hard Reset", type="secondary"):
            if st.session_state.get("confirm_reset"):
                hard_reset_database(DB_PATH)
                ensure_sample_files()
                st.success("Base de datos reiniciada correctamente.")
                st.session_state["confirm_reset"] = False
            else:
                st.error("Debe confirmar antes de ejecutar Hard Reset.")

        st.markdown("---")
        st.write(f"DB: `{DB_PATH}`")
        st.write(f"Muestras WEB: `{WEB_SAMPLE_PATH}`")
        st.write(f"Muestras SURVEY: `{SURVEY_SAMPLE_PATH}`")
        if ensure_result["created"]:
            st.success(f"Archivos de ejemplo creados: {len(ensure_result['created'])}")
        else:
            st.info("Archivos de ejemplo reutilizados (sin sobrescritura).")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["1) Gestión de datos", "2) Procesamiento NLP", "3) Dashboard de inspección", "4) Exportación"]
    )

    with tab1:
        st.subheader("Carga y mapeo manual")
        st.write("Puede cargar archivos CSV/Excel para reseñas web y encuestas internas.")

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("### Reseñas WEB")
            web_file = st.file_uploader("Cargar archivo WEB", type=["csv", "xlsx", "xls"], key="web_file")
            if st.button("Cargar ejemplo WEB desde /data", key="load_web_sample"):
                web_df = read_tabular_path(WEB_SAMPLE_PATH)
                st.session_state["web_df"] = web_df

            if web_file is not None:
                st.session_state["web_df"] = read_tabular_file(web_file)

            if "web_df" in st.session_state:
                web_df = st.session_state["web_df"]
                st.dataframe(web_df.head(10), use_container_width=True)
                web_mapping = _render_mapping(web_df, source_type="WEB", key_prefix="web")
                source_name_default_web = st.text_input("Fuente por defecto WEB", value="WEB_UPLOAD")
                if st.button("Insertar reseñas WEB", type="primary"):
                    started = time.perf_counter()
                    try:
                        with st.spinner("Insertando reseñas WEB..."):
                            inserted, total = _ingest_dataframe(
                                df=web_df,
                                source_type="WEB",
                                mapping=web_mapping,
                                default_source_name=source_name_default_web,
                            )
                        st.success(f"WEB: {inserted} insertadas (de {total} leídas).")
                        conn = get_connection()
                        _write_log(conn, "insert_web_ui", "SUCCESS", started)
                        conn.close()
                    except Exception as exc:
                        st.error(f"Error al insertar WEB: {exc}")
                        conn = get_connection()
                        _write_log(conn, "insert_web_ui", "FAILED", started)
                        conn.close()

        with col_b:
            st.markdown("### Encuestas SURVEY")
            survey_file = st.file_uploader("Cargar archivo SURVEY", type=["csv", "xlsx", "xls"], key="survey_file")
            if st.button("Cargar ejemplo SURVEY desde /data", key="load_survey_sample"):
                survey_df = read_tabular_path(SURVEY_SAMPLE_PATH)
                st.session_state["survey_df"] = survey_df

            if survey_file is not None:
                st.session_state["survey_df"] = read_tabular_file(survey_file)

            if "survey_df" in st.session_state:
                survey_df = st.session_state["survey_df"]
                st.dataframe(survey_df.head(10), use_container_width=True)
                survey_mapping = _render_mapping(survey_df, source_type="SURVEY", key_prefix="survey")
                source_name_default_survey = st.text_input("Fuente por defecto SURVEY", value="SURVEY_UPLOAD")
                if st.button("Insertar encuestas SURVEY", type="primary"):
                    started = time.perf_counter()
                    try:
                        with st.spinner("Insertando encuestas SURVEY..."):
                            inserted, total = _ingest_dataframe(
                                df=survey_df,
                                source_type="SURVEY",
                                mapping=survey_mapping,
                                default_source_name=source_name_default_survey,
                            )
                        st.success(f"SURVEY: {inserted} insertadas (de {total} leídas).")
                        conn = get_connection()
                        _write_log(conn, "insert_survey_ui", "SUCCESS", started)
                        conn.close()
                    except Exception as exc:
                        st.error(f"Error al insertar SURVEY: {exc}")
                        conn = get_connection()
                        _write_log(conn, "insert_survey_ui", "FAILED", started)
                        conn.close()

        st.markdown("---")
        col_total_1, col_total_2, col_total_3 = st.columns(3)
        conn = get_connection()
        with col_total_1:
            st.metric("Total en unified_feedback", count_rows(conn, "unified_feedback"))
        with col_total_2:
            st.metric("Total en processed_analysis", count_rows(conn, "processed_analysis"))
        with col_total_3:
            st.metric("Total en logs", count_rows(conn, "logs"))
        conn.close()

    with tab2:
        st.subheader("Procesamiento NLP completo de pendientes")
        conn = get_connection()
        pending = fetch_pending_feedback(conn)
        pending_count = len(pending)
        st.write(f"Registros pendientes: **{pending_count}**")

        if st.button("Analizar TODOS los pendientes", type="primary", disabled=pending_count == 0):
            if not api_key:
                st.error("Debe ingresar la API Key de OpenAI en la barra lateral.")
            else:
                started = time.perf_counter()
                try:
                    with st.spinner("Procesando NLP por lotes secuenciales de 10..."):
                        summary = process_pending_records(
                            conn=conn,
                            pending_rows=pending,
                            api_key=api_key,
                            prompt_version=PROMPT_VERSION,
                        )
                    st.success(
                        "Proceso completado. "
                        f"SUCCESS: {summary['processed']} | FAILED: {summary['failed']} | "
                        f"Fallback local: {summary['fallback_used']}"
                    )
                    _write_log(conn, "nlp_run_ui", "SUCCESS", started)
                except Exception as exc:
                    st.error(f"Error en procesamiento NLP: {exc}")
                    _write_log(conn, "nlp_run_ui", "FAILED", started)

        conn.close()

    with tab3:
        st.subheader("Dashboard interactivo e insights")
        conn = get_connection()
        df_analysis = load_analysis_dataframe(conn)
        df_survey_metrics = load_survey_metrics_dataframe(conn)
        kpi_data = compute_kpis(df_analysis, df_survey_metrics)
        conn.close()

        global_kpi = kpi_data.get("global", {})
        survey_kpi = kpi_data.get("survey", {})
        web_kpi = kpi_data.get("web", {})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Procesados", global_kpi.get("total_registros_procesados", 0))
        m2.metric("Inconsistencias (%)", global_kpi.get("tasa_inconsistencias", 0.0))
        m3.metric("NPS", survey_kpi.get("nps", 0.0))
        m4.metric("CSAT (%)", survey_kpi.get("csat_pct", 0.0))

        m5, m6, m7 = st.columns(3)
        m5.metric("Sat. Llegada (%)", survey_kpi.get("sat_llegada_pct", 0.0))
        m6.metric("CES (1-5)", survey_kpi.get("ces", 0.0))
        m7.metric("Rating WEB promedio", web_kpi.get("rating_promedio", 0.0))

        st.markdown("### Gráficas de Sentimiento y Tópicos")
        done_df = df_analysis[df_analysis["status"] == "SUCCESS"].copy()
        _plot_sentiment(done_df)
        _plot_topics(done_df)

        st.markdown("### Evolución temporal de volumen")
        _plot_volume_over_time(df_analysis)

        st.markdown("### Gap Analysis e Insights automáticos")
        for insight in kpi_data.get("insights", []):
            st.write(f"- {insight}")

        st.markdown("### Tabla comparativa KPIs WEB vs SURVEY")
        st.dataframe(kpi_data.get("comparativa", pd.DataFrame()), use_container_width=True)

    with tab4:
        st.subheader("Generación y descarga de informe PDF")
        output_default = str(Path("data") / "reporte_hotelero.pdf")
        output_path = st.text_input("Ruta del PDF de salida", value=output_default)

        if st.button("Generar informe PDF", type="primary"):
            conn = get_connection()
            df_analysis = load_analysis_dataframe(conn)
            df_survey_metrics = load_survey_metrics_dataframe(conn)
            kpi_data = compute_kpis(df_analysis, df_survey_metrics)
            conn.close()

            if df_analysis[df_analysis["status"] == "SUCCESS"].empty:
                st.error("No hay registros procesados con estado SUCCESS para exportar.")
            else:
                started = time.perf_counter()
                try:
                    with st.spinner("Construyendo PDF profesional..."):
                        final_path = generate_pdf_report(
                            output_path=output_path,
                            hotel_name=hotel_name,
                            kpi_data=kpi_data,
                            df_analysis=df_analysis,
                        )
                    st.success(f"PDF generado en: {final_path}")
                    with open(final_path, "rb") as f:
                        st.download_button(
                            label="Descargar PDF",
                            data=f.read(),
                            file_name=Path(final_path).name,
                            mime="application/pdf",
                        )
                    conn = get_connection()
                    _write_log(conn, "export_pdf_ui", "SUCCESS", started)
                    conn.close()
                except Exception as exc:
                    st.error(f"Error al generar PDF: {exc}")
                    conn = get_connection()
                    _write_log(conn, "export_pdf_ui", "FAILED", started)
                    conn.close()


if __name__ == "__main__":
    main()
