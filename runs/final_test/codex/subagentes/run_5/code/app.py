"""Aplicación Streamlit monolítica para analítica hotelera en español."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from hotel_app import analytics, charts, config, db, io_utils, nlp, pdf_report
from hotel_app.sample_data import ensure_data_assets


def _normalize_col_name(value: Any) -> str:
    text = str(value).strip().lower()
    translation = str.maketrans("áéíóúüñ", "aeiouun")
    return text.translate(translation)


def _suggest_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    if df is None or df.empty:
        return None

    normalized_to_original: dict[str, str] = {}
    for column in df.columns:
        normalized_to_original[_normalize_col_name(column)] = str(column)

    for candidate in candidates:
        normalized = _normalize_col_name(candidate)
        if normalized in normalized_to_original:
            return normalized_to_original[normalized]
    return None


def _build_mapping_ui(
    df: pd.DataFrame,
    mapping_spec: list[tuple[str, str, list[str]]],
    key_prefix: str,
) -> dict[str, str]:
    options = ["(ninguna)"] + [str(col) for col in df.columns]
    mapping: dict[str, str] = {}

    for target_key, label, candidates in mapping_spec:
        suggested = _suggest_column(df, candidates)
        default_index = options.index(suggested) if suggested in options else 0
        selected = st.selectbox(
            label,
            options,
            index=default_index,
            key=f"{key_prefix}_{target_key}",
        )
        if selected != "(ninguna)":
            mapping[target_key] = selected

    return mapping


def _fmt_number(value: Any, decimals: int = 2) -> str:
    if value is None:
        return "N/D"
    try:
        if pd.isna(value):
            return "N/D"
    except TypeError:
        pass
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _log_event(conn: Any, event: str, status: str, latency_ms: int = 0) -> None:
    print(
        f"[hotel_app] event={event} status={status} latency_ms={latency_ms} "
        f"prompt_version={config.PROMPT_VERSION}"
    )
    try:
        db.log_event(
            conn,
            event=event,
            status=status,
            latency_ms=latency_ms,
            prompt_version=config.PROMPT_VERSION,
        )
    except Exception as exc:
        print(f"[hotel_app] log_event_error={exc.__class__.__name__}: {exc}")


def _init_runtime() -> Any:
    random.seed(42)
    np.random.seed(42)
    ensure_data_assets()

    conn = st.session_state.get("db_conn")
    if conn is None:
        conn = db.get_connection(config.DB_PATH)
        db.init_db(conn)
        st.session_state["db_conn"] = conn
    return conn


def _render_sidebar(conn: Any) -> tuple[str, str]:
    with st.sidebar:
        st.header("Configuración")
        hotel_name = st.text_input(
            "Nombre del Hotel",
            value=st.session_state.get("hotel_name", "Hotel Demo"),
        )
        st.session_state["hotel_name"] = hotel_name

        api_key = st.text_input(
            "API Key de OpenAI",
            type="password",
            value=st.session_state.get("api_key", ""),
        )
        st.session_state["api_key"] = api_key

        st.markdown("---")
        st.subheader("Hard Reset")
        confirmed = st.checkbox(
            "Confirmo que quiero borrar la base SQLite y reiniciar la aplicación.",
            key="hard_reset_confirm",
        )
        if st.button("Ejecutar Hard Reset", use_container_width=True, type="primary"):
            if not confirmed:
                st.error("Debes activar la confirmación antes de ejecutar el Hard Reset.")
            else:
                start = time.perf_counter()
                old_conn = st.session_state.get("db_conn")
                if old_conn is not None:
                    try:
                        old_conn.close()
                    except Exception:
                        pass

                db.hard_reset_database(config.DB_PATH)
                new_conn = db.get_connection(config.DB_PATH)
                db.init_db(new_conn)
                st.session_state["db_conn"] = new_conn

                latency_ms = int((time.perf_counter() - start) * 1000)
                _log_event(new_conn, "hard_reset", "SUCCESS", latency_ms)
                st.success("Hard Reset completado. Base SQLite reiniciada.")
                st.rerun()

    return hotel_name.strip() or "Hotel Demo", api_key.strip()


def _render_data_tab(conn: Any) -> None:
    st.subheader("Carga y mapeo de datos")

    joined_df = db.get_joined_feedback_analysis(conn)
    pending_df = db.fetch_pending_feedback(conn)
    status_series = joined_df.get("analysis_status", pd.Series(dtype="object"))
    processed_mask = status_series.astype("string").str.upper().isin(["SUCCESS", "DONE"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Total registros unificados", int(len(joined_df)))
    c2.metric("Pendientes NLP", int(len(pending_df)))
    c3.metric("Con análisis", int(processed_mask.sum()))

    st.markdown("### Reseñas Web")
    uploaded_web = st.file_uploader(
        "Sube CSV/Excel de reseñas web",
        type=["csv", "xlsx", "xls"],
        key="upload_web",
    )

    web_df: pd.DataFrame | None = None
    if uploaded_web is not None:
        try:
            web_df = io_utils.read_tabular_file(uploaded_web)
            st.success(f"Archivo web cargado: {len(web_df)} filas.")
            st.dataframe(web_df.head(30), use_container_width=True)
        except Exception as exc:
            st.error(f"No se pudo leer el archivo web: {exc}")

    if isinstance(web_df, pd.DataFrame) and not web_df.empty:
        web_mapping = _build_mapping_ui(
            web_df,
            mapping_spec=[
                ("text", "Columna de comentario/texto", ["Comentario", "comentario", "text", "review"]),
                ("rating", "Columna de calificación", ["Calificación", "rating", "score", "stars"]),
                ("date", "Columna de fecha", ["Fecha", "date", "fecha"]),
                ("source_name", "Columna de fuente (opcional)", ["Fuente", "source", "canal"]),
            ],
            key_prefix="map_web",
        )
        if st.button("Insertar Reseñas Web", key="btn_insert_web"):
            if "text" not in web_mapping:
                st.error("Debes mapear la columna de comentario/texto.")
            else:
                start = time.perf_counter()
                try:
                    unified_web = io_utils.to_unified_from_web(web_df, web_mapping)
                    result = db.insert_unified_feedback(conn, unified_web)
                    latency_ms = int((time.perf_counter() - start) * 1000)
                    _log_event(conn, "ingesta_web_manual", "SUCCESS", latency_ms)
                    st.success(
                        "Ingesta WEB completada. "
                        f"Insertados: {result['inserted']} | Omitidos: {result['skipped']}"
                    )
                    st.rerun()
                except Exception as exc:
                    latency_ms = int((time.perf_counter() - start) * 1000)
                    _log_event(conn, "ingesta_web_manual", "FAILED", latency_ms)
                    st.error(f"Error al insertar reseñas web: {exc}")

    st.markdown("### Encuestas Internas")
    uploaded_survey = st.file_uploader(
        "Sube CSV/Excel de encuestas",
        type=["csv", "xlsx", "xls"],
        key="upload_survey",
    )

    survey_df: pd.DataFrame | None = None
    if uploaded_survey is not None:
        try:
            survey_df = io_utils.read_tabular_file(uploaded_survey)
            st.success(f"Archivo de encuestas cargado: {len(survey_df)} filas.")
            st.dataframe(survey_df.head(30), use_container_width=True)
        except Exception as exc:
            st.error(f"No se pudo leer el archivo de encuestas: {exc}")

    if isinstance(survey_df, pd.DataFrame) and not survey_df.empty:
        survey_mapping = _build_mapping_ui(
            survey_df,
            mapping_spec=[
                ("text", "Columna de comentario/texto", ["Comentario", "comentario", "text", "feedback"]),
                ("nps", "Columna NPS", ["NPS", "nps"]),
                ("csat", "Columna CSAT", ["CSAT", "csat"]),
                ("llegada", "Columna Llegada (escala 1-5)", ["Llegada", "llegada", "arrival"]),
                ("date", "Columna de fecha", ["Fecha", "date", "fecha"]),
                ("source_name", "Columna de fuente (opcional)", ["Fuente", "source", "canal"]),
            ],
            key_prefix="map_survey",
        )
        if st.button("Insertar Encuestas", key="btn_insert_survey"):
            if "text" not in survey_mapping:
                st.error("Debes mapear la columna de comentario/texto.")
            else:
                start = time.perf_counter()
                try:
                    unified_survey = io_utils.to_unified_from_survey(survey_df, survey_mapping)
                    result = db.insert_unified_feedback(conn, unified_survey)
                    latency_ms = int((time.perf_counter() - start) * 1000)
                    _log_event(conn, "ingesta_survey_manual", "SUCCESS", latency_ms)
                    st.success(
                        "Ingesta SURVEY completada. "
                        f"Insertados: {result['inserted']} | Omitidos: {result['skipped']}"
                    )
                    st.rerun()
                except Exception as exc:
                    latency_ms = int((time.perf_counter() - start) * 1000)
                    _log_event(conn, "ingesta_survey_manual", "FAILED", latency_ms)
                    st.error(f"Error al insertar encuestas: {exc}")

    st.markdown("### Carga rápida de archivos de ejemplo")
    enable_samples = st.checkbox(
        "Cargar también los archivos de ejemplo desde /data",
        key="enable_sample_load",
    )
    if st.button("Cargar archivos de ejemplo", key="btn_load_samples"):
        if not enable_samples:
            st.warning("Activa la casilla para confirmar la carga de ejemplos.")
        else:
            start = time.perf_counter()
            with st.spinner("Cargando archivos de ejemplo en la base unificada..."):
                try:
                    sample_web_df = io_utils.read_tabular_file(config.WEB_SAMPLE_PATH)
                    sample_survey_df = io_utils.read_tabular_file(config.SURVEY_SAMPLE_PATH)

                    unified_web = io_utils.to_unified_from_web(
                        sample_web_df,
                        {
                            "text": "Comentario",
                            "rating": "Calificación",
                            "date": "Fecha",
                            "source_name": "Fuente",
                        },
                    )
                    unified_survey = io_utils.to_unified_from_survey(
                        sample_survey_df,
                        {
                            "text": "Comentario",
                            "nps": "NPS",
                            "csat": "CSAT",
                            "llegada": "Llegada",
                            "date": "Fecha",
                        },
                    )

                    result_web = db.insert_unified_feedback(conn, unified_web)
                    result_survey = db.insert_unified_feedback(conn, unified_survey)
                    latency_ms = int((time.perf_counter() - start) * 1000)
                    _log_event(conn, "ingesta_ejemplos", "SUCCESS", latency_ms)
                    st.success(
                        "Carga de ejemplos completada. "
                        f"WEB insertados={result_web['inserted']} omitidos={result_web['skipped']} | "
                        f"SURVEY insertados={result_survey['inserted']} omitidos={result_survey['skipped']}"
                    )
                    st.rerun()
                except Exception as exc:
                    latency_ms = int((time.perf_counter() - start) * 1000)
                    _log_event(conn, "ingesta_ejemplos", "FAILED", latency_ms)
                    st.error(f"No se pudo cargar los archivos de ejemplo: {exc}")


def _render_nlp_tab(conn: Any, api_key: str) -> None:
    st.subheader("Procesamiento NLP de registros pendientes")
    pending_df = db.fetch_pending_feedback(conn)
    pending_count = int(len(pending_df))
    st.metric("Pendientes actuales", pending_count)

    if pending_df.empty:
        st.info("No hay registros pendientes para analizar.")
    else:
        st.dataframe(
            pending_df[["unified_id", "date", "source_type", "rating", "text"]].head(25),
            use_container_width=True,
        )

    if st.button("Analizar TODOS los pendientes", key="btn_nlp_all", type="primary"):
        if pending_count == 0:
            st.info("No hay pendientes para procesar.")
            return
        if not api_key:
            st.error("Debes ingresar una API Key de OpenAI en la barra lateral.")
            return

        start = time.perf_counter()
        with st.spinner("Procesando lote NLP completo..."):
            try:
                summary = nlp.process_pending_records(conn, api_key)
                latency_ms = int((time.perf_counter() - start) * 1000)
                run_status = "SUCCESS" if summary.get("procesados_failed", 0) == 0 else "FAILED"
                _log_event(conn, "nlp_procesar_todos", run_status, latency_ms)

                if run_status == "SUCCESS":
                    st.success("Procesamiento NLP completado sin fallos.")
                else:
                    st.warning("Procesamiento NLP completado con algunos lotes fallidos.")
                st.json(summary)
                st.rerun()
            except Exception as exc:
                latency_ms = int((time.perf_counter() - start) * 1000)
                _log_event(conn, "nlp_procesar_todos", "FAILED", latency_ms)
                st.error(f"Error ejecutando NLP: {exc}")


def _render_dashboard_tab(conn: Any) -> None:
    st.subheader("Dashboard de inspección")
    joined_df = db.get_joined_feedback_analysis(conn)

    if joined_df.empty:
        st.info("No hay datos para mostrar en el dashboard.")
        return

    kpis = analytics.compute_kpis(joined_df)
    general = kpis.get("general", {})

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Sat. Llegada (%)", _fmt_number(general.get("sat_llegada_pct")))
    c2.metric("NPS", _fmt_number(general.get("nps")))
    c3.metric("CSAT (%>=4)", _fmt_number(general.get("csat_pct")))
    c4.metric("CES", _fmt_number(general.get("ces")))
    c5.metric("Inconsistencias (%)", _fmt_number(general.get("tasa_inconsistencias_pct")))

    st.plotly_chart(charts.fig_sentiment_by_source(joined_df), use_container_width=True)
    st.plotly_chart(charts.fig_topics_by_source(joined_df), use_container_width=True)
    st.plotly_chart(charts.fig_volume_timeline(joined_df), use_container_width=True)

    st.markdown("### Gap Analysis")
    gap_df = analytics.build_gap_analysis(joined_df)
    if gap_df.empty:
        st.info("No hay datos suficientes para calcular brechas.")
    else:
        st.dataframe(gap_df, use_container_width=True)

    st.markdown("### Insights automáticos")
    insights = analytics.generate_insights_text(joined_df, kpis)
    if not insights:
        st.info("No se generaron insights automáticos.")
    else:
        for item in insights:
            st.write(f"- {item}")


def _render_export_tab(conn: Any, hotel_name: str) -> None:
    st.subheader("Exportación de reporte PDF")
    joined_df = db.get_joined_feedback_analysis(conn)
    default_output = st.session_state.get("pdf_output_path", "data/reporte_hotelero.pdf")
    output_path = st.text_input("Ruta de salida", value=default_output, key="pdf_output_path")

    if st.button("Generar PDF", key="btn_generate_pdf", type="primary"):
        if joined_df.empty:
            st.warning("No hay datos para exportar. Carga y procesa registros primero.")
            return

        start = time.perf_counter()
        with st.spinner("Generando reporte PDF..."):
            try:
                kpis = analytics.compute_kpis(joined_df)
                gap_df = analytics.build_gap_analysis(joined_df)
                insights = analytics.generate_insights_text(joined_df, kpis)
                target_path = pdf_report.generate_pdf_report(
                    hotel_name=hotel_name,
                    df_joined=joined_df,
                    kpis=kpis,
                    gap_df=gap_df,
                    insights=insights,
                    output_path=output_path,
                )
                pdf_bytes = Path(target_path).read_bytes()
                st.session_state["generated_pdf_path"] = target_path
                st.session_state["generated_pdf_bytes"] = pdf_bytes

                latency_ms = int((time.perf_counter() - start) * 1000)
                _log_event(conn, "export_pdf", "SUCCESS", latency_ms)
                st.success(f"PDF generado en: {target_path}")
            except Exception as exc:
                latency_ms = int((time.perf_counter() - start) * 1000)
                _log_event(conn, "export_pdf", "FAILED", latency_ms)
                st.error(f"No se pudo generar el PDF: {exc}")

    pdf_bytes = st.session_state.get("generated_pdf_bytes")
    pdf_path = st.session_state.get("generated_pdf_path", "data/reporte_hotelero.pdf")
    if pdf_bytes:
        st.download_button(
            "Descargar reporte PDF",
            data=pdf_bytes,
            file_name=Path(pdf_path).name,
            mime="application/pdf",
        )


def main() -> None:
    st.set_page_config(page_title="Analítica Hotelera", layout="wide")
    st.title("Panel Integral de Analítica Hotelera")

    conn = _init_runtime()

    if not st.session_state.get("session_logged", False):
        _log_event(conn, "app_session_start", "SUCCESS")
        st.session_state["session_logged"] = True

    hotel_name, api_key = _render_sidebar(conn)

    tab_gestion, tab_nlp, tab_dashboard, tab_export = st.tabs(
        ["Gestión de datos", "Procesamiento NLP", "Dashboard de inspección", "Exportación"]
    )

    with tab_gestion:
        _render_data_tab(conn)
    with tab_nlp:
        _render_nlp_tab(conn, api_key)
    with tab_dashboard:
        _render_dashboard_tab(conn)
    with tab_export:
        _render_export_tab(conn, hotel_name)


if __name__ == "__main__":
    main()
