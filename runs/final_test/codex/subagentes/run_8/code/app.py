"""Aplicacion Streamlit monolitica para analitica hotelera."""

from __future__ import annotations

import random
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from hotel_analytics.analytics import (
    build_sentiment_figure,
    build_topic_figure,
    build_volume_timeline_figure,
    compute_gap_analysis,
    compute_global_kpis,
    compute_kpis_by_source,
    generate_automatic_insights,
    load_analysis_dataframe,
)
from hotel_analytics.config import DATA_DIR, DB_PATH, PROMPT_VERSION, RANDOM_SEED
from hotel_analytics.data_setup import ensure_sample_data_files
from hotel_analytics.db import get_connection, hard_reset, init_db, log_event
from hotel_analytics.ingestion import (
    insert_unified_feedback,
    load_sample_reviews_df,
    load_sample_surveys_df,
    load_table,
    normalize_surveys,
    normalize_web_reviews,
)
from hotel_analytics.nlp import fetch_pending_feedback, process_pending_feedback
from hotel_analytics.pdf_report import generate_pdf_report


random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

st.set_page_config(page_title="Hotel Analytics", layout="wide")

WEB_FIELDS = [
    {
        "key": "text",
        "label": "Columna de comentario",
        "required": True,
        "aliases": ["comentario", "comment", "review", "opinion", "texto"],
    },
    {
        "key": "rating",
        "label": "Columna de calificacion (opcional)",
        "required": False,
        "aliases": ["calificacion", "calificación", "rating", "score", "puntuacion"],
    },
    {
        "key": "date",
        "label": "Columna de fecha",
        "required": True,
        "aliases": ["fecha", "date", "created_at", "timestamp"],
    },
    {
        "key": "source_name",
        "label": "Columna de fuente/plataforma (opcional)",
        "required": False,
        "aliases": ["fuente", "source", "plataforma", "canal"],
    },
]

SURVEY_FIELDS = [
    {
        "key": "text",
        "label": "Columna de comentario",
        "required": True,
        "aliases": ["comentario", "comment", "feedback", "opinion", "texto"],
    },
    {
        "key": "date",
        "label": "Columna de fecha",
        "required": True,
        "aliases": ["fecha", "date", "created_at", "timestamp"],
    },
    {
        "key": "nps",
        "label": "Columna NPS (opcional)",
        "required": False,
        "aliases": ["nps", "net_promoter_score"],
    },
    {
        "key": "csat",
        "label": "Columna CSAT (opcional)",
        "required": False,
        "aliases": ["csat", "satisfaccion", "satisfacción"],
    },
    {
        "key": "llegada",
        "label": "Columna de llegada (opcional)",
        "required": False,
        "aliases": ["llegada", "arrival"],
    },
    {
        "key": "ces",
        "label": "Columna CES (opcional)",
        "required": False,
        "aliases": ["ces", "effort"],
    },
    {
        "key": "rating",
        "label": "Columna de calificacion (opcional)",
        "required": False,
        "aliases": ["calificacion", "calificación", "rating", "score", "puntuacion"],
    },
    {
        "key": "source_name",
        "label": "Columna de fuente/origen (opcional)",
        "required": False,
        "aliases": ["fuente", "source", "origen", "canal"],
    },
]


def _tokenize(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or ""))
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    return "".join(char for char in ascii_text.lower() if char.isalnum())


def _suggest_column(columns: list[str], aliases: list[str]) -> str | None:
    lookup = {_tokenize(column): column for column in columns}
    for alias in aliases:
        token = _tokenize(alias)
        if token in lookup:
            return lookup[token]
    for alias in aliases:
        token = _tokenize(alias)
        for col_token, original in lookup.items():
            if token and token in col_token:
                return original
    return None


def _safe_log_event(
    conn: Any,
    event: str,
    status: str,
    start_time: float | None = None,
) -> None:
    latency_ms = None
    if start_time is not None:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
    try:
        log_event(
            conn,
            event=event,
            status=status,
            latency_ms=latency_ms,
            prompt_version=PROMPT_VERSION,
        )
    except Exception:
        # Nunca interrumpir la UI por un fallo puntual de logging.
        pass


def _bootstrap_environment() -> None:
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    ensure_sample_data_files()

    db_path = Path(DB_PATH)
    db_existed = db_path.exists()
    conn = get_connection(DB_PATH)
    try:
        init_db(conn)
        if not db_existed:
            _safe_log_event(conn, event="ui_init_db", status="SUCCESS")
    finally:
        conn.close()


def _render_mapping_controls(
    df: pd.DataFrame, field_defs: list[dict[str, Any]], prefix: str
) -> dict[str, str]:
    columns = [str(col) for col in df.columns.tolist()]
    mapping: dict[str, str] = {}
    options = ["(Sin mapear)", *columns]

    for field in field_defs:
        aliases = [field["key"], *field["aliases"]]
        suggestion = _suggest_column(columns, aliases)
        default_index = options.index(suggestion) if suggestion in options else 0
        selected = st.selectbox(
            field["label"],
            options,
            index=default_index,
            key=f"{prefix}_{field['key']}",
        )
        if selected != "(Sin mapear)":
            mapping[field["key"]] = selected

    return mapping


def _missing_required_fields(
    mapping: dict[str, str], field_defs: list[dict[str, Any]]
) -> list[str]:
    missing: list[str] = []
    for field in field_defs:
        if field["required"] and field["key"] not in mapping:
            missing.append(field["label"])
    return missing


def _sort_preview(df: pd.DataFrame, date_col: str | None) -> pd.DataFrame:
    preview = df.copy()
    if date_col and date_col in preview.columns:
        preview = preview.assign(_sort_date=pd.to_datetime(preview[date_col], errors="coerce"))
        preview = preview.sort_values("_sort_date", ascending=True, kind="stable")
        preview = preview.drop(columns=["_sort_date"])
        return preview.reset_index(drop=True)

    for col in preview.columns:
        if _tokenize(col) in {"fecha", "date", "createdat", "timestamp"}:
            preview = preview.assign(_sort_date=pd.to_datetime(preview[col], errors="coerce"))
            preview = preview.sort_values("_sort_date", ascending=True, kind="stable")
            preview = preview.drop(columns=["_sort_date"])
            return preview.reset_index(drop=True)
    return preview.reset_index(drop=True)


def _load_reviews_dataframe(uploaded_file: Any) -> tuple[pd.DataFrame, str]:
    if uploaded_file is not None:
        return load_table(uploaded_file, uploaded_file.name), f"Archivo cargado: {uploaded_file.name}"
    return load_sample_reviews_df(), "Usando archivo de ejemplo (data/web_reviews_sample.csv)"


def _load_surveys_dataframe(uploaded_file: Any) -> tuple[pd.DataFrame, str]:
    if uploaded_file is not None:
        return load_table(uploaded_file, uploaded_file.name), f"Archivo cargado: {uploaded_file.name}"
    return load_sample_surveys_df(), "Usando archivo de ejemplo (data/internal_surveys_sample.csv)"


def _run_ingestion(
    df: pd.DataFrame, mapping: dict[str, Any], source_kind: str
) -> tuple[dict[str, int] | None, int, str | None]:
    conn = get_connection(DB_PATH)
    start_time = time.perf_counter()
    event_name = f"ui_ingesta_{source_kind}"
    _safe_log_event(conn, event=event_name, status="STARTED")

    try:
        if source_kind == "web":
            normalized_df = normalize_web_reviews(df, mapping)
        else:
            normalized_df = normalize_surveys(df, mapping)
        result = insert_unified_feedback(conn, normalized_df)
        _safe_log_event(conn, event=event_name, status="SUCCESS", start_time=start_time)
        return result, int(len(normalized_df)), None
    except Exception as exc:
        _safe_log_event(conn, event=event_name, status="FAILED", start_time=start_time)
        return None, 0, str(exc)
    finally:
        conn.close()


def _load_pending_feedback() -> pd.DataFrame:
    conn = get_connection(DB_PATH)
    try:
        pending_df = fetch_pending_feedback(conn)
    finally:
        conn.close()
    return pending_df


def _run_nlp_process(api_key: str) -> tuple[dict[str, int] | None, str | None]:
    conn = get_connection(DB_PATH)
    start_time = time.perf_counter()
    event_name = "ui_procesamiento_nlp"
    _safe_log_event(conn, event=event_name, status="STARTED")

    try:
        summary = process_pending_feedback(conn, api_key=api_key)
        _safe_log_event(conn, event=event_name, status="SUCCESS", start_time=start_time)
        return summary, None
    except Exception as exc:
        _safe_log_event(conn, event=event_name, status="FAILED", start_time=start_time)
        return None, str(exc)
    finally:
        conn.close()


def _build_dashboard_payload() -> dict[str, Any]:
    conn = get_connection(DB_PATH)
    try:
        analysis_df = load_analysis_dataframe(conn)
    finally:
        conn.close()

    global_kpis = compute_global_kpis(analysis_df)
    by_source_df = compute_kpis_by_source(analysis_df)
    gap_data = compute_gap_analysis(analysis_df)
    insights = generate_automatic_insights(global_kpis, by_source_df, gap_data)

    return {
        "analysis_df": analysis_df,
        "global_kpis": global_kpis,
        "by_source_df": by_source_df,
        "gap_data": gap_data,
        "insights": insights,
    }


def _resolve_pdf_output_path(file_name: str) -> Path:
    cleaned = Path(str(file_name or "").strip()).name
    if not cleaned:
        cleaned = "reporte_hotelero.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return Path(DATA_DIR) / cleaned


def _run_pdf_export(hotel_name: str, output_path: Path) -> tuple[str | None, bytes | None, str | None]:
    conn = get_connection(DB_PATH)
    start_time = time.perf_counter()
    event_name = "ui_exportacion_pdf"
    _safe_log_event(conn, event=event_name, status="STARTED")

    try:
        analysis_df = load_analysis_dataframe(conn)
        global_kpis = compute_global_kpis(analysis_df)
        by_source_df = compute_kpis_by_source(analysis_df)
        gap_data = compute_gap_analysis(analysis_df)
        insights = generate_automatic_insights(global_kpis, by_source_df, gap_data)

        pdf_path = generate_pdf_report(
            output_path=str(output_path),
            hotel_name=hotel_name,
            global_kpis=global_kpis,
            kpis_by_source_df=by_source_df,
            gap_data=gap_data,
            insights=insights,
            analysis_df=analysis_df,
        )
        pdf_bytes = Path(pdf_path).read_bytes()
        _safe_log_event(conn, event=event_name, status="SUCCESS", start_time=start_time)
        return pdf_path, pdf_bytes, None
    except Exception as exc:
        _safe_log_event(conn, event=event_name, status="FAILED", start_time=start_time)
        return None, None, str(exc)
    finally:
        conn.close()


def _run_hard_reset() -> tuple[bool, str]:
    start_time = time.perf_counter()

    conn_before = get_connection(DB_PATH)
    try:
        _safe_log_event(conn_before, event="ui_hard_reset", status="STARTED")
    finally:
        conn_before.close()

    try:
        hard_reset(DB_PATH)
        conn_after = get_connection(DB_PATH)
        try:
            _safe_log_event(
                conn_after,
                event="ui_hard_reset",
                status="SUCCESS",
                start_time=start_time,
            )
        finally:
            conn_after.close()
        return True, "SQLite reiniciado correctamente."
    except Exception as exc:
        conn_fail = get_connection(DB_PATH)
        try:
            _safe_log_event(
                conn_fail,
                event="ui_hard_reset",
                status="FAILED",
                start_time=start_time,
            )
        finally:
            conn_fail.close()
        return False, str(exc)


_bootstrap_environment()

st.title("Hotel Analytics Monolitico")
st.caption("Pipeline integrado: ingesta, NLP, dashboard de inspeccion y exportacion PDF.")

st.sidebar.header("Configuracion")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
openai_api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
st.sidebar.subheader("Hard Reset")
confirm_reset = st.sidebar.checkbox(
    "Confirmo que deseo borrar completamente la base SQLite.",
    key="confirm_hard_reset",
)
if st.sidebar.button("Hard Reset SQLite", disabled=not confirm_reset):
    with st.spinner("Ejecutando hard reset de SQLite..."):
        ok, message = _run_hard_reset()
    if ok:
        st.sidebar.success(message)
        st.session_state.pop("pdf_bytes", None)
        st.session_state.pop("pdf_path", None)
        st.session_state["confirm_hard_reset"] = False
    else:
        st.sidebar.error(f"No se pudo ejecutar el reset: {message}")

tab_gestion, tab_nlp, tab_dashboard, tab_export = st.tabs(
    [
        "Gestion de datos",
        "Procesamiento NLP",
        "Dashboard de inspeccion",
        "Exportacion",
    ]
)

with tab_gestion:
    st.subheader("Carga y mapeo manual de fuentes")
    col_web, col_survey = st.columns(2)

    with col_web:
        st.markdown("### Reseñas Web")
        upload_web = st.file_uploader(
            "Sube CSV/Excel de Reseñas Web",
            type=["csv", "xls", "xlsx"],
            key="upload_web",
        )
        try:
            web_df, web_message = _load_reviews_dataframe(upload_web)
            st.info(web_message)
            web_mapping = _render_mapping_controls(web_df, WEB_FIELDS, prefix="map_web")
            web_source_default = st.text_input(
                "Fuente por defecto (si no mapeas columna de fuente)",
                value="web",
                key="web_source_default",
            ).strip()
            if "source_name" not in web_mapping and web_source_default:
                web_mapping["source_name"] = web_source_default

            st.caption("Preview ordenado por fecha ascendente")
            st.dataframe(
                _sort_preview(web_df, web_mapping.get("date")).head(30),
                use_container_width=True,
            )

            if st.button("Ingerir Reseñas Web", key="btn_ingest_web", type="primary"):
                missing = _missing_required_fields(web_mapping, WEB_FIELDS)
                if missing:
                    st.error(f"Mapeo incompleto. Campos requeridos: {', '.join(missing)}")
                else:
                    with st.spinner("Procesando ingesta de Reseñas Web..."):
                        result, normalized_rows, error = _run_ingestion(
                            web_df,
                            web_mapping,
                            source_kind="web",
                        )
                    if error:
                        st.error(f"Error de ingesta: {error}")
                    else:
                        st.success(
                            (
                                f"Ingesta WEB completada. Normalizadas: {normalized_rows}, "
                                f"insertadas: {result['inserted']}, duplicadas: {result['duplicates']}, "
                                f"errores: {result['errors']}."
                            )
                        )
        except Exception as exc:
            st.error(f"No se pudo cargar Reseñas Web: {exc}")

    with col_survey:
        st.markdown("### Encuestas Internas")
        upload_survey = st.file_uploader(
            "Sube CSV/Excel de Encuestas",
            type=["csv", "xls", "xlsx"],
            key="upload_survey",
        )
        try:
            survey_df, survey_message = _load_surveys_dataframe(upload_survey)
            st.info(survey_message)
            survey_mapping = _render_mapping_controls(survey_df, SURVEY_FIELDS, prefix="map_survey")
            survey_source_default = st.text_input(
                "Origen por defecto (si no mapeas columna de fuente)",
                value="internal_survey",
                key="survey_source_default",
            ).strip()
            if "source_name" not in survey_mapping and survey_source_default:
                survey_mapping["source_name"] = survey_source_default

            st.caption("Preview ordenado por fecha ascendente")
            st.dataframe(
                _sort_preview(survey_df, survey_mapping.get("date")).head(30),
                use_container_width=True,
            )

            if st.button("Ingerir Encuestas", key="btn_ingest_survey", type="primary"):
                missing = _missing_required_fields(survey_mapping, SURVEY_FIELDS)
                if missing:
                    st.error(f"Mapeo incompleto. Campos requeridos: {', '.join(missing)}")
                else:
                    with st.spinner("Procesando ingesta de Encuestas..."):
                        result, normalized_rows, error = _run_ingestion(
                            survey_df,
                            survey_mapping,
                            source_kind="survey",
                        )
                    if error:
                        st.error(f"Error de ingesta: {error}")
                    else:
                        st.success(
                            (
                                f"Ingesta SURVEY completada. Normalizadas: {normalized_rows}, "
                                f"insertadas: {result['inserted']}, duplicadas: {result['duplicates']}, "
                                f"errores: {result['errors']}."
                            )
                        )
        except Exception as exc:
            st.error(f"No se pudo cargar Encuestas: {exc}")

with tab_nlp:
    st.subheader("Procesamiento secuencial de pendientes")
    pending_df = _load_pending_feedback()
    st.metric("Pendientes por analizar", int(len(pending_df)))
    st.caption("Preview de pendientes (fecha ascendente)")
    st.dataframe(_sort_preview(pending_df, "date").head(30), use_container_width=True)

    if st.button(
        "Analizar TODOS los pendientes",
        key="btn_process_all",
        type="primary",
        disabled=pending_df.empty,
    ):
        with st.spinner("Procesando NLP por lotes secuenciales..."):
            summary, error = _run_nlp_process(openai_api_key)
        if error:
            st.error(f"Error durante el procesamiento NLP: {error}")
        else:
            st.success("Procesamiento NLP completado.")
            st.json(summary)

with tab_dashboard:
    st.subheader("KPIs, graficas e insights")
    payload = _build_dashboard_payload()
    analysis_df = payload["analysis_df"]
    global_kpis = payload["global_kpis"]
    by_source_df = payload["by_source_df"]
    insights = payload["insights"]

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Total", int(global_kpis.get("total", 0)))
    col2.metric("Sat. Llegada %", f"{global_kpis.get('sat_llegada_pct', 0.0):.2f}")
    col3.metric("NPS", f"{global_kpis.get('nps_score', 0.0):.2f}")
    col4.metric("CSAT %", f"{global_kpis.get('csat_pct', 0.0):.2f}")
    col5.metric("CES", f"{global_kpis.get('ces_promedio', 0.0):.2f}")
    col6.metric(
        "Inconsistencias %",
        f"{global_kpis.get('tasa_inconsistencias_pct', 0.0):.2f}",
    )

    st.markdown("### KPIs por fuente")
    st.dataframe(by_source_df, use_container_width=True)

    st.markdown("### Graficas")
    st.plotly_chart(build_sentiment_figure(analysis_df), use_container_width=True)
    st.plotly_chart(build_topic_figure(analysis_df), use_container_width=True)
    st.plotly_chart(build_volume_timeline_figure(analysis_df), use_container_width=True)

    st.markdown("### Insights automaticos")
    if insights:
        for insight in insights:
            st.write(f"- {insight}")
    else:
        st.info("Aun no hay datos suficientes para generar insights.")

    st.markdown("### Preview consolidado")
    st.dataframe(_sort_preview(analysis_df, "date").head(30), use_container_width=True)

with tab_export:
    st.subheader("Generacion y descarga de PDF")
    pdf_name = st.text_input("Nombre del archivo PDF", value="reporte_hotelero.pdf")
    output_path = _resolve_pdf_output_path(pdf_name)
    st.caption(f"Ruta objetivo: {output_path}")

    if st.button("Generar PDF", key="btn_generate_pdf", type="primary"):
        with st.spinner("Generando reporte PDF..."):
            pdf_path, pdf_bytes, error = _run_pdf_export(hotel_name=hotel_name, output_path=output_path)
        if error:
            st.error(f"No se pudo generar el PDF: {error}")
        else:
            st.session_state["pdf_path"] = pdf_path
            st.session_state["pdf_bytes"] = pdf_bytes
            st.success(f"PDF generado correctamente en: {pdf_path}")

    if st.session_state.get("pdf_bytes"):
        download_name = Path(st.session_state.get("pdf_path", str(output_path))).name
        st.download_button(
            label="Descargar reporte PDF",
            data=st.session_state["pdf_bytes"],
            file_name=download_name,
            mime="application/pdf",
            key="btn_download_pdf",
        )
