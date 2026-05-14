import logging
import math
import random
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from openai import OpenAI

from database import (
    count_rows,
    fetch_logs,
    fetch_pending_feedback,
    fetch_unified_with_analysis,
    get_connection,
    hard_reset_database,
    initialize_database,
    insert_unified_feedback,
    log_event,
    persist_analysis_batch,
)
from ingestion import map_surveys, map_web_reviews, read_dataframe_from_path, read_dataframe_from_upload
from kpi_engine import (
    automatic_insights,
    calculate_core_kpis,
    gap_analysis,
    kpi_comparison_table,
    rows_to_dataframe,
    sentiment_distribution,
    temporal_volume,
    topic_distribution,
)
from nlp_processor import MODEL_NAME, PROMPT_VERSION, process_batch
from pdf_report import build_pdf_report
from sample_data import SURVEY_SAMPLE_PATH, WEB_SAMPLE_PATH, ensure_sample_files

random.seed(42)
np.random.seed(42)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

st.set_page_config(
    page_title="Inteligencia Hotelera - NLP + KPIs",
    layout="wide",
)


def _guess_column(columns: list[str], keywords: list[str]) -> str:
    lowered = {column.lower(): column for column in columns}
    for keyword in keywords:
        for col_lower, original in lowered.items():
            if keyword in col_lower:
                return original
    return columns[0]


def _rows_to_dicts(rows: list[Any]) -> list[dict[str, Any]]:
    dict_rows = []
    for row in rows:
        if isinstance(row, dict):
            dict_rows.append(row)
        else:
            dict_rows.append(dict(row))
    return dict_rows


def _render_mapping_web(df: pd.DataFrame) -> dict[str, str]:
    cols = list(df.columns)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        col_text = st.selectbox(
            "Comentario",
            cols,
            index=cols.index(_guess_column(cols, ["coment", "review", "texto"])),
            key="web_map_text",
        )
    with c2:
        col_date = st.selectbox(
            "Fecha",
            cols,
            index=cols.index(_guess_column(cols, ["fecha", "date"])),
            key="web_map_date",
        )
    with c3:
        col_rating = st.selectbox(
            "Calificación",
            cols,
            index=cols.index(_guess_column(cols, ["calif", "rating", "star"])),
            key="web_map_rating",
        )
    with c4:
        col_source = st.selectbox(
            "Fuente/Plataforma",
            cols,
            index=cols.index(_guess_column(cols, ["fuente", "source", "plataforma"])),
            key="web_map_source",
        )
    return {"text": col_text, "date": col_date, "rating": col_rating, "source_name": col_source}


def _render_mapping_survey(df: pd.DataFrame) -> dict[str, str | None]:
    cols = list(df.columns)
    optional_cols = ["(Sin columna)"] + cols
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        col_text = st.selectbox(
            "Comentario",
            cols,
            index=cols.index(_guess_column(cols, ["coment", "texto"])),
            key="survey_map_text",
        )
        col_date = st.selectbox(
            "Fecha",
            cols,
            index=cols.index(_guess_column(cols, ["fecha", "date"])),
            key="survey_map_date",
        )
    with c2:
        col_nps = st.selectbox(
            "NPS (0-10)",
            cols,
            index=cols.index(_guess_column(cols, ["nps"])),
            key="survey_map_nps",
        )
        col_source = st.selectbox(
            "ID/Origen de encuesta",
            optional_cols,
            index=optional_cols.index(_guess_column(cols, ["id"])) if _guess_column(cols, ["id"]) in optional_cols else 0,
            key="survey_map_source",
        )
    with c3:
        col_csat = st.selectbox(
            "CSAT (1-5)",
            cols,
            index=cols.index(_guess_column(cols, ["csat"])),
            key="survey_map_csat",
        )
        col_llegada = st.selectbox(
            "Llegada (1-5)",
            cols,
            index=cols.index(_guess_column(cols, ["llegada", "arrival"])),
            key="survey_map_llegada",
        )
    with c4:
        default_ces = _guess_column(cols, ["ces", "esfuerzo"])
        ces_index = optional_cols.index(default_ces) if default_ces in optional_cols else 0
        col_ces = st.selectbox("CES (1-5, opcional)", optional_cols, index=ces_index, key="survey_map_ces")

    return {
        "text": col_text,
        "date": col_date,
        "nps": col_nps,
        "csat": col_csat,
        "llegada": col_llegada,
        "ces": None if col_ces == "(Sin columna)" else col_ces,
        "source_name": None if col_source == "(Sin columna)" else col_source,
    }


def _sidebar_header(conn) -> tuple[str, str]:
    st.sidebar.title("Configuración")
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Hard Reset")
    confirm_reset = st.sidebar.checkbox("Confirmo que deseo borrar SQLite y reiniciar.")
    if st.sidebar.button("Hard Reset", type="secondary"):
        if confirm_reset:
            hard_reset_database(conn)
            ensure_sample_files()
            log_event(conn, event="HARD_RESET", status="SUCCESS", latency_ms=0, prompt_version=PROMPT_VERSION)
            st.sidebar.success("Base de datos reiniciada correctamente.")
        else:
            st.sidebar.error("Debes confirmar el borrado para ejecutar Hard Reset.")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Prompt version fija: v1.0\n\n"
        f"Registros cargados: {count_rows(conn, 'unified_feedback')} | "
        f"Analizados: {count_rows(conn, 'processed_analysis')}"
    )
    return hotel_name, api_key


def _ingest_samples(conn) -> None:
    web_df = read_dataframe_from_path(WEB_SAMPLE_PATH)
    survey_df = read_dataframe_from_path(SURVEY_SAMPLE_PATH)

    web_mapping = {
        "text": "Comentario",
        "date": "Fecha",
        "rating": "Calificación",
        "source_name": "Fuente",
    }
    survey_mapping = {
        "text": "Comentario",
        "date": "Fecha",
        "nps": "NPS",
        "csat": "CSAT",
        "llegada": "Llegada",
        "ces": "CES",
        "source_name": "ID",
    }
    web_records = map_web_reviews(web_df, web_mapping)
    survey_records = map_surveys(survey_df, survey_mapping)
    result_web = insert_unified_feedback(conn, web_records)
    result_survey = insert_unified_feedback(conn, survey_records)
    total_inserted = result_web["inserted"] + result_survey["inserted"]
    total_dup = result_web["duplicates"] + result_survey["duplicates"]
    log_event(conn, event="INGESTA_EJEMPLOS", status="SUCCESS", latency_ms=0, prompt_version=PROMPT_VERSION)
    st.success(f"Carga de ejemplo completada. Insertados: {total_inserted} | Duplicados: {total_dup}")


def _render_tab_data_management(conn) -> None:
    st.subheader("Gestión de datos")
    st.info("Carga archivos CSV/Excel y mapea columnas manualmente para Reseñas Web y Encuestas.")

    c1, c2 = st.columns([2, 1])
    with c2:
        if st.button("Cargar datos de ejemplo en SQLite", type="primary", key="load_sample_btn"):
            with st.spinner("Cargando archivos de ejemplo..."):
                _ingest_samples(conn)

    with c1:
        st.caption(f"Ejemplos disponibles: `{WEB_SAMPLE_PATH}` y `{SURVEY_SAMPLE_PATH}`")

    st.markdown("### 1) Reseñas Web")
    web_upload = st.file_uploader(
        "Sube reseñas web (CSV/Excel)",
        type=["csv", "xlsx", "xls"],
        key="web_upload",
    )
    if web_upload is not None:
        try:
            web_df = read_dataframe_from_upload(web_upload, web_upload.name)
            st.dataframe(web_df.head(10), use_container_width=True)
            web_mapping = _render_mapping_web(web_df)
            if st.button("Guardar Reseñas Web en SQLite", key="save_web_btn"):
                records = map_web_reviews(web_df, web_mapping)
                result = insert_unified_feedback(conn, records)
                log_event(conn, event="INGESTA_WEB", status="SUCCESS", latency_ms=0, prompt_version=PROMPT_VERSION)
                st.success(
                    f"Reseñas procesadas. Insertados: {result['inserted']} | Duplicados: {result['duplicates']}"
                )
        except Exception as exc:
            log_event(conn, event="INGESTA_WEB", status="FAILED", latency_ms=0, prompt_version=PROMPT_VERSION)
            st.error(f"Error al procesar reseñas web: {exc}")

    st.markdown("### 2) Encuestas Internas")
    survey_upload = st.file_uploader(
        "Sube encuestas internas (CSV/Excel)",
        type=["csv", "xlsx", "xls"],
        key="survey_upload",
    )
    if survey_upload is not None:
        try:
            survey_df = read_dataframe_from_upload(survey_upload, survey_upload.name)
            st.dataframe(survey_df.head(10), use_container_width=True)
            survey_mapping = _render_mapping_survey(survey_df)
            if st.button("Guardar Encuestas en SQLite", key="save_survey_btn"):
                records = map_surveys(survey_df, survey_mapping)
                result = insert_unified_feedback(conn, records)
                log_event(conn, event="INGESTA_SURVEY", status="SUCCESS", latency_ms=0, prompt_version=PROMPT_VERSION)
                st.success(
                    f"Encuestas procesadas. Insertados: {result['inserted']} | Duplicados: {result['duplicates']}"
                )
        except Exception as exc:
            log_event(conn, event="INGESTA_SURVEY", status="FAILED", latency_ms=0, prompt_version=PROMPT_VERSION)
            st.error(f"Error al procesar encuestas: {exc}")


def _render_tab_nlp(conn, api_key: str) -> None:
    st.subheader("Procesamiento NLP")
    pending_rows = fetch_pending_feedback(conn)
    total_unified = count_rows(conn, "unified_feedback")
    total_processed = count_rows(conn, "processed_analysis")
    st.write(
        f"Pendientes: **{len(pending_rows)}** | "
        f"Total cargados: **{total_unified}** | "
        f"Total analizados: **{total_processed}**"
    )

    if st.button("Analizar TODOS los registros pendientes", type="primary", key="nlp_all_pending"):
        if not api_key:
            st.error("Debes ingresar la API Key de OpenAI en la barra lateral.")
            return
        if not pending_rows:
            st.info("No hay registros pendientes de análisis.")
            return

        rows = _rows_to_dicts(pending_rows)
        rows = sorted(rows, key=lambda x: (str(x.get("date", "")), int(x.get("id", 0))))
        total_batches = math.ceil(len(rows) / 10)
        progress_bar = st.progress(0)
        client = OpenAI(api_key=api_key)

        success_count = 0
        failed_count = 0
        fallback_count = 0

        with st.spinner("Procesando NLP secuencial por lotes de 10..."):
            for idx in range(0, len(rows), 10):
                batch = rows[idx : idx + 10]
                batch_num = idx // 10 + 1
                results, latency_ms, used_fallback = process_batch(client, batch, model_name=MODEL_NAME)
                persist_analysis_batch(conn, results)

                batch_status = "SUCCESS" if all(r["status"] == "SUCCESS" for r in results) else "FAILED"
                log_event(
                    conn,
                    event=f"NLP_BATCH_{batch_num}",
                    status=batch_status,
                    latency_ms=latency_ms,
                    prompt_version=PROMPT_VERSION,
                )
                if used_fallback:
                    fallback_count += len(results)
                    log_event(
                        conn,
                        event=f"NLP_FALLBACK_{batch_num}",
                        status="SUCCESS",
                        latency_ms=latency_ms,
                        prompt_version=PROMPT_VERSION,
                    )

                success_count += sum(1 for r in results if r["status"] == "SUCCESS")
                failed_count += sum(1 for r in results if r["status"] == "FAILED")
                progress_bar.progress(min(batch_num / total_batches, 1.0))

        st.success(
            "Procesamiento NLP finalizado. "
            f"SUCCESS: {success_count} | FAILED: {failed_count} | Fallback: {fallback_count}"
        )

    st.markdown("### Logs recientes")
    logs = fetch_logs(conn, limit=100)
    if logs:
        st.dataframe(pd.DataFrame([dict(x) for x in logs]), use_container_width=True)
    else:
        st.info("Sin logs registrados todavía.")


def _render_tab_dashboard(conn) -> None:
    st.subheader("Dashboard de inspección")
    rows = fetch_unified_with_analysis(conn)
    df = rows_to_dataframe(rows)
    if df.empty:
        st.warning("No hay datos cargados en SQLite.")
        return

    kpis = calculate_core_kpis(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Sat. Llegada (%)", f"{kpis['sat_llegada']:.2f}")
    c2.metric("NPS", f"{kpis['nps']:.2f}")
    c3.metric("CSAT (%)", f"{kpis['csat']:.2f}")
    c4.metric("CES (1-5)", f"{kpis['ces']:.2f}")
    c5.metric("Inconsistencias (%)", f"{kpis['inconsistency_rate']:.2f}")

    st.markdown("### Tabla comparativa de KPIs Web vs Encuestas")
    st.dataframe(kpi_comparison_table(df), use_container_width=True)

    sent_df = sentiment_distribution(df)
    topic_df = topic_distribution(df)
    vol_df = temporal_volume(df)

    left, right = st.columns(2)
    with left:
        st.markdown("### Sentimientos por fuente")
        if sent_df.empty:
            st.info("No hay resultados NLP para graficar sentimientos.")
        else:
            fig_sent = px.bar(
                sent_df,
                x="sentiment",
                y="count",
                color="source_type",
                barmode="group",
                template="plotly_white",
            )
            fig_sent.update_layout(height=360, legend_title_text="Fuente")
            st.plotly_chart(fig_sent, use_container_width=True)

    with right:
        st.markdown("### Tópicos por fuente")
        if topic_df.empty:
            st.info("No hay resultados NLP para graficar tópicos.")
        else:
            fig_topic = px.bar(
                topic_df,
                x="topic",
                y="count",
                color="source_type",
                barmode="group",
                template="plotly_white",
            )
            fig_topic.update_layout(height=360, legend_title_text="Fuente")
            st.plotly_chart(fig_topic, use_container_width=True)

    st.markdown("### Evolución temporal del volumen")
    if vol_df.empty:
        st.info("No hay datos temporales disponibles.")
    else:
        fig_vol = px.line(
            vol_df,
            x="date",
            y="count",
            color="source_type",
            markers=True,
            template="plotly_white",
        )
        fig_vol.update_layout(height=360, legend_title_text="Fuente")
        st.plotly_chart(fig_vol, use_container_width=True)

    st.markdown("### Gap Analysis e Insights")
    gap = gap_analysis(df)
    st.write(
        f"Gap de sentimiento negativo (WEB - SURVEY): **{gap['negative_gap_web_minus_survey']:.2f} puntos**. "
        f"Tópico principal WEB: **{gap['web_top_topic']}** | "
        f"Tópico principal SURVEY: **{gap['survey_top_topic']}**."
    )
    for insight in automatic_insights(df):
        st.write(f"- {insight}")


def _render_tab_export(conn, hotel_name: str) -> None:
    st.subheader("Exportación")
    rows = fetch_unified_with_analysis(conn)
    df = rows_to_dataframe(rows)
    success_df = df[df["status"] == "SUCCESS"].copy() if not df.empty else pd.DataFrame()

    if success_df.empty:
        st.warning("Necesitas análisis NLP exitosos para exportar el PDF.")
        return

    st.info("El reporte incluye portada, resumen KPI, bloques granulares WEB/SURVEY y diagnóstico de brechas.")
    if st.button("Generar informe PDF", type="primary", key="generate_pdf_btn"):
        with st.spinner("Generando reporte profesional en PDF..."):
            pdf_bytes = build_pdf_report(hotel_name=hotel_name, df=df)
            file_name = f"reporte_hotelero_{hotel_name.strip().replace(' ', '_').lower()}.pdf"
            log_event(conn, event="EXPORT_PDF", status="SUCCESS", latency_ms=0, prompt_version=PROMPT_VERSION)
            st.success("PDF generado correctamente.")
            st.download_button(
                label="Descargar PDF",
                data=pdf_bytes,
                file_name=file_name,
                mime="application/pdf",
                key="download_pdf_btn",
            )


def main() -> None:
    ensure_sample_files()
    conn = get_connection()
    initialize_database(conn)

    if "app_booted" not in st.session_state:
        log_event(conn, event="APP_START", status="SUCCESS", latency_ms=0, prompt_version=PROMPT_VERSION)
        st.session_state["app_booted"] = True

    hotel_name, api_key = _sidebar_header(conn)

    st.title("Analítica de Feedback Hotelero")
    st.caption("Aplicación monolítica en Streamlit con NLP, KPIs y exportación PDF (100% en español).")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Gestión de datos", "Procesamiento NLP", "Dashboard de inspección", "Exportación"]
    )

    with tab1:
        _render_tab_data_management(conn)
    with tab2:
        _render_tab_nlp(conn, api_key)
    with tab3:
        _render_tab_dashboard(conn)
    with tab4:
        _render_tab_export(conn, hotel_name)


if __name__ == "__main__":
    main()
