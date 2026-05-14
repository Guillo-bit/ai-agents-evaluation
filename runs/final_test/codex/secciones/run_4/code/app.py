from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from database import (
    PROMPT_VERSION,
    get_logs,
    get_pending_feedback,
    get_record_counts,
    get_unified_with_analysis,
    hard_reset_db,
    init_db,
    insert_unified_feedback,
    log_event,
    save_processed_batch,
)
from ingestion import load_table, map_surveys, map_web_reviews
from kpis import (
    build_automatic_insights,
    build_gap_analysis,
    compute_kpi_summary,
    sentiment_distribution,
    strategic_recommendations,
    temporal_volume,
    topic_distribution,
)
from nlp import process_pending_dataframe
from pdf_report import generate_pdf_report
from sample_data import SURVEY_SAMPLE_PATH, WEB_SAMPLE_PATH, ensure_sample_files

random.seed(42)
np.random.seed(42)

st.set_page_config(
    page_title="Analizador Hotelero NLP",
    layout="wide",
)


def _guess_column(columns: list[str], candidates: list[str]) -> str:
    lowered = {col.lower(): col for col in columns}
    for token in candidates:
        for low_col, original in lowered.items():
            if token in low_col:
                return original
    return columns[0]


def _bootstrap() -> None:
    init_db()
    created = ensure_sample_files()
    if created:
        log_event(
            event=f"Archivos de ejemplo creados: {', '.join(created)}",
            status="SUCCESS",
            prompt_version=PROMPT_VERSION,
        )


def _render_sidebar() -> tuple[str, str]:
    st.sidebar.title("Configuración")
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password")
    st.sidebar.caption(f"prompt_version: {PROMPT_VERSION}")
    st.sidebar.markdown("---")
    st.sidebar.subheader("Mantenimiento")
    confirm_reset = st.sidebar.checkbox("Confirmo que deseo ejecutar Hard Reset")
    if st.sidebar.button("Hard Reset", use_container_width=True):
        if not confirm_reset:
            st.sidebar.error("Debes confirmar antes de ejecutar Hard Reset.")
        else:
            with st.spinner("Reiniciando base SQLite..."):
                hard_reset_db()
                log_event("Hard Reset ejecutado", status="SUCCESS", prompt_version=PROMPT_VERSION)
            st.sidebar.success("Base reiniciada correctamente.")
            st.rerun()

    return hotel_name, api_key


def _ingest_sample_data(hotel_name: str) -> tuple[int, int]:
    web_df = pd.read_csv(WEB_SAMPLE_PATH)
    survey_df = pd.read_csv(SURVEY_SAMPLE_PATH)

    web_records = map_web_reviews(
        web_df,
        mapping={
            "source_name": "Fuente",
            "date": "Fecha",
            "rating": "Calificación",
            "text": "Comentario",
        },
        hotel_name=hotel_name,
    )
    survey_records = map_surveys(
        survey_df,
        mapping={
            "source_name": "ID",
            "date": "Fecha",
            "nps": "NPS",
            "csat": "CSAT",
            "llegada": "Llegada",
            "ces": None,
            "text": "Comentario",
        },
        hotel_name=hotel_name,
    )
    ins_web, dup_web = insert_unified_feedback(web_records)
    ins_sur, dup_sur = insert_unified_feedback(survey_records)
    inserted = ins_web + ins_sur
    duplicated = dup_web + dup_sur
    return inserted, duplicated


def _tab_data_management(hotel_name: str) -> None:
    st.subheader("Gestión de datos")
    st.write(
        "Carga archivos CSV/Excel y mapea columnas manualmente para reseñas web y encuestas."
    )
    st.info(
        f"Archivos de ejemplo disponibles: `{WEB_SAMPLE_PATH}` y `{SURVEY_SAMPLE_PATH}`. "
        "Se generan solo si no existen."
    )

    if st.button("Cargar archivos de ejemplo en la base", use_container_width=True):
        with st.spinner("Insertando archivos de ejemplo..."):
            inserted, duplicated = _ingest_sample_data(hotel_name)
            log_event(
                f"Ingesta de muestras. insertados={inserted}, duplicados={duplicated}",
                status="SUCCESS",
                prompt_version=PROMPT_VERSION,
            )
        st.success(f"Carga completada. Insertados: {inserted} | Duplicados: {duplicated}")

    st.markdown("### Reseñas Web")
    web_file = st.file_uploader(
        "Subir archivo de reseñas (CSV/XLSX)",
        type=["csv", "xlsx", "xls"],
        key="web_upload",
    )
    if web_file is not None:
        try:
            web_df = load_table(web_file)
            st.dataframe(web_df.head(10), use_container_width=True)
            web_cols = web_df.columns.tolist()
            col_w1, col_w2 = st.columns(2)
            with col_w1:
                web_source_col = st.selectbox(
                    "Columna de fuente/plataforma",
                    options=web_cols,
                    index=web_cols.index(_guess_column(web_cols, ["fuente", "source", "plataforma"])),
                    key="web_source_col",
                )
                web_date_col = st.selectbox(
                    "Columna de fecha",
                    options=web_cols,
                    index=web_cols.index(_guess_column(web_cols, ["fecha", "date"])),
                    key="web_date_col",
                )
            with col_w2:
                web_rating_col = st.selectbox(
                    "Columna de calificación (1-5)",
                    options=web_cols,
                    index=web_cols.index(_guess_column(web_cols, ["calificación", "calificacion", "rating"])),
                    key="web_rating_col",
                )
                web_text_col = st.selectbox(
                    "Columna de comentario",
                    options=web_cols,
                    index=web_cols.index(_guess_column(web_cols, ["comentario", "texto", "review", "text"])),
                    key="web_text_col",
                )

            if st.button("Guardar reseñas web", key="btn_save_web"):
                with st.spinner("Normalizando e insertando reseñas web..."):
                    records = map_web_reviews(
                        web_df,
                        mapping={
                            "source_name": web_source_col,
                            "date": web_date_col,
                            "rating": web_rating_col,
                            "text": web_text_col,
                        },
                        hotel_name=hotel_name,
                    )
                    inserted, duplicated = insert_unified_feedback(records)
                    log_event(
                        f"Ingesta WEB manual. insertados={inserted}, duplicados={duplicated}",
                        status="SUCCESS",
                        prompt_version=PROMPT_VERSION,
                    )
                st.success(f"Reseñas procesadas. Insertados: {inserted} | Duplicados: {duplicated}")
        except Exception as exc:
            st.error(f"Error en archivo de reseñas: {exc}")

    st.markdown("### Encuestas Internas")
    survey_file = st.file_uploader(
        "Subir archivo de encuestas (CSV/XLSX)",
        type=["csv", "xlsx", "xls"],
        key="survey_upload",
    )
    if survey_file is not None:
        try:
            survey_df = load_table(survey_file)
            st.dataframe(survey_df.head(10), use_container_width=True)
            survey_cols = survey_df.columns.tolist()
            optional_cols = ["(No usar)"] + survey_cols
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                survey_source_col = st.selectbox(
                    "Columna identificador/fuente",
                    options=optional_cols,
                    index=optional_cols.index(
                        _guess_column(survey_cols, ["id", "fuente", "source"])
                        if survey_cols
                        else "(No usar)"
                    ),
                    key="survey_source_col",
                )
                survey_date_col = st.selectbox(
                    "Columna fecha",
                    options=survey_cols,
                    index=survey_cols.index(_guess_column(survey_cols, ["fecha", "date"])),
                    key="survey_date_col",
                )
                survey_text_col = st.selectbox(
                    "Columna comentario",
                    options=survey_cols,
                    index=survey_cols.index(_guess_column(survey_cols, ["comentario", "texto", "text"])),
                    key="survey_text_col",
                )
            with col_s2:
                survey_nps_col = st.selectbox(
                    "Columna NPS (0-10)",
                    options=survey_cols,
                    index=survey_cols.index(_guess_column(survey_cols, ["nps"])),
                    key="survey_nps_col",
                )
                survey_csat_col = st.selectbox(
                    "Columna CSAT (1-5)",
                    options=survey_cols,
                    index=survey_cols.index(_guess_column(survey_cols, ["csat"])),
                    key="survey_csat_col",
                )
                survey_llegada_col = st.selectbox(
                    "Columna Llegada (1-5)",
                    options=survey_cols,
                    index=survey_cols.index(_guess_column(survey_cols, ["llegada", "arrival"])),
                    key="survey_llegada_col",
                )
                survey_ces_col = st.selectbox(
                    "Columna CES (opcional)",
                    options=optional_cols,
                    index=0,
                    key="survey_ces_col",
                )

            if st.button("Guardar encuestas internas", key="btn_save_survey"):
                with st.spinner("Normalizando e insertando encuestas..."):
                    records = map_surveys(
                        survey_df,
                        mapping={
                            "source_name": None if survey_source_col == "(No usar)" else survey_source_col,
                            "date": survey_date_col,
                            "nps": survey_nps_col,
                            "csat": survey_csat_col,
                            "llegada": survey_llegada_col,
                            "ces": None if survey_ces_col == "(No usar)" else survey_ces_col,
                            "text": survey_text_col,
                        },
                        hotel_name=hotel_name,
                    )
                    inserted, duplicated = insert_unified_feedback(records)
                    log_event(
                        f"Ingesta SURVEY manual. insertados={inserted}, duplicados={duplicated}",
                        status="SUCCESS",
                        prompt_version=PROMPT_VERSION,
                    )
                st.success(f"Encuestas procesadas. Insertados: {inserted} | Duplicados: {duplicated}")
        except Exception as exc:
            st.error(f"Error en archivo de encuestas: {exc}")

    counts = get_record_counts()
    st.markdown("### Estado actual de la base")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total registros", counts["total"])
    c2.metric("Procesados OK", counts["processed"])
    c3.metric("Fallidos", counts["failed"])


def _tab_nlp(api_key: str) -> None:
    st.subheader("Procesamiento NLP")
    pending_df = get_pending_feedback()
    st.write(f"Registros pendientes: **{len(pending_df)}**")
    if not pending_df.empty:
        st.dataframe(pending_df.head(20), use_container_width=True)

    if st.button("Analizar TODOS los registros pendientes", type="primary"):
        if pending_df.empty:
            st.info("No hay registros pendientes.")
            return
        if not api_key:
            st.error("Ingresa la API Key de OpenAI en el sidebar.")
            return

        total_batches = math.ceil(len(pending_df) / 10)
        progress = st.progress(0)
        status_box = st.empty()
        total_success = 0
        total_failed = 0
        total_fallback = 0

        with st.spinner("Procesando lotes NLP de forma secuencial..."):
            for idx in range(total_batches):
                batch_df = pending_df.iloc[idx * 10 : (idx + 1) * 10].copy()
                t0 = time.perf_counter()
                batch_results, metrics = process_pending_dataframe(batch_df, api_key)
                # Persistencia inmediata por lote.
                save_processed_batch(batch_results)
                latency_ms = int((time.perf_counter() - t0) * 1000)

                status = "SUCCESS" if metrics["failed"] == 0 else "FAILED"
                log_event(
                    event=f"Batch NLP {idx + 1}/{total_batches}",
                    status=status,
                    latency_ms=latency_ms,
                    prompt_version=PROMPT_VERSION,
                )

                total_success += metrics["success"]
                total_failed += metrics["failed"]
                total_fallback += metrics["fallback"]
                progress.progress((idx + 1) / total_batches)
                status_box.write(
                    f"Lote {idx + 1}/{total_batches}: "
                    f"OK={metrics['success']} | FAILED={metrics['failed']} | fallback={metrics['fallback']}"
                )

        st.success(
            "Procesamiento completado. "
            f"Total OK={total_success}, FAILED={total_failed}, fallback={total_fallback}"
        )
        st.rerun()


def _tab_dashboard() -> None:
    st.subheader("Dashboard de inspección")
    df = get_unified_with_analysis()

    if df.empty:
        st.info("No hay datos cargados todavía.")
        return

    summary_df, raw_kpis = compute_kpi_summary(df)
    gap = build_gap_analysis(df)
    insights = build_automatic_insights(df)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Sat. Llegada SURVEY", f"{raw_kpis['SURVEY']['sat_llegada']:.1f}%")
    m2.metric("NPS SURVEY", f"{raw_kpis['SURVEY']['nps']:.1f}")
    m3.metric("CSAT SURVEY", f"{raw_kpis['SURVEY']['csat']:.1f}%")
    m4.metric("CES SURVEY", f"{raw_kpis['SURVEY']['ces']:.2f}")
    m5.metric("Inconsistencias", f"{raw_kpis['SURVEY']['tasa_inconsistencias']:.1f}%")

    st.markdown("### Tabla comparativa de KPIs (WEB vs SURVEY)")
    st.dataframe(summary_df, use_container_width=True)

    sent_df = sentiment_distribution(df)
    topic_df = topic_distribution(df)
    volume_df = temporal_volume(df)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Sentimiento por fuente")
        if sent_df.empty:
            st.warning("No hay datos de sentimiento disponibles.")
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

    with col2:
        st.markdown("#### Tópicos por fuente")
        if topic_df.empty:
            st.warning("No hay datos de tópicos disponibles.")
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

    st.markdown("#### Evolución temporal de volumen")
    if volume_df.empty:
        st.warning("No hay fechas válidas para mostrar evolución temporal.")
    else:
        fig_vol = px.line(
            volume_df,
            x="date",
            y="total",
            color="source_type",
            markers=True,
            template="plotly_white",
            labels={"date": "Fecha", "total": "Volumen", "source_type": "Fuente"},
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    st.markdown("### Insights automáticos")
    for line in insights:
        st.write(f"- {line}")

    st.markdown("### Gap Analysis")
    st.write(
        f"- Brecha sentimiento negativo (SURVEY - WEB): **{gap['gap_sentimiento_negativo']:.2f}** puntos"
    )
    st.write(
        f"- Brecha inconsistencias (SURVEY - WEB): **{gap['gap_inconsistencias']:.2f}** puntos"
    )
    st.write(f"- Tópico principal WEB: **{gap['topico_web']}**")
    st.write(f"- Tópico principal SURVEY: **{gap['topico_survey']}**")

    st.markdown("### Recomendaciones estratégicas")
    for idx, rec in enumerate(strategic_recommendations(df), start=1):
        st.write(f"{idx}. {rec}")

    st.markdown("### Logs de ejecución")
    st.dataframe(get_logs().head(200), use_container_width=True)


def _tab_export(hotel_name: str) -> None:
    st.subheader("Exportación")
    st.write("Genera un PDF profesional con resumen ejecutivo, análisis granular y recomendaciones.")
    output_pdf = Path("data/reporte_hotelero.pdf")

    if st.button("Generar informe PDF", type="primary"):
        df = get_unified_with_analysis()
        if df.empty:
            st.error("No hay datos para exportar. Carga y procesa registros primero.")
        else:
            with st.spinner("Construyendo PDF..."):
                generated_path = generate_pdf_report(output_pdf, hotel_name, df)
                log_event(
                    event=f"PDF generado: {generated_path}",
                    status="SUCCESS",
                    prompt_version=PROMPT_VERSION,
                )
            st.success(f"PDF generado en: {generated_path}")

    if output_pdf.exists():
        with output_pdf.open("rb") as file_obj:
            st.download_button(
                label="Descargar reporte PDF",
                data=file_obj.read(),
                file_name=output_pdf.name,
                mime="application/pdf",
                use_container_width=True,
            )


def main() -> None:
    _bootstrap()
    hotel_name, api_key = _render_sidebar()

    st.title("Plataforma Hotelera de Análisis NLP")
    st.caption("Ingesta + NLP + KPIs + Dashboard + PDF (interfaz 100% en español)")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1) Gestión de datos",
            "2) Procesamiento NLP",
            "3) Dashboard de inspección",
            "4) Exportación",
        ]
    )

    with tab1:
        _tab_data_management(hotel_name)
    with tab2:
        _tab_nlp(api_key)
    with tab3:
        _tab_dashboard()
    with tab4:
        _tab_export(hotel_name)


if __name__ == "__main__":
    main()
