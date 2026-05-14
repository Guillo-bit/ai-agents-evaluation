from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import PROMPT_VERSION, SURVEY_SAMPLE_PATH, WEB_SAMPLE_PATH, set_global_determinism
from db import (
    get_connection,
    get_full_dataset,
    hard_reset,
    init_db,
    insert_unified_feedback,
    log_event,
)
from ingestion import prepare_survey_records, prepare_web_records, read_table
from insights import build_automatic_insights, build_recommendations
from kpi_engine import (
    calculate_business_kpis,
    comparative_summary,
    gap_analysis,
    rows_to_dataframe,
    sentiment_distribution,
    temporal_volume,
    topic_distribution,
)
from nlp_processor import process_pending_records
from pdf_report import generate_pdf_report
from sample_data import ensure_sample_files


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOGGER = logging.getLogger("hotel_analytics")


def get_db() -> object:
    if "db_conn" not in st.session_state:
        conn = get_connection()
        init_db(conn)
        st.session_state["db_conn"] = conn
    return st.session_state["db_conn"]


def auto_mapping_web(columns: list[str]) -> dict[str, str]:
    by_lower = {c.lower(): c for c in columns}
    return {
        "source_name": by_lower.get("fuente", columns[0]),
        "date": by_lower.get("fecha", columns[0]),
        "rating": by_lower.get("calificación (1-5)", by_lower.get("calificacion (1-5)", columns[0])),
        "text": by_lower.get("comentario", columns[0]),
    }


def auto_mapping_survey(columns: list[str]) -> dict[str, str]:
    by_lower = {c.lower(): c for c in columns}
    return {
        "source_name": by_lower.get("id", columns[0]),
        "date": by_lower.get("fecha", columns[0]),
        "text": by_lower.get("comentario", columns[0]),
        "nps": by_lower.get("nps (0-10)", columns[0]),
        "csat": by_lower.get("csat (1-5)", columns[0]),
        "arrival": by_lower.get("llegada (1-5)", columns[0]),
        "ces": by_lower.get("ces (1-5)", columns[0]),
    }


def render_mapping_controls(
    title: str,
    columns: list[str],
    default_mapping: dict[str, str],
    keys_prefix: str,
) -> dict[str, str]:
    st.markdown(f"**{title}**")
    selected = {}
    for field, label in [
        ("source_name", "Columna de fuente/ID"),
        ("date", "Columna de fecha"),
        ("rating", "Columna de rating"),
        ("text", "Columna de comentario"),
    ]:
        if field not in default_mapping:
            continue
        options = columns
        default_index = options.index(default_mapping[field]) if default_mapping[field] in options else 0
        selected[field] = st.selectbox(
            label,
            options=options,
            index=default_index,
            key=f"{keys_prefix}_{field}",
        )
    return selected


def render_survey_mapping_controls(columns: list[str], default_mapping: dict[str, str]) -> dict[str, str]:
    st.markdown("**Mapeo manual para Encuestas**")
    selected = {}
    selected["source_name"] = st.selectbox(
        "Columna de ID de encuesta",
        options=columns,
        index=columns.index(default_mapping["source_name"]) if default_mapping["source_name"] in columns else 0,
        key="survey_source_name",
    )
    selected["date"] = st.selectbox(
        "Columna de fecha",
        options=columns,
        index=columns.index(default_mapping["date"]) if default_mapping["date"] in columns else 0,
        key="survey_date",
    )
    selected["text"] = st.selectbox(
        "Columna de comentario",
        options=columns,
        index=columns.index(default_mapping["text"]) if default_mapping["text"] in columns else 0,
        key="survey_text",
    )
    selected["nps"] = st.selectbox(
        "Columna NPS (0-10)",
        options=["(Sin columna)"] + columns,
        index=(["(Sin columna)"] + columns).index(default_mapping["nps"]) if default_mapping["nps"] in columns else 0,
        key="survey_nps",
    )
    selected["csat"] = st.selectbox(
        "Columna CSAT (1-5)",
        options=["(Sin columna)"] + columns,
        index=(["(Sin columna)"] + columns).index(default_mapping["csat"]) if default_mapping["csat"] in columns else 0,
        key="survey_csat",
    )
    selected["arrival"] = st.selectbox(
        "Columna Llegada (1-5)",
        options=["(Sin columna)"] + columns,
        index=(["(Sin columna)"] + columns).index(default_mapping["arrival"])
        if default_mapping["arrival"] in columns
        else 0,
        key="survey_arrival",
    )
    selected["ces"] = st.selectbox(
        "Columna CES (1-5)",
        options=["(Sin columna)"] + columns,
        index=(["(Sin columna)"] + columns).index(default_mapping["ces"]) if default_mapping["ces"] in columns else 0,
        key="survey_ces",
    )

    for k in ("nps", "csat", "arrival", "ces"):
        if selected[k] == "(Sin columna)":
            selected[k] = ""
    return selected


def main() -> None:
    st.set_page_config(page_title="Inteligencia Hotelera", page_icon="H", layout="wide")
    set_global_determinism()
    ensure_sample_files()

    conn = get_db()
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password")
    st.sidebar.markdown("---")
    st.sidebar.caption(f"prompt_version: {PROMPT_VERSION}")
    confirm_reset = st.sidebar.checkbox("Confirmo borrar la base SQLite", value=False)
    if st.sidebar.button("Hard Reset", type="primary"):
        if confirm_reset:
            with st.spinner("Reiniciando base de datos..."):
                hard_reset(conn)
                log_event(conn, "hard_reset", "SUCCESS", PROMPT_VERSION, latency_ms=0)
            st.sidebar.success("Base reiniciada correctamente.")
            st.rerun()
        else:
            st.sidebar.error("Debes confirmar el Hard Reset para continuar.")

    st.title("Plataforma de Analítica Hotelera")
    st.caption("Ingesta unificada de reseñas y encuestas, análisis NLP y reporte ejecutivo en PDF.")

    tab_data, tab_nlp, tab_dashboard, tab_export = st.tabs(
        ["1) Gestión de datos", "2) Procesamiento NLP", "3) Dashboard de inspección", "4) Exportación"]
    )

    with tab_data:
        st.subheader("Carga y mapeo manual de fuentes")
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("### Reseñas Web")
            web_file = st.file_uploader("Subir archivo WEB (CSV/XLSX)", type=["csv", "xlsx", "xls"], key="web_file")
            if web_file is not None:
                st.session_state["web_df_cache"] = read_table(web_file)
            if st.button("Usar muestra WEB", key="use_web_sample"):
                st.session_state["web_df_cache"] = pd.read_csv(WEB_SAMPLE_PATH)
            web_df = st.session_state.get("web_df_cache")

            if web_df is not None and not web_df.empty:
                st.dataframe(web_df.head(10), use_container_width=True)
                web_defaults = auto_mapping_web(web_df.columns.tolist())
                web_mapping = render_mapping_controls(
                    "Mapeo manual para Reseñas Web",
                    web_df.columns.tolist(),
                    web_defaults,
                    "web_map",
                )
                if st.button("Ingerir Reseñas Web", key="ingest_web"):
                    with st.spinner("Insertando reseñas web en SQLite..."):
                        records = prepare_web_records(web_df, web_mapping, hotel_name)
                        inserted = insert_unified_feedback(conn, records)
                        log_event(conn, "ingesta_web", "SUCCESS", PROMPT_VERSION, latency_ms=0)
                    st.success(f"Reseñas procesadas: {len(records)} | Insertadas nuevas: {inserted}")
                    LOGGER.info("Ingesta WEB completada. total=%s inserted=%s", len(records), inserted)

        with col_b:
            st.markdown("### Encuestas Internas")
            survey_file = st.file_uploader(
                "Subir archivo SURVEY (CSV/XLSX)", type=["csv", "xlsx", "xls"], key="survey_file"
            )
            if survey_file is not None:
                st.session_state["survey_df_cache"] = read_table(survey_file)
            if st.button("Usar muestra SURVEY", key="use_survey_sample"):
                st.session_state["survey_df_cache"] = pd.read_csv(SURVEY_SAMPLE_PATH)
            survey_df = st.session_state.get("survey_df_cache")

            if survey_df is not None and not survey_df.empty:
                st.dataframe(survey_df.head(10), use_container_width=True)
                survey_defaults = auto_mapping_survey(survey_df.columns.tolist())
                survey_mapping = render_survey_mapping_controls(survey_df.columns.tolist(), survey_defaults)
                if st.button("Ingerir Encuestas", key="ingest_survey"):
                    with st.spinner("Insertando encuestas en SQLite..."):
                        records = prepare_survey_records(survey_df, survey_mapping, hotel_name)
                        inserted = insert_unified_feedback(conn, records)
                        log_event(conn, "ingesta_survey", "SUCCESS", PROMPT_VERSION, latency_ms=0)
                    st.success(f"Encuestas procesadas: {len(records)} | Insertadas nuevas: {inserted}")
                    LOGGER.info("Ingesta SURVEY completada. total=%s inserted=%s", len(records), inserted)

        st.markdown("---")
        if st.button("Cargar ambos archivos de ejemplo", key="ingest_both_samples"):
            with st.spinner("Cargando muestras WEB + SURVEY en SQLite..."):
                web_df = pd.read_csv(WEB_SAMPLE_PATH)
                survey_df = pd.read_csv(SURVEY_SAMPLE_PATH)
                web_inserted = insert_unified_feedback(conn, prepare_web_records(web_df, auto_mapping_web(web_df.columns.tolist()), hotel_name))
                survey_inserted = insert_unified_feedback(
                    conn,
                    prepare_survey_records(survey_df, auto_mapping_survey(survey_df.columns.tolist()), hotel_name),
                )
                log_event(conn, "ingesta_muestras", "SUCCESS", PROMPT_VERSION, latency_ms=0)
            st.success(f"Insertadas nuevas desde muestras: WEB={web_inserted}, SURVEY={survey_inserted}")

        current_df = rows_to_dataframe(get_full_dataset(conn))
        st.caption(f"Registros totales en `unified_feedback`: {len(current_df)}")
        if not current_df.empty:
            st.dataframe(current_df.head(20), use_container_width=True)

    with tab_nlp:
        st.subheader("Análisis NLP de pendientes")
        data_df = rows_to_dataframe(get_full_dataset(conn))
        pending_count = int(((data_df["status"] != "SUCCESS") | (data_df["status"].isna())).sum()) if not data_df.empty else 0
        st.write(f"Registros pendientes de análisis: **{pending_count}**")

        if st.button("Analizar TODOS los registros pendientes", key="run_nlp_all"):
            with st.spinner("Procesando NLP por lotes secuenciales de 10..."):
                stats = process_pending_records(conn, api_key=api_key, prompt_version=PROMPT_VERSION)
            st.success(
                f"Finalizado. Total pendientes: {stats.total} | "
                f"Éxitos: {stats.success} | Fallidos: {stats.failed} | Fallback local: {stats.fallback}"
            )
            LOGGER.info("NLP finalizado: %s", stats)

        st.info(
            "Configuración activa: modelo gpt-4o-mini, temperature=0, top_p=1, "
            "batches de 10, máximo 500 caracteres por registro."
        )

    with tab_dashboard:
        st.subheader("KPIs y gráficas interactivas")
        df = rows_to_dataframe(get_full_dataset(conn))
        kpis = calculate_business_kpis(df)
        comp_df = comparative_summary(df)
        gap_df = gap_analysis(df)
        insights = build_automatic_insights(df, kpis, gap_df)

        metric_cols = st.columns(5)
        metric_cols[0].metric("Sat. Llegada (%)", _display_num(kpis.get("sat_llegada")))
        metric_cols[1].metric("NPS", _display_num(kpis.get("nps")))
        metric_cols[2].metric("CSAT (%)", _display_num(kpis.get("csat")))
        metric_cols[3].metric("CES", _display_num(kpis.get("ces")))
        metric_cols[4].metric("Inconsistencias (%)", _display_num(kpis.get("inconsistencias")))

        st.markdown("### Comparativa WEB vs SURVEY")
        st.dataframe(comp_df, use_container_width=True)

        senti_df = sentiment_distribution(df)
        if not senti_df.empty:
            fig_sent = px.bar(
                senti_df,
                x="sentiment",
                y="conteo",
                color="source_type",
                barmode="group",
                template="plotly_white",
                title="Distribución de sentimiento por fuente",
            )
            st.plotly_chart(fig_sent, use_container_width=True)

        top_df = topic_distribution(df)
        if not top_df.empty:
            fig_topic = px.bar(
                top_df,
                x="topic",
                y="conteo",
                color="source_type",
                barmode="group",
                template="plotly_white",
                title="Distribución de tópicos por fuente",
            )
            st.plotly_chart(fig_topic, use_container_width=True)

        time_df = temporal_volume(df)
        if not time_df.empty:
            fig_time = px.line(
                time_df,
                x="date",
                y="conteo",
                color="source_type",
                markers=True,
                template="plotly_white",
                title="Evolución temporal del volumen de feedback",
            )
            st.plotly_chart(fig_time, use_container_width=True)

        st.markdown("### Insights automáticos")
        for insight in insights:
            st.write(f"- {insight}")

        st.markdown("### Gap Analysis")
        st.dataframe(gap_df, use_container_width=True)

    with tab_export:
        st.subheader("Generación de informe PDF")
        df = rows_to_dataframe(get_full_dataset(conn))
        if df.empty:
            st.warning("No hay datos para exportar.")
        else:
            kpis = calculate_business_kpis(df)
            comp_df = comparative_summary(df)
            gap_df = gap_analysis(df)
            insights = build_automatic_insights(df, kpis, gap_df)
            recommendations = build_recommendations(gap_df, kpis)

            if st.button("Generar PDF profesional"):
                with st.spinner("Construyendo informe PDF..."):
                    pdf_bytes = generate_pdf_report(
                        hotel_name=hotel_name,
                        df=df,
                        kpis=kpis,
                        comparative_df=comp_df,
                        gap_df=gap_df,
                        insights=insights,
                        recommendations=recommendations,
                    )
                    out_dir = Path("data")
                    out_dir.mkdir(exist_ok=True)
                    out_path = out_dir / "reporte_hotelero.pdf"
                    out_path.write_bytes(pdf_bytes)
                    log_event(conn, "pdf_export", "SUCCESS", PROMPT_VERSION, latency_ms=0)
                st.success("PDF generado correctamente.")
                st.download_button(
                    "Descargar PDF",
                    data=pdf_bytes,
                    file_name="reporte_hotelero.pdf",
                    mime="application/pdf",
                )
                st.caption(f"También guardado localmente en: {out_path}")


def _display_num(value: float | None) -> str:
    if value is None:
        return "-"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "-"
    if pd.isna(value):
        return "-"
    return f"{value:.2f}"


if __name__ == "__main__":
    main()
