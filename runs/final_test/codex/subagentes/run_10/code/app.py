"""Aplicacion principal Streamlit para analitica hotelera unificada."""

from __future__ import annotations

import time
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from hotel_analytics.config import DATA_DIR, DB_PATH, PROMPT_VERSION, ensure_determinism
from hotel_analytics.database import (
    get_pending_feedback,
    hard_reset,
    init_db,
    load_processed_dataframe,
    load_survey_metrics_dataframe,
    load_unified_dataframe,
    log_event,
)
from hotel_analytics.ingestion import (
    ingest_survey_dataframe,
    ingest_web_dataframe,
    read_uploaded_file,
)
from hotel_analytics.kpis import (
    build_analysis_dataset,
    build_automatic_insights,
    build_gap_analysis,
    compute_kpis_by_source,
    compute_sentiment_distribution,
    compute_topic_distribution,
    compute_volume_evolution,
)
from hotel_analytics.nlp import analyze_pending_feedback
from hotel_analytics.pdf_report import build_pdf_report
from hotel_analytics.sample_data import ensure_sample_files


WEB_REQUIRED_FIELDS: dict[str, str] = {
    "fuente": "Fuente",
    "fecha": "Fecha",
    "calificacion": "Calificacion",
    "comentario": "Comentario",
}
SURVEY_REQUIRED_FIELDS: dict[str, str] = {
    "id": "ID",
    "fecha": "Fecha",
    "nps": "NPS",
    "csat": "CSAT",
    "llegada": "Llegada",
    "comentario": "Comentario",
}


def app_bootstrap() -> dict[str, Path]:
    """Inicializa determinismo, base de datos y archivos de ejemplo."""
    ensure_determinism()
    init_db(DB_PATH)
    sample_files = ensure_sample_files(DATA_DIR)
    return sample_files


def log_event_console(
    event: str,
    status: str,
    latency_ms: int | None = None,
    db_path: str | None = None,
) -> None:
    """Registra un evento en SQL y consola."""
    db_value = db_path or DB_PATH
    log_event(event=event, status=status, latency_ms=latency_ms, db_path=db_value)
    print(
        (
            f"[LOG] event={event} status={status} latency_ms={latency_ms} "
            f"prompt_version={PROMPT_VERSION}"
        )
    )


def normalize_kpis_display(kpis_df: pd.DataFrame) -> pd.DataFrame:
    """Renombra columnas de KPIs para visualizacion en espanol."""
    if kpis_df.empty:
        return kpis_df

    shown = kpis_df.copy()
    shown["source_type"] = shown["source_type"].map(
        {"WEB": "WEB", "SURVEY": "ENCUESTAS"}
    ).fillna(shown["source_type"])
    return shown.rename(
        columns={
            "source_type": "Fuente",
            "total_registros": "Total registros",
            "sat_llegada_pct": "Sat. Llegada (%)",
            "nps": "NPS",
            "csat_pct": "CSAT (%)",
            "ces_promedio": "CES (promedio)",
            "inconsistencia_pct": "Inconsistencias (%)",
        }
    )


def render_sidebar() -> tuple[str, str]:
    """Renderiza la barra lateral y controla el Hard Reset."""
    st.sidebar.header("Configuracion")
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password")
    st.sidebar.caption(f"Prompt version: {PROMPT_VERSION}")

    if "confirm_hard_reset" not in st.session_state:
        st.session_state["confirm_hard_reset"] = False

    if st.sidebar.button("Hard Reset", type="secondary"):
        st.session_state["confirm_hard_reset"] = True

    if st.session_state["confirm_hard_reset"]:
        st.sidebar.warning("Confirmacion requerida: esta accion borra la base SQLite.")
        col_ok, col_cancel = st.sidebar.columns(2)
        with col_ok:
            if st.button("Confirmar Reset", key="btn_confirm_reset"):
                started = time.perf_counter()
                try:
                    hard_reset(DB_PATH)
                    latency = int((time.perf_counter() - started) * 1000)
                    log_event_console(
                        event="hard_reset",
                        status="SUCCESS",
                        latency_ms=latency,
                        db_path=DB_PATH,
                    )
                    st.sidebar.success("Base de datos reiniciada correctamente.")
                except Exception as error:  # pragma: no cover
                    latency = int((time.perf_counter() - started) * 1000)
                    log_event_console(
                        event="hard_reset",
                        status="ERROR",
                        latency_ms=latency,
                        db_path=DB_PATH,
                    )
                    st.sidebar.error(f"Error en Hard Reset: {error}")
                finally:
                    st.session_state["confirm_hard_reset"] = False
        with col_cancel:
            if st.button("Cancelar", key="btn_cancel_reset"):
                st.session_state["confirm_hard_reset"] = False

    return hotel_name, api_key


def default_mapping_for_columns(
    columns: list[str],
    required: dict[str, str],
) -> dict[str, str]:
    """Construye mapeo inicial por coincidencia flexible de nombres."""
    normalized = {normalize_token(str(col)): str(col) for col in columns}
    mapping: dict[str, str] = {}
    for key, label in required.items():
        selected = ""
        label_norm = normalize_token(label)
        key_norm = normalize_token(key)

        if label_norm in normalized:
            selected = normalized[label_norm]
        elif key_norm in normalized:
            selected = normalized[key_norm]
        elif key == "calificacion":
            fallback = "calificacion"
            if fallback in normalized:
                selected = normalized[fallback]

        mapping[key] = selected
    return mapping


def normalize_token(value: str) -> str:
    """Normaliza texto para comparaciones robustas de columnas."""
    raw = str(value).strip().lower()
    no_accents = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    return no_accents


def render_mapping_section(
    title: str,
    df: pd.DataFrame,
    prefix: str,
    required_fields: dict[str, str],
) -> dict[str, str]:
    """Dibuja selectboxes para mapeo manual de columnas."""
    st.markdown(f"**{title}**")
    if df.empty:
        st.info("No hay datos para mapear.")
        return {key: "" for key in required_fields}

    available_columns = list(df.columns)
    options = [""] + available_columns
    defaults = default_mapping_for_columns(available_columns, required_fields)

    mapping: dict[str, str] = {}
    for field_key, label in required_fields.items():
        default_col = defaults.get(field_key, "")
        default_idx = options.index(default_col) if default_col in options else 0
        mapping[field_key] = st.selectbox(
            f"{label} ({field_key})",
            options=options,
            index=default_idx,
            key=f"{prefix}_{field_key}",
        )
    return mapping


def mapping_complete(mapping: dict[str, str]) -> bool:
    """Indica si el mapeo requerido esta completo."""
    return all(str(value).strip() for value in mapping.values())


def render_samples_status(sample_paths: dict[str, Path]) -> None:
    """Muestra el estado de archivos de ejemplo."""
    st.subheader("Estado de archivos de ejemplo")
    rows: list[dict[str, str]] = []
    for key, path in sample_paths.items():
        rows.append(
            {
                "archivo": path.name,
                "ruta": str(path),
                "existe": "Si" if path.exists() else "No",
            }
        )
    status_df = pd.DataFrame(rows)
    st.dataframe(status_df, use_container_width=True, hide_index=True)


def ingest_sample_files(sample_paths: dict[str, Path]) -> None:
    """Ingesta los dos archivos de ejemplo con spinner y logs."""
    started = time.perf_counter()
    try:
        web_df = pd.read_csv(sample_paths["web_reviews_sample"])
        survey_df = pd.read_csv(sample_paths["internal_surveys_sample"])

        web_mapping = default_mapping_for_columns(list(web_df.columns), WEB_REQUIRED_FIELDS)
        survey_mapping = default_mapping_for_columns(
            list(survey_df.columns),
            SURVEY_REQUIRED_FIELDS,
        )

        web_result = ingest_web_dataframe(web_df, web_mapping, db_path=DB_PATH)
        survey_result = ingest_survey_dataframe(survey_df, survey_mapping, db_path=DB_PATH)
        latency = int((time.perf_counter() - started) * 1000)
        log_event_console("ingesta_samples", "SUCCESS", latency, db_path=DB_PATH)

        st.success("Ingesta de archivos de ejemplo completada.")
        st.write("Resultado WEB:", web_result)
        st.write("Resultado SURVEY:", survey_result)
    except Exception as error:  # pragma: no cover
        latency = int((time.perf_counter() - started) * 1000)
        log_event_console("ingesta_samples", "ERROR", latency, db_path=DB_PATH)
        st.error(f"Error en ingesta de muestras: {error}")


def render_data_management_tab(sample_paths: dict[str, Path]) -> None:
    """Tab de gestion de datos e ingesta manual."""
    st.header("Gestion de datos")
    render_samples_status(sample_paths)

    if st.button("Ingestar archivos de ejemplo"):
        with st.spinner("Ingestando archivos de ejemplo..."):
            ingest_sample_files(sample_paths)

    st.markdown("---")
    st.subheader("Carga manual de archivos")

    col_web, col_survey = st.columns(2)

    with col_web:
        st.markdown("### Resenas WEB")
        web_upload = st.file_uploader(
            "Subir archivo WEB (CSV o Excel)",
            type=["csv", "xlsx", "xls", "xlsm"],
            key="upload_web",
        )
        web_df = pd.DataFrame()
        if web_upload is not None:
            try:
                web_df = read_uploaded_file(web_upload)
                st.success("Archivo WEB cargado.")
                st.dataframe(web_df.head(10), use_container_width=True)
            except Exception as error:
                st.error(f"No se pudo leer el archivo WEB: {error}")
                web_df = pd.DataFrame()

        web_mapping = render_mapping_section(
            "Mapeo manual WEB",
            web_df,
            "web_map",
            WEB_REQUIRED_FIELDS,
        )
        if st.button("Ingestar WEB", key="btn_ingest_web"):
            if web_df.empty:
                st.warning("Primero carga un archivo WEB valido.")
            elif not mapping_complete(web_mapping):
                st.warning("Completa todas las columnas requeridas para WEB.")
            else:
                with st.spinner("Ingestando WEB..."):
                    started = time.perf_counter()
                    try:
                        result = ingest_web_dataframe(web_df, web_mapping, db_path=DB_PATH)
                        latency = int((time.perf_counter() - started) * 1000)
                        log_event_console("ingesta_web", "SUCCESS", latency, db_path=DB_PATH)
                        st.success("Ingesta WEB completada.")
                        st.write(result)
                    except Exception as error:
                        latency = int((time.perf_counter() - started) * 1000)
                        log_event_console("ingesta_web", "ERROR", latency, db_path=DB_PATH)
                        st.error(f"Error en ingesta WEB: {error}")

    with col_survey:
        st.markdown("### Encuestas SURVEY")
        survey_upload = st.file_uploader(
            "Subir archivo SURVEY (CSV o Excel)",
            type=["csv", "xlsx", "xls", "xlsm"],
            key="upload_survey",
        )
        survey_df = pd.DataFrame()
        if survey_upload is not None:
            try:
                survey_df = read_uploaded_file(survey_upload)
                st.success("Archivo SURVEY cargado.")
                st.dataframe(survey_df.head(10), use_container_width=True)
            except Exception as error:
                st.error(f"No se pudo leer el archivo SURVEY: {error}")
                survey_df = pd.DataFrame()

        survey_mapping = render_mapping_section(
            "Mapeo manual SURVEY",
            survey_df,
            "survey_map",
            SURVEY_REQUIRED_FIELDS,
        )
        if st.button("Ingestar SURVEY", key="btn_ingest_survey"):
            if survey_df.empty:
                st.warning("Primero carga un archivo SURVEY valido.")
            elif not mapping_complete(survey_mapping):
                st.warning("Completa todas las columnas requeridas para SURVEY.")
            else:
                with st.spinner("Ingestando SURVEY..."):
                    started = time.perf_counter()
                    try:
                        result = ingest_survey_dataframe(
                            survey_df,
                            survey_mapping,
                            db_path=DB_PATH,
                        )
                        latency = int((time.perf_counter() - started) * 1000)
                        log_event_console(
                            "ingesta_survey",
                            "SUCCESS",
                            latency,
                            db_path=DB_PATH,
                        )
                        st.success("Ingesta SURVEY completada.")
                        st.write(result)
                    except Exception as error:
                        latency = int((time.perf_counter() - started) * 1000)
                        log_event_console(
                            "ingesta_survey",
                            "ERROR",
                            latency,
                            db_path=DB_PATH,
                        )
                        st.error(f"Error en ingesta SURVEY: {error}")


def render_nlp_tab(api_key: str) -> None:
    """Tab para procesamiento NLP de todos los pendientes."""
    st.header("Procesamiento NLP")
    pending_rows = get_pending_feedback(db_path=DB_PATH)
    pending_count = len(pending_rows)
    st.metric("Registros pendientes", pending_count)

    if pending_count > 0:
        preview = pd.DataFrame(pending_rows).head(20)
        st.dataframe(preview, use_container_width=True)
    else:
        st.info("No hay pendientes por procesar.")

    if st.button("Analizar TODOS los pendientes", type="primary"):
        with st.spinner("Procesando NLP por lotes secuenciales..."):
            started = time.perf_counter()
            try:
                summary = analyze_pending_feedback(api_key=api_key, db_path=DB_PATH)
                latency = int((time.perf_counter() - started) * 1000)
                log_event_console("nlp_tab_run", "SUCCESS", latency, db_path=DB_PATH)
                st.success("Procesamiento NLP finalizado.")
                st.json(summary)
            except Exception as error:  # pragma: no cover
                latency = int((time.perf_counter() - started) * 1000)
                log_event_console("nlp_tab_run", "ERROR", latency, db_path=DB_PATH)
                st.error(f"Error durante el procesamiento NLP: {error}")


def build_dashboard_figures(
    sentiment_df: pd.DataFrame,
    topic_df: pd.DataFrame,
    volume_df: pd.DataFrame,
) -> tuple[Any, Any, Any]:
    """Construye figuras Plotly con plantilla white."""
    sentiment_fig = px.bar(
        sentiment_df,
        x="sentiment",
        y="conteo",
        color="source_type",
        barmode="group",
        title="Sentimientos por fuente",
        labels={
            "sentiment": "Sentimiento",
            "conteo": "Conteo",
            "source_type": "Fuente",
        },
        template="plotly_white",
    )
    topic_fig = px.bar(
        topic_df,
        x="topic",
        y="conteo",
        color="source_type",
        barmode="group",
        title="Topicos por fuente",
        labels={"topic": "Topico", "conteo": "Conteo", "source_type": "Fuente"},
        template="plotly_white",
    )
    volume_fig = px.line(
        volume_df,
        x="date",
        y="volumen",
        color="source_type",
        markers=True,
        title="Evolucion temporal de volumen",
        labels={"date": "Fecha", "volumen": "Volumen", "source_type": "Fuente"},
        template="plotly_white",
    )
    return sentiment_fig, topic_fig, volume_fig


def render_dashboard_tab() -> dict[str, Any]:
    """Tab de dashboard con KPIs, graficas e insights."""
    st.header("Dashboard de inspeccion")

    unified_df = load_unified_dataframe(db_path=DB_PATH)
    processed_df = load_processed_dataframe(db_path=DB_PATH)
    survey_metrics_df = load_survey_metrics_dataframe(db_path=DB_PATH)

    if unified_df.empty:
        st.info("No hay datos en la base. Primero realiza una ingesta.")
        empty_df = pd.DataFrame()
        return {
            "kpis_df": empty_df,
            "gap_df": empty_df,
            "sentiment_df": empty_df,
            "topic_df": empty_df,
            "insights": ["No hay datos suficientes para generar insights automaticos."],
        }

    dataset = build_analysis_dataset(unified_df, processed_df, survey_metrics_df)
    kpis_df = compute_kpis_by_source(dataset)
    sentiment_df = compute_sentiment_distribution(dataset)
    topic_df = compute_topic_distribution(dataset)
    volume_df = compute_volume_evolution(dataset)
    gap_df = build_gap_analysis(kpis_df)
    insights = build_automatic_insights(kpis_df, sentiment_df, topic_df)

    kpis_display = normalize_kpis_display(kpis_df)
    st.subheader("KPIs por fuente")
    st.dataframe(kpis_display, use_container_width=True, hide_index=True)

    if not kpis_df.empty:
        web_row = kpis_df[kpis_df["source_type"] == "WEB"]
        survey_row = kpis_df[kpis_df["source_type"] == "SURVEY"]

        col1, col2, col3 = st.columns(3)
        with col1:
            web_total = int(web_row["total_registros"].iloc[0]) if not web_row.empty else 0
            st.metric("Total WEB", web_total)
        with col2:
            survey_total = (
                int(survey_row["total_registros"].iloc[0]) if not survey_row.empty else 0
            )
            st.metric("Total SURVEY", survey_total)
        with col3:
            total_incons = pd.to_numeric(
                dataset["inconsistency_flag"], errors="coerce"
            ).fillna(0).sum()
            total_reg = len(dataset.index)
            incons_rate = (float(total_incons) / total_reg * 100.0) if total_reg else 0.0
            st.metric("Inconsistencias totales (%)", f"{incons_rate:.2f}%")

    st.subheader("Graficas")
    if sentiment_df.empty or topic_df.empty or volume_df.empty:
        st.warning("No hay suficiente informacion procesada para mostrar graficas completas.")
    else:
        sentiment_fig, topic_fig, volume_fig = build_dashboard_figures(
            sentiment_df,
            topic_df,
            volume_df,
        )
        st.plotly_chart(sentiment_fig, use_container_width=True)
        st.plotly_chart(topic_fig, use_container_width=True)
        st.plotly_chart(volume_fig, use_container_width=True)

    st.subheader("Gap analysis")
    st.dataframe(gap_df, use_container_width=True, hide_index=True)

    st.subheader("Insights automaticos")
    for insight in insights:
        st.write(f"- {insight}")

    return {
        "kpis_df": kpis_df,
        "gap_df": gap_df,
        "sentiment_df": sentiment_df,
        "topic_df": topic_df,
        "insights": insights,
    }


def render_export_tab(hotel_name: str, dashboard_payload: dict[str, Any]) -> None:
    """Tab de exportacion PDF."""
    st.header("Exportacion")
    st.write("Genera el informe final en PDF con analisis de brechas y recomendaciones.")

    output_path = Path(DATA_DIR) / "reporte_hotelero.pdf"
    kpis_df = dashboard_payload.get("kpis_df", pd.DataFrame())
    gap_df = dashboard_payload.get("gap_df", pd.DataFrame())
    sentiment_df = dashboard_payload.get("sentiment_df", pd.DataFrame())
    topic_df = dashboard_payload.get("topic_df", pd.DataFrame())
    insights = dashboard_payload.get("insights", [])

    if st.button("Generar PDF profesional", type="primary"):
        with st.spinner("Generando PDF..."):
            started = time.perf_counter()
            try:
                pdf_bytes = build_pdf_report(
                    hotel_name=hotel_name,
                    kpis_df=kpis_df,
                    gap_df=gap_df,
                    sentiment_df=sentiment_df,
                    topic_df=topic_df,
                    insights=insights,
                    output_path=str(output_path),
                )
                st.session_state["pdf_bytes"] = pdf_bytes
                latency = int((time.perf_counter() - started) * 1000)
                log_event_console("export_pdf", "SUCCESS", latency, db_path=DB_PATH)
                st.success(f"PDF generado en: {output_path}")
            except Exception as error:  # pragma: no cover
                latency = int((time.perf_counter() - started) * 1000)
                log_event_console("export_pdf", "ERROR", latency, db_path=DB_PATH)
                st.error(f"Error al generar PDF: {error}")

    if "pdf_bytes" in st.session_state:
        st.download_button(
            label="Descargar reporte_hotelero.pdf",
            data=st.session_state["pdf_bytes"],
            file_name="reporte_hotelero.pdf",
            mime="application/pdf",
        )


def main() -> None:
    """Punto de entrada principal de Streamlit."""
    st.set_page_config(
        page_title="Analitica Hotelera",
        page_icon=":bar_chart:",
        layout="wide",
    )
    sample_paths = app_bootstrap()
    hotel_name, api_key = render_sidebar()

    st.title("Analitica Hotelera Unificada")
    st.caption(
        "Aplicacion monolitica Streamlit para resenas WEB y encuestas internas (100% en espanol)."
    )
    st.caption(f"Prompt version activo: {PROMPT_VERSION}")

    tab_data, tab_nlp, tab_dashboard, tab_export = st.tabs(
        [
            "Gestion de datos",
            "Procesamiento NLP",
            "Dashboard de inspeccion",
            "Exportacion",
        ]
    )

    with tab_data:
        render_data_management_tab(sample_paths)
    with tab_nlp:
        render_nlp_tab(api_key)
    with tab_dashboard:
        dashboard_payload = render_dashboard_tab()
    with tab_export:
        render_export_tab(hotel_name, dashboard_payload)


if __name__ == "__main__":
    main()
