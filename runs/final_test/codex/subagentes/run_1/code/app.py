from __future__ import annotations

import logging
import re
import time
import unicodedata
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from hotel_app.analytics import (
    build_analysis_dataframe,
    build_gap_analysis,
    compute_global_kpis,
    compute_kpis_by_source,
    generate_automatic_insights,
    temporal_volume,
)
from hotel_app.config import (
    DATA_DIR,
    DB_PATH,
    PROMPT_VERSION,
    SURVEY_SAMPLE_PATH,
    WEB_SAMPLE_PATH,
)
from hotel_app.db import get_pending_nlp, hard_reset, init_db, log_event
from hotel_app.ingestion import (
    ingest_survey_data,
    ingest_web_data,
    normalize_surveys,
    normalize_web_reviews,
    read_tabular_file,
)
from hotel_app.nlp import process_all_pending
from hotel_app.reporting import build_pdf_report
from hotel_app.sample_data import ensure_data_dir, ensure_sample_files


LOGGER = logging.getLogger("hotel_streamlit_app")

WEB_MAPPING_ALIASES: dict[str, list[str]] = {
    "source": ["source", "fuente", "canal", "origen", "plataforma"],
    "author": ["author", "autor", "usuario", "cliente", "nombre"],
    "date": ["date", "fecha", "created_at", "created", "dia"],
    "rating": ["rating", "calificacion", "calificación", "score", "stars", "nota"],
    "text": ["text", "comentario", "review", "opinion", "opinión", "mensaje"],
}

SURVEY_MAPPING_ALIASES: dict[str, list[str]] = {
    "id": ["id", "encuesta_id", "survey_id", "codigo", "código", "folio"],
    "date": ["date", "fecha", "created_at", "created", "dia"],
    "nps": ["nps", "net_promoter_score"],
    "csat": ["csat", "satisfaccion", "satisfacción", "satisfaction"],
    "arrival": ["arrival", "llegada", "checkin", "check_in"],
    "text": ["text", "comentario", "opinion", "opinión", "mensaje", "feedback"],
}

WEB_MAPPING_LABELS: dict[str, str] = {
    "source": "Columna de fuente (canal/origen)",
    "author": "Columna de autor (usuario/cliente)",
    "date": "Columna de fecha",
    "rating": "Columna de calificación",
    "text": "Columna de comentario",
}

SURVEY_MAPPING_LABELS: dict[str, str] = {
    "id": "Columna de identificador",
    "date": "Columna de fecha",
    "nps": "Columna de NPS",
    "csat": "Columna de CSAT",
    "arrival": "Columna de satisfacción de llegada",
    "text": "Columna de comentario",
}


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    LOGGER.setLevel(logging.INFO)


def _normalize_text(value: Any) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or "").strip().lower())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def _suggest_column(columns: list[str], aliases: list[str]) -> str | None:
    if not columns:
        return None

    normalized_columns = [_normalize_text(column) for column in columns]
    for alias in aliases:
        alias_normalized = _normalize_text(alias)
        for index, column_normalized in enumerate(normalized_columns):
            if column_normalized == alias_normalized:
                return columns[index]
        for index, column_normalized in enumerate(normalized_columns):
            if alias_normalized in column_normalized:
                return columns[index]
    return None


def _build_default_mapping(
    columns: list[str],
    aliases_by_key: dict[str, list[str]],
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    missing: list[str] = []

    for key, aliases in aliases_by_key.items():
        suggestion = _suggest_column(columns, aliases)
        if suggestion is None:
            missing.append(key)
            continue
        mapping[key] = suggestion

    if missing:
        raise ValueError(
            "No se pudo inferir mapeo automático para: " + ", ".join(sorted(missing))
        )
    return mapping


def _load_tabular(uploaded_file: Any) -> tuple[pd.DataFrame | None, str | None]:
    if uploaded_file is None:
        return None, None
    try:
        dataframe = read_tabular_file(uploaded_file)
    except Exception as exc:
        return None, f"No se pudo leer el archivo: {exc}"

    if not isinstance(dataframe, pd.DataFrame):
        return None, "El archivo no se pudo interpretar como tabla."

    dataframe = dataframe.copy()
    dataframe.columns = [str(column) for column in dataframe.columns]
    return dataframe, None


def _register_event(
    *,
    event: str,
    started_at: float,
    status: str,
    prompt_version: str | None = PROMPT_VERSION,
) -> None:
    latency_ms = int((time.perf_counter() - started_at) * 1000)
    LOGGER.info(
        "event=%s status=%s latency_ms=%s prompt_version=%s",
        event,
        status,
        latency_ms,
        prompt_version,
    )
    try:
        log_event(
            DB_PATH,
            event=event,
            latency_ms=latency_ms,
            status=status,
            prompt_version=prompt_version,
        )
    except Exception:
        LOGGER.exception("No se pudo registrar el evento '%s' en SQLite.", event)


def _initialize_runtime_once() -> None:
    if st.session_state.get("_runtime_initialized", False):
        return

    started_at = time.perf_counter()
    status = "SUCCESS"
    error_message = ""
    try:
        ensure_data_dir(DATA_DIR)
        ensure_sample_files(WEB_SAMPLE_PATH, SURVEY_SAMPLE_PATH)
        init_db(DB_PATH)
    except Exception as exc:
        status = "ERROR"
        error_message = str(exc)
        LOGGER.exception("Fallo durante la inicialización.")
    finally:
        _register_event(event="init", started_at=started_at, status=status)
        st.session_state["_runtime_initialized"] = True
        st.session_state["_runtime_init_status"] = status
        st.session_state["_runtime_init_error"] = error_message


def _render_mapping_selectors(
    *,
    dataframe: pd.DataFrame,
    aliases_by_key: dict[str, list[str]],
    labels_by_key: dict[str, str],
    prefix: str,
) -> dict[str, str]:
    columns = [str(column) for column in dataframe.columns]
    mapping: dict[str, str] = {}
    for key in aliases_by_key:
        suggestion = _suggest_column(columns, aliases_by_key[key])
        default_index = 0
        if suggestion in columns:
            default_index = columns.index(suggestion)
        mapping[key] = st.selectbox(
            labels_by_key[key],
            options=columns,
            index=default_index,
            key=f"{prefix}_map_{key}",
        )
    return mapping


def _build_sentiment_by_source_chart(df: pd.DataFrame) -> Any:
    if df.empty:
        return None
    working = df.copy()
    if "source_type" not in working.columns or "sentiment" not in working.columns:
        return None
    working["source_type"] = working["source_type"].astype("string").fillna("DESCONOCIDO")
    working["sentiment"] = (
        working["sentiment"].astype("string").fillna("Sin clasificar").replace("", "Sin clasificar")
    )
    grouped = (
        working.groupby(["source_type", "sentiment"], as_index=False)
        .size()
        .rename(columns={"size": "conteo"})
    )
    if grouped.empty:
        return None
    figure = px.bar(
        grouped,
        x="source_type",
        y="conteo",
        color="sentiment",
        barmode="group",
        template="plotly_white",
        labels={
            "source_type": "Fuente",
            "conteo": "Volumen",
            "sentiment": "Sentimiento",
        },
        title="Sentimiento por fuente",
    )
    return figure


def _build_topic_by_source_chart(df: pd.DataFrame) -> Any:
    if df.empty:
        return None
    working = df.copy()
    if "source_type" not in working.columns or "topic" not in working.columns:
        return None
    working["source_type"] = working["source_type"].astype("string").fillna("DESCONOCIDO")
    working["topic"] = working["topic"].astype("string").fillna("Sin clasificar").replace("", "Sin clasificar")
    grouped = (
        working.groupby(["source_type", "topic"], as_index=False)
        .size()
        .rename(columns={"size": "conteo"})
    )
    if grouped.empty:
        return None
    figure = px.bar(
        grouped,
        x="source_type",
        y="conteo",
        color="topic",
        barmode="group",
        template="plotly_white",
        labels={
            "source_type": "Fuente",
            "conteo": "Volumen",
            "topic": "Tópico",
        },
        title="Tópicos por fuente",
    )
    return figure


def _build_temporal_volume_chart(df: pd.DataFrame) -> Any:
    temporal_df = temporal_volume(df)
    if temporal_df.empty:
        return None
    figure = px.line(
        temporal_df,
        x="date",
        y="volume",
        color="source_type",
        markers=True,
        template="plotly_white",
        labels={
            "date": "Fecha",
            "volume": "Volumen",
            "source_type": "Fuente",
        },
        title="Evolución temporal de volumen",
    )
    return figure


def _load_analysis_bundle() -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame, dict[str, Any], str]:
    analysis_df = build_analysis_dataframe(DB_PATH)
    global_kpis = compute_global_kpis(analysis_df)
    kpis_by_source = compute_kpis_by_source(analysis_df)
    gap_analysis = build_gap_analysis(analysis_df)
    insights = generate_automatic_insights(analysis_df, kpis_by_source, gap_analysis)
    return analysis_df, global_kpis, kpis_by_source, gap_analysis, insights


def main() -> None:
    _configure_logging()
    st.set_page_config(
        page_title="Analítica Hotelera",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _initialize_runtime_once()

    st.title("Plataforma de Analítica Hotelera")
    st.caption(
        "Flujo completo de ingesta, procesamiento NLP, inspección analítica y exportación ejecutiva."
    )

    init_status = st.session_state.get("_runtime_init_status")
    init_error = st.session_state.get("_runtime_init_error")
    if init_status == "ERROR":
        st.error(
            "Hubo un problema durante la inicialización del sistema. "
            f"Detalle: {init_error or 'Error no especificado'}"
        )

    with st.sidebar:
        st.header("Configuración")
        hotel_name = st.text_input(
            "Nombre del Hotel",
            value=st.session_state.get("hotel_name", "Hotel Sin Nombre"),
            key="hotel_name",
        )
        api_key = st.text_input(
            "API Key de OpenAI",
            type="password",
            value=st.session_state.get("api_key", ""),
            key="api_key",
        )

        st.markdown("---")
        st.subheader("Hard Reset")
        confirm_reset = st.checkbox(
            "Confirmo que deseo borrar y reconstruir la base de datos.",
            key="confirm_hard_reset",
        )
        if st.button("Hard Reset", use_container_width=True):
            if not confirm_reset:
                st.warning("Debes confirmar antes de ejecutar el reinicio total.")
            else:
                started_at = time.perf_counter()
                status = "SUCCESS"
                try:
                    with st.spinner("Reiniciando base de datos y recreando archivos base..."):
                        hard_reset(DB_PATH)
                        ensure_data_dir(DATA_DIR)
                        ensure_sample_files(WEB_SAMPLE_PATH, SURVEY_SAMPLE_PATH)
                        st.session_state.pop("generated_pdf_bytes", None)
                        st.session_state.pop("generated_pdf_name", None)
                    st.success("Reinicio total ejecutado correctamente.")
                    st.session_state["confirm_hard_reset"] = False
                except Exception as exc:
                    status = "ERROR"
                    st.error(f"No se pudo ejecutar el reinicio total: {exc}")
                    LOGGER.exception("Reinicio total falló.")
                finally:
                    _register_event(event="hard reset", started_at=started_at, status=status)

    tab_data, tab_nlp, tab_dashboard, tab_export = st.tabs(
        [
            "Gestión de datos",
            "Procesamiento NLP",
            "Dashboard de inspección",
            "Exportación",
        ]
    )

    with tab_data:
        st.subheader("Carga de Reseñas WEB")
        web_file = st.file_uploader(
            "Sube archivo WEB (CSV, XLSX o XLS)",
            type=["csv", "xlsx", "xls"],
            key="web_uploader",
        )
        web_df, web_error = _load_tabular(web_file)
        if web_error:
            st.error(web_error)
        elif web_df is not None:
            st.write(f"Registros leídos (WEB): {len(web_df)}")
            st.dataframe(web_df.head(20), use_container_width=True)
            if web_df.empty:
                st.warning("El archivo WEB está vacío.")
            else:
                web_mapping = _render_mapping_selectors(
                    dataframe=web_df,
                    aliases_by_key=WEB_MAPPING_ALIASES,
                    labels_by_key=WEB_MAPPING_LABELS,
                    prefix="web",
                )
                if st.button("Ingestar Reseñas WEB", key="btn_ingest_web"):
                    started_at = time.perf_counter()
                    status = "SUCCESS"
                    try:
                        with st.spinner("Ingestando y normalizando reseñas web..."):
                            normalized = normalize_web_reviews(web_df, web_mapping)
                            inserted = ingest_web_data(DB_PATH, normalized)
                        st.success(
                            f"WEB procesado: {len(normalized)} normalizados, {inserted} insertados."
                        )
                    except Exception as exc:
                        status = "ERROR"
                        st.error(f"Falló la ingesta WEB: {exc}")
                        LOGGER.exception("Error en ingesta WEB.")
                    finally:
                        _register_event(
                            event="ingest web",
                            started_at=started_at,
                            status=status,
                        )
        else:
            st.info("Sube un archivo WEB para habilitar preview y mapeo manual.")

        st.markdown("---")
        st.subheader("Carga de Encuestas Internas")
        survey_file = st.file_uploader(
            "Sube archivo de encuestas internas (CSV, XLSX o XLS)",
            type=["csv", "xlsx", "xls"],
            key="survey_uploader",
        )
        survey_df, survey_error = _load_tabular(survey_file)
        if survey_error:
            st.error(survey_error)
        elif survey_df is not None:
            st.write(f"Registros leídos (encuestas internas): {len(survey_df)}")
            st.dataframe(survey_df.head(20), use_container_width=True)
            if survey_df.empty:
                st.warning("El archivo de encuestas internas está vacío.")
            else:
                survey_mapping = _render_mapping_selectors(
                    dataframe=survey_df,
                    aliases_by_key=SURVEY_MAPPING_ALIASES,
                    labels_by_key=SURVEY_MAPPING_LABELS,
                    prefix="survey",
                )
                if st.button("Ingestar encuestas internas", key="btn_ingest_survey"):
                    started_at = time.perf_counter()
                    status = "SUCCESS"
                    try:
                        with st.spinner("Ingestando y normalizando encuestas internas..."):
                            normalized_feedback, normalized_metrics = normalize_surveys(
                                survey_df, survey_mapping
                            )
                            inserted = ingest_survey_data(
                                DB_PATH,
                                normalized_feedback,
                                normalized_metrics,
                            )
                        st.success(
                            "Encuestas internas procesadas: "
                            f"{len(normalized_feedback)} comentarios normalizados, "
                            f"{len(normalized_metrics)} métricas normalizadas, "
                            f"{inserted} insertados en comentarios."
                        )
                    except Exception as exc:
                        status = "ERROR"
                        st.error(f"Falló la ingesta de encuestas internas: {exc}")
                        LOGGER.exception("Error en ingesta de encuestas internas.")
                    finally:
                        _register_event(
                            event="ingest survey",
                            started_at=started_at,
                            status=status,
                        )
        else:
            st.info("Sube un archivo de encuestas internas para habilitar vista previa y mapeo manual.")

        st.markdown("---")
        st.subheader("Ingesta automática de archivos de ejemplo")
        st.caption(
            "Este botón ingesta automáticamente "
            "`web_reviews_sample.csv` e `internal_surveys_sample.csv`."
        )
        if st.button("Ingestar archivos de ejemplo", key="btn_ingest_samples"):
            started_at = time.perf_counter()
            status = "SUCCESS"
            try:
                with st.spinner("Ingestando muestras de reseñas web y encuestas internas..."):
                    web_sample_df = read_tabular_file(WEB_SAMPLE_PATH)
                    survey_sample_df = read_tabular_file(SURVEY_SAMPLE_PATH)

                    web_sample_mapping = _build_default_mapping(
                        [str(column) for column in web_sample_df.columns],
                        WEB_MAPPING_ALIASES,
                    )
                    survey_sample_mapping = _build_default_mapping(
                        [str(column) for column in survey_sample_df.columns],
                        SURVEY_MAPPING_ALIASES,
                    )

                    normalized_web = normalize_web_reviews(web_sample_df, web_sample_mapping)
                    inserted_web = ingest_web_data(DB_PATH, normalized_web)

                    normalized_survey_feedback, normalized_survey_metrics = normalize_surveys(
                        survey_sample_df,
                        survey_sample_mapping,
                    )
                    inserted_survey = ingest_survey_data(
                        DB_PATH,
                        normalized_survey_feedback,
                        normalized_survey_metrics,
                    )
                st.success(
                    "Muestras ingeridas correctamente. "
                    f"WEB: {len(normalized_web)} normalizados / {inserted_web} insertados. "
                    f"Encuestas internas: {len(normalized_survey_feedback)} comentarios normalizados / "
                    f"{len(normalized_survey_metrics)} métricas normalizadas / "
                    f"{inserted_survey} insertados."
                )
            except Exception as exc:
                status = "ERROR"
                st.error(f"No se pudo completar la ingesta de muestras: {exc}")
                LOGGER.exception("Error en ingesta de muestras.")
            finally:
                _register_event(
                    event="ingest sample",
                    started_at=started_at,
                    status=status,
                )

    with tab_nlp:
        st.subheader("Ejecución de NLP")
        try:
            pending_rows = get_pending_nlp(DB_PATH)
            pending = [
                row
                for row in pending_rows
                if str(row["source_type"]).strip().upper() in {"WEB", "SURVEY"}
            ]
        except Exception as exc:
            pending = []
            st.error(f"No se pudo consultar pendientes: {exc}")
            LOGGER.exception("Error consultando pendientes NLP.")

        st.metric("Registros pendientes", len(pending))
        st.caption(f"Versión de prompt activa: {PROMPT_VERSION}")

        if st.button("Analizar TODOS los pendientes", key="btn_run_nlp", type="primary"):
            if not pending:
                st.info("No hay registros pendientes para analizar.")
            elif not str(api_key).strip():
                st.error("Debes ingresar la clave API de OpenAI en la barra lateral.")
            else:
                started_at = time.perf_counter()
                status = "SUCCESS"
                try:
                    with st.spinner("Procesando registros pendientes con NLP..."):
                        summary = process_all_pending(
                            DB_PATH,
                            api_key=str(api_key).strip(),
                            prompt_version=PROMPT_VERSION,
                        )
                    failed = int(summary.get("failed", 0))
                    if failed > 0:
                        status = "PARTIAL"
                        st.warning(
                            "NLP finalizado con incidencias. "
                            f"Total={summary.get('total', 0)}, "
                            f"Success={summary.get('success', 0)}, "
                            f"Failed={failed}, "
                            f"Batches={summary.get('batches', 0)}, "
                            f"Duración={summary.get('duration_ms', 0)} ms."
                        )
                    else:
                        st.success(
                            "NLP completado correctamente. "
                            f"Total={summary.get('total', 0)}, "
                            f"Success={summary.get('success', 0)}, "
                            f"Batches={summary.get('batches', 0)}, "
                            f"Duración={summary.get('duration_ms', 0)} ms."
                        )
                except Exception as exc:
                    status = "ERROR"
                    st.error(f"Ocurrió un error en el procesamiento NLP: {exc}")
                    LOGGER.exception("Ejecución NLP falló.")
                finally:
                    _register_event(
                        event="nlp run",
                        started_at=started_at,
                        status=status,
                        prompt_version=PROMPT_VERSION,
                    )

    with tab_dashboard:
        st.subheader("Vista de inspección analítica")
        try:
            analysis_df, global_kpis, kpis_by_source, gap_analysis, insights = (
                _load_analysis_bundle()
            )
        except Exception as exc:
            analysis_df = pd.DataFrame()
            global_kpis = {}
            kpis_by_source = pd.DataFrame()
            gap_analysis = {}
            insights = ""
            st.error(f"No se pudo construir el dashboard: {exc}")
            LOGGER.exception("Construcción de dashboard falló.")

        if analysis_df.empty:
            st.info("No hay datos en SQLite para mostrar en el dashboard.")
        else:
            kpi_col_1, kpi_col_2, kpi_col_3, kpi_col_4, kpi_col_5, kpi_col_6 = st.columns(6)
            kpi_col_1.metric("Total", int(global_kpis.get("total_registros", 0)))
            kpi_col_2.metric("Sat. Llegada", f"{global_kpis.get('sat_llegada', 0.0):.2f}%")
            kpi_col_3.metric("NPS", f"{global_kpis.get('nps', 0.0):.2f}")
            kpi_col_4.metric("CSAT", f"{global_kpis.get('csat', 0.0):.2f}%")
            kpi_col_5.metric("CES", f"{global_kpis.get('ces', 0.0):.2f}")
            kpi_col_6.metric(
                "Inconsistencias",
                f"{global_kpis.get('tasa_inconsistencias', 0.0):.2f}%",
            )

            st.markdown("#### KPIs por fuente")
            st.dataframe(kpis_by_source, use_container_width=True)

            sentiment_fig = _build_sentiment_by_source_chart(analysis_df)
            if sentiment_fig is not None:
                st.plotly_chart(sentiment_fig, use_container_width=True)
            else:
                st.info("No hay suficiente información para graficar sentimiento por fuente.")

            topic_fig = _build_topic_by_source_chart(analysis_df)
            if topic_fig is not None:
                st.plotly_chart(topic_fig, use_container_width=True)
            else:
                st.info("No hay suficiente información para graficar tópicos por fuente.")

            temporal_fig = _build_temporal_volume_chart(analysis_df)
            if temporal_fig is not None:
                st.plotly_chart(temporal_fig, use_container_width=True)
            else:
                st.info("No hay suficiente información para graficar evolución temporal.")

            st.markdown("#### Conclusiones automáticas")
            st.text(insights or "No hay conclusiones automáticas disponibles.")

            st.markdown("#### Resumen de brecha WEB vs encuestas internas")
            st.write(gap_analysis.get("summary", "No hay resumen de brecha disponible."))

            sentiment_gap_rows = gap_analysis.get("sentiment", {}).get("gap_table", [])
            topic_gap_rows = gap_analysis.get("topics", {}).get("gap_table", [])

            if sentiment_gap_rows:
                st.markdown("**Brecha de sentimiento (pp)**")
                st.dataframe(pd.DataFrame(sentiment_gap_rows), use_container_width=True)
            if topic_gap_rows:
                st.markdown("**Brecha de tópicos (pp)**")
                st.dataframe(pd.DataFrame(topic_gap_rows), use_container_width=True)

    with tab_export:
        st.subheader("Exportación de reporte PDF")
        st.caption("Genera un reporte ejecutivo descargable con KPIs, brechas y conclusiones.")
        try:
            analysis_df, _, kpis_by_source, gap_analysis, insights = _load_analysis_bundle()
        except Exception as exc:
            analysis_df = pd.DataFrame()
            kpis_by_source = pd.DataFrame()
            gap_analysis = {}
            insights = ""
            st.error(f"No se pudieron cargar los datos para exportación: {exc}")
            LOGGER.exception("Carga para exportación falló.")

        if st.button("Generar PDF", key="btn_generate_pdf", type="primary"):
            started_at = time.perf_counter()
            status = "SUCCESS"
            try:
                with st.spinner("Generando reporte PDF..."):
                    pdf_bytes = build_pdf_report(
                        hotel_name=(hotel_name or "Hotel Sin Nombre"),
                        analysis_df=analysis_df,
                        kpis_by_source=kpis_by_source,
                        gap_analysis=gap_analysis,
                        insights_text=insights,
                        generated_at=datetime.now(),
                    )
                    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", hotel_name.strip() or "hotel")
                    file_name = f"reporte_{safe_name.lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                    st.session_state["generated_pdf_bytes"] = pdf_bytes
                    st.session_state["generated_pdf_name"] = file_name
                st.success("PDF generado correctamente.")
            except Exception as exc:
                status = "ERROR"
                st.error(f"No se pudo generar el PDF: {exc}")
                LOGGER.exception("Generación de PDF falló.")
            finally:
                _register_event(
                    event="pdf export",
                    started_at=started_at,
                    status=status,
                    prompt_version=PROMPT_VERSION,
                )

        pdf_payload = st.session_state.get("generated_pdf_bytes")
        pdf_name = st.session_state.get("generated_pdf_name", "reporte_hotel.pdf")
        if pdf_payload:
            st.download_button(
                "Descargar PDF",
                data=pdf_payload,
                file_name=pdf_name,
                mime="application/pdf",
                key="btn_download_pdf",
            )
        else:
            st.info("Aún no se ha generado ningún PDF.")


if __name__ == "__main__":
    main()
