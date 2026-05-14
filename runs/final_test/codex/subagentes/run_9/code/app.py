from __future__ import annotations

import logging
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
import streamlit as st

from hotel_analytics.analytics import build_analytics_bundle
from hotel_analytics.config import (
    DB_PATH,
    DATA_DIR,
    INTERNAL_SURVEYS_SAMPLE_PATH,
    PROMPT_VERSION,
    WEB_REVIEWS_SAMPLE_PATH,
    ensure_data_dir,
    initialize_seeds,
)
from hotel_analytics.database import hard_reset_database, initialize_database, log_event
from hotel_analytics.ingestion import SURVEY_METRICS_STORE_PATH, insert_survey_feedback, insert_web_feedback
from hotel_analytics.nlp_pipeline import get_pending_feedback, process_pending_feedback
from hotel_analytics.pdf_report import generate_pdf_report
from hotel_analytics.sample_data import ensure_sample_data


LOGGER = logging.getLogger("hotel_analytics_app")
if not LOGGER.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _normalize_label(value: str) -> str:
    return (
        value.lower()
        .strip()
        .replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace("ü", "u")
        .replace("ñ", "n")
    )


def _suggest_column(columns: list[str], candidates: list[str]) -> str:
    normalized_columns = {column: _normalize_label(column) for column in columns}
    for candidate in candidates:
        normalized_candidate = _normalize_label(candidate)
        for column, normalized_column in normalized_columns.items():
            if normalized_candidate == normalized_column or normalized_candidate in normalized_column:
                return column
    return columns[0]


def _register_event(event: str, status: str, started_at: float | None = None) -> None:
    latency_ms = int((perf_counter() - started_at) * 1000) if started_at is not None else None
    LOGGER.info("Evento=%s | status=%s | latency_ms=%s", event, status, latency_ms)
    try:
        log_event(
            event=event,
            status=status,
            latency_ms=latency_ms,
            prompt_version=PROMPT_VERSION,
            db_path=DB_PATH,
        )
    except Exception as exc:
        LOGGER.error("No se pudo registrar evento en SQLite: %s", exc)


def _bootstrap() -> None:
    started_at = perf_counter()
    initialize_seeds()
    ensure_data_dir()
    initialize_database(DB_PATH)
    ensure_sample_data()
    _register_event(event="app_inicio", status="SUCCESS", started_at=started_at)


def _read_uploaded_table(uploaded_file: Any) -> pd.DataFrame:
    suffix = Path(uploaded_file.name).suffix.lower()
    uploaded_file.seek(0)
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(uploaded_file)
    msg = f"Formato no soportado ({suffix}). Cargue CSV o Excel."
    raise ValueError(msg)


def _render_hard_reset() -> None:
    if "confirm_hard_reset" not in st.session_state:
        st.session_state["confirm_hard_reset"] = False
    if "hard_reset_checked" not in st.session_state:
        st.session_state["hard_reset_checked"] = False

    if st.button("Hard Reset", use_container_width=True):
        st.session_state["confirm_hard_reset"] = True
        _register_event(event="hard_reset_solicitado", status="STARTED")

    if st.session_state["confirm_hard_reset"]:
        st.warning("Esta acción eliminará todas las tablas SQLite y no se puede deshacer.")
        st.session_state["hard_reset_checked"] = st.checkbox(
            "Confirmo que quiero ejecutar Hard Reset",
            value=st.session_state["hard_reset_checked"],
        )
        confirm_clicked = st.button(
            "Confirmar Hard Reset",
            type="primary",
            disabled=not st.session_state["hard_reset_checked"],
            use_container_width=True,
        )
        if confirm_clicked:
            started_at = perf_counter()
            try:
                hard_reset_database(DB_PATH)
                if SURVEY_METRICS_STORE_PATH.exists():
                    SURVEY_METRICS_STORE_PATH.unlink()
                st.session_state.pop("pdf_generado_path", None)
                _register_event(event="hard_reset_ejecutado", status="SUCCESS", started_at=started_at)
                st.success("Hard Reset ejecutado correctamente.")
                st.session_state["confirm_hard_reset"] = False
                st.session_state["hard_reset_checked"] = False
                st.rerun()
            except Exception as exc:
                _register_event(event="hard_reset_ejecutado", status="FAILED", started_at=started_at)
                LOGGER.exception("Error en Hard Reset")
                st.error(f"No se pudo ejecutar Hard Reset: {exc}")


def _load_web_dataframe() -> pd.DataFrame | None:
    source_mode = st.radio(
        "Origen de datos WEB",
        options=["Archivo subido", "Archivo de ejemplo"],
        horizontal=True,
        key="web_source_mode",
    )
    if source_mode == "Archivo de ejemplo":
        if WEB_REVIEWS_SAMPLE_PATH.exists():
            df = pd.read_csv(WEB_REVIEWS_SAMPLE_PATH)
            st.caption(f"Usando ejemplo: {WEB_REVIEWS_SAMPLE_PATH.name}")
            return df
        st.error("No se encontró el archivo de ejemplo WEB.")
        return None

    uploaded = st.file_uploader(
        "Cargar reseñas WEB (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
        key="web_uploader",
    )
    if uploaded is None:
        return None

    return _read_uploaded_table(uploaded)


def _load_survey_dataframe() -> pd.DataFrame | None:
    source_mode = st.radio(
        "Origen de datos SURVEY",
        options=["Archivo subido", "Archivo de ejemplo"],
        horizontal=True,
        key="survey_source_mode",
    )
    if source_mode == "Archivo de ejemplo":
        if INTERNAL_SURVEYS_SAMPLE_PATH.exists():
            df = pd.read_csv(INTERNAL_SURVEYS_SAMPLE_PATH)
            st.caption(f"Usando ejemplo: {INTERNAL_SURVEYS_SAMPLE_PATH.name}")
            return df
        st.error("No se encontró el archivo de ejemplo SURVEY.")
        return None

    uploaded = st.file_uploader(
        "Cargar encuestas SURVEY (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
        key="survey_uploader",
    )
    if uploaded is None:
        return None

    return _read_uploaded_table(uploaded)


def _render_web_mapping(df_web: pd.DataFrame) -> dict[str, str]:
    columns = [str(column) for column in df_web.columns]
    text_default = _suggest_column(columns, ["comentario", "texto", "review", "text"])
    rating_default = _suggest_column(columns, ["calificacion", "rating", "estrellas", "score"])
    date_default = _suggest_column(columns, ["fecha", "date"])
    source_default = _suggest_column(columns, ["fuente", "source", "plataforma", "sitio"])

    return {
        "text": st.selectbox(
            "Columna de Comentario (WEB)",
            options=columns,
            index=columns.index(text_default),
            key="web_map_text",
        ),
        "rating": st.selectbox(
            "Columna de Calificación (WEB)",
            options=columns,
            index=columns.index(rating_default),
            key="web_map_rating",
        ),
        "date": st.selectbox(
            "Columna de Fecha (WEB)",
            options=columns,
            index=columns.index(date_default),
            key="web_map_date",
        ),
        "source_name": st.selectbox(
            "Columna de Fuente/Plataforma (WEB)",
            options=columns,
            index=columns.index(source_default),
            key="web_map_source",
        ),
    }


def _render_survey_mapping(df_survey: pd.DataFrame) -> dict[str, str]:
    columns = [str(column) for column in df_survey.columns]
    optional_columns = ["(No usar)", *columns]

    text_default = _suggest_column(columns, ["comentario", "texto", "feedback", "text"])
    date_default = _suggest_column(columns, ["fecha", "date"])
    source_default = _suggest_column(columns, ["id", "encuesta", "source", "origen"])
    nps_default = _suggest_column(columns, ["nps"])
    csat_default = _suggest_column(columns, ["csat", "satisfaccion"])
    llegada_default = _suggest_column(columns, ["llegada", "arrival", "check-in"])

    mapping: dict[str, str] = {
        "text": st.selectbox(
            "Columna de Comentario (SURVEY)",
            options=columns,
            index=columns.index(text_default),
            key="survey_map_text",
        ),
        "date": st.selectbox(
            "Columna de Fecha (SURVEY)",
            options=columns,
            index=columns.index(date_default),
            key="survey_map_date",
        ),
        "source_name": st.selectbox(
            "Columna de ID/Fuente (SURVEY)",
            options=columns,
            index=columns.index(source_default),
            key="survey_map_source",
        ),
    }

    nps_col = st.selectbox(
        "Columna NPS (opcional)",
        options=optional_columns,
        index=optional_columns.index(nps_default) if nps_default in optional_columns else 0,
        key="survey_map_nps",
    )
    csat_col = st.selectbox(
        "Columna CSAT (opcional)",
        options=optional_columns,
        index=optional_columns.index(csat_default) if csat_default in optional_columns else 0,
        key="survey_map_csat",
    )
    llegada_col = st.selectbox(
        "Columna Llegada (opcional)",
        options=optional_columns,
        index=optional_columns.index(llegada_default) if llegada_default in optional_columns else 0,
        key="survey_map_llegada",
    )

    if nps_col != "(No usar)":
        mapping["nps"] = nps_col
    if csat_col != "(No usar)":
        mapping["csat"] = csat_col
    if llegada_col != "(No usar)":
        mapping["llegada"] = llegada_col
    return mapping


def _render_data_management_tab() -> None:
    st.subheader("Ingesta de Reseñas WEB")
    with st.container(border=True):
        try:
            df_web = _load_web_dataframe()
        except Exception as exc:
            LOGGER.exception("Error al cargar archivo WEB")
            st.error(f"No se pudo leer el archivo WEB: {exc}")
            df_web = None

        if df_web is not None and not df_web.empty:
            st.write("Previsualización WEB")
            st.dataframe(df_web.head(10), use_container_width=True)
            st.write("Mapeo manual de columnas WEB")
            web_mapping = _render_web_mapping(df_web)

            if st.button("Insertar reseñas WEB en SQLite", type="primary", key="insert_web_btn"):
                started_at = perf_counter()
                try:
                    with st.spinner("Insertando reseñas WEB en SQLite..."):
                        summary = insert_web_feedback(df_web, mapping=web_mapping, db_path=DB_PATH)
                    _register_event(event="ingesta_web", status="SUCCESS", started_at=started_at)
                    st.success("Reseñas WEB insertadas correctamente.")
                    st.json(summary)
                except Exception as exc:
                    _register_event(event="ingesta_web", status="FAILED", started_at=started_at)
                    LOGGER.exception("Error en ingesta WEB")
                    st.error(f"Error al insertar reseñas WEB: {exc}")
        elif df_web is not None and df_web.empty:
            st.warning("El archivo WEB no contiene filas.")
        else:
            st.info("Cargue un archivo WEB o seleccione el archivo de ejemplo.")

    st.subheader("Ingesta de Encuestas SURVEY")
    with st.container(border=True):
        try:
            df_survey = _load_survey_dataframe()
        except Exception as exc:
            LOGGER.exception("Error al cargar archivo SURVEY")
            st.error(f"No se pudo leer el archivo SURVEY: {exc}")
            df_survey = None

        if df_survey is not None and not df_survey.empty:
            st.write("Previsualización SURVEY")
            st.dataframe(df_survey.head(10), use_container_width=True)
            st.write("Mapeo manual de columnas SURVEY")
            survey_mapping = _render_survey_mapping(df_survey)

            if st.button("Insertar encuestas SURVEY en SQLite", type="primary", key="insert_survey_btn"):
                started_at = perf_counter()
                try:
                    with st.spinner("Insertando encuestas SURVEY en SQLite..."):
                        summary = insert_survey_feedback(df_survey, mapping=survey_mapping, db_path=DB_PATH)
                    _register_event(event="ingesta_survey", status="SUCCESS", started_at=started_at)
                    st.success("Encuestas SURVEY insertadas correctamente.")
                    st.json(summary)
                except Exception as exc:
                    _register_event(event="ingesta_survey", status="FAILED", started_at=started_at)
                    LOGGER.exception("Error en ingesta SURVEY")
                    st.error(f"Error al insertar encuestas SURVEY: {exc}")
        elif df_survey is not None and df_survey.empty:
            st.warning("El archivo SURVEY no contiene filas.")
        else:
            st.info("Cargue un archivo SURVEY o seleccione el archivo de ejemplo.")


def _render_nlp_tab(api_key: str) -> None:
    pending = get_pending_feedback(db_path=DB_PATH)
    st.metric("Registros pendientes por analizar", len(pending))

    if not api_key.strip():
        st.warning("No se detectó API Key. Se permitirá procesamiento con fallback local.")

    process_clicked = st.button(
        "Analizar TODOS los pendientes",
        type="primary",
        disabled=len(pending) == 0,
    )
    if not process_clicked:
        return

    started_at = perf_counter()
    try:
        with st.spinner("Procesando NLP en lotes secuenciales..."):
            summary = process_pending_feedback(api_key=api_key.strip(), db_path=DB_PATH)
        _register_event(event="nlp_procesamiento_ui", status="SUCCESS", started_at=started_at)
        st.success("Procesamiento NLP finalizado.")
        st.json(summary)
    except Exception as exc:
        _register_event(event="nlp_procesamiento_ui", status="FAILED", started_at=started_at)
        LOGGER.exception("Error en procesamiento NLP")
        st.error(f"Ocurrió un error durante el procesamiento NLP: {exc}")


def _render_dashboard_tab() -> None:
    started_at = perf_counter()
    try:
        with st.spinner("Construyendo dashboard analítico..."):
            bundle = build_analytics_bundle(db_path=DB_PATH)
        _register_event(event="dashboard_cargado", status="SUCCESS", started_at=started_at)
    except Exception as exc:
        _register_event(event="dashboard_cargado", status="FAILED", started_at=started_at)
        LOGGER.exception("Error al construir dashboard")
        st.error(f"No se pudo construir el dashboard: {exc}")
        return

    unified_df = bundle["unified_df"]
    kpi_table = bundle["kpi_table"]
    figures = bundle["figures"]
    insights = bundle["insights"]

    if unified_df.empty:
        st.warning("No hay datos en SQLite. Cargue información en la pestaña 'Gestión de datos'.")
        return

    st.subheader("Tabla comparativa KPIs WEB vs SURVEY")
    if kpi_table.empty:
        st.info("No hay KPIs disponibles todavía.")
    else:
        formatted_table = kpi_table.applymap(lambda value: "N/A" if pd.isna(value) else f"{float(value):.2f}")
        st.dataframe(formatted_table, use_container_width=True)

    st.subheader("Gráficas de análisis")
    st.plotly_chart(figures["sentimientos_por_fuente"], use_container_width=True)
    st.plotly_chart(figures["topicos_por_fuente"], use_container_width=True)
    st.plotly_chart(figures["volumen_temporal"], use_container_width=True)

    st.subheader("Insights automáticos")
    if not insights:
        st.info("No hay insights automáticos disponibles.")
    else:
        for insight in insights:
            st.markdown(f"- {insight}")


def _render_export_tab(hotel_name: str) -> None:
    pdf_output_path = DATA_DIR / "reporte_hotelero.pdf"
    generate_clicked = st.button("Generar reporte PDF", type="primary")

    if generate_clicked:
        started_at = perf_counter()
        try:
            with st.spinner("Generando informe PDF profesional..."):
                generated_path = generate_pdf_report(
                    output_path=pdf_output_path,
                    hotel_name=hotel_name.strip() or "Hotel sin nombre",
                    db_path=DB_PATH,
                )
            st.session_state["pdf_generado_path"] = str(generated_path)
            _register_event(event="pdf_generado", status="SUCCESS", started_at=started_at)
            st.success(f"Reporte generado: {generated_path.name}")
        except Exception as exc:
            _register_event(event="pdf_generado", status="FAILED", started_at=started_at)
            LOGGER.exception("Error al generar PDF")
            st.error(f"No se pudo generar el PDF: {exc}")

    existing_pdf = st.session_state.get("pdf_generado_path", "")
    if not existing_pdf:
        return

    pdf_path = Path(existing_pdf)
    if not pdf_path.exists():
        st.warning("El archivo PDF no está disponible en disco.")
        return

    with pdf_path.open("rb") as file_handle:
        pdf_bytes = file_handle.read()
    st.download_button(
        label="Descargar reporte PDF",
        data=pdf_bytes,
        file_name=pdf_path.name,
        mime="application/pdf",
    )


def main() -> None:
    st.set_page_config(page_title="Analítica Hotelera", layout="wide")
    st.title("Plataforma de Analítica Hotelera")
    st.caption("Aplicación monolítica en Streamlit para ingesta, NLP, dashboard y reporte PDF.")

    if "app_bootstrapped" not in st.session_state:
        try:
            with st.spinner("Inicializando base de datos y datos de ejemplo..."):
                _bootstrap()
            st.session_state["app_bootstrapped"] = True
        except Exception as exc:
            LOGGER.exception("Error al inicializar aplicación")
            st.error(f"No se pudo inicializar la aplicación: {exc}")
            return

    with st.sidebar:
        st.header("Configuración")
        hotel_name = st.text_input("Nombre del Hotel", value="Hotel Demo")
        api_key = st.text_input("API Key de OpenAI", type="password")
        _render_hard_reset()

    tabs = st.tabs(
        [
            "Gestión de datos",
            "Procesamiento NLP",
            "Dashboard de inspección",
            "Exportación",
        ]
    )
    with tabs[0]:
        _render_data_management_tab()
    with tabs[1]:
        _render_nlp_tab(api_key=api_key)
    with tabs[2]:
        _render_dashboard_tab()
    with tabs[3]:
        _render_export_tab(hotel_name=hotel_name)


if __name__ == "__main__":
    main()
