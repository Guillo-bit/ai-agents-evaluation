from __future__ import annotations

import logging
import re
import time
import unicodedata
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import PROMPT_VERSION, set_global_determinism
from src.data_ingestion import (
    build_survey_records,
    build_web_records,
    load_sample_dataframes,
    read_table_file,
)
from src.database import (
    fetch_pending_feedback,
    hard_reset_database,
    init_db,
    insert_unified_feedback,
    load_joined_feedback,
    log_event,
)
from src.insights import (
    generate_automatic_insights,
    generate_gap_analysis,
    generate_strategic_recommendations,
)
from src.kpis import build_comparative_kpi_table, build_kpi_summary
from src.nlp_processor import process_all_pending_feedback
from src.pdf_report import build_pdf_report_bytes, save_pdf_report
from src.sample_data import ensure_sample_files

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

LOGGER = logging.getLogger("app_streamlit")
LOGGER.setLevel(logging.INFO)

UPLOAD_TYPES = ["csv", "xlsx", "xls"]
PLACEHOLDER_OPTION = "-- Seleccione --"

WEB_REQUIRED_KEYS = ("fuente", "autor", "fecha", "calificacion", "comentario")
SURVEY_REQUIRED_KEYS = ("id", "fecha", "nps", "csat", "llegada", "comentario")

WEB_SYNONYMS = {
    "fuente": ("fuente", "plataforma", "canal", "origen", "source"),
    "autor": ("autor", "usuario", "cliente", "author", "nombre"),
    "fecha": ("fecha", "date", "dia", "timestamp"),
    "calificacion": ("calificacion", "rating", "score", "estrellas", "stars"),
    "comentario": ("comentario", "review", "texto", "comment", "opinion"),
}

SURVEY_SYNONYMS = {
    "id": ("id", "surveyid", "encuestaid", "clienteid", "codigo"),
    "fecha": ("fecha", "date", "dia", "timestamp"),
    "nps": ("nps",),
    "csat": ("csat", "satisfaccion", "satisfaction"),
    "llegada": ("llegada", "arrival", "checkin", "checkinscore"),
    "comentario": ("comentario", "texto", "comment", "opinion"),
}


SOURCE_NORMALIZATION = {
    "INTERNAL_SURVEY": "SURVEY",
    "ENCUESTA": "SURVEY",
    "SURVEY": "SURVEY",
    "REVIEW": "WEB",
    "REVIEWS": "WEB",
    "WEB": "WEB",
}


def _normalize_token(value: Any) -> str:
    text = str(value or "").strip().lower()
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "", ascii_text)


def _safe_log_event(event: str, status: str, latency_ms: int | None = None) -> None:
    try:
        log_event(
            event=event,
            status=status,
            latency_ms=latency_ms,
            prompt_version=PROMPT_VERSION,
        )
        LOGGER.info("Evento registrado | status=%s | event=%s", status, event)
    except Exception:
        LOGGER.exception("No se pudo registrar el evento: %s", event)


def _bootstrap_app() -> bool:
    start = time.perf_counter()
    try:
        set_global_determinism()
        ensure_sample_files()
        init_db()
        elapsed = int((time.perf_counter() - start) * 1000)
        if not st.session_state.get("startup_logged", False):
            _safe_log_event("app_arranque", "SUCCESS", latency_ms=elapsed)
            st.session_state["startup_logged"] = True
        return True
    except Exception as exc:
        LOGGER.exception("Fallo de arranque")
        st.error(f"No se pudo iniciar la aplicacion: {exc}")
        return False


def _infer_default_mapping(
    columns: list[Any],
    required_keys: tuple[str, ...],
    synonyms: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    normalized_columns = {column: _normalize_token(column) for column in columns}
    used_columns: set[Any] = set()
    mapping: dict[str, Any] = {}

    for required_key in required_keys:
        candidates = synonyms.get(required_key, (required_key,))
        selected_column = None

        for candidate in candidates:
            candidate_token = _normalize_token(candidate)
            for column, normalized_column in normalized_columns.items():
                if column in used_columns:
                    continue
                if normalized_column == candidate_token:
                    selected_column = column
                    break
            if selected_column is not None:
                break

        if selected_column is None:
            for candidate in candidates:
                candidate_token = _normalize_token(candidate)
                for column, normalized_column in normalized_columns.items():
                    if column in used_columns:
                        continue
                    if candidate_token and candidate_token in normalized_column:
                        selected_column = column
                        break
                if selected_column is not None:
                    break

        if selected_column is not None:
            mapping[required_key] = selected_column
            used_columns.add(selected_column)

    return mapping


def _render_manual_mapping(
    title: str,
    columns: list[Any],
    required_keys: tuple[str, ...],
    defaults: dict[str, Any],
    key_prefix: str,
) -> tuple[dict[str, Any], list[str]]:
    st.markdown(f"#### {title}")
    mapping: dict[str, Any] = {}
    missing: list[str] = []

    options = [PLACEHOLDER_OPTION] + columns
    for required_key in required_keys:
        default_value = defaults.get(required_key)
        default_index = options.index(default_value) if default_value in options else 0

        selected = st.selectbox(
            f"Columna para '{required_key}'",
            options,
            index=default_index,
            key=f"{key_prefix}_{required_key}",
            format_func=lambda value: PLACEHOLDER_OPTION if value == PLACEHOLDER_OPTION else str(value),
        )

        if selected == PLACEHOLDER_OPTION:
            missing.append(required_key)
        else:
            mapping[required_key] = selected

    return mapping, missing


def _load_joined_df() -> pd.DataFrame:
    records = load_joined_feedback()
    return pd.DataFrame(records)


def _load_counts() -> tuple[int, int]:
    total_records = len(load_joined_feedback())
    pending_records = len(fetch_pending_feedback())
    return total_records, pending_records


def _prepare_visual_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "source_type", "status", "sentiment", "topic"])

    prepared = df.copy()
    for column_name in ("date", "source_type", "status", "sentiment", "topic"):
        if column_name not in prepared.columns:
            prepared[column_name] = None

    prepared["source_type"] = prepared["source_type"].astype(str).str.strip().str.upper()
    prepared["source_type"] = prepared["source_type"].replace(SOURCE_NORMALIZATION)
    prepared["status"] = prepared["status"].astype(str).str.strip().str.upper()
    prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")
    return prepared


def _build_sentiment_chart(df: pd.DataFrame):
    prepared = _prepare_visual_df(df)
    filtered = prepared.loc[
        prepared["source_type"].isin(["WEB", "SURVEY"])
        & (prepared["status"] == "SUCCESS")
        & prepared["sentiment"].notna()
    ].copy()

    if filtered.empty:
        return None

    filtered["sentiment"] = filtered["sentiment"].astype(str).str.strip()
    filtered = filtered.loc[filtered["sentiment"] != ""]
    if filtered.empty:
        return None

    grouped = (
        filtered.groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .reset_index(name="total")
    )

    figure = px.bar(
        grouped,
        x="sentiment",
        y="total",
        color="source_type",
        barmode="group",
        template="plotly_white",
        title="Distribucion de sentimientos",
        labels={"sentiment": "Sentimiento", "total": "Cantidad", "source_type": "Fuente"},
    )
    figure.update_layout(legend_title_text="Fuente")
    return figure


def _build_topic_chart(df: pd.DataFrame):
    prepared = _prepare_visual_df(df)
    filtered = prepared.loc[
        prepared["source_type"].isin(["WEB", "SURVEY"])
        & (prepared["status"] == "SUCCESS")
        & prepared["topic"].notna()
    ].copy()

    if filtered.empty:
        return None

    filtered["topic"] = filtered["topic"].astype(str).str.strip()
    filtered = filtered.loc[filtered["topic"] != ""]
    if filtered.empty:
        return None

    grouped = filtered.groupby(["source_type", "topic"], dropna=False).size().reset_index(name="total")
    grouped = grouped.sort_values("total", ascending=False)

    figure = px.bar(
        grouped,
        x="topic",
        y="total",
        color="source_type",
        barmode="group",
        template="plotly_white",
        title="Distribucion de topicos",
        labels={"topic": "Topico", "total": "Cantidad", "source_type": "Fuente"},
    )
    figure.update_layout(legend_title_text="Fuente")
    return figure


def _build_volume_chart(df: pd.DataFrame):
    prepared = _prepare_visual_df(df)
    filtered = prepared.loc[
        prepared["source_type"].isin(["WEB", "SURVEY"]) & prepared["date"].notna()
    ].copy()

    if filtered.empty:
        return None

    grouped = (
        filtered.groupby([filtered["date"].dt.date, "source_type"], dropna=False)
        .size()
        .reset_index(name="total")
        .rename(columns={"date": "fecha"})
    )
    grouped["fecha"] = pd.to_datetime(grouped["fecha"], errors="coerce")

    figure = px.line(
        grouped,
        x="fecha",
        y="total",
        color="source_type",
        markers=True,
        template="plotly_white",
        title="Evolucion temporal de volumen",
        labels={"fecha": "Fecha", "total": "Cantidad", "source_type": "Fuente"},
    )
    figure.update_layout(legend_title_text="Fuente")
    return figure


def _insert_records(
    records: list[dict[str, Any]],
    source_label: str,
) -> None:
    start = time.perf_counter()
    inserted = insert_unified_feedback(records)
    elapsed = int((time.perf_counter() - start) * 1000)
    _safe_log_event(
        event=f"insert_{source_label} total={len(records)} inserted={inserted}",
        status="SUCCESS",
        latency_ms=elapsed,
    )
    st.success(
        f"Carga completada para {source_label}: "
        f"{inserted} registros nuevos de {len(records)} procesados."
    )


def _render_sidebar() -> tuple[str, str]:
    with st.sidebar:
        st.header("Configuracion")
        hotel_name = st.text_input("Nombre del Hotel", value="Hotel Demo")
        api_key = st.text_input("API Key de OpenAI", type="password")
        st.caption(f"prompt_version: {PROMPT_VERSION}")

        st.markdown("---")
        st.subheader("Hard Reset")
        reset_confirmed = st.checkbox(
            "Confirmo que deseo borrar SQLite y reiniciar el esquema.",
            key="hard_reset_confirmation",
        )

        if st.button("Ejecutar Hard Reset", use_container_width=True):
            if not reset_confirmed:
                st.warning("Debe confirmar el hard reset antes de ejecutar.")
            else:
                start = time.perf_counter()
                with st.spinner("Reiniciando base de datos SQLite..."):
                    try:
                        hard_reset_database()
                        ensure_sample_files()
                        elapsed = int((time.perf_counter() - start) * 1000)
                        _safe_log_event("hard_reset_database", "SUCCESS", elapsed)
                        st.session_state.pop("reporte_pdf_bytes", None)
                        st.success("Hard reset completado. Esquema reiniciado.")
                    except Exception as exc:
                        elapsed = int((time.perf_counter() - start) * 1000)
                        _safe_log_event(
                            f"hard_reset_database_error detail={str(exc)[:160]}",
                            "FAILED",
                            elapsed,
                        )
                        LOGGER.exception("Error durante hard reset")
                        st.error(f"No se pudo completar el hard reset: {exc}")

    return hotel_name.strip(), api_key.strip()


def _render_data_management_tab() -> None:
    st.subheader("Gestion de datos")
    st.caption("Carga manual y carga de ejemplos con insercion idempotente en SQLite.")

    try:
        total_records, pending_records = _load_counts()
        col_total, col_pending = st.columns(2)
        col_total.metric("Registros totales", total_records)
        col_pending.metric("Registros pendientes", pending_records)
    except Exception as exc:
        LOGGER.exception("Error al cargar contadores")
        st.error(f"No fue posible obtener los contadores: {exc}")

    st.markdown("---")
    st.markdown("### Carga de archivos manual")
    col_web, col_survey = st.columns(2)

    web_df: pd.DataFrame | None = None
    survey_df: pd.DataFrame | None = None

    with col_web:
        st.markdown("#### Resenas WEB")
        uploaded_web = st.file_uploader(
            "Suba un archivo WEB (CSV/XLS/XLSX)",
            type=UPLOAD_TYPES,
            key="uploader_web",
        )
        if uploaded_web is not None:
            try:
                web_df = read_table_file(uploaded_web)
                st.success(f"Archivo WEB cargado: {uploaded_web.name}")
                st.dataframe(web_df.head(20), use_container_width=True)
            except Exception as exc:
                LOGGER.exception("Error cargando archivo WEB")
                st.error(f"No se pudo leer el archivo WEB: {exc}")

    with col_survey:
        st.markdown("#### Encuestas internas")
        uploaded_survey = st.file_uploader(
            "Suba un archivo SURVEY (CSV/XLS/XLSX)",
            type=UPLOAD_TYPES,
            key="uploader_survey",
        )
        if uploaded_survey is not None:
            try:
                survey_df = read_table_file(uploaded_survey)
                st.success(f"Archivo SURVEY cargado: {uploaded_survey.name}")
                st.dataframe(survey_df.head(20), use_container_width=True)
            except Exception as exc:
                LOGGER.exception("Error cargando archivo SURVEY")
                st.error(f"No se pudo leer el archivo SURVEY: {exc}")

    if web_df is not None:
        default_web_mapping = _infer_default_mapping(
            columns=list(web_df.columns),
            required_keys=WEB_REQUIRED_KEYS,
            synonyms=WEB_SYNONYMS,
        )
        web_mapping, web_missing = _render_manual_mapping(
            title="Mapeo manual para WEB",
            columns=list(web_df.columns),
            required_keys=WEB_REQUIRED_KEYS,
            defaults=default_web_mapping,
            key_prefix="web_mapping",
        )

        if st.button("Insertar resenas WEB en SQLite", key="btn_insert_web"):
            if web_missing:
                st.error(
                    "Complete el mapeo WEB. Campos faltantes: "
                    + ", ".join(web_missing)
                )
            else:
                try:
                    records = build_web_records(web_df, web_mapping)
                    if not records:
                        st.warning("No se generaron registros WEB validos para insertar.")
                    else:
                        _insert_records(records, "web")
                except Exception as exc:
                    _safe_log_event(
                        event=f"insert_web_error detail={str(exc)[:160]}",
                        status="FAILED",
                    )
                    LOGGER.exception("Error insertando WEB")
                    st.error(f"Error al insertar registros WEB: {exc}")

    if survey_df is not None:
        default_survey_mapping = _infer_default_mapping(
            columns=list(survey_df.columns),
            required_keys=SURVEY_REQUIRED_KEYS,
            synonyms=SURVEY_SYNONYMS,
        )
        survey_mapping, survey_missing = _render_manual_mapping(
            title="Mapeo manual para SURVEY",
            columns=list(survey_df.columns),
            required_keys=SURVEY_REQUIRED_KEYS,
            defaults=default_survey_mapping,
            key_prefix="survey_mapping",
        )

        if st.button("Insertar encuestas SURVEY en SQLite", key="btn_insert_survey"):
            if survey_missing:
                st.error(
                    "Complete el mapeo SURVEY. Campos faltantes: "
                    + ", ".join(survey_missing)
                )
            else:
                try:
                    records = build_survey_records(survey_df, survey_mapping)
                    if not records:
                        st.warning("No se generaron registros SURVEY validos para insertar.")
                    else:
                        _insert_records(records, "survey")
                except Exception as exc:
                    _safe_log_event(
                        event=f"insert_survey_error detail={str(exc)[:160]}",
                        status="FAILED",
                    )
                    LOGGER.exception("Error insertando SURVEY")
                    st.error(f"Error al insertar registros SURVEY: {exc}")

    st.markdown("---")
    st.markdown("### Carga de archivos de ejemplo")
    if st.button("Cargar archivos de ejemplo", key="btn_load_samples"):
        start = time.perf_counter()
        try:
            sample_web_df, sample_survey_df = load_sample_dataframes()
            default_web_mapping = _infer_default_mapping(
                columns=list(sample_web_df.columns),
                required_keys=WEB_REQUIRED_KEYS,
                synonyms=WEB_SYNONYMS,
            )
            default_survey_mapping = _infer_default_mapping(
                columns=list(sample_survey_df.columns),
                required_keys=SURVEY_REQUIRED_KEYS,
                synonyms=SURVEY_SYNONYMS,
            )

            missing_web = [k for k in WEB_REQUIRED_KEYS if k not in default_web_mapping]
            missing_survey = [k for k in SURVEY_REQUIRED_KEYS if k not in default_survey_mapping]

            if missing_web or missing_survey:
                missing_parts = []
                if missing_web:
                    missing_parts.append(f"WEB faltantes: {', '.join(missing_web)}")
                if missing_survey:
                    missing_parts.append(f"SURVEY faltantes: {', '.join(missing_survey)}")
                raise ValueError("; ".join(missing_parts))

            web_records = build_web_records(sample_web_df, default_web_mapping)
            survey_records = build_survey_records(sample_survey_df, default_survey_mapping)

            inserted_web = insert_unified_feedback(web_records)
            inserted_survey = insert_unified_feedback(survey_records)
            elapsed = int((time.perf_counter() - start) * 1000)

            _safe_log_event(
                event=(
                    "insert_samples "
                    f"web_total={len(web_records)} web_inserted={inserted_web} "
                    f"survey_total={len(survey_records)} survey_inserted={inserted_survey}"
                ),
                status="SUCCESS",
                latency_ms=elapsed,
            )
            st.success(
                "Carga de ejemplo completada: "
                f"WEB nuevos={inserted_web}, SURVEY nuevos={inserted_survey}."
            )
        except Exception as exc:
            elapsed = int((time.perf_counter() - start) * 1000)
            _safe_log_event(
                event=f"insert_samples_error detail={str(exc)[:160]}",
                status="FAILED",
                latency_ms=elapsed,
            )
            LOGGER.exception("Error cargando ejemplos")
            st.error(f"No se pudieron cargar los archivos de ejemplo: {exc}")


def _render_nlp_tab(api_key: str) -> None:
    st.subheader("Procesamiento NLP")
    st.caption("Ejecucion secuencial sobre todos los registros pendientes.")

    try:
        pending_count = len(fetch_pending_feedback())
        st.metric("Pendientes por procesar", pending_count)
    except Exception as exc:
        LOGGER.exception("Error al consultar pendientes")
        st.error(f"No se pudo consultar pendientes: {exc}")
        pending_count = 0

    if st.button("Analizar TODOS los registros pendientes", type="primary"):
        if not api_key:
            st.error("Ingrese la API Key de OpenAI en la barra lateral.")
            return

        start = time.perf_counter()
        _safe_log_event("nlp_ejecucion_inicio", "SUCCESS")

        with st.spinner("Procesando pendientes con NLP..."):
            try:
                metrics = process_all_pending_feedback(api_key)
                elapsed = int((time.perf_counter() - start) * 1000)
                _safe_log_event(
                    event=(
                        "nlp_ejecucion_fin "
                        f"total={metrics.get('total_pending', 0)} "
                        f"success={metrics.get('processed_success', 0)} "
                        f"failed={metrics.get('processed_failed', 0)} "
                        f"fallback={metrics.get('used_fallback', 0)}"
                    ),
                    status="SUCCESS",
                    latency_ms=elapsed,
                )
                st.success(
                    "Analisis NLP completado. "
                    f"Exitosos={metrics.get('processed_success', 0)}, "
                    f"Fallidos={metrics.get('processed_failed', 0)}."
                )
                st.write("Resumen de ejecucion:")
                st.dataframe(pd.DataFrame([metrics]), use_container_width=True)
            except Exception as exc:
                elapsed = int((time.perf_counter() - start) * 1000)
                _safe_log_event(
                    event=f"nlp_ejecucion_error detail={str(exc)[:160]}",
                    status="FAILED",
                    latency_ms=elapsed,
                )
                LOGGER.exception("Error durante procesamiento NLP")
                st.error(f"Fallo el procesamiento NLP: {exc}")


def _render_dashboard_tab() -> None:
    st.subheader("Dashboard de inspeccion")

    try:
        df = _load_joined_df()
    except Exception as exc:
        LOGGER.exception("Error cargando join")
        st.error(f"No se pudo cargar la informacion de la base: {exc}")
        return

    if df.empty:
        st.info("No hay datos para mostrar en dashboard.")
        return

    try:
        kpi_summary = build_kpi_summary(df)
        kpi_table = build_comparative_kpi_table(df)
        gap = generate_gap_analysis(df)
        insights = generate_automatic_insights(df, kpi_summary)
    except Exception as exc:
        LOGGER.exception("Error calculando KPIs e insights")
        st.error(f"No se pudieron calcular KPIs/insights: {exc}")
        return

    st.markdown("### Tabla comparativa de KPIs")
    st.dataframe(kpi_table, use_container_width=True)

    st.markdown("### Visualizaciones")
    chart_col_1, chart_col_2 = st.columns(2)

    sentiment_chart = _build_sentiment_chart(df)
    topic_chart = _build_topic_chart(df)
    volume_chart = _build_volume_chart(df)

    with chart_col_1:
        if sentiment_chart is not None:
            st.plotly_chart(sentiment_chart, use_container_width=True)
        else:
            st.info("Sin datos de sentimiento para graficar.")

    with chart_col_2:
        if topic_chart is not None:
            st.plotly_chart(topic_chart, use_container_width=True)
        else:
            st.info("Sin datos de topicos para graficar.")

    if volume_chart is not None:
        st.plotly_chart(volume_chart, use_container_width=True)
    else:
        st.info("Sin datos de fechas para graficar evolucion de volumen.")

    st.markdown("### Insights automaticos WEB vs SURVEY")
    summary_text = str(gap.get("summary_text", "")).strip()
    if summary_text:
        st.write(summary_text)

    if insights:
        for index, insight in enumerate(insights, start=1):
            st.write(f"{index}. {insight}")
    else:
        st.info("No se generaron insights automaticos con los datos disponibles.")


def _render_export_tab(hotel_name: str) -> None:
    st.subheader("Exportacion")
    st.caption("Generacion de informe PDF profesional y descarga del resultado.")

    output_path = "data/reporte_hotelero.pdf"

    if st.button("Generar PDF profesional", type="primary"):
        start = time.perf_counter()
        with st.spinner("Generando reporte PDF..."):
            try:
                df = _load_joined_df()
                kpi_summary = build_kpi_summary(df)
                kpi_table = build_comparative_kpi_table(df)
                gap = generate_gap_analysis(df)
                insights = generate_automatic_insights(df, kpi_summary)
                recommendations = generate_strategic_recommendations(gap)

                pdf_bytes = build_pdf_report_bytes(
                    hotel_name=hotel_name or "Hotel sin nombre",
                    df=df,
                    kpi_table=kpi_table,
                    gap=gap,
                    insights=insights,
                    recommendations=recommendations,
                )
                save_pdf_report(output_path, pdf_bytes)

                elapsed = int((time.perf_counter() - start) * 1000)
                _safe_log_event(
                    event=f"pdf_generado bytes={len(pdf_bytes)} path={output_path}",
                    status="SUCCESS",
                    latency_ms=elapsed,
                )

                st.session_state["reporte_pdf_bytes"] = pdf_bytes
                st.success(f"PDF generado y guardado en '{output_path}'.")
            except Exception as exc:
                elapsed = int((time.perf_counter() - start) * 1000)
                _safe_log_event(
                    event=f"pdf_generado_error detail={str(exc)[:160]}",
                    status="FAILED",
                    latency_ms=elapsed,
                )
                LOGGER.exception("Error generando PDF")
                st.error(f"No se pudo generar el PDF: {exc}")

    pdf_bytes = st.session_state.get("reporte_pdf_bytes")
    if isinstance(pdf_bytes, (bytes, bytearray)) and len(pdf_bytes) > 0:
        st.download_button(
            label="Descargar reporte PDF",
            data=pdf_bytes,
            file_name="reporte_hotelero.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        st.caption(f"Archivo local actualizado: {output_path}")


def main() -> None:
    st.set_page_config(
        page_title="Analitica hotelera unificada",
        page_icon="A",
        layout="wide",
    )

    st.title("Plataforma hotelera unificada")
    st.write(
        "Aplicacion monolitica para carga de datos, procesamiento NLP, "
        "dashboard de inspeccion y exportacion de reportes."
    )

    app_ready = _bootstrap_app()
    hotel_name, api_key = _render_sidebar()

    tab_data, tab_nlp, tab_dashboard, tab_export = st.tabs(
        [
            "Gestion de datos",
            "Procesamiento NLP",
            "Dashboard de inspeccion",
            "Exportacion",
        ]
    )

    with tab_data:
        if app_ready:
            _render_data_management_tab()

    with tab_nlp:
        if app_ready:
            _render_nlp_tab(api_key)

    with tab_dashboard:
        if app_ready:
            _render_dashboard_tab()

    with tab_export:
        if app_ready:
            _render_export_tab(hotel_name)


if __name__ == "__main__":
    main()
