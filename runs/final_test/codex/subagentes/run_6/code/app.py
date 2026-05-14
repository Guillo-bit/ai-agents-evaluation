"""Aplicacion Streamlit monolitica para analisis hotelero en espanol."""

from __future__ import annotations

import io
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from analytics import (
    build_analysis_dataframe,
    build_sentiment_chart,
    build_topic_chart,
    build_volume_timeline_chart,
    calculate_kpis,
    compute_gap_analysis,
    generate_automatic_insights,
)
from config import DATA_DIR, DB_PATH, DEFAULT_DATE_FORMAT, initialize_determinism
from database import (
    compute_feedback_hash,
    fetch_pending_feedback,
    get_connection,
    hard_reset_database,
    insert_unified_feedback,
    load_processed_analysis_df,
    load_survey_metrics_df,
    load_unified_feedback_df,
    log_event,
    upsert_survey_metrics,
)
from nlp_processor import process_pending_feedback
from pdf_report import build_pdf_report
from sample_data import ensure_data_directory, ensure_sample_data_files, read_tabular_file


initialize_determinism()


def _get_db_connection() -> sqlite3.Connection:
    """Obtiene una conexion SQLite persistente en session_state."""
    conn = st.session_state.get("db_conn")
    if conn is None:
        conn = get_connection(DB_PATH)
        st.session_state["db_conn"] = conn
        return conn

    try:
        conn.execute("SELECT 1;")
        return conn
    except sqlite3.Error:
        conn = get_connection(DB_PATH)
        st.session_state["db_conn"] = conn
        return conn


def _load_uploaded_dataframe(uploaded_file: Any) -> pd.DataFrame:
    """Lee un CSV/Excel subido por usuario y retorna DataFrame."""
    suffix = Path(uploaded_file.name).suffix.lower()
    payload = io.BytesIO(uploaded_file.getvalue())

    if suffix == ".csv":
        return pd.read_csv(payload)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(payload)
    raise ValueError("Formato no soportado. Use CSV, XLSX o XLS.")


def _normalize_text(value: Any) -> str:
    """Limpia texto para insercion en BD."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _to_float_or_none(value: Any) -> float | None:
    """Convierte a float cuando sea posible."""
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_date_to_iso(value: Any) -> str | None:
    """Parsea fecha a formato YYYY-MM-DD."""
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()
    if not text:
        return None

    parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    if pd.isna(parsed):
        parsed = pd.to_datetime(text, errors="coerce", dayfirst=False)
    if pd.isna(parsed):
        return None

    return parsed.strftime(DEFAULT_DATE_FORMAT)


def _default_index(options: list[str], candidates: list[str], fallback: int = 0) -> int:
    """Busca el primer candidato disponible en una lista de opciones."""
    lowered = {opt.lower(): idx for idx, opt in enumerate(options)}
    for candidate in candidates:
        if candidate in options:
            return options.index(candidate)
        idx = lowered.get(candidate.lower())
        if idx is not None:
            return idx
    return fallback


def _map_web_reviews_to_unified(
    dataframe: pd.DataFrame,
    text_col: str,
    date_col: str,
    rating_col: str | None,
    source_name_col: str | None,
    default_source_name: str = "Web Upload",
) -> tuple[list[dict[str, Any]], int]:
    """Mapea resenas web a esquema unificado."""
    records: list[dict[str, Any]] = []
    skipped_rows = 0

    for _, row in dataframe.iterrows():
        text = _normalize_text(row.get(text_col))
        date = _parse_date_to_iso(row.get(date_col))
        if not text or not date:
            skipped_rows += 1
            continue

        source_name = (
            _normalize_text(row.get(source_name_col))
            if source_name_col
            else default_source_name
        )
        if not source_name:
            source_name = default_source_name

        rating = _to_float_or_none(row.get(rating_col)) if rating_col else None
        hash_value = compute_feedback_hash(text, date)

        records.append(
            {
                "text": text,
                "rating": rating,
                "date": date,
                "source_name": source_name,
                "source_type": "WEB",
                "hash": hash_value,
            }
        )

    return records, skipped_rows


def _map_surveys_to_unified_and_metrics(
    dataframe: pd.DataFrame,
    text_col: str,
    date_col: str,
    nps_col: str | None,
    csat_col: str | None,
    llegada_col: str | None,
    ces_col: str | None,
    source_name_col: str | None,
    default_source_name: str = "Encuesta Interna",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Mapea encuestas a esquema unificado y metricas de encuesta."""
    unified_records: list[dict[str, Any]] = []
    metrics_records: list[dict[str, Any]] = []
    skipped_rows = 0

    for _, row in dataframe.iterrows():
        text = _normalize_text(row.get(text_col))
        date = _parse_date_to_iso(row.get(date_col))
        if not text or not date:
            skipped_rows += 1
            continue

        source_name = (
            _normalize_text(row.get(source_name_col))
            if source_name_col
            else default_source_name
        )
        if not source_name:
            source_name = default_source_name

        nps_value = _to_float_or_none(row.get(nps_col)) if nps_col else None
        csat_value = _to_float_or_none(row.get(csat_col)) if csat_col else None
        ces_value = _to_float_or_none(row.get(ces_col)) if ces_col else None
        llegada_value = None
        if llegada_col:
            llegada_raw = row.get(llegada_col)
            llegada_num = _to_float_or_none(llegada_raw)
            if llegada_num is not None:
                llegada_value = llegada_num
            else:
                llegada_text = _normalize_text(llegada_raw)
                llegada_value = llegada_text or None

        rating_value = csat_value if csat_value is not None else nps_value
        hash_value = compute_feedback_hash(text, date)

        unified_records.append(
            {
                "text": text,
                "rating": rating_value,
                "date": date,
                "source_name": source_name,
                "source_type": "SURVEY",
                "hash": hash_value,
            }
        )
        metrics_records.append(
            {
                "hash": hash_value,
                "nps": nps_value,
                "csat": csat_value,
                "llegada": llegada_value,
                "ces": ces_value,
            }
        )

    return unified_records, metrics_records, skipped_rows


def _fetch_unified_ids_by_hash(
    conn: sqlite3.Connection,
    hashes: list[str],
) -> dict[str, int]:
    """Obtiene IDs de unified_feedback para una lista de hashes."""
    unique_hashes = list(dict.fromkeys(hashes))
    if not unique_hashes:
        return {}

    placeholders = ",".join(["?"] * len(unique_hashes))
    query = (
        "SELECT id, hash FROM unified_feedback "
        f"WHERE hash IN ({placeholders});"
    )
    rows = conn.execute(query, tuple(unique_hashes)).fetchall()
    return {str(row["hash"]): int(row["id"]) for row in rows}


def _insert_web_records(
    conn: sqlite3.Connection,
    records: list[dict[str, Any]],
    event_prefix: str,
) -> dict[str, int]:
    """Inserta registros WEB de forma idempotente."""
    result = insert_unified_feedback(conn, records)
    inserted = len(result.get("insertados", []))
    ignored = len(result.get("ignorados", []))
    log_event(
        conn,
        event=f"{event_prefix}_web insertados={inserted} ignorados={ignored}",
        status="INFO",
        latency_ms=0,
    )
    return {"insertados": inserted, "ignorados": ignored}


def _insert_survey_records(
    conn: sqlite3.Connection,
    unified_records: list[dict[str, Any]],
    metrics_records: list[dict[str, Any]],
    event_prefix: str,
) -> dict[str, int]:
    """Inserta encuestas y persiste metricas en survey_metrics."""
    unified_result = insert_unified_feedback(conn, unified_records)
    inserted = len(unified_result.get("insertados", []))
    ignored = len(unified_result.get("ignorados", []))

    hash_to_id = _fetch_unified_ids_by_hash(
        conn,
        [record["hash"] for record in unified_records if "hash" in record],
    )
    metric_payload: list[dict[str, Any]] = []
    for metric in metrics_records:
        unified_id = hash_to_id.get(metric.get("hash", ""))
        if unified_id is None:
            continue
        metric_payload.append(
            {
                "unified_id": unified_id,
                "nps": metric.get("nps"),
                "csat": metric.get("csat"),
                "llegada": metric.get("llegada"),
                "ces": metric.get("ces"),
            }
        )

    upserted_metrics = upsert_survey_metrics(conn, metric_payload)
    log_event(
        conn,
        event=(
            f"{event_prefix}_survey insertados={inserted} "
            f"ignorados={ignored} metricas_upsert={upserted_metrics}"
        ),
        status="INFO",
        latency_ms=0,
    )
    return {
        "insertados": inserted,
        "ignorados": ignored,
        "metricas_upsert": upserted_metrics,
    }


def _load_all_dataframes(
    conn: sqlite3.Connection,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Carga tablas de trabajo para UI y dashboard."""
    return (
        load_unified_feedback_df(conn),
        load_processed_analysis_df(conn),
        load_survey_metrics_df(conn),
    )


def _build_status_counts(
    unified_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    survey_metrics_df: pd.DataFrame,
) -> dict[str, int]:
    """Calcula conteos operativos de la aplicacion."""
    total = int(len(unified_df))

    if unified_df.empty or "source_type" not in unified_df.columns:
        web_count = 0
        survey_count = 0
    else:
        source = unified_df["source_type"].fillna("").astype(str).str.lower()
        web_count = int(source.str.contains(r"web|review|google|tripadvisor").sum())
        survey_count = int(source.str.contains(r"survey|encuesta|intern").sum())

    other_count = max(total - web_count - survey_count, 0)
    analyzed = int(len(processed_df))
    success = int((processed_df.get("status") == "SUCCESS").sum()) if not processed_df.empty else 0
    failed = int((processed_df.get("status") == "FAILED").sum()) if not processed_df.empty else 0
    pending = max(total - analyzed, 0)

    return {
        "total": total,
        "web": web_count,
        "survey": survey_count,
        "other": other_count,
        "analyzed": analyzed,
        "success": success,
        "failed": failed,
        "pending": pending,
        "survey_metrics": int(len(survey_metrics_df)),
    }


def _format_metric_value(value: Any, suffix: str = "") -> str:
    """Formatea valores para metricas de Streamlit."""
    if value is None:
        return "N/D"
    if isinstance(value, (int, float)) and not pd.isna(value):
        return f"{float(value):.2f}{suffix}"
    return "N/D"


def _slugify(value: str) -> str:
    """Convierte texto a formato seguro para nombre de archivo."""
    base = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    return base or "hotel"


def main() -> None:
    """Punto de entrada principal de la aplicacion Streamlit."""
    st.set_page_config(
        page_title="Analitica Hotelera Integrada",
        page_icon=":bar_chart:",
        layout="wide",
    )

    conn = _get_db_connection()

    st.title("Sistema Monolitico de Analitica Hotelera")
    st.caption(
        "Flujo integral: ingestion, NLP, dashboard e informe PDF profesional."
    )

    flash_message = st.session_state.pop("flash_message", None)
    if flash_message:
        st.success(flash_message)

    st.sidebar.header("Configuracion")
    default_hotel_name = st.session_state.get("hotel_name", "Hotel Demo")
    hotel_name = st.sidebar.text_input(
        "Nombre del Hotel",
        value=default_hotel_name,
        help="Este nombre aparece en dashboard y PDF.",
    ).strip()
    if not hotel_name:
        hotel_name = "Hotel Demo"
    st.session_state["hotel_name"] = hotel_name

    default_api_key = st.session_state.get("api_key", "")
    api_key = st.sidebar.text_input(
        "API Key de OpenAI",
        value=default_api_key,
        type="password",
        help="Si se deja vacio, NLP usa fallback local determinista.",
    ).strip()
    st.session_state["api_key"] = api_key

    st.sidebar.markdown("---")
    reset_triggered = False
    confirm_text = ""
    confirm_check = False
    with st.sidebar.expander("Hard Reset", expanded=False):
        st.warning(
            "Accion destructiva: elimina la base SQLite y reinicia el flujo.",
        )
        with st.form("form_hard_reset", clear_on_submit=True):
            confirm_text = st.text_input("Escribe BORRAR para confirmar")
            confirm_check = st.checkbox(
                "Confirmo que quiero borrar la base de datos y reiniciar"
            )
            reset_triggered = st.form_submit_button("Hard Reset", type="secondary")

    if reset_triggered:
        if confirm_text.upper() == "BORRAR" and confirm_check:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            new_conn = hard_reset_database(DB_PATH)
            st.session_state["db_conn"] = new_conn
            log_event(
                new_conn,
                event="ui_hard_reset_ejecutado",
                status="WARNING",
                latency_ms=0,
            )
            st.session_state["flash_message"] = "Hard Reset completado. Base reiniciada."
            st.rerun()
        else:
            st.sidebar.error("Confirmacion incompleta. No se realizo el Hard Reset.")

    tab_data, tab_nlp, tab_dashboard, tab_export = st.tabs(
        [
            "Gestion de datos",
            "Procesamiento NLP",
            "Dashboard de inspeccion",
            "Exportacion",
        ]
    )

    with tab_data:
        st.subheader("Ingestion y normalizacion")

        data_dir = ensure_data_directory(DATA_DIR)
        sample_paths = ensure_sample_data_files(data_dir)

        st.info("Archivos de ejemplo garantizados y reutilizados cuando ya existen.")
        st.code(
            "Ruta de datos: " + str(data_dir)
            + "\nResenas Web: " + str(sample_paths["web_reviews_sample"])
            + "\nEncuestas: " + str(sample_paths["internal_surveys_sample"]),
            language="text",
        )

        unified_df, processed_df, survey_metrics_df = _load_all_dataframes(conn)
        counts = _build_status_counts(unified_df, processed_df, survey_metrics_df)

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Registros totales", counts["total"])
        c2.metric("Fuente WEB", counts["web"])
        c3.metric("Fuente SURVEY", counts["survey"])
        c4.metric("Analizados", counts["analyzed"])
        c5.metric("Pendientes", counts["pending"])
        c6.metric("Metricas encuesta", counts["survey_metrics"])

        st.markdown("### Carga manual de Resenas Web (CSV/Excel)")
        uploaded_web = st.file_uploader(
            "Seleccione archivo de Resenas Web",
            type=["csv", "xlsx", "xls"],
            key="upload_web_file",
        )
        if uploaded_web is not None:
            try:
                web_df = _load_uploaded_dataframe(uploaded_web)
                st.dataframe(web_df.head(20), use_container_width=True, hide_index=True)

                columns = list(web_df.columns)
                optional_columns = ["(Ninguna)"] + columns
                with st.form("form_map_web"):
                    w1, w2 = st.columns(2)
                    text_col = w1.selectbox(
                        "Columna de comentario",
                        columns,
                        index=_default_index(columns, ["Comentario", "comment", "texto"]),
                    )
                    date_col = w2.selectbox(
                        "Columna de fecha",
                        columns,
                        index=_default_index(columns, ["Fecha", "date", "fecha"]),
                    )
                    rating_option = w1.selectbox(
                        "Columna de calificacion (opcional)",
                        optional_columns,
                        index=_default_index(
                            optional_columns,
                            ["Calificacion", "Calificaci\u00f3n", "rating", "score"],
                        ),
                    )
                    source_option = w2.selectbox(
                        "Columna de fuente (opcional)",
                        optional_columns,
                        index=_default_index(
                            optional_columns,
                            ["Fuente", "source_name", "source", "(Ninguna)"],
                        ),
                    )
                    save_web = st.form_submit_button("Guardar resenas en SQLite")

                if save_web:
                    rating_col = None if rating_option == "(Ninguna)" else rating_option
                    source_col = None if source_option == "(Ninguna)" else source_option
                    web_records, skipped_rows = _map_web_reviews_to_unified(
                        dataframe=web_df,
                        text_col=text_col,
                        date_col=date_col,
                        rating_col=rating_col,
                        source_name_col=source_col,
                        default_source_name="Web Upload",
                    )

                    if not web_records:
                        st.error("No se encontraron filas validas para insertar en WEB.")
                    else:
                        result = _insert_web_records(
                            conn=conn,
                            records=web_records,
                            event_prefix="ui_carga_manual",
                        )
                        st.success(
                            "Carga WEB completada. "
                            f"Insertados: {result['insertados']}, "
                            f"Ignorados (idempotencia): {result['ignorados']}."
                        )
                        if skipped_rows > 0:
                            st.warning(
                                f"Filas omitidas por fecha/texto invalido: {skipped_rows}."
                            )
            except Exception as exc:  # noqa: BLE001
                log_event(
                    conn,
                    event=f"ui_carga_manual_web_error:{type(exc).__name__}",
                    status="ERROR",
                    latency_ms=0,
                )
                st.error(f"Error al leer/mapear resenas web: {exc}")

        st.markdown("### Carga manual de Encuestas (CSV/Excel)")
        uploaded_survey = st.file_uploader(
            "Seleccione archivo de Encuestas",
            type=["csv", "xlsx", "xls"],
            key="upload_survey_file",
        )
        if uploaded_survey is not None:
            try:
                survey_df = _load_uploaded_dataframe(uploaded_survey)
                st.dataframe(survey_df.head(20), use_container_width=True, hide_index=True)

                columns = list(survey_df.columns)
                optional_columns = ["(Ninguna)"] + columns
                with st.form("form_map_survey"):
                    s1, s2 = st.columns(2)
                    text_col = s1.selectbox(
                        "Columna de comentario",
                        columns,
                        index=_default_index(columns, ["Comentario", "comment", "texto"]),
                    )
                    date_col = s2.selectbox(
                        "Columna de fecha",
                        columns,
                        index=_default_index(columns, ["Fecha", "date", "fecha"]),
                    )
                    nps_option = s1.selectbox(
                        "Columna NPS (opcional)",
                        optional_columns,
                        index=_default_index(optional_columns, ["NPS", "(Ninguna)"]),
                    )
                    csat_option = s2.selectbox(
                        "Columna CSAT (opcional)",
                        optional_columns,
                        index=_default_index(optional_columns, ["CSAT", "(Ninguna)"]),
                    )
                    llegada_option = s1.selectbox(
                        "Columna Llegada (opcional)",
                        optional_columns,
                        index=_default_index(optional_columns, ["Llegada", "(Ninguna)"]),
                    )
                    ces_option = s2.selectbox(
                        "Columna CES (opcional)",
                        optional_columns,
                        index=_default_index(optional_columns, ["CES", "(Ninguna)"]),
                    )
                    source_option = s1.selectbox(
                        "Columna identificador/fuente (opcional)",
                        optional_columns,
                        index=_default_index(
                            optional_columns,
                            ["ID", "Fuente", "source_name", "(Ninguna)"],
                        ),
                    )
                    save_survey = st.form_submit_button("Guardar encuestas en SQLite")

                if save_survey:
                    nps_col = None if nps_option == "(Ninguna)" else nps_option
                    csat_col = None if csat_option == "(Ninguna)" else csat_option
                    llegada_col = None if llegada_option == "(Ninguna)" else llegada_option
                    ces_col = None if ces_option == "(Ninguna)" else ces_option
                    source_col = None if source_option == "(Ninguna)" else source_option

                    survey_records, metric_records, skipped_rows = (
                        _map_surveys_to_unified_and_metrics(
                            dataframe=survey_df,
                            text_col=text_col,
                            date_col=date_col,
                            nps_col=nps_col,
                            csat_col=csat_col,
                            llegada_col=llegada_col,
                            ces_col=ces_col,
                            source_name_col=source_col,
                            default_source_name="Encuesta Interna",
                        )
                    )

                    if not survey_records:
                        st.error("No se encontraron filas validas para insertar en SURVEY.")
                    else:
                        result = _insert_survey_records(
                            conn=conn,
                            unified_records=survey_records,
                            metrics_records=metric_records,
                            event_prefix="ui_carga_manual",
                        )
                        st.success(
                            "Carga SURVEY completada. "
                            f"Insertados: {result['insertados']}, "
                            f"Ignorados (idempotencia): {result['ignorados']}, "
                            f"Metricas upsert: {result['metricas_upsert']}."
                        )
                        if skipped_rows > 0:
                            st.warning(
                                f"Filas omitidas por fecha/texto invalido: {skipped_rows}."
                            )
            except Exception as exc:  # noqa: BLE001
                log_event(
                    conn,
                    event=f"ui_carga_manual_survey_error:{type(exc).__name__}",
                    status="ERROR",
                    latency_ms=0,
                )
                st.error(f"Error al leer/mapear encuestas: {exc}")

        st.markdown("### Carga automatica de archivos de ejemplo")
        if st.button(
            "Cargar automaticamente ambos archivos de ejemplo en SQLite",
            key="btn_load_samples",
            use_container_width=True,
        ):
            with st.spinner("Cargando datos de ejemplo en SQLite..."):
                try:
                    web_sample_df = read_tabular_file(sample_paths["web_reviews_sample"])
                    survey_sample_df = read_tabular_file(sample_paths["internal_surveys_sample"])

                    web_records, web_skipped = _map_web_reviews_to_unified(
                        dataframe=web_sample_df,
                        text_col="Comentario",
                        date_col="Fecha",
                        rating_col=(
                            "Calificaci\u00f3n"
                            if "Calificaci\u00f3n" in web_sample_df.columns
                            else "Calificacion"
                        ),
                        source_name_col="Fuente" if "Fuente" in web_sample_df.columns else None,
                        default_source_name="Web Sample",
                    )
                    web_result = _insert_web_records(conn, web_records, "ui_carga_sample")

                    survey_records, survey_metrics, survey_skipped = (
                        _map_surveys_to_unified_and_metrics(
                            dataframe=survey_sample_df,
                            text_col="Comentario",
                            date_col="Fecha",
                            nps_col="NPS" if "NPS" in survey_sample_df.columns else None,
                            csat_col="CSAT" if "CSAT" in survey_sample_df.columns else None,
                            llegada_col="Llegada" if "Llegada" in survey_sample_df.columns else None,
                            ces_col="CES" if "CES" in survey_sample_df.columns else None,
                            source_name_col="ID" if "ID" in survey_sample_df.columns else None,
                            default_source_name="Survey Sample",
                        )
                    )
                    survey_result = _insert_survey_records(
                        conn,
                        survey_records,
                        survey_metrics,
                        "ui_carga_sample",
                    )

                    log_event(
                        conn,
                        event=(
                            "ui_carga_automatica_samples "
                            f"web_insertados={web_result['insertados']} "
                            f"survey_insertados={survey_result['insertados']}"
                        ),
                        status="INFO",
                        latency_ms=0,
                    )
                    st.success("Carga automatica finalizada.")
                    st.write(
                        {
                            "web": {
                                "insertados": web_result["insertados"],
                                "ignorados": web_result["ignorados"],
                                "omitidos": web_skipped,
                            },
                            "survey": {
                                "insertados": survey_result["insertados"],
                                "ignorados": survey_result["ignorados"],
                                "metricas_upsert": survey_result["metricas_upsert"],
                                "omitidos": survey_skipped,
                            },
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    log_event(
                        conn,
                        event=f"ui_carga_sample_error:{type(exc).__name__}",
                        status="ERROR",
                        latency_ms=0,
                    )
                    st.error(f"No se pudieron cargar los archivos de ejemplo: {exc}")

    with tab_nlp:
        st.subheader("Analisis NLP de pendientes")

        pending_records = fetch_pending_feedback(conn)
        st.info(
            f"Pendientes actuales: {len(pending_records)} "
            "(flujo ordenado por fecha ascendente)."
        )

        if st.button("Analizar TODOS los pendientes", type="primary"):
            with st.spinner("Procesando registros pendientes con NLP..."):
                try:
                    summary = process_pending_feedback(conn, api_key=api_key)
                    st.session_state["last_nlp_summary"] = summary
                    log_event(
                        conn,
                        event=(
                            "ui_nlp_ejecucion "
                            f"total={summary['total']} "
                            f"success={summary['success']} "
                            f"failed={summary['failed']} "
                            f"fallback={summary['fallback']}"
                        ),
                        status="INFO",
                        latency_ms=0,
                    )
                    st.success("Procesamiento NLP completado.")
                except Exception as exc:  # noqa: BLE001
                    log_event(
                        conn,
                        event=f"ui_nlp_error:{type(exc).__name__}",
                        status="ERROR",
                        latency_ms=0,
                    )
                    st.error(f"Error en procesamiento NLP: {exc}")

        summary = st.session_state.get("last_nlp_summary")
        if summary:
            st.markdown("### Resumen de ejecucion")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Total", summary.get("total", 0))
            r2.metric("Success", summary.get("success", 0))
            r3.metric("Failed", summary.get("failed", 0))
            r4.metric("Fallback", summary.get("fallback", 0))

    with tab_dashboard:
        st.subheader("KPIs, visualizacion e inspeccion")

        unified_df, processed_df, survey_metrics_df = _load_all_dataframes(conn)
        analysis_df = build_analysis_dataframe(unified_df, processed_df, survey_metrics_df)
        kpis = calculate_kpis(unified_df, processed_df, survey_metrics_df)
        gap_analysis = compute_gap_analysis(analysis_df)
        insights = generate_automatic_insights(kpis, gap_analysis)

        st.markdown("### Metricas principales")
        kpi_cols = st.columns(5)
        kpi_cols[0].metric(
            "NPS",
            _format_metric_value(kpis.get("nps", {}).get("total"), " pts"),
        )
        kpi_cols[1].metric(
            "CSAT",
            _format_metric_value(kpis.get("csat", {}).get("total"), "%"),
        )
        kpi_cols[2].metric(
            "Sat. Llegada",
            _format_metric_value(kpis.get("sat_llegada", {}).get("total"), "%"),
        )
        kpi_cols[3].metric(
            "CES",
            _format_metric_value(kpis.get("ces", {}).get("total")),
        )
        kpi_cols[4].metric(
            "Tasa inconsistencias",
            _format_metric_value(kpis.get("tasa_inconsistencias", {}).get("total"), "%"),
        )

        comparativa = kpis.get("comparativa_web_survey")
        if isinstance(comparativa, pd.DataFrame):
            st.dataframe(comparativa, use_container_width=True, hide_index=True)

        st.markdown("### Graficas")
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(
                build_sentiment_chart(analysis_df),
                use_container_width=True,
                theme=None,
            )
        with g2:
            st.plotly_chart(
                build_topic_chart(analysis_df),
                use_container_width=True,
                theme=None,
            )

        st.plotly_chart(
            build_volume_timeline_chart(analysis_df),
            use_container_width=True,
            theme=None,
        )

        st.markdown("### Gap Analysis")
        ga1, ga2 = st.columns(2)
        with ga1:
            st.caption("Brecha de sentimiento WEB vs SURVEY")
            st.dataframe(
                gap_analysis.get("sentimiento", pd.DataFrame()),
                use_container_width=True,
                hide_index=True,
            )
        with ga2:
            st.caption("Brecha de topicos WEB vs SURVEY")
            st.dataframe(
                gap_analysis.get("topicos", pd.DataFrame()),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### Insights automaticos")
        if insights:
            for index, insight in enumerate(insights, start=1):
                st.write(f"{index}. {insight}")
        else:
            st.info("No hay suficientes datos para insights automaticos.")

    with tab_export:
        st.subheader("Generacion de informe PDF")
        st.write(
            "Genere un informe profesional con KPIs, brechas e insights integrados."
        )

        unified_df, processed_df, survey_metrics_df = _load_all_dataframes(conn)
        analysis_df = build_analysis_dataframe(unified_df, processed_df, survey_metrics_df)
        kpis = calculate_kpis(unified_df, processed_df, survey_metrics_df)
        gap_analysis = compute_gap_analysis(analysis_df)
        insights = generate_automatic_insights(kpis, gap_analysis)

        default_pdf_name = f"informe_{_slugify(hotel_name)}.pdf"
        pdf_name = st.text_input(
            "Nombre del archivo PDF",
            value=default_pdf_name,
            help="Se guardara dentro de la carpeta data/.",
        ).strip()
        if not pdf_name.lower().endswith(".pdf"):
            pdf_name = f"{pdf_name}.pdf"

        if st.button("Generar PDF profesional", use_container_width=True):
            with st.spinner("Generando reporte PDF..."):
                try:
                    output_dir = ensure_data_directory(DATA_DIR)
                    output_path = output_dir / pdf_name
                    pdf_path = build_pdf_report(
                        output_path=output_path,
                        hotel_name=hotel_name,
                        analysis_df=analysis_df,
                        kpis=kpis,
                        gap_analysis=gap_analysis,
                        insights=insights,
                    )
                    st.session_state["last_pdf_path"] = str(pdf_path)
                    log_event(
                        conn,
                        event=f"ui_pdf_generado archivo={pdf_path.name}",
                        status="INFO",
                        latency_ms=0,
                    )
                    st.success(f"PDF generado correctamente: {pdf_path}")
                except Exception as exc:  # noqa: BLE001
                    log_event(
                        conn,
                        event=f"ui_pdf_error:{type(exc).__name__}",
                        status="ERROR",
                        latency_ms=0,
                    )
                    st.error(f"No se pudo generar el PDF: {exc}")

        last_pdf_path = st.session_state.get("last_pdf_path")
        if last_pdf_path and Path(last_pdf_path).exists():
            pdf_path = Path(last_pdf_path)
            st.download_button(
                "Descargar PDF",
                data=pdf_path.read_bytes(),
                file_name=pdf_path.name,
                mime="application/pdf",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
