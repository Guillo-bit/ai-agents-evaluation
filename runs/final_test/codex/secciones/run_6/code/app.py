from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import PROMPT_VERSION, SURVEY_SAMPLE_PATH, WEB_SAMPLE_PATH, initialize_environment
from database import (
    fetch_logs,
    fetch_pending_feedback,
    fetch_unified_with_analysis,
    hard_reset_database,
    initialize_database,
    insert_unified_feedback,
    log_event,
)
from kpi_engine import (
    build_gap_analysis,
    compute_global_metrics,
    compute_kpis_by_source,
    generate_automatic_insights,
    prepare_analysis_dataframe,
    sentiment_distribution,
    temporal_volume,
    topic_distribution,
)
from nlp_processor import process_pending_feedback
from pdf_report import generate_pdf_report
from sample_data import ensure_sample_files, load_file


st.set_page_config(
    page_title="Analítica Hotelera con NLP",
    page_icon="🏨",
    layout="wide",
)


initialize_environment()
initialize_database()
sample_status = ensure_sample_files()


def _normalize_web_df(raw_df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "text": raw_df[mapping["comentario"]],
            "rating": pd.to_numeric(raw_df[mapping["calificacion"]], errors="coerce"),
            "date": raw_df[mapping["fecha"]],
            "source_name": raw_df[mapping["fuente"]].astype(str),
            "source_type": "WEB",
            "nps": pd.NA,
            "csat": pd.NA,
            "arrival": pd.NA,
            "ces": pd.NA,
        }
    )
    return df


def _normalize_survey_df(raw_df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    nps = pd.to_numeric(raw_df[mapping["nps"]], errors="coerce")
    csat = pd.to_numeric(raw_df[mapping["csat"]], errors="coerce")
    arrival = pd.to_numeric(raw_df[mapping["llegada"]], errors="coerce")

    if mapping.get("ces") and mapping.get("ces") != "<Seleccionar>":
        ces = pd.to_numeric(raw_df[mapping["ces"]], errors="coerce")
    else:
        ces = csat

    df = pd.DataFrame(
        {
            "text": raw_df[mapping["comentario"]],
            "rating": csat,
            "date": raw_df[mapping["fecha"]],
            "source_name": raw_df[mapping["id"]].astype(str),
            "source_type": "SURVEY",
            "nps": nps,
            "csat": csat,
            "arrival": arrival,
            "ces": ces,
        }
    )
    return df


def _ingest_sample_files() -> dict[str, int]:
    web_raw = pd.read_csv(WEB_SAMPLE_PATH)
    survey_raw = pd.read_csv(SURVEY_SAMPLE_PATH)

    web_df = web_raw.rename(
        columns={
            "Comentario": "text",
            "Calificación": "rating",
            "Fecha": "date",
            "Fuente": "source_name",
        }
    )
    web_df["source_type"] = "WEB"
    web_df["nps"] = pd.NA
    web_df["csat"] = pd.NA
    web_df["arrival"] = pd.NA
    web_df["ces"] = pd.NA

    survey_df = survey_raw.rename(
        columns={
            "Comentario": "text",
            "Fecha": "date",
            "ID": "source_name",
            "NPS": "nps",
            "Llegada": "arrival",
            "CES": "ces",
            "CSAT": "csat",
        }
    )
    survey_df["rating"] = pd.to_numeric(survey_df["csat"], errors="coerce")
    survey_df["source_type"] = "SURVEY"

    web_result = insert_unified_feedback(web_df)
    survey_result = insert_unified_feedback(survey_df)

    return {
        "insertados": web_result["insertados"] + survey_result["insertados"],
        "duplicados": web_result["duplicados"] + survey_result["duplicados"],
        "errores": web_result["errores"] + survey_result["errores"],
    }


def _render_mapping_ui(
    raw_df: pd.DataFrame,
    source_type: str,
    key_prefix: str,
) -> dict[str, str | None]:
    cols = ["<Seleccionar>"] + raw_df.columns.tolist()

    if source_type == "WEB":
        return {
            "fuente": st.selectbox("Columna de Fuente", cols, key=f"{key_prefix}_fuente"),
            "fecha": st.selectbox("Columna de Fecha", cols, key=f"{key_prefix}_fecha"),
            "calificacion": st.selectbox("Columna de Calificación (1-5)", cols, key=f"{key_prefix}_calif"),
            "comentario": st.selectbox("Columna de Comentario", cols, key=f"{key_prefix}_coment"),
        }

    return {
        "id": st.selectbox("Columna de ID de encuesta", cols, key=f"{key_prefix}_id"),
        "fecha": st.selectbox("Columna de Fecha", cols, key=f"{key_prefix}_fecha"),
        "nps": st.selectbox("Columna de NPS (0-10)", cols, key=f"{key_prefix}_nps"),
        "csat": st.selectbox("Columna de CSAT (1-5)", cols, key=f"{key_prefix}_csat"),
        "llegada": st.selectbox("Columna de Llegada (1-5)", cols, key=f"{key_prefix}_llegada"),
        "ces": st.selectbox("Columna de CES (1-5) - opcional", cols, key=f"{key_prefix}_ces"),
        "comentario": st.selectbox("Columna de Comentario", cols, key=f"{key_prefix}_coment"),
    }


def _mapping_is_valid(mapping: dict[str, str | None], source_type: str) -> bool:
    required_web = ["fuente", "fecha", "calificacion", "comentario"]
    required_survey = ["id", "fecha", "nps", "csat", "llegada", "comentario"]
    required = required_web if source_type == "WEB" else required_survey
    return all(mapping.get(field) and mapping.get(field) != "<Seleccionar>" for field in required)


if "hotel_name" not in st.session_state:
    st.session_state["hotel_name"] = "Hotel Demo"
if "api_key" not in st.session_state:
    st.session_state["api_key"] = ""

st.sidebar.header("Configuración")
st.session_state["hotel_name"] = st.sidebar.text_input(
    "Nombre del Hotel",
    value=st.session_state["hotel_name"],
)
st.session_state["api_key"] = st.sidebar.text_input(
    "API Key de OpenAI",
    value=st.session_state["api_key"],
    type="password",
    help="Se usará para procesar NLP con gpt-4o-mini.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Hard Reset")
confirm_reset = st.sidebar.checkbox("Confirmo que deseo borrar y reiniciar SQLite")
if st.sidebar.button("Hard Reset", type="primary"):
    if confirm_reset:
        with st.spinner("Ejecutando hard reset de la base..."):
            hard_reset_database()
            log_event("Hard reset ejecutado desde UI", "SUCCESS")
        st.sidebar.success("Base reiniciada correctamente.")
    else:
        st.sidebar.error("Debes confirmar antes de ejecutar Hard Reset.")

st.sidebar.markdown("---")
st.sidebar.caption(f"prompt_version: {PROMPT_VERSION}")

st.title("Plataforma de Analítica Hotelera con NLP")
st.caption("Ingesta de reseñas/encuestas, procesamiento NLP, dashboard e informe PDF en español.")

if sample_status["web"] or sample_status["survey"]:
    generated_msg = []
    if sample_status["web"]:
        generated_msg.append("web_reviews_sample.csv")
    if sample_status["survey"]:
        generated_msg.append("internal_surveys_sample.csv")
    st.info(f"Se generaron archivos de ejemplo: {', '.join(generated_msg)}")

tab_data, tab_nlp, tab_dash, tab_export = st.tabs(
    [
        "1) Gestión de datos",
        "2) Procesamiento NLP",
        "3) Dashboard de inspección",
        "4) Exportación",
    ]
)

with tab_data:
    st.subheader("Carga y mapeo manual")
    st.write("Carga archivos CSV/Excel para Reseñas Web y Encuestas. El mapeo de columnas es manual.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Archivo de ejemplo WEB**")
        st.code(str(WEB_SAMPLE_PATH))
    with col_b:
        st.markdown("**Archivo de ejemplo SURVEY**")
        st.code(str(SURVEY_SAMPLE_PATH))

    if st.button("Ingerir archivos de ejemplo en SQLite"):
        with st.spinner("Insertando archivos de ejemplo..."):
            result = _ingest_sample_files()
        st.success(
            f"Ingesta ejemplo completada. Insertados: {result['insertados']}, "
            f"Duplicados: {result['duplicados']}, Errores: {result['errores']}."
        )

    st.markdown("---")
    up_col1, up_col2 = st.columns(2)

    with up_col1:
        st.markdown("### Reseñas Web")
        web_file = st.file_uploader("Subir CSV/Excel de reseñas web", type=["csv", "xlsx", "xls"], key="web_upl")

        if web_file is not None:
            try:
                web_raw = load_file(web_file)
                st.dataframe(web_raw.head(10), use_container_width=True)
                web_map = _render_mapping_ui(web_raw, "WEB", "web_map")

                if st.button("Guardar reseñas web en SQLite"):
                    if not _mapping_is_valid(web_map, "WEB"):
                        st.error("Completa todas las columnas obligatorias para WEB.")
                    else:
                        web_norm = _normalize_web_df(web_raw, web_map)
                        result = insert_unified_feedback(web_norm)
                        st.success(
                            f"WEB guardado. Insertados: {result['insertados']}, "
                            f"Duplicados: {result['duplicados']}, Errores: {result['errores']}."
                        )
            except Exception as err:
                st.error(f"No se pudo procesar el archivo WEB: {err}")

    with up_col2:
        st.markdown("### Encuestas")
        survey_file = st.file_uploader(
            "Subir CSV/Excel de encuestas", type=["csv", "xlsx", "xls"], key="surv_upl"
        )

        if survey_file is not None:
            try:
                survey_raw = load_file(survey_file)
                st.dataframe(survey_raw.head(10), use_container_width=True)
                survey_map = _render_mapping_ui(survey_raw, "SURVEY", "survey_map")

                if st.button("Guardar encuestas en SQLite"):
                    if not _mapping_is_valid(survey_map, "SURVEY"):
                        st.error("Completa todas las columnas obligatorias para SURVEY.")
                    else:
                        survey_norm = _normalize_survey_df(survey_raw, survey_map)
                        result = insert_unified_feedback(survey_norm)
                        st.success(
                            f"SURVEY guardado. Insertados: {result['insertados']}, "
                            f"Duplicados: {result['duplicados']}, Errores: {result['errores']}."
                        )
            except Exception as err:
                st.error(f"No se pudo procesar el archivo SURVEY: {err}")

with tab_nlp:
    st.subheader("Procesamiento NLP de registros pendientes")
    pending_df = fetch_pending_feedback()
    st.metric("Pendientes por analizar", value=int(len(pending_df)))

    if len(pending_df) > 0:
        st.dataframe(pending_df[["id", "date", "source_type", "source_name", "text"]].head(20), use_container_width=True)

    if st.button("Analizar TODOS los registros pendientes", type="primary"):
        with st.spinner("Procesando NLP en lotes secuenciales de 10..."):
            summary = process_pending_feedback(pending_df, st.session_state["api_key"])

        if summary["failed"] == 0:
            st.success(
                f"Proceso completado. Procesados: {summary['procesados']}, "
                f"SUCCESS: {summary['success']}, fallback local: {summary['fallback']}."
            )
        else:
            st.warning(
                f"Proceso finalizado con fallos. Procesados: {summary['procesados']}, "
                f"SUCCESS: {summary['success']}, FAILED: {summary['failed']}, "
                f"fallback local: {summary['fallback']}."
            )

    if not st.session_state["api_key"]:
        st.info("Sin API Key, el sistema aplicará fallback local para clasificación NLP.")

with tab_dash:
    st.subheader("KPIs y gráficas interactivas")
    full_df = fetch_unified_with_analysis()
    analysis_df = prepare_analysis_dataframe(full_df)

    if analysis_df.empty:
        st.warning("No hay registros cargados. Ve a Gestión de datos para iniciar.")
    else:
        metrics = compute_global_metrics(analysis_df)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Total Registros", metrics["total_registros"])
        m2.metric("NPS Global", metrics["nps_global"])
        m3.metric("CSAT Global (%)", metrics["csat_global"])
        m4.metric("Sat. Llegada (%)", metrics["sat_llegada_global"])
        m5.metric("CES Global", metrics["ces_global"])
        m6.metric("Inconsistencias (%)", metrics["tasa_inconsistencias"])

        st.markdown("### Tabla comparativa WEB vs SURVEY")
        kpi_by_source = compute_kpis_by_source(analysis_df)
        st.dataframe(kpi_by_source, use_container_width=True)

        sent_df = sentiment_distribution(analysis_df)
        topic_df = topic_distribution(analysis_df)
        vol_df = temporal_volume(analysis_df)

        if not sent_df.empty:
            fig_sent = px.bar(
                sent_df,
                x="sentiment",
                y="count",
                color="source_type",
                barmode="group",
                template="plotly_white",
                title="Distribución de sentimiento por fuente",
            )
            st.plotly_chart(fig_sent, use_container_width=True)

        if not topic_df.empty:
            fig_topic = px.bar(
                topic_df,
                x="topic",
                y="count",
                color="source_type",
                barmode="group",
                template="plotly_white",
                title="Distribución de tópicos por fuente",
            )
            st.plotly_chart(fig_topic, use_container_width=True)

        if not vol_df.empty:
            fig_vol = px.line(
                vol_df,
                x="date",
                y="count",
                color="source_type",
                markers=True,
                template="plotly_white",
                title="Evolución temporal del volumen de comentarios",
            )
            st.plotly_chart(fig_vol, use_container_width=True)

        st.markdown("### Insights automáticos")
        for insight in generate_automatic_insights(analysis_df):
            st.write(f"- {insight}")

        gap = build_gap_analysis(analysis_df)
        st.markdown("### Gap Analysis")
        st.write(gap["resumen"])
        st.write(gap["brecha_principal"])

    st.markdown("---")
    st.markdown("### Logs de ejecución")
    logs_df = fetch_logs(limit=100)
    st.dataframe(logs_df, use_container_width=True)

with tab_export:
    st.subheader("Generación de informe PDF profesional")
    export_df = fetch_unified_with_analysis()

    if export_df.empty:
        st.warning("No hay datos para exportar. Carga y procesa registros antes de generar el informe.")
    else:
        output_pdf = Path("data") / "reporte_hotelero.pdf"

        if st.button("Generar PDF", type="primary"):
            with st.spinner("Construyendo informe PDF..."):
                pdf_path = generate_pdf_report(
                    hotel_name=st.session_state["hotel_name"],
                    analysis_df=export_df,
                    output_path=output_pdf,
                )
                log_event("PDF generado correctamente", "SUCCESS")
            st.success(f"Informe PDF generado en: {pdf_path}")

        if output_pdf.exists():
            with output_pdf.open("rb") as f:
                st.download_button(
                    label="Descargar informe PDF",
                    data=f.read(),
                    file_name=output_pdf.name,
                    mime="application/pdf",
                )
