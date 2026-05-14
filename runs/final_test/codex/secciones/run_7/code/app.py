import random
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from data_manager import (
    ensure_sample_files,
    map_survey_to_unified,
    map_web_to_unified,
    normalize_survey_df,
    read_uploaded_or_sample,
)
from database import (
    PROMPT_VERSION,
    fetch_joined_feedback,
    fetch_logs,
    fetch_pending_feedback,
    get_counts,
    hard_reset,
    init_db,
    insert_unified_feedback,
    log_event,
    save_processed_batch,
)
from kpi_engine import (
    auto_insights,
    calculate_inconsistency_rate,
    calculate_survey_kpis,
    gap_analysis,
    sentiment_distribution,
    temporal_volume,
    topic_distribution,
    web_survey_kpi_table,
)
from nlp_engine import process_in_batches
from pdf_report import generate_pdf_report

random.seed(42)
np.random.seed(42)

st.set_page_config(page_title="Analizador Hotelero", layout="wide")


def _ensure_runtime() -> dict:
    init_db()
    samples = ensure_sample_files()
    if "survey_kpi_df" not in st.session_state:
        survey_sample = pd.read_csv(samples["survey_path"])
        if set(["Fecha", "NPS", "CSAT", "Llegada"]).issubset(survey_sample.columns):
            st.session_state["survey_kpi_df"] = normalize_survey_df(
                survey_sample, "Fecha", "NPS", "CSAT", "Llegada"
            )
        else:
            st.session_state["survey_kpi_df"] = pd.DataFrame(columns=["Fecha", "NPS", "CSAT", "Llegada"])
    return samples


def _source_selector(columns: list[str], label: str, key: str) -> str | None:
    options = ["(Ninguna)"] + columns
    selected = st.selectbox(label, options, key=key)
    return None if selected == "(Ninguna)" else selected


def _calc_inconsistency(rating: float | None, sentiment: str | None) -> int:
    if sentiment is None or rating is None:
        return 0
    try:
        value = float(rating)
    except (TypeError, ValueError):
        return 0
    if value >= 4 and sentiment == "Negativo":
        return 1
    if value <= 2 and sentiment == "Positivo":
        return 1
    return 0


def _render_sidebar() -> tuple[str, str]:
    st.sidebar.title("Configuracion")
    hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
    api_key = st.sidebar.text_input("API Key de OpenAI", type="password")
    st.sidebar.caption(f"prompt_version = {PROMPT_VERSION}")

    confirm_reset = st.sidebar.checkbox("Confirmar Hard Reset", value=False)
    if st.sidebar.button("Hard Reset", type="secondary"):
        if confirm_reset:
            hard_reset()
            st.session_state["survey_kpi_df"] = pd.DataFrame(columns=["Fecha", "NPS", "CSAT", "Llegada"])
            log_event("Hard Reset ejecutado")
            st.sidebar.success("Base SQLite reiniciada.")
            st.rerun()
        else:
            st.sidebar.error("Debes marcar la confirmacion para ejecutar el Hard Reset.")

    counts = get_counts()
    st.sidebar.markdown("### Estado")
    st.sidebar.write(f"Total: {counts['total']}")
    st.sidebar.write(f"Pendientes: {counts['pending']}")
    st.sidebar.write(f"Exitosos: {counts['success']}")
    st.sidebar.write(f"Fallidos: {counts['failed']}")

    return hotel_name, api_key


def _tab_data_management(samples: dict) -> None:
    st.subheader("Carga y mapeo de fuentes")
    info_sample = []
    if samples["created_web"]:
        info_sample.append("web_reviews_sample.csv")
    if samples["created_survey"]:
        info_sample.append("internal_surveys_sample.csv")
    if info_sample:
        st.success(f"Se generaron archivos de ejemplo: {', '.join(info_sample)}.")
    else:
        st.info("Se reutilizaron archivos de ejemplo existentes en /data.")

    col_web, col_survey = st.columns(2)

    with col_web:
        st.markdown("### Reseñas Web")
        web_file = st.file_uploader("Archivo reseñas (CSV/Excel)", type=["csv", "xlsx", "xls"], key="web_file")
        web_df = read_uploaded_or_sample(web_file, samples["web_path"])
        st.dataframe(web_df.head(8), use_container_width=True)
        web_cols = web_df.columns.tolist()

        web_date_col = st.selectbox("Columna Fecha (WEB)", web_cols, key="web_date_col")
        web_rating_col = st.selectbox("Columna Calificación (WEB)", web_cols, key="web_rating_col")
        web_text_col = st.selectbox("Columna Comentario (WEB)", web_cols, key="web_text_col")
        web_source_col = _source_selector(web_cols, "Columna Fuente (opcional)", key="web_source_col")
        web_default_source = st.text_input("Nombre fuente por defecto (WEB)", value="WEB_UPLOAD")

        if st.button("Guardar Reseñas Web en SQLite", use_container_width=True):
            with st.spinner("Insertando reseñas web..."):
                records = map_web_to_unified(
                    web_df,
                    date_col=web_date_col,
                    rating_col=web_rating_col,
                    text_col=web_text_col,
                    source_col=web_source_col,
                    default_source=web_default_source,
                )
                stats = insert_unified_feedback(records)
                log_event(f"Ingesta WEB completada. inserted={stats['inserted']} ignored={stats['ignored']}")
            st.success(f"WEB: insertados={stats['inserted']} | duplicados ignorados={stats['ignored']}")

    with col_survey:
        st.markdown("### Encuestas Internas")
        survey_file = st.file_uploader(
            "Archivo encuestas (CSV/Excel)", type=["csv", "xlsx", "xls"], key="survey_file"
        )
        survey_df = read_uploaded_or_sample(survey_file, samples["survey_path"])
        st.dataframe(survey_df.head(8), use_container_width=True)
        survey_cols = survey_df.columns.tolist()

        sv_date_col = st.selectbox("Columna Fecha (SURVEY)", survey_cols, key="sv_date_col")
        sv_text_col = st.selectbox("Columna Comentario (SURVEY)", survey_cols, key="sv_text_col")

        default_rating_idx = survey_cols.index("CSAT") if "CSAT" in survey_cols else 0
        sv_rating_col = st.selectbox(
            "Columna Rating para inconsistencia (SURVEY)",
            survey_cols,
            index=default_rating_idx,
            key="sv_rating_col",
        )
        sv_source_col = _source_selector(survey_cols, "Columna Source/ID (opcional)", key="sv_source_col")
        sv_default_source = st.text_input("Nombre fuente por defecto (SURVEY)", value="SURVEY_UPLOAD")

        nps_default_idx = survey_cols.index("NPS") if "NPS" in survey_cols else 0
        csat_default_idx = survey_cols.index("CSAT") if "CSAT" in survey_cols else 0
        llegada_default_idx = survey_cols.index("Llegada") if "Llegada" in survey_cols else 0
        sv_nps_col = st.selectbox("Columna NPS", survey_cols, index=nps_default_idx, key="sv_nps_col")
        sv_csat_col = st.selectbox("Columna CSAT", survey_cols, index=csat_default_idx, key="sv_csat_col")
        sv_llegada_col = st.selectbox(
            "Columna Llegada (1-5)", survey_cols, index=llegada_default_idx, key="sv_llegada_col"
        )

        if st.button("Guardar Encuestas en SQLite", use_container_width=True):
            with st.spinner("Insertando encuestas y normalizando KPIs..."):
                records = map_survey_to_unified(
                    survey_df,
                    date_col=sv_date_col,
                    text_col=sv_text_col,
                    rating_col=sv_rating_col,
                    source_col=sv_source_col,
                    default_source=sv_default_source,
                )
                stats = insert_unified_feedback(records)
                survey_kpi_df = normalize_survey_df(
                    survey_df,
                    date_col=sv_date_col,
                    nps_col=sv_nps_col,
                    csat_col=sv_csat_col,
                    llegada_col=sv_llegada_col,
                )
                existing = st.session_state.get("survey_kpi_df", pd.DataFrame())
                combined = pd.concat([existing, survey_kpi_df], ignore_index=True)
                combined = combined.drop_duplicates().sort_values("Fecha")
                st.session_state["survey_kpi_df"] = combined
                log_event(f"Ingesta SURVEY completada. inserted={stats['inserted']} ignored={stats['ignored']}")
            st.success(f"SURVEY: insertados={stats['inserted']} | duplicados ignorados={stats['ignored']}")


def _tab_nlp(api_key: str) -> None:
    st.subheader("Procesamiento NLP de pendientes")
    pending = fetch_pending_feedback()
    st.write(f"Registros pendientes: **{len(pending)}**")

    if st.button("Analizar TODOS los pendientes", type="primary"):
        if not pending:
            st.info("No hay pendientes por analizar.")
            return

        success_count = 0
        failed_count = 0
        id_to_rating = {int(r["id"]): r.get("rating") for r in pending}

        with st.spinner("Procesando lotes secuenciales de 10 registros..."):
            for i, batch_results in enumerate(process_in_batches(pending, api_key=api_key, batch_size=10), start=1):
                for row in batch_results:
                    if row["status"] == "SUCCESS":
                        row["inconsistency_flag"] = _calc_inconsistency(
                            id_to_rating.get(int(row["unified_id"])),
                            row.get("sentiment"),
                        )
                        success_count += 1
                    else:
                        row["inconsistency_flag"] = 0
                        failed_count += 1
                save_processed_batch(batch_results)
                log_event(f"Lote NLP #{i} guardado. filas={len(batch_results)}")

        st.success(f"Procesamiento terminado. SUCCESS={success_count} | FAILED={failed_count}")

    with st.expander("Ver ultimos logs", expanded=False):
        logs = fetch_logs(limit=60)
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True)
        else:
            st.caption("Sin logs aun.")


def _tab_dashboard() -> None:
    st.subheader("Dashboard de inspeccion")
    joined = fetch_joined_feedback()
    if not joined:
        st.warning("No hay datos en SQLite. Carga datos en la pestaña Gestion de datos.")
        return

    analysis_df = pd.DataFrame(joined)
    survey_df = st.session_state.get("survey_kpi_df", pd.DataFrame(columns=["Fecha", "NPS", "CSAT", "Llegada"]))

    survey_kpis = calculate_survey_kpis(survey_df)
    inconsistency_rate = calculate_inconsistency_rate(analysis_df)
    counts = get_counts()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total registros", counts["total"])
    m2.metric("Pendientes NLP", counts["pending"])
    m3.metric("Tasa inconsistencias", f"{inconsistency_rate:.2f}%")
    m4.metric("NPS (encuestas)", f"{survey_kpis['nps']:.2f}")

    st.markdown("### KPIs internos (Encuestas)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sat. Llegada", f"{survey_kpis['sat_llegada']:.2f}%")
    c2.metric("CSAT", f"{survey_kpis['csat']:.2f}%")
    c3.metric("CES", f"{survey_kpis['ces']:.2f}")
    c4.metric("Inconsistencias", f"{inconsistency_rate:.2f}%")

    st.markdown("### Comparativa WEB vs SURVEY")
    comp = web_survey_kpi_table(analysis_df, survey_df)
    st.dataframe(comp, use_container_width=True)

    st.markdown("### Sentimiento por fuente")
    sent_df = sentiment_distribution(analysis_df)
    if sent_df.empty:
        st.info("No hay resultados NLP exitosos para graficar sentimiento.")
    else:
        fig_sent = px.bar(
            sent_df,
            x="sentiment",
            y="count",
            color="source_type",
            barmode="group",
            template="plotly_white",
            labels={"sentiment": "Sentimiento", "count": "Volumen", "source_type": "Fuente"},
        )
        st.plotly_chart(fig_sent, use_container_width=True)

    st.markdown("### Topicos por fuente")
    topic_df = topic_distribution(analysis_df)
    if topic_df.empty:
        st.info("No hay resultados NLP exitosos para graficar topicos.")
    else:
        fig_topic = px.bar(
            topic_df,
            x="topic",
            y="count",
            color="source_type",
            barmode="group",
            template="plotly_white",
            labels={"topic": "Topico", "count": "Volumen", "source_type": "Fuente"},
        )
        st.plotly_chart(fig_topic, use_container_width=True)

    st.markdown("### Evolucion temporal de volumen")
    vol_df = temporal_volume(analysis_df)
    if vol_df.empty:
        st.info("No hay volumen temporal disponible.")
    else:
        fig_vol = px.line(
            vol_df,
            x="fecha",
            y="count",
            color="source_type",
            markers=True,
            template="plotly_white",
            labels={"fecha": "Fecha", "count": "Volumen", "source_type": "Fuente"},
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    st.markdown("### Gap Analysis e Insights automaticos")
    gaps = gap_analysis(analysis_df)
    st.write(
        f"Brecha sentimiento positivo (WEB - SURVEY): **{gaps['gap_sentimiento_pp']:.2f} pp** | "
        f"Topico WEB: **{gaps['topico_web']}** | Topico SURVEY: **{gaps['topico_encuestas']}**"
    )
    for insight in auto_insights(analysis_df, survey_df):
        st.write(f"- {insight}")


def _tab_export(hotel_name: str) -> None:
    st.subheader("Exportacion de informe PDF")
    joined = fetch_joined_feedback()
    if not joined:
        st.warning("No hay datos para exportar. Primero carga y procesa informacion.")
        return

    analysis_df = pd.DataFrame(joined)
    survey_df = st.session_state.get("survey_kpi_df", pd.DataFrame(columns=["Fecha", "NPS", "CSAT", "Llegada"]))
    pdf_path = Path("data/reporte_hotelero.pdf")

    if st.button("Generar PDF profesional", type="primary"):
        with st.spinner("Construyendo informe PDF..."):
            output = generate_pdf_report(hotel_name=hotel_name, analysis_df=analysis_df, survey_df=survey_df, output_path=str(pdf_path))
            log_event(f"PDF generado en {output}")
        st.success(f"PDF generado: {output}")

    if pdf_path.exists():
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="Descargar reporte PDF",
                data=f.read(),
                file_name=pdf_path.name,
                mime="application/pdf",
                use_container_width=True,
            )
    else:
        st.info("Aun no se ha generado el PDF.")


def main() -> None:
    st.title("Analizador Hotelero Integral (Streamlit)")
    st.caption("Interfaz y salida 100% en español | procesamiento determinista | prompt_version v1.0")

    samples = _ensure_runtime()
    hotel_name, api_key = _render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Gestion de datos", "Procesamiento NLP", "Dashboard de inspeccion", "Exportacion"]
    )

    with tab1:
        _tab_data_management(samples)
    with tab2:
        _tab_nlp(api_key)
    with tab3:
        _tab_dashboard()
    with tab4:
        _tab_export(hotel_name)


if __name__ == "__main__":
    main()
