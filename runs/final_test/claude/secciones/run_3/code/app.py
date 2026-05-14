"""Aplicación principal Streamlit — interfaz 100% en español."""

import random
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

random.seed(42)
np.random.seed(42)

import database as db
import data_generator
from nlp_processor import process_pending
from kpis import compute_kpis, get_gap_analysis
from pdf_report import generate_pdf

PROMPT_VERSION = "v1.0"

# ── Inicialización ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
)

db.init_db()
created_files = data_generator.ensure_sample_data()

# ── Sidebar ─────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Configuración")
    hotel_name = st.text_input("Nombre del Hotel", value="Mi Hotel")
    api_key = st.text_input("API Key de OpenAI", type="password")

    st.divider()
    fb_count = db.get_feedback_count()
    an_count = db.get_analysis_count()
    st.metric("Registros cargados", fb_count)
    st.metric("Registros analizados", an_count)

    st.divider()
    if st.button("Hard Reset", type="secondary"):
        st.session_state["confirm_reset"] = True

    if st.session_state.get("confirm_reset"):
        st.warning("¿Está seguro? Se borrarán TODOS los datos.")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Confirmar"):
                db.hard_reset()
                st.session_state["confirm_reset"] = False
                st.success("Base de datos reiniciada.")
                st.rerun()
        with col2:
            if st.button("Cancelar"):
                st.session_state["confirm_reset"] = False
                st.rerun()

if created_files:
    st.toast(f"Archivos de ejemplo generados: {len(created_files)}")

# ── Pestañas ────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "📂 Gestión de Datos",
    "🔬 Procesamiento NLP",
    "📊 Dashboard",
    "📄 Exportación PDF",
])

# ════════════════════════════════════════════════════════════════════════════════
# PESTAÑA 1: GESTIÓN DE DATOS
# ════════════════════════════════════════════════════════════════════════════════

with tab1:
    st.header("Gestión de Datos")

    col_web, col_survey = st.columns(2)

    # ── Reseñas Web ──────────────────────────────────────────────────────────
    with col_web:
        st.subheader("Reseñas Web")
        web_file = st.file_uploader(
            "Cargar archivo de reseñas (CSV/Excel)",
            type=["csv", "xlsx"],
            key="web_upload",
        )

        if web_file is not None:
            if web_file.name.endswith(".csv"):
                df_web = pd.read_csv(web_file)
            else:
                df_web = pd.read_excel(web_file)

            st.dataframe(df_web.head(10), use_container_width=True)

            st.markdown("**Mapeo de columnas:**")
            cols = [""] + list(df_web.columns)
            col_text_web = st.selectbox("Columna de Comentario (Web)", cols, key="web_text")
            col_rating_web = st.selectbox("Columna de Calificación (Web)", cols, key="web_rating")
            col_date_web = st.selectbox("Columna de Fecha (Web)", cols, key="web_date")
            col_source_web = st.selectbox("Columna de Fuente (Web)", cols, key="web_source")

            if st.button("Cargar Reseñas Web", type="primary"):
                if not col_text_web:
                    st.error("Debe seleccionar la columna de comentario.")
                else:
                    records = []
                    for _, row in df_web.iterrows():
                        text = str(row.get(col_text_web, "")).strip()
                        if not text or text == "nan":
                            continue
                        records.append({
                            "text": text,
                            "rating": float(row[col_rating_web]) if col_rating_web and pd.notna(row.get(col_rating_web)) else None,
                            "date": str(row[col_date_web]) if col_date_web and pd.notna(row.get(col_date_web)) else "",
                            "source_name": str(row[col_source_web]) if col_source_web and pd.notna(row.get(col_source_web)) else "Web",
                            "source_type": "WEB",
                        })

                    if records:
                        with st.spinner("Insertando registros..."):
                            inserted = db.insert_feedback(records)
                        st.success(f"Se insertaron {inserted} reseñas web ({len(records) - inserted} duplicados ignorados).")
                        st.rerun()
                    else:
                        st.warning("No se encontraron registros válidos.")

    # ── Encuestas ────────────────────────────────────────────────────────────
    with col_survey:
        st.subheader("Encuestas Internas")
        survey_file = st.file_uploader(
            "Cargar archivo de encuestas (CSV/Excel)",
            type=["csv", "xlsx"],
            key="survey_upload",
        )

        if survey_file is not None:
            if survey_file.name.endswith(".csv"):
                df_survey = pd.read_csv(survey_file)
            else:
                df_survey = pd.read_excel(survey_file)

            st.dataframe(df_survey.head(10), use_container_width=True)

            st.markdown("**Mapeo de columnas:**")
            cols_s = [""] + list(df_survey.columns)
            col_text_surv = st.selectbox("Columna de Comentario (Encuesta)", cols_s, key="surv_text")
            col_rating_surv = st.selectbox("Columna de CSAT (Encuesta)", cols_s, key="surv_rating")
            col_date_surv = st.selectbox("Columna de Fecha (Encuesta)", cols_s, key="surv_date")
            col_id_surv = st.selectbox("Columna de ID Encuesta", cols_s, key="surv_source")
            col_nps_surv = st.selectbox("Columna de NPS (Encuesta)", cols_s, key="surv_nps")
            col_llegada_surv = st.selectbox("Columna de Llegada (Encuesta)", cols_s, key="surv_llegada")

            if st.button("Cargar Encuestas", type="primary"):
                if not col_text_surv:
                    st.error("Debe seleccionar la columna de comentario.")
                else:
                    records = []
                    for _, row in df_survey.iterrows():
                        text = str(row.get(col_text_surv, "")).strip()
                        if not text or text == "nan":
                            continue
                        records.append({
                            "text": text,
                            "rating": float(row[col_rating_surv]) if col_rating_surv and pd.notna(row.get(col_rating_surv)) else None,
                            "date": str(row[col_date_surv]) if col_date_surv and pd.notna(row.get(col_date_surv)) else "",
                            "source_name": str(row[col_id_surv]) if col_id_surv and pd.notna(row.get(col_id_surv)) else "Encuesta",
                            "source_type": "SURVEY",
                        })

                    # Guardar NPS y Llegada en session_state para KPIs
                    nps_map = {}
                    llegada_map = {}
                    for _, row in df_survey.iterrows():
                        text = str(row.get(col_text_surv, "")).strip()
                        date = str(row.get(col_date_surv, "")) if col_date_surv else ""
                        key = f"{text}{date}"
                        if col_nps_surv and pd.notna(row.get(col_nps_surv)):
                            nps_map[key] = float(row[col_nps_surv])
                        if col_llegada_surv and pd.notna(row.get(col_llegada_surv)):
                            llegada_map[key] = float(row[col_llegada_surv])

                    st.session_state["nps_map"] = nps_map
                    st.session_state["llegada_map"] = llegada_map

                    if records:
                        with st.spinner("Insertando registros..."):
                            inserted = db.insert_feedback(records)
                        st.success(f"Se insertaron {inserted} encuestas ({len(records) - inserted} duplicados ignorados).")
                        st.rerun()
                    else:
                        st.warning("No se encontraron registros válidos.")

    # ── Vista de datos cargados ──────────────────────────────────────────────
    st.divider()
    st.subheader("Datos Cargados en el Sistema")
    all_data = db.get_all_feedback_with_analysis()
    if all_data:
        df_loaded = pd.DataFrame(all_data)
        st.dataframe(df_loaded, use_container_width=True, height=300)
    else:
        st.info("No hay datos cargados. Suba archivos de reseñas y/o encuestas.")


# ════════════════════════════════════════════════════════════════════════════════
# PESTAÑA 2: PROCESAMIENTO NLP
# ════════════════════════════════════════════════════════════════════════════════

with tab2:
    st.header("Procesamiento NLP")

    pending = db.get_pending_feedback()
    st.info(f"Registros pendientes de análisis: **{len(pending)}**")

    if not pending:
        st.success("Todos los registros han sido procesados.")
    else:
        if not api_key:
            st.warning("Ingrese su API Key de OpenAI en la barra lateral para procesar.")
        else:
            if st.button("Analizar Todos los Registros Pendientes", type="primary"):
                progress_bar = st.progress(0, text="Procesando registros...")
                status_text = st.empty()

                def update_progress(pct):
                    progress_bar.progress(pct, text=f"Procesando... {pct*100:.0f}%")

                with st.spinner("Procesando con gpt-4o-mini..."):
                    stats = process_pending(api_key, progress_callback=update_progress)

                progress_bar.progress(1.0, text="¡Completado!")
                st.success(
                    f"Procesamiento completado: {stats['success']} exitosos, "
                    f"{stats['failed']} fallidos de {stats['total']} total."
                )
                db.log_event(
                    event="NLP_BATCH_COMPLETE",
                    latency_ms=0,
                    status="SUCCESS",
                    prompt_version=PROMPT_VERSION,
                )
                st.rerun()

    # Mostrar resultados procesados
    st.divider()
    st.subheader("Resultados del Análisis")
    all_data = db.get_all_feedback_with_analysis()
    processed = [r for r in all_data if r.get("sentiment")]
    if processed:
        df_proc = pd.DataFrame(processed)
        st.dataframe(
            df_proc[["text", "source_type", "sentiment", "topic", "confidence",
                      "inconsistency_flag", "status"]],
            use_container_width=True,
            height=400,
        )
    else:
        st.info("No hay resultados de análisis todavía.")

    # Logs
    st.divider()
    st.subheader("Registro de Eventos (Logs)")
    logs = db.get_logs()
    if logs:
        df_logs = pd.DataFrame(logs)
        st.dataframe(df_logs, use_container_width=True, height=200)
    else:
        st.info("No hay eventos registrados.")


# ════════════════════════════════════════════════════════════════════════════════
# PESTAÑA 3: DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════

with tab3:
    st.header("Dashboard de Inspección")

    all_data = db.get_all_feedback_with_analysis()
    if not all_data:
        st.info("No hay datos para mostrar. Cargue datos y ejecute el procesamiento NLP.")
    else:
        df_dash = pd.DataFrame(all_data)

        # Inyectar NPS y Llegada desde session_state
        nps_map = st.session_state.get("nps_map", {})
        llegada_map = st.session_state.get("llegada_map", {})
        df_dash["nps_score"] = df_dash.apply(
            lambda r: nps_map.get(f"{r['text']}{r['date']}"), axis=1
        )
        df_dash["llegada_score"] = df_dash.apply(
            lambda r: llegada_map.get(f"{r['text']}{r['date']}"), axis=1
        )

        kpi_data = compute_kpis(df_dash)
        gaps = get_gap_analysis(df_dash)

        # ── KPIs ──
        st.subheader("Indicadores Clave (KPIs)")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Sat. Llegada", f"{kpi_data['sat_llegada']:.1f}%")
        k2.metric("NPS", f"{kpi_data['nps']:.1f}")
        k3.metric("CSAT", f"{kpi_data['csat']:.1f}%")
        k4.metric("CES", f"{kpi_data['ces']:.2f}")
        k5.metric("Inconsistencias", f"{kpi_data['tasa_inconsistencias']:.1f}%")

        st.divider()

        # ── Gráficas ──
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            if kpi_data["sentiment_distribution"]:
                labels = list(kpi_data["sentiment_distribution"].keys())
                values = list(kpi_data["sentiment_distribution"].values())
                colors = {"Positivo": "#27ae60", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
                bar_colors = [colors.get(l, "#95a5a6") for l in labels]

                fig_sent = go.Figure(data=[go.Bar(x=labels, y=values, marker_color=bar_colors)])
                fig_sent.update_layout(
                    title="Distribución de Sentimiento",
                    template="plotly_white",
                    height=400,
                )
                st.plotly_chart(fig_sent, use_container_width=True)

        with col_g2:
            if kpi_data["topic_distribution"]:
                labels = list(kpi_data["topic_distribution"].keys())
                values = list(kpi_data["topic_distribution"].values())

                fig_topic = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.4)])
                fig_topic.update_layout(
                    title="Distribución de Tópicos",
                    template="plotly_white",
                    height=400,
                )
                st.plotly_chart(fig_topic, use_container_width=True)

        # ── Brecha Web vs Encuestas ──
        st.divider()
        st.subheader("Análisis de Brechas: Web vs. Encuestas")

        if gaps:
            sentiment_gaps = [g for g in gaps if g["dimension"] == "Sentimiento"]
            if sentiment_gaps:
                cats = [g["categoria"] for g in sentiment_gaps]
                web_vals = [g["web_pct"] for g in sentiment_gaps]
                surv_vals = [g["survey_pct"] for g in sentiment_gaps]

                fig_gap = go.Figure()
                fig_gap.add_trace(go.Bar(name="Web", x=cats, y=web_vals, marker_color="#2e86c1"))
                fig_gap.add_trace(go.Bar(name="Encuestas", x=cats, y=surv_vals, marker_color="#e67e22"))
                fig_gap.update_layout(
                    title="Brecha de Sentimiento: Web vs. Encuestas",
                    barmode="group", template="plotly_white",
                    yaxis_title="Porcentaje (%)", height=400,
                )
                st.plotly_chart(fig_gap, use_container_width=True)

            df_gaps = pd.DataFrame(gaps)
            st.dataframe(df_gaps, use_container_width=True)
        else:
            st.info("Se necesitan datos de ambas fuentes (Web y Encuestas) para el análisis de brechas.")

        # ── Evolución temporal ──
        st.divider()
        st.subheader("Evolución Temporal")
        df_temp = df_dash.copy()
        df_temp["date"] = pd.to_datetime(df_temp["date"], errors="coerce")
        df_temp = df_temp.dropna(subset=["date"])

        if not df_temp.empty:
            df_temp["month"] = df_temp["date"].dt.to_period("M").astype(str)
            monthly = df_temp.groupby(["month", "source_type"]).size().reset_index(name="count")

            fig_time = go.Figure()
            for stype in ["WEB", "SURVEY"]:
                subset = monthly[monthly["source_type"] == stype]
                fig_time.add_trace(go.Scatter(
                    x=subset["month"], y=subset["count"],
                    mode="lines+markers", name=stype,
                ))
            fig_time.update_layout(
                title="Volumen mensual de feedback",
                template="plotly_white",
                yaxis_title="Cantidad", height=400,
            )
            st.plotly_chart(fig_time, use_container_width=True)

        # ── Insights automáticos ──
        st.divider()
        st.subheader("Insights Automáticos")

        insights = []
        sd = kpi_data.get("sentiment_distribution", {})
        if sd:
            dominant = max(sd, key=sd.get)
            insights.append(f"El sentimiento predominante es **{dominant}** con {sd[dominant]} registros.")

        td = kpi_data.get("topic_distribution", {})
        if td:
            top_topic = max(td, key=td.get)
            insights.append(f"El tópico más mencionado es **{top_topic}** con {td[top_topic]} menciones.")

        if kpi_data["tasa_inconsistencias"] > 10:
            insights.append(
                f"La tasa de inconsistencias es del **{kpi_data['tasa_inconsistencias']:.1f}%**, "
                "lo cual sugiere discrepancias entre calificaciones numéricas y comentarios textuales."
            )

        sentiment_gaps = [g for g in gaps if g["dimension"] == "Sentimiento"]
        for g in sentiment_gaps:
            if abs(g["gap"]) > 10:
                direction = "más alta en web" if g["gap"] > 0 else "más alta en encuestas"
                insights.append(
                    f"Se detecta una brecha significativa en **{g['categoria']}** "
                    f"({direction}, diferencia de {abs(g['gap']):.1f}pp)."
                )

        if insights:
            for insight in insights:
                st.markdown(f"- {insight}")
        else:
            st.info("Procese los datos para generar insights automáticos.")


# ════════════════════════════════════════════════════════════════════════════════
# PESTAÑA 4: EXPORTACIÓN PDF
# ════════════════════════════════════════════════════════════════════════════════

with tab4:
    st.header("Exportación de Informe PDF")

    all_data = db.get_all_feedback_with_analysis()
    processed = [r for r in all_data if r.get("sentiment")]

    if not processed:
        st.info("No hay datos procesados. Complete el análisis NLP primero.")
    else:
        st.write(f"Se incluirán **{len(processed)}** registros analizados en el informe.")

        if st.button("Generar Informe PDF", type="primary"):
            with st.spinner("Generando informe PDF..."):
                df_pdf = pd.DataFrame(all_data)

                # Inyectar NPS y Llegada
                nps_map = st.session_state.get("nps_map", {})
                llegada_map = st.session_state.get("llegada_map", {})
                df_pdf["nps_score"] = df_pdf.apply(
                    lambda r: nps_map.get(f"{r['text']}{r['date']}"), axis=1
                )
                df_pdf["llegada_score"] = df_pdf.apply(
                    lambda r: llegada_map.get(f"{r['text']}{r['date']}"), axis=1
                )

                pdf_bytes = generate_pdf(df_pdf, hotel_name)

            st.success("Informe generado exitosamente.")
            st.download_button(
                label="Descargar Informe PDF",
                data=pdf_bytes,
                file_name=f"informe_feedback_{hotel_name.replace(' ', '_')}.pdf",
                mime="application/pdf",
            )

            db.log_event(
                event="PDF_GENERATED",
                latency_ms=0,
                status="SUCCESS",
                prompt_version=PROMPT_VERSION,
            )
