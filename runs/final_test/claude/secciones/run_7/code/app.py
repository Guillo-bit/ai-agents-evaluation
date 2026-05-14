"""Aplicación principal Streamlit — Análisis de Experiencia del Huésped."""

import random
import os
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database as db
import sample_data
import nlp_engine
import kpis
import pdf_report

# ── Determinismo ──
random.seed(42)
np.random.seed(42)

PROMPT_VERSION = "v1.0"

# ── Inicialización ──
db.init_db()
sample_data.ensure_sample_files()

# ── Configuración de página ──
st.set_page_config(
    page_title="Análisis Hotelero — Experiencia del Huésped",
    page_icon="🏨",
    layout="wide",
)

# ═══════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════
with st.sidebar:
    st.header("Configuración")
    hotel_name = st.text_input("Nombre del Hotel", value="Mi Hotel")
    api_key = st.text_input("API Key de OpenAI", type="password")

    st.divider()
    st.subheader("Estado de la base de datos")
    total_fb = db.count_feedback()
    total_proc = db.count_processed()
    st.metric("Registros cargados", total_fb)
    st.metric("Registros procesados", total_proc)
    pending = total_fb - total_proc
    if pending > 0:
        st.warning(f"{pending} registros pendientes de procesar")

    st.divider()
    st.subheader("Mantenimiento")
    if st.button("Hard Reset", type="secondary"):
        st.session_state["confirm_reset"] = True

    if st.session_state.get("confirm_reset"):
        st.error("¿Confirmar borrado completo de la base de datos?")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Sí, borrar"):
                db.hard_reset()
                st.session_state["confirm_reset"] = False
                st.success("Base de datos reiniciada.")
                st.rerun()
        with col2:
            if st.button("Cancelar"):
                st.session_state["confirm_reset"] = False
                st.rerun()

# ═══════════════════════════════════════════
# PESTAÑAS
# ═══════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "Gestión de Datos",
    "Procesamiento NLP",
    "Dashboard de Inspección",
    "Exportación PDF",
])

# ═══════════════════════════════════════════
# TAB 1: GESTIÓN DE DATOS
# ═══════════════════════════════════════════
with tab1:
    st.header("Gestión de Datos")

    col_web, col_survey = st.columns(2)

    # ── Reseñas Web ──
    with col_web:
        st.subheader("Reseñas Web")

        use_sample_web = st.checkbox("Usar datos de ejemplo (Reseñas)", value=True)

        if use_sample_web:
            web_df = pd.read_csv(sample_data.WEB_PATH)
            st.success(f"Cargados {len(web_df)} registros de ejemplo")
        else:
            web_file = st.file_uploader("Subir CSV/Excel de Reseñas Web", type=["csv", "xlsx"], key="web_upload")
            web_df = None
            if web_file:
                if web_file.name.endswith(".csv"):
                    web_df = pd.read_csv(web_file)
                else:
                    web_df = pd.read_excel(web_file)
                st.success(f"Archivo cargado: {len(web_df)} filas")

        if web_df is not None and not web_df.empty:
            st.write("**Vista previa:**")
            st.dataframe(web_df.head(5), use_container_width=True)

            st.write("**Mapeo de columnas:**")
            cols = ["(ninguna)"] + list(web_df.columns)
            map_text_w = st.selectbox("Columna de Comentario", cols,
                                      index=cols.index("Comentario") if "Comentario" in cols else 0,
                                      key="map_text_w")
            map_rating_w = st.selectbox("Columna de Calificación (1-5)", cols,
                                        index=cols.index("Calificacion") if "Calificacion" in cols else 0,
                                        key="map_rating_w")
            map_date_w = st.selectbox("Columna de Fecha", cols,
                                      index=cols.index("Fecha") if "Fecha" in cols else 0,
                                      key="map_date_w")
            map_source_w = st.selectbox("Columna de Fuente", cols,
                                        index=cols.index("Fuente") if "Fuente" in cols else 0,
                                        key="map_source_w")

            if st.button("Cargar Reseñas Web a BD", key="load_web"):
                if map_text_w == "(ninguna)" or map_date_w == "(ninguna)":
                    st.error("Debes mapear al menos Comentario y Fecha.")
                else:
                    rows = []
                    for _, r in web_df.iterrows():
                        text = str(r[map_text_w]) if map_text_w != "(ninguna)" else ""
                        if not text or text == "nan":
                            continue
                        rows.append({
                            "text": text[:500],
                            "rating": float(r[map_rating_w]) if map_rating_w != "(ninguna)" and pd.notna(r.get(map_rating_w)) else None,
                            "date": str(r[map_date_w]) if map_date_w != "(ninguna)" else "",
                            "source_name": str(r[map_source_w]) if map_source_w != "(ninguna)" else "Web",
                            "source_type": "WEB",
                        })
                    inserted = db.insert_feedback(rows)
                    st.success(f"{inserted} reseñas web insertadas ({len(rows) - inserted} duplicados omitidos).")
                    st.rerun()

    # ── Encuestas ──
    with col_survey:
        st.subheader("Encuestas Internas")

        use_sample_survey = st.checkbox("Usar datos de ejemplo (Encuestas)", value=True)

        if use_sample_survey:
            survey_df = pd.read_csv(sample_data.SURVEY_PATH)
            st.success(f"Cargados {len(survey_df)} registros de ejemplo")
        else:
            survey_file = st.file_uploader("Subir CSV/Excel de Encuestas", type=["csv", "xlsx"], key="survey_upload")
            survey_df = None
            if survey_file:
                if survey_file.name.endswith(".csv"):
                    survey_df = pd.read_csv(survey_file)
                else:
                    survey_df = pd.read_excel(survey_file)
                st.success(f"Archivo cargado: {len(survey_df)} filas")

        if survey_df is not None and not survey_df.empty:
            st.write("**Vista previa:**")
            st.dataframe(survey_df.head(5), use_container_width=True)

            st.write("**Mapeo de columnas:**")
            cols_s = ["(ninguna)"] + list(survey_df.columns)
            map_text_s = st.selectbox("Columna de Comentario", cols_s,
                                      index=cols_s.index("Comentario") if "Comentario" in cols_s else 0,
                                      key="map_text_s")
            map_rating_s = st.selectbox("Columna de CSAT (1-5)", cols_s,
                                        index=cols_s.index("CSAT") if "CSAT" in cols_s else 0,
                                        key="map_rating_s")
            map_date_s = st.selectbox("Columna de Fecha", cols_s,
                                      index=cols_s.index("Fecha") if "Fecha" in cols_s else 0,
                                      key="map_date_s")
            map_source_s = st.selectbox("Columna de ID Encuesta", cols_s,
                                        index=cols_s.index("ID_Encuesta") if "ID_Encuesta" in cols_s else 0,
                                        key="map_source_s")

            if st.button("Cargar Encuestas a BD", key="load_survey"):
                if map_text_s == "(ninguna)" or map_date_s == "(ninguna)":
                    st.error("Debes mapear al menos Comentario y Fecha.")
                else:
                    rows = []
                    for _, r in survey_df.iterrows():
                        text = str(r[map_text_s]) if map_text_s != "(ninguna)" else ""
                        if not text or text == "nan":
                            continue
                        rows.append({
                            "text": text[:500],
                            "rating": float(r[map_rating_s]) if map_rating_s != "(ninguna)" and pd.notna(r.get(map_rating_s)) else None,
                            "date": str(r[map_date_s]) if map_date_s != "(ninguna)" else "",
                            "source_name": str(r[map_source_s]) if map_source_s != "(ninguna)" else "Encuesta",
                            "source_type": "SURVEY",
                        })
                    inserted = db.insert_feedback(rows)
                    st.success(f"{inserted} encuestas insertadas ({len(rows) - inserted} duplicados omitidos).")
                    st.rerun()

# ═══════════════════════════════════════════
# TAB 2: PROCESAMIENTO NLP
# ═══════════════════════════════════════════
with tab2:
    st.header("Procesamiento NLP")

    pending_ids = db.get_pending_ids()
    total_pending = len(pending_ids)

    if total_pending == 0:
        st.info("No hay registros pendientes de procesar. Carga datos en la pestaña anterior.")
    else:
        st.write(f"**{total_pending} registros pendientes** de análisis NLP.")
        st.write(f"Modelo: `gpt-4o-mini` | Batch size: {nlp_engine.BATCH_SIZE} | Prompt: `{PROMPT_VERSION}`")

        if not api_key:
            st.warning("Ingresa tu API Key de OpenAI en la barra lateral para continuar.")
        else:
            if st.button("Procesar todos los registros pendientes", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                def update_progress(pct):
                    progress_bar.progress(pct)
                    status_text.text(f"Procesando... {pct*100:.0f}%")

                with st.spinner("Ejecutando análisis NLP..."):
                    stats = nlp_engine.process_all(api_key, progress_callback=update_progress)

                progress_bar.progress(1.0)
                status_text.empty()

                if stats["failed"] > 0:
                    st.warning(
                        f"Completado: {stats['success']} exitosos, {stats['failed']} fallidos "
                        f"(se usó fallback local)."
                    )
                else:
                    st.success(f"Análisis completado: {stats['success']} registros procesados exitosamente.")

                st.rerun()

    # Mostrar registros ya procesados
    proc_count = db.count_processed()
    if proc_count > 0:
        st.divider()
        st.subheader(f"Registros procesados: {proc_count}")
        df_analysis = db.get_analysis_df()
        st.dataframe(
            df_analysis[["text", "rating", "source_type", "sentiment", "topic", "confidence",
                         "inconsistency_flag", "status"]].head(50),
            use_container_width=True,
        )

# ═══════════════════════════════════════════
# TAB 3: DASHBOARD
# ═══════════════════════════════════════════
with tab3:
    st.header("Dashboard de Inspección")

    df_analysis = db.get_analysis_df()

    if df_analysis.empty:
        st.info("No hay datos procesados. Ejecuta el análisis NLP primero.")
    else:
        # Enriquecer con columnas de encuesta
        df_feedback = db.get_all_feedback_df()
        merged = df_analysis.copy()

        # Mapear columnas extra de encuestas desde el CSV de ejemplo
        if os.path.exists(sample_data.SURVEY_PATH):
            survey_extra = pd.read_csv(sample_data.SURVEY_PATH)
            if "NPS" in survey_extra.columns:
                survey_fb = df_feedback[df_feedback["source_type"] == "SURVEY"]
                if not survey_fb.empty:
                    feedback_dates = survey_fb[["id", "date", "text"]].copy()
                    survey_extra_mapped = survey_extra.rename(columns={"Fecha": "date", "Comentario": "text"})
                    merge_key = pd.merge(
                        feedback_dates, survey_extra_mapped[["date", "text", "NPS", "CSAT", "Llegada"]],
                        on=["date", "text"], how="left",
                    )
                    extra_map = dict(zip(merge_key["id"], merge_key[["NPS", "CSAT", "Llegada"]].to_dict("records")))
                    merged["NPS"] = merged["unified_id"].map(lambda x: extra_map.get(x, {}).get("NPS"))
                    merged["CSAT"] = merged["unified_id"].map(lambda x: extra_map.get(x, {}).get("CSAT"))
                    merged["Llegada"] = merged["unified_id"].map(lambda x: extra_map.get(x, {}).get("Llegada"))

        # ── KPIs ──
        st.subheader("Indicadores Clave (KPIs)")
        kpi_cols = st.columns(5)

        web_avg = kpis.calc_web_avg_rating(merged)
        nps_val = kpis.calc_nps(merged)
        csat_val = kpis.calc_csat(merged)
        ces_val = kpis.calc_ces(merged)
        arrival_val = kpis.calc_arrival_satisfaction(merged)

        with kpi_cols[0]:
            st.metric("Calif. Web Promedio", f"{web_avg:.2f}/5" if web_avg else "N/A")
        with kpi_cols[1]:
            st.metric("NPS", f"{nps_val:.1f}" if nps_val is not None else "N/A")
        with kpi_cols[2]:
            st.metric("CSAT", f"{csat_val:.1f}%" if csat_val is not None else "N/A")
        with kpi_cols[3]:
            st.metric("CES", f"{ces_val:.2f}" if ces_val else "N/A")
        with kpi_cols[4]:
            st.metric("Sat. Llegada", f"{arrival_val:.1f}%" if arrival_val is not None else "N/A")

        inconsistency_rate = kpis.calc_inconsistency_rate(df_analysis)
        st.metric("Tasa de Inconsistencias", f"{inconsistency_rate:.1f}%")

        st.divider()

        # ── Gráficas ──
        chart_col1, chart_col2 = st.columns(2)

        # Sentimiento general
        with chart_col1:
            st.subheader("Distribución de Sentimiento")
            sent_dist = kpis.sentiment_distribution(df_analysis)
            color_map = {"Positivo": "#2ecc71", "Neutral": "#f39c12", "Negativo": "#e74c3c"}
            fig_sent = px.pie(
                sent_dist, values="count", names="sentiment",
                color="sentiment", color_discrete_map=color_map,
            )
            fig_sent.update_layout(template="plotly_white")
            st.plotly_chart(fig_sent, use_container_width=True)

        # Tópicos
        with chart_col2:
            st.subheader("Distribución de Tópicos")
            topic_dist = kpis.topic_distribution(df_analysis)
            fig_topic = px.bar(
                topic_dist, x="topic", y="count", color="topic",
                labels={"topic": "Tópico", "count": "Menciones"},
            )
            fig_topic.update_layout(template="plotly_white", showlegend=False)
            st.plotly_chart(fig_topic, use_container_width=True)

        st.divider()

        # Sentimiento por fuente
        st.subheader("Sentimiento por Fuente (WEB vs. SURVEY)")
        comp_col1, comp_col2 = st.columns(2)
        with comp_col1:
            st.write("**Reseñas Web**")
            web_sent = kpis.sentiment_distribution(df_analysis, "WEB")
            if not web_sent.empty:
                fig_web = px.pie(web_sent, values="count", names="sentiment",
                                 color="sentiment", color_discrete_map=color_map)
                fig_web.update_layout(template="plotly_white")
                st.plotly_chart(fig_web, use_container_width=True)
            else:
                st.info("Sin datos web")

        with comp_col2:
            st.write("**Encuestas Internas**")
            survey_sent = kpis.sentiment_distribution(df_analysis, "SURVEY")
            if not survey_sent.empty:
                fig_surv = px.pie(survey_sent, values="count", names="sentiment",
                                  color="sentiment", color_discrete_map=color_map)
                fig_surv.update_layout(template="plotly_white")
                st.plotly_chart(fig_surv, use_container_width=True)
            else:
                st.info("Sin datos de encuestas")

        st.divider()

        # Evolución temporal
        st.subheader("Evolución Temporal de Volumen")
        vol_df = kpis.temporal_volume(df_analysis)
        if not vol_df.empty:
            fig_vol = px.line(
                vol_df, x="month", y="count", color="source_type",
                markers=True,
                labels={"month": "Mes", "count": "Registros", "source_type": "Fuente"},
                color_discrete_map={"WEB": "#3498db", "SURVEY": "#e67e22"},
            )
            fig_vol.update_layout(template="plotly_white")
            st.plotly_chart(fig_vol, use_container_width=True)

        st.divider()

        # Gap Analysis
        st.subheader("Análisis de Brechas (Gap Analysis)")
        gap_df = kpis.gap_analysis(df_analysis)
        if not gap_df.empty:
            fig_gap = px.bar(
                gap_df, x="topic", y="pct_negativo", color="source_type",
                barmode="group",
                labels={"topic": "Tópico", "pct_negativo": "% Negativo", "source_type": "Fuente"},
                color_discrete_map={"WEB": "#3498db", "SURVEY": "#e67e22"},
            )
            fig_gap.update_layout(template="plotly_white")
            st.plotly_chart(fig_gap, use_container_width=True)
            st.dataframe(gap_df, use_container_width=True)

        st.divider()

        # Insights automáticos
        st.subheader("Insights Automáticos")
        insights = pdf_report._generate_insights(df_analysis, gap_df, merged)
        for ins in insights:
            st.write(f"- {ins}")

# ═══════════════════════════════════════════
# TAB 4: EXPORTACIÓN PDF
# ═══════════════════════════════════════════
with tab4:
    st.header("Exportación de Reporte PDF")

    df_analysis = db.get_analysis_df()
    df_feedback = db.get_all_feedback_df()

    if df_analysis.empty:
        st.info("No hay datos procesados. Ejecuta el análisis NLP antes de generar el reporte.")
    else:
        st.write(f"Se generará un reporte para **{hotel_name}** con **{len(df_analysis)} registros** analizados.")

        if st.button("Generar Reporte PDF", type="primary"):
            with st.spinner("Generando reporte PDF..."):
                # Enriquecer con datos extra de encuestas
                if os.path.exists(sample_data.SURVEY_PATH):
                    survey_extra = pd.read_csv(sample_data.SURVEY_PATH)
                    survey_fb = df_feedback[df_feedback["source_type"] == "SURVEY"]
                    if not survey_fb.empty and "NPS" in survey_extra.columns:
                        survey_extra_mapped = survey_extra.rename(columns={"Fecha": "date", "Comentario": "text"})
                        merge_key = pd.merge(
                            survey_fb[["id", "date", "text"]],
                            survey_extra_mapped[["date", "text", "NPS", "CSAT", "Llegada"]],
                            on=["date", "text"], how="left",
                        )
                        for col in ["NPS", "CSAT", "Llegada"]:
                            col_map = dict(zip(merge_key["id"], merge_key[col]))
                            df_feedback[col] = df_feedback["id"].map(col_map)

                try:
                    pdf_bytes = pdf_report.generate_pdf(hotel_name, df_feedback, df_analysis)
                    st.success("Reporte generado exitosamente.")
                    st.download_button(
                        label="Descargar Reporte PDF",
                        data=pdf_bytes,
                        file_name=f"reporte_{hotel_name.replace(' ', '_').lower()}.pdf",
                        mime="application/pdf",
                    )
                except Exception as e:
                    st.error(f"Error al generar el PDF: {e}")
                    st.info("Nota: La generación de gráficas en PDF requiere kaleido (`pip install kaleido`).")
