"""Aplicación principal Streamlit — Análisis de Feedback Hotelero."""

import random
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

random.seed(42)
np.random.seed(42)

import database
import sample_data
import nlp_engine
import kpis
import pdf_report

PROMPT_VERSION = "v1.0"

# ---------------------------------------------------------------------------
# Inicialización
# ---------------------------------------------------------------------------

database.init_db()
sample_data.ensure_sample_data()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Feedback Hotelero", page_icon="🏨", layout="wide")

st.sidebar.title("Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
if st.sidebar.button("Hard Reset", type="secondary"):
    st.session_state["confirm_reset"] = True

if st.session_state.get("confirm_reset"):
    st.sidebar.warning("¿Está seguro? Se borrarán todos los datos procesados.")
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Confirmar"):
        database.hard_reset()
        database.init_db()
        st.session_state["confirm_reset"] = False
        st.sidebar.success("Base de datos reiniciada.")
        st.rerun()
    if col2.button("Cancelar"):
        st.session_state["confirm_reset"] = False
        st.rerun()

# ---------------------------------------------------------------------------
# Pestañas
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "Gestión de Datos",
    "Procesamiento NLP",
    "Dashboard",
    "Exportación PDF",
])

# ======================== TAB 1: GESTIÓN DE DATOS =========================

with tab1:
    st.header("Gestión de Datos")
    st.markdown("Cargue archivos CSV o Excel con reseñas web y/o encuestas internas.")

    # --- Reseñas Web ---
    st.subheader("Reseñas Web")

    web_source = st.radio(
        "Origen de datos (Web):",
        ["Archivo de ejemplo", "Subir archivo"],
        key="web_source",
        horizontal=True,
    )

    web_df = None
    if web_source == "Archivo de ejemplo":
        if os.path.exists(sample_data.WEB_REVIEWS_PATH):
            web_df = pd.read_csv(sample_data.WEB_REVIEWS_PATH)
            st.success(f"Datos de ejemplo cargados: {len(web_df)} registros.")
            st.dataframe(web_df.head(10), use_container_width=True)
    else:
        web_file = st.file_uploader("Subir CSV/Excel de reseñas web", type=["csv", "xlsx"], key="web_upload")
        if web_file:
            if web_file.name.endswith(".xlsx"):
                web_df = pd.read_excel(web_file)
            else:
                web_df = pd.read_csv(web_file)
            st.dataframe(web_df.head(10), use_container_width=True)

    if web_df is not None:
        st.markdown("**Mapeo de columnas (Reseñas Web):**")
        cols = list(web_df.columns)
        col_text = st.selectbox("Columna de Comentario (Web)", cols, index=cols.index("Comentario") if "Comentario" in cols else 0, key="web_text")
        col_rating = st.selectbox("Columna de Calificación (Web)", cols, index=cols.index("Calificacion") if "Calificacion" in cols else 0, key="web_rating")
        col_date = st.selectbox("Columna de Fecha (Web)", cols, index=cols.index("Fecha") if "Fecha" in cols else 0, key="web_date")
        col_source = st.selectbox("Columna de Fuente (Web)", cols, index=cols.index("Fuente") if "Fuente" in cols else 0, key="web_source_col")

        if st.button("Cargar Reseñas Web a la Base de Datos", key="load_web"):
            records = []
            for _, row in web_df.iterrows():
                text = str(row[col_text]).strip()
                if not text or text.lower() == "nan":
                    continue
                records.append({
                    "text": text[:500],
                    "rating": float(row[col_rating]) if pd.notna(row[col_rating]) else None,
                    "date": str(row[col_date]),
                    "source_name": str(row[col_source]),
                    "source_type": "WEB",
                })
            if records:
                inserted = database.insert_feedback(records)
                st.success(f"{inserted} reseñas web insertadas ({len(records) - inserted} duplicadas omitidas).")
                database.log_event(f"LOAD_WEB inserted={inserted}", 0, "SUCCESS", PROMPT_VERSION)
            else:
                st.warning("No se encontraron registros válidos.")

    st.markdown("---")

    # --- Encuestas ---
    st.subheader("Encuestas Internas")

    survey_source = st.radio(
        "Origen de datos (Encuestas):",
        ["Archivo de ejemplo", "Subir archivo"],
        key="survey_source",
        horizontal=True,
    )

    survey_df = None
    if survey_source == "Archivo de ejemplo":
        if os.path.exists(sample_data.SURVEYS_PATH):
            survey_df = pd.read_csv(sample_data.SURVEYS_PATH)
            st.success(f"Datos de ejemplo cargados: {len(survey_df)} registros.")
            st.dataframe(survey_df.head(10), use_container_width=True)
    else:
        survey_file = st.file_uploader("Subir CSV/Excel de encuestas", type=["csv", "xlsx"], key="survey_upload")
        if survey_file:
            if survey_file.name.endswith(".xlsx"):
                survey_df = pd.read_excel(survey_file)
            else:
                survey_df = pd.read_csv(survey_file)
            st.dataframe(survey_df.head(10), use_container_width=True)

    if survey_df is not None:
        st.markdown("**Mapeo de columnas (Encuestas):**")
        scols = list(survey_df.columns)
        scol_text = st.selectbox("Columna de Comentario (Encuesta)", scols, index=scols.index("Comentario") if "Comentario" in scols else 0, key="survey_text")
        scol_rating = st.selectbox("Columna de NPS (Encuesta)", scols, index=scols.index("NPS") if "NPS" in scols else 0, key="survey_rating")
        scol_date = st.selectbox("Columna de Fecha (Encuesta)", scols, index=scols.index("Fecha") if "Fecha" in scols else 0, key="survey_date")
        scol_source = st.selectbox("Columna de ID Encuesta", scols, index=scols.index("ID_Encuesta") if "ID_Encuesta" in scols else 0, key="survey_source_col")

        has_llegada = "Llegada" in scols
        if has_llegada:
            st.info("Se detectó columna 'Llegada' — se usará para el KPI de Satisfacción de Llegada.")

        has_csat = "CSAT" in scols

        if st.button("Cargar Encuestas a la Base de Datos", key="load_survey"):
            records = []
            extras = []
            for _, row in survey_df.iterrows():
                text = str(row[scol_text]).strip()
                if not text or text.lower() == "nan":
                    continue
                records.append({
                    "text": text[:500],
                    "rating": float(row[scol_rating]) if pd.notna(row[scol_rating]) else None,
                    "date": str(row[scol_date]),
                    "source_name": str(row[scol_source]),
                    "source_type": "SURVEY",
                })
                extras.append({
                    "csat": float(row["CSAT"]) if has_csat and pd.notna(row.get("CSAT")) else None,
                    "llegada": float(row["Llegada"]) if has_llegada and pd.notna(row.get("Llegada")) else None,
                })

            if records:
                inserted = database.insert_feedback(records)
                # Insertar extras para los registros recién insertados
                import sqlite3 as _sql
                conn = _sql.connect(database.DB_PATH)
                for rec, ext in zip(records, extras):
                    h = database.compute_hash(rec["text"], rec["date"])
                    row_id = conn.execute("SELECT id FROM unified_feedback WHERE hash = ?", (h,)).fetchone()
                    if row_id:
                        database.insert_survey_extras(row_id[0], ext["csat"], ext["llegada"])
                conn.close()
                st.success(f"{inserted} encuestas insertadas ({len(records) - inserted} duplicadas omitidas).")
                database.log_event(f"LOAD_SURVEY inserted={inserted}", 0, "SUCCESS", PROMPT_VERSION)
            else:
                st.warning("No se encontraron registros válidos.")

    # Resumen actual
    st.markdown("---")
    st.subheader("Resumen de la Base de Datos")
    counts = database.get_feedback_count()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total", counts["total"])
    c2.metric("Procesados", counts["processed"])
    c3.metric("Fallidos", counts["failed"])
    c4.metric("Pendientes", counts["pending"])


# ======================== TAB 2: PROCESAMIENTO NLP ========================

with tab2:
    st.header("Procesamiento NLP")

    counts = database.get_feedback_count()
    st.info(f"Registros pendientes de análisis: **{counts['pending']}**")

    if counts["pending"] == 0:
        st.success("No hay registros pendientes. Todos los registros han sido procesados.")
    else:
        if not api_key:
            st.warning("Ingrese su API Key de OpenAI en la barra lateral para continuar.")
        else:
            if st.button("Analizar TODOS los registros pendientes", type="primary"):
                progress_bar = st.progress(0, text="Iniciando análisis NLP...")

                def update_progress(current, total):
                    pct = current / total
                    progress_bar.progress(pct, text=f"Procesando... {current}/{total} registros")

                with st.spinner("Procesando con gpt-4o-mini..."):
                    result = nlp_engine.process_all_pending(api_key, progress_callback=update_progress)

                progress_bar.progress(1.0, text="Análisis completado.")
                st.success(
                    f"Análisis completado: {result['success']} exitosos, "
                    f"{result['failed']} fallidos de {result['total']} totales."
                )
                st.rerun()


# ======================== TAB 3: DASHBOARD ================================

with tab3:
    st.header("Dashboard de Inspección")

    df = kpis.get_dataframe()
    processed = df[df["status"] == "SUCCESS"] if not df.empty else pd.DataFrame()

    if processed.empty:
        st.info("No hay datos procesados aún. Procese registros en la pestaña 'Procesamiento NLP'.")
    else:
        # KPIs
        st.subheader("Indicadores Clave (KPIs)")
        arrival_raw = database.get_arrival_data()
        arrival_data = pd.Series(arrival_raw) if arrival_raw else None

        k1, k2, k3, k4, k5 = st.columns(5)
        nps = kpis.calc_nps(df)
        csat = kpis.calc_csat(df)
        ces = kpis.calc_ces(df)
        arrival = kpis.calc_arrival_satisfaction(df, arrival_data)
        incon = kpis.calc_inconsistency_rate(df)

        k1.metric("NPS", f"{nps}" if nps is not None else "N/A")
        k2.metric("CSAT", f"{csat}%" if csat is not None else "N/A")
        k3.metric("CES (Web)", f"{ces}" if ces is not None else "N/A")
        k4.metric("Sat. Llegada", f"{arrival}%" if arrival is not None else "N/A")
        k5.metric("Inconsistencias", f"{incon}%" if incon is not None else "N/A")

        st.markdown("---")

        # Gráficas
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Sentimiento por Fuente")
            dist = kpis.sentiment_distribution(df)
            if not dist.empty:
                fig = go.Figure()
                for src in ["WEB", "SURVEY"]:
                    sub = dist[dist["source_type"] == src]
                    label = "Reseñas Web" if src == "WEB" else "Encuestas"
                    fig.add_trace(go.Bar(
                        x=sub["sentiment"], y=sub["count"], name=label,
                        marker_color="#2980b9" if src == "WEB" else "#27ae60",
                    ))
                fig.update_layout(template="plotly_white", barmode="group", height=400)
                st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.subheader("Tópicos por Fuente")
            tdist = kpis.topic_distribution(df)
            if not tdist.empty:
                fig2 = go.Figure()
                for src in ["WEB", "SURVEY"]:
                    sub = tdist[tdist["source_type"] == src]
                    label = "Reseñas Web" if src == "WEB" else "Encuestas"
                    fig2.add_trace(go.Bar(
                        x=sub["topic"], y=sub["count"], name=label,
                        marker_color="#2980b9" if src == "WEB" else "#27ae60",
                    ))
                fig2.update_layout(template="plotly_white", barmode="group", height=400)
                st.plotly_chart(fig2, use_container_width=True)

        # Temporal
        st.subheader("Evolución Temporal del Volumen")
        vol = kpis.temporal_volume(df)
        if not vol.empty:
            fig3 = go.Figure()
            for src in ["WEB", "SURVEY"]:
                sub = vol[vol["source_type"] == src]
                label = "Reseñas Web" if src == "WEB" else "Encuestas"
                fig3.add_trace(go.Scatter(
                    x=sub["month"], y=sub["count"], mode="lines+markers", name=label,
                    line=dict(color="#2980b9" if src == "WEB" else "#27ae60", width=2),
                ))
            fig3.update_layout(template="plotly_white", height=350)
            st.plotly_chart(fig3, use_container_width=True)

        # Gap Analysis
        st.markdown("---")
        st.subheader("Análisis de Brechas (Gap Analysis)")

        sent_by_src = kpis.sentiment_by_source(df)
        gap_data = []
        for s in ["Positivo", "Neutral", "Negativo"]:
            w = sent_by_src.get("WEB", {}).get(s, 0)
            sv = sent_by_src.get("SURVEY", {}).get(s, 0)
            gap_data.append({"Sentimiento": s, "Reseñas Web": f"{w}%", "Encuestas": f"{sv}%", "Brecha (pp)": f"{w - sv:+.1f}"})
        st.table(pd.DataFrame(gap_data))

        # Insights
        st.subheader("Insights Automáticos")
        insights = kpis.generate_insights(df)
        for ins in insights:
            st.markdown(f"- {ins}")

        # Detalle
        st.markdown("---")
        st.subheader("Detalle de Registros Procesados")
        display_cols = ["id", "text", "rating", "date", "source_type", "sentiment", "topic", "confidence", "inconsistency_flag"]
        available = [c for c in display_cols if c in df.columns]
        st.dataframe(
            processed[available].reset_index(drop=True),
            use_container_width=True,
            height=400,
        )


# ======================== TAB 4: EXPORTACIÓN PDF ==========================

with tab4:
    st.header("Exportación de Informe PDF")

    df = kpis.get_dataframe()
    processed = df[df["status"] == "SUCCESS"] if not df.empty else pd.DataFrame()

    if processed.empty:
        st.info("No hay datos procesados. Procese registros antes de generar el informe.")
    else:
        st.markdown(f"**Hotel:** {hotel_name}")
        st.markdown(f"**Registros procesados:** {len(processed)}")

        if st.button("Generar Informe PDF", type="primary"):
            with st.spinner("Generando informe PDF con gráficas..."):
                arrival_raw = database.get_arrival_data()
                arrival_data = pd.Series(arrival_raw) if arrival_raw else None
                try:
                    pdf_bytes = pdf_report.generate_pdf(hotel_name, df, arrival_data)
                    st.success("Informe generado exitosamente.")
                    st.download_button(
                        label="Descargar PDF",
                        data=pdf_bytes,
                        file_name=f"informe_{hotel_name.replace(' ', '_').lower()}.pdf",
                        mime="application/pdf",
                    )
                    database.log_event("PDF_GENERATED", 0, "SUCCESS", PROMPT_VERSION)
                except Exception as e:
                    st.error(f"Error al generar PDF: {e}")
                    database.log_event(f"PDF_ERROR: {str(e)[:200]}", 0, "FAILED", PROMPT_VERSION)
