import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import random
import os
from datetime import datetime

import database
import data_generator
import nlp_processor
import kpi_calculator
import pdf_report

# Determinism
random.seed(42)
np.random.seed(42)

# Page config
st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database
database.init_db()

# Generate sample data if needed
data_generator.generate_sample_data()

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Ejemplo")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")

st.sidebar.markdown("---")
st.sidebar.subheader("Mantenimiento")

if st.sidebar.button("Hard Reset", type="secondary"):
    if 'confirm_reset' not in st.session_state:
        st.session_state.confirm_reset = True
        st.sidebar.warning("¿Está seguro? Presione nuevamente para confirmar.")
    else:
        database.hard_reset()
        database.log_event("HARD_RESET", status="OK")
        if 'confirm_reset' in st.session_state:
            del st.session_state.confirm_reset
        st.sidebar.success("Base de datos reiniciada correctamente.")
        st.rerun()
else:
    if 'confirm_reset' in st.session_state:
        del st.session_state.confirm_reset

# ==========================================
# MAIN CONTENT - TABS
# ==========================================
st.title("Sistema de Análisis de Feedback Hotelero")

tab1, tab2, tab3, tab4 = st.tabs([
    "📂 Gestión de Datos",
    "🔬 Procesamiento NLP",
    "📊 Dashboard",
    "📄 Exportación PDF"
])

# ==========================================
# TAB 1: GESTIÓN DE DATOS
# ==========================================
with tab1:
    st.header("Gestión de Datos")

    col1, col2 = st.columns(2)

    # --- Web Reviews Upload ---
    with col1:
        st.subheader("Reseñas Web")

        # Option to load sample data
        if st.button("Cargar datos de ejemplo (Web)", key="load_sample_web"):
            sample_path = "data/web_reviews_sample.csv"
            if os.path.exists(sample_path):
                df_sample = pd.read_csv(sample_path)
                st.session_state['web_df'] = df_sample
                st.success(f"Datos de ejemplo cargados: {len(df_sample)} registros")
            else:
                st.error("Archivo de ejemplo no encontrado.")

        web_file = st.file_uploader("Subir archivo de reseñas web", type=["csv", "xlsx"], key="web_upload")
        if web_file is not None:
            if web_file.name.endswith('.csv'):
                df_web = pd.read_csv(web_file)
            else:
                df_web = pd.read_excel(web_file)
            st.session_state['web_df'] = df_web
            st.success(f"Archivo cargado: {len(df_web)} registros")

        if 'web_df' in st.session_state:
            df_web = st.session_state['web_df']
            st.write("Vista previa:")
            st.dataframe(df_web.head(10), use_container_width=True)

            st.markdown("**Mapeo de columnas:**")
            cols = list(df_web.columns)
            col_text = st.selectbox("Columna de Comentario (Web)", cols,
                                     index=cols.index("Comentario") if "Comentario" in cols else 0,
                                     key="web_text_col")
            col_rating = st.selectbox("Columna de Calificación (Web)", cols,
                                       index=cols.index("Calificación") if "Calificación" in cols else (cols.index("Calificacion") if "Calificacion" in cols else 0),
                                       key="web_rating_col")
            col_date = st.selectbox("Columna de Fecha (Web)", cols,
                                     index=cols.index("Fecha") if "Fecha" in cols else 0,
                                     key="web_date_col")
            col_source = st.selectbox("Columna de Fuente (Web)", cols,
                                       index=cols.index("Fuente") if "Fuente" in cols else 0,
                                       key="web_source_col")

            if st.button("Guardar Reseñas Web en BD", key="save_web"):
                records = []
                for _, row in df_web.iterrows():
                    records.append({
                        'text': str(row[col_text])[:500],
                        'rating': float(row[col_rating]) if pd.notna(row[col_rating]) else None,
                        'date': str(row[col_date]),
                        'source_name': str(row[col_source]),
                        'source_type': 'WEB'
                    })
                # Sort by date ascending
                records.sort(key=lambda x: x['date'])
                inserted = database.insert_feedback(records)
                database.log_event(f"IMPORT_WEB: {inserted} registros insertados")
                st.success(f"Se insertaron {inserted} registros de reseñas web.")

    # --- Surveys Upload ---
    with col2:
        st.subheader("Encuestas Internas")

        if st.button("Cargar datos de ejemplo (Encuestas)", key="load_sample_survey"):
            sample_path = "data/internal_surveys_sample.csv"
            if os.path.exists(sample_path):
                df_sample = pd.read_csv(sample_path)
                st.session_state['survey_df'] = df_sample
                st.success(f"Datos de ejemplo cargados: {len(df_sample)} registros")
            else:
                st.error("Archivo de ejemplo no encontrado.")

        survey_file = st.file_uploader("Subir archivo de encuestas", type=["csv", "xlsx"], key="survey_upload")
        if survey_file is not None:
            if survey_file.name.endswith('.csv'):
                df_survey = pd.read_csv(survey_file)
            else:
                df_survey = pd.read_excel(survey_file)
            st.session_state['survey_df'] = df_survey
            st.success(f"Archivo cargado: {len(df_survey)} registros")

        if 'survey_df' in st.session_state:
            df_survey = st.session_state['survey_df']
            st.write("Vista previa:")
            st.dataframe(df_survey.head(10), use_container_width=True)

            st.markdown("**Mapeo de columnas:**")
            cols = list(df_survey.columns)
            col_text_s = st.selectbox("Columna de Comentario (Encuesta)", cols,
                                       index=cols.index("Comentario") if "Comentario" in cols else 0,
                                       key="survey_text_col")
            col_csat = st.selectbox("Columna de CSAT (Encuesta)", cols,
                                     index=cols.index("CSAT") if "CSAT" in cols else 0,
                                     key="survey_csat_col")
            col_nps = st.selectbox("Columna de NPS (Encuesta)", cols,
                                    index=cols.index("NPS") if "NPS" in cols else 0,
                                    key="survey_nps_col")
            col_llegada = st.selectbox("Columna de Llegada (Encuesta)", cols,
                                        index=cols.index("Llegada") if "Llegada" in cols else 0,
                                        key="survey_llegada_col")
            col_date_s = st.selectbox("Columna de Fecha (Encuesta)", cols,
                                       index=cols.index("Fecha") if "Fecha" in cols else 0,
                                       key="survey_date_col")
            col_id_s = st.selectbox("Columna de ID (Encuesta)", cols,
                                     index=cols.index("ID_Encuesta") if "ID_Encuesta" in cols else 0,
                                     key="survey_id_col")

            if st.button("Guardar Encuestas en BD", key="save_survey"):
                records = []
                for _, row in df_survey.iterrows():
                    records.append({
                        'text': str(row[col_text_s])[:500],
                        'rating': float(row[col_csat]) if pd.notna(row[col_csat]) else None,
                        'date': str(row[col_date_s]),
                        'source_name': str(row[col_id_s]),
                        'source_type': 'SURVEY'
                    })
                records.sort(key=lambda x: x['date'])
                inserted = database.insert_feedback(records)
                database.log_event(f"IMPORT_SURVEY: {inserted} registros insertados")
                st.success(f"Se insertaron {inserted} registros de encuestas.")

    # Show current DB status
    st.markdown("---")
    st.subheader("Estado de la Base de Datos")
    all_data = database.get_all_feedback_with_analysis()
    if all_data:
        df_all = pd.DataFrame(all_data)
        total = len(df_all)
        web_count = len(df_all[df_all['source_type'] == 'WEB']) if 'source_type' in df_all.columns else 0
        survey_count = len(df_all[df_all['source_type'] == 'SURVEY']) if 'source_type' in df_all.columns else 0
        processed = len(df_all[df_all['status'].notna()]) if 'status' in df_all.columns else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total registros", total)
        c2.metric("Reseñas Web", web_count)
        c3.metric("Encuestas", survey_count)
        c4.metric("Procesados", processed)
    else:
        st.info("No hay datos en la base de datos. Cargue archivos arriba.")

# ==========================================
# TAB 2: PROCESAMIENTO NLP
# ==========================================
with tab2:
    st.header("Procesamiento NLP")

    pending = database.get_pending_feedback()
    st.info(f"Registros pendientes de análisis: {len(pending)}")

    if not api_key:
        st.warning("Ingrese su API Key de OpenAI en la barra lateral para procesar.")

    if st.button("Analizar TODOS los registros pendientes", disabled=(not api_key or len(pending) == 0)):
        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_progress(batch_num, total_batches):
            progress = batch_num / total_batches
            progress_bar.progress(progress)
            status_text.text(f"Procesando lote {batch_num} de {total_batches}...")

        with st.spinner("Procesando con gpt-4o-mini..."):
            try:
                results = nlp_processor.process_feedback(pending, api_key, progress_callback=update_progress)
                database.insert_analysis(results)
                database.log_event(f"NLP_COMPLETE: {len(results)} registros procesados", status="OK")

                success_count = sum(1 for r in results if r['status'] == 'SUCCESS')
                failed_count = sum(1 for r in results if r['status'] == 'FAILED')

                progress_bar.progress(1.0)
                status_text.text("¡Procesamiento completado!")

                st.success(f"Procesamiento completado: {success_count} exitosos, {failed_count} fallidos.")

                if failed_count > 0:
                    st.warning(f"{failed_count} registros usaron el análisis de respaldo local.")

            except Exception as e:
                st.error(f"Error durante el procesamiento: {str(e)}")
                database.log_event(f"NLP_ERROR: {str(e)}", status="ERROR")

    # Show processed data preview
    st.markdown("---")
    st.subheader("Datos Procesados")
    all_data = database.get_all_feedback_with_analysis()
    if all_data:
        df_processed = pd.DataFrame(all_data)
        processed_only = df_processed[df_processed['status'].notna()] if 'status' in df_processed.columns else pd.DataFrame()
        if not processed_only.empty:
            display_cols = ['text', 'rating', 'date', 'source_type', 'sentiment', 'topic', 'confidence', 'inconsistency_flag', 'status']
            available_cols = [c for c in display_cols if c in processed_only.columns]
            st.dataframe(processed_only[available_cols], use_container_width=True)
        else:
            st.info("Aún no hay registros procesados.")

    # Show logs
    st.markdown("---")
    st.subheader("Registro de Eventos")
    logs = database.get_logs()
    if logs:
        st.dataframe(pd.DataFrame(logs), use_container_width=True)

# ==========================================
# TAB 3: DASHBOARD
# ==========================================
with tab3:
    st.header("Dashboard de Inspección")

    all_data = database.get_all_feedback_with_analysis()

    if not all_data:
        st.info("No hay datos para mostrar. Cargue y procese datos primero.")
    else:
        df_dash = pd.DataFrame(all_data)
        df_processed = df_dash[df_dash['status'].notna()] if 'status' in df_dash.columns else pd.DataFrame()

        if df_processed.empty:
            st.info("No hay datos procesados aún. Ejecute el procesamiento NLP primero.")
        else:
            df_web = df_processed[df_processed['source_type'] == 'WEB']
            df_survey = df_processed[df_processed['source_type'] == 'SURVEY']

            # Load raw survey data for NPS/Llegada calculations
            survey_raw_path = "data/internal_surveys_sample.csv"
            df_surveys_raw = pd.DataFrame()
            if os.path.exists(survey_raw_path) and 'survey_df' in st.session_state:
                df_surveys_raw = st.session_state['survey_df']
            elif os.path.exists(survey_raw_path):
                df_surveys_raw = pd.read_csv(survey_raw_path)

            # --- KPI METRICS ---
            st.subheader("Indicadores Clave de Rendimiento (KPIs)")

            kpi_cols = st.columns(5)

            csat_total = kpi_calculator.calculate_csat(df_processed)
            ces_total = kpi_calculator.calculate_ces(df_processed)
            inc_rate = kpi_calculator.calculate_inconsistency_rate(df_processed)
            nps_val = kpi_calculator.calculate_nps(df_surveys_raw) if not df_surveys_raw.empty else 0
            arrival_sat = kpi_calculator.calculate_arrival_satisfaction(df_surveys_raw) if not df_surveys_raw.empty else 0

            kpi_cols[0].metric("CSAT General", f"{csat_total:.1f}%")
            kpi_cols[1].metric("CES General", f"{ces_total:.2f}")
            kpi_cols[2].metric("NPS", f"{nps_val:.1f}")
            kpi_cols[3].metric("Sat. Llegada", f"{arrival_sat:.1f}%")
            kpi_cols[4].metric("Tasa Inconsist.", f"{inc_rate:.1f}%")

            st.markdown("---")

            # --- SENTIMENT CHARTS ---
            st.subheader("Análisis de Sentimiento")

            color_map = {'Positivo': '#4CAF50', 'Neutral': '#FFC107', 'Negativo': '#F44336'}

            col_sent1, col_sent2 = st.columns(2)

            with col_sent1:
                # Overall sentiment pie chart
                sent_dist = kpi_calculator.get_sentiment_distribution(df_processed)
                if not sent_dist.empty:
                    fig_sent = go.Figure(data=[go.Pie(
                        labels=sent_dist['sentiment'],
                        values=sent_dist['count'],
                        marker_colors=[color_map.get(s, '#999') for s in sent_dist['sentiment']],
                        textinfo='label+percent',
                        hole=0.3
                    )])
                    fig_sent.update_layout(title="Distribución General de Sentimiento", template="plotly_white", height=400)
                    st.plotly_chart(fig_sent, use_container_width=True)

            with col_sent2:
                # Sentiment by source
                sent_by_source = kpi_calculator.get_sentiment_by_source(df_processed)
                if not sent_by_source.empty:
                    fig_sent_source = go.Figure()
                    for sentiment in sent_by_source.columns:
                        fig_sent_source.add_trace(go.Bar(
                            name=sentiment,
                            x=sent_by_source.index,
                            y=sent_by_source[sentiment],
                            marker_color=color_map.get(sentiment, '#999')
                        ))
                    fig_sent_source.update_layout(
                        title="Sentimiento por Fuente (Web vs Encuestas)",
                        barmode='group',
                        template="plotly_white",
                        yaxis_title="Porcentaje (%)",
                        height=400
                    )
                    st.plotly_chart(fig_sent_source, use_container_width=True)

            st.markdown("---")

            # --- TOPIC CHARTS ---
            st.subheader("Análisis de Tópicos")

            col_top1, col_top2 = st.columns(2)

            with col_top1:
                topic_dist = kpi_calculator.get_topic_distribution(df_processed)
                if not topic_dist.empty:
                    fig_topic = go.Figure(data=[go.Bar(
                        x=topic_dist['topic'],
                        y=topic_dist['count'],
                        marker_color='#1a237e',
                        text=topic_dist['percentage'].apply(lambda x: f"{x}%"),
                        textposition='auto'
                    )])
                    fig_topic.update_layout(
                        title="Distribución General de Tópicos",
                        template="plotly_white",
                        xaxis_title="Tópico",
                        yaxis_title="Cantidad",
                        height=400
                    )
                    st.plotly_chart(fig_topic, use_container_width=True)

            with col_top2:
                topic_by_source = kpi_calculator.get_topic_by_source(df_processed)
                if not topic_by_source.empty:
                    fig_topic_source = go.Figure()
                    for source in topic_by_source.index:
                        fig_topic_source.add_trace(go.Bar(
                            name=source,
                            x=topic_by_source.columns,
                            y=topic_by_source.loc[source],
                        ))
                    fig_topic_source.update_layout(
                        title="Tópicos por Fuente (Web vs Encuestas)",
                        barmode='group',
                        template="plotly_white",
                        yaxis_title="Porcentaje (%)",
                        height=400
                    )
                    st.plotly_chart(fig_topic_source, use_container_width=True)

            st.markdown("---")

            # --- TEMPORAL EVOLUTION ---
            st.subheader("Evolución Temporal")
            temporal = kpi_calculator.get_temporal_volume(df_processed)
            if not temporal.empty:
                fig_temporal = px.line(
                    temporal, x='month', y='count', color='source_type',
                    markers=True,
                    title="Volumen de Feedback por Mes",
                    labels={'month': 'Mes', 'count': 'Cantidad', 'source_type': 'Fuente'},
                    template="plotly_white"
                )
                fig_temporal.update_layout(height=400)
                st.plotly_chart(fig_temporal, use_container_width=True)

            st.markdown("---")

            # --- INSIGHTS ---
            st.subheader("Insights Automáticos")
            insights = kpi_calculator.generate_insights(df_processed, df_surveys_raw)
            for insight in insights:
                st.markdown(f"- {insight}")

# ==========================================
# TAB 4: EXPORTACIÓN PDF
# ==========================================
with tab4:
    st.header("Exportación de Informe PDF")

    all_data = database.get_all_feedback_with_analysis()

    if not all_data:
        st.info("No hay datos procesados para exportar. Complete los pasos anteriores primero.")
    else:
        df_export = pd.DataFrame(all_data)
        df_processed = df_export[df_export['status'].notna()] if 'status' in df_export.columns else pd.DataFrame()

        if df_processed.empty:
            st.info("No hay datos procesados para exportar.")
        else:
            st.write(f"Se generará un informe para **{hotel_name}** con **{len(df_processed)}** registros procesados.")

            if st.button("Generar Informe PDF"):
                with st.spinner("Generando informe PDF..."):
                    try:
                        df_web = df_processed[df_processed['source_type'] == 'WEB']
                        df_survey = df_processed[df_processed['source_type'] == 'SURVEY']

                        # Load raw survey data
                        survey_raw_path = "data/internal_surveys_sample.csv"
                        df_surveys_raw = pd.DataFrame()
                        if 'survey_df' in st.session_state:
                            df_surveys_raw = st.session_state['survey_df']
                        elif os.path.exists(survey_raw_path):
                            df_surveys_raw = pd.read_csv(survey_raw_path)

                        # Calculate KPIs
                        kpis_web = {
                            'csat': kpi_calculator.calculate_csat(df_web),
                            'ces': kpi_calculator.calculate_ces(df_web),
                            'inconsistency_rate': kpi_calculator.calculate_inconsistency_rate(df_web),
                        }
                        kpis_survey = {
                            'csat': kpi_calculator.calculate_csat(df_survey),
                            'ces': kpi_calculator.calculate_ces(df_survey),
                            'inconsistency_rate': kpi_calculator.calculate_inconsistency_rate(df_survey),
                            'nps': kpi_calculator.calculate_nps(df_surveys_raw) if not df_surveys_raw.empty else 0,
                            'arrival_satisfaction': kpi_calculator.calculate_arrival_satisfaction(df_surveys_raw) if not df_surveys_raw.empty else 0,
                        }

                        insights = kpi_calculator.generate_insights(df_processed, df_surveys_raw)

                        # Create Plotly figures for PDF
                        color_map = {'Positivo': '#4CAF50', 'Neutral': '#FFC107', 'Negativo': '#F44336'}

                        # Overall sentiment
                        sent_dist = kpi_calculator.get_sentiment_distribution(df_processed)
                        sentiment_fig = None
                        if not sent_dist.empty:
                            sentiment_fig = go.Figure(data=[go.Pie(
                                labels=sent_dist['sentiment'], values=sent_dist['count'],
                                marker_colors=[color_map.get(s, '#999') for s in sent_dist['sentiment']],
                                textinfo='label+percent', hole=0.3
                            )])
                            sentiment_fig.update_layout(title="Distribución General de Sentimiento", template="plotly_white")

                        # Sentiment by source (web)
                        sentiment_web_fig = None
                        if not df_web.empty:
                            sent_web = kpi_calculator.get_sentiment_distribution(df_web)
                            if not sent_web.empty:
                                sentiment_web_fig = go.Figure(data=[go.Pie(
                                    labels=sent_web['sentiment'], values=sent_web['count'],
                                    marker_colors=[color_map.get(s, '#999') for s in sent_web['sentiment']],
                                    textinfo='label+percent', hole=0.3
                                )])
                                sentiment_web_fig.update_layout(title="Sentimiento - Reseñas Web", template="plotly_white")

                        # Sentiment by source (survey)
                        sentiment_survey_fig = None
                        if not df_survey.empty:
                            sent_surv = kpi_calculator.get_sentiment_distribution(df_survey)
                            if not sent_surv.empty:
                                sentiment_survey_fig = go.Figure(data=[go.Pie(
                                    labels=sent_surv['sentiment'], values=sent_surv['count'],
                                    marker_colors=[color_map.get(s, '#999') for s in sent_surv['sentiment']],
                                    textinfo='label+percent', hole=0.3
                                )])
                                sentiment_survey_fig.update_layout(title="Sentimiento - Encuestas", template="plotly_white")

                        # Topic charts
                        topic_web_fig = None
                        if not df_web.empty:
                            topic_web = kpi_calculator.get_topic_distribution(df_web)
                            if not topic_web.empty:
                                topic_web_fig = go.Figure(data=[go.Bar(
                                    x=topic_web['topic'], y=topic_web['count'],
                                    marker_color='#1a237e',
                                    text=topic_web['percentage'].apply(lambda x: f"{x}%"),
                                    textposition='auto'
                                )])
                                topic_web_fig.update_layout(title="Tópicos - Reseñas Web", template="plotly_white")

                        topic_survey_fig = None
                        if not df_survey.empty:
                            topic_surv = kpi_calculator.get_topic_distribution(df_survey)
                            if not topic_surv.empty:
                                topic_survey_fig = go.Figure(data=[go.Bar(
                                    x=topic_surv['topic'], y=topic_surv['count'],
                                    marker_color='#283593',
                                    text=topic_surv['percentage'].apply(lambda x: f"{x}%"),
                                    textposition='auto'
                                )])
                                topic_survey_fig.update_layout(title="Tópicos - Encuestas", template="plotly_white")

                        # Temporal
                        temporal = kpi_calculator.get_temporal_volume(df_processed)
                        temporal_fig = None
                        if not temporal.empty:
                            temporal_fig = go.Figure()
                            for source in temporal['source_type'].unique():
                                source_data = temporal[temporal['source_type'] == source]
                                temporal_fig.add_trace(go.Scatter(
                                    x=source_data['month'], y=source_data['count'],
                                    mode='lines+markers', name=source
                                ))
                            temporal_fig.update_layout(
                                title="Evolución Temporal del Volumen de Feedback",
                                template="plotly_white",
                                xaxis_title="Mes", yaxis_title="Cantidad"
                            )

                        # Generate PDF
                        pdf_bytes = pdf_report.generate_pdf(
                            hotel_name=hotel_name,
                            df=df_processed,
                            df_surveys_raw=df_surveys_raw,
                            kpis_web=kpis_web,
                            kpis_survey=kpis_survey,
                            insights=insights,
                            sentiment_fig=sentiment_fig,
                            topic_fig=None,
                            temporal_fig=temporal_fig,
                            sentiment_web_fig=sentiment_web_fig,
                            sentiment_survey_fig=sentiment_survey_fig,
                            topic_web_fig=topic_web_fig,
                            topic_survey_fig=topic_survey_fig,
                        )

                        database.log_event("PDF_GENERATED", status="OK")
                        st.success("Informe PDF generado correctamente.")

                        st.download_button(
                            label="Descargar Informe PDF",
                            data=pdf_bytes,
                            file_name=f"informe_feedback_{hotel_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.pdf",
                            mime="application/pdf"
                        )

                    except Exception as e:
                        st.error(f"Error al generar el PDF: {str(e)}")
                        database.log_event(f"PDF_ERROR: {str(e)}", status="ERROR")
