import random
import numpy as np

random.seed(42)
np.random.seed(42)

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import io

from database import DatabaseManager
from data_generator import generate_sample_data
from nlp_processor import NLPProcessor
from kpi_calculator import KPICalculator
from pdf_generator import PDFGenerator

prompt_version = "v1.0"

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Análisis de Feedback Hotelero",
    layout="wide",
    page_icon="🏨",
)

# ---------------------------------------------------------------------------
# Helper: load survey DataFrame from data/ directory
# ---------------------------------------------------------------------------

def _load_survey_df():
    """Intenta leer el CSV de encuestas internas y devuelve un DataFrame con
    las columnas NPS, CSAT y Llegada, o None si el archivo no existe."""
    path = os.path.join("data", "internal_surveys_sample.csv")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        required = {"NPS", "CSAT", "Llegada"}
        if not required.issubset(set(df.columns)):
            return None
        return df
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Plotly chart helper functions
# ---------------------------------------------------------------------------

_SENTIMENT_COLORS = {"Positivo": "green", "Neutral": "gray", "Negativo": "red"}


def create_sentiment_chart(sentiment_series, title):
    """Crea un grafico de barras verticales de distribucion de sentimiento."""
    if sentiment_series is None or sentiment_series.empty:
        fig = go.Figure()
        fig.update_layout(title=title, template="plotly_white")
        return fig
    df = sentiment_series.reset_index()
    df.columns = ["Sentimiento", "Cantidad"]
    colors = [_SENTIMENT_COLORS.get(s, "blue") for s in df["Sentimiento"]]
    fig = px.bar(
        df,
        x="Sentimiento",
        y="Cantidad",
        color="Sentimiento",
        color_discrete_map=_SENTIMENT_COLORS,
        title=title,
        template="plotly_white",
    )
    fig.update_layout(showlegend=False)
    return fig


def create_topic_chart(topic_series, title):
    """Crea un grafico de barras horizontales con la distribucion de topicos."""
    if topic_series is None or topic_series.empty:
        fig = go.Figure()
        fig.update_layout(title=title, template="plotly_white")
        return fig
    df = topic_series.reset_index()
    df.columns = ["Tema", "Cantidad"]
    df = df.sort_values("Cantidad", ascending=True)
    fig = px.bar(
        df,
        x="Cantidad",
        y="Tema",
        orientation="h",
        title=title,
        template="plotly_white",
    )
    fig.update_layout(showlegend=False)
    return fig


def create_sentiment_comparison_chart(sentiment_by_source_df):
    """Crea un grafico de barras agrupadas comparando sentimiento por fuente."""
    if sentiment_by_source_df is None or sentiment_by_source_df.empty:
        fig = go.Figure()
        fig.update_layout(
            title="Sentimiento por Fuente", template="plotly_white"
        )
        return fig
    df = sentiment_by_source_df.reset_index()
    df_melted = df.melt(
        id_vars="source_type",
        var_name="Sentimiento",
        value_name="Cantidad",
    )
    fig = px.bar(
        df_melted,
        x="source_type",
        y="Cantidad",
        color="Sentimiento",
        barmode="group",
        color_discrete_map=_SENTIMENT_COLORS,
        title="Sentimiento por Fuente (WEB vs Encuestas)",
        labels={"source_type": "Fuente"},
        template="plotly_white",
    )
    return fig


def create_monthly_volume_chart(monthly_df):
    """Crea un grafico de lineas con el volumen mensual de registros."""
    if monthly_df is None or monthly_df.empty:
        fig = go.Figure()
        fig.update_layout(title="Volumen Mensual", template="plotly_white")
        return fig
    fig = px.line(
        monthly_df,
        x="month",
        y="count",
        color="source_type",
        title="Volumen Mensual de Feedback",
        labels={
            "month": "Mes",
            "count": "Cantidad",
            "source_type": "Fuente",
        },
        template="plotly_white",
        markers=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Configuración")
hotel_name = st.sidebar.text_input("Nombre del Hotel", value="Hotel Demo")
api_key = st.sidebar.text_input("API Key de OpenAI", type="password")
st.sidebar.divider()

if st.sidebar.button("Reinicio Total de Base de Datos", type="secondary"):
    st.session_state["confirm_reset"] = True

if st.session_state.get("confirm_reset", False):
    confirm = st.sidebar.checkbox(
        "Confirmo que deseo eliminar TODOS los datos"
    )
    if confirm:
        db_reset = DatabaseManager()
        db_reset.hard_reset()
        st.session_state["confirm_reset"] = False
        st.rerun()

# ---------------------------------------------------------------------------
# Initialize DB & sample data
# ---------------------------------------------------------------------------
db = DatabaseManager()
generate_sample_data("data")

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Gestión de Datos", "🧠 Procesamiento NLP", "📈 Dashboard", "📄 Exportación"]
)

# ========================== TAB 1 – Gestión de Datos =======================
with tab1:
    st.header("Gestión de Datos")

    # --- Section 1: Web reviews upload ---
    with st.expander("Reseñas Web", expanded=True):
        web_file = st.file_uploader(
            "Subir archivo CSV o Excel de reseñas web",
            type=["csv", "xlsx", "xls"],
            key="web_upload",
        )
        if web_file is not None:
            try:
                if web_file.name.endswith(".csv"):
                    web_df = pd.read_csv(web_file)
                else:
                    web_df = pd.read_excel(web_file)
                st.dataframe(web_df.head(10))
                columns = [""] + list(web_df.columns)
                col_fuente = st.selectbox(
                    "Columna para Fuente", columns, key="web_fuente"
                )
                col_autor = st.selectbox(
                    "Columna para Autor", columns, key="web_autor"
                )
                col_fecha = st.selectbox(
                    "Columna para Fecha", columns, key="web_fecha"
                )
                col_calificacion = st.selectbox(
                    "Columna para Calificación", columns, key="web_calificacion"
                )
                col_comentario = st.selectbox(
                    "Columna para Comentario", columns, key="web_comentario"
                )
                if st.button("Cargar Reseñas Web"):
                    if not col_comentario:
                        st.error("Debe seleccionar al menos la columna de Comentario.")
                    else:
                        count = 0
                        with st.spinner("Cargando reseñas web..."):
                            for _, row in web_df.iterrows():
                                text = str(row[col_comentario]) if col_comentario else ""
                                rating = (
                                    float(row[col_calificacion])
                                    if col_calificacion and pd.notna(row.get(col_calificacion))
                                    else None
                                )
                                date = (
                                    str(row[col_fecha])
                                    if col_fecha and pd.notna(row.get(col_fecha))
                                    else None
                                )
                                source_name = (
                                    str(row[col_fuente])
                                    if col_fuente and pd.notna(row.get(col_fuente))
                                    else "WEB"
                                )
                                db.insert_feedback(
                                    text=text,
                                    rating=rating,
                                    date=date,
                                    source_name=source_name,
                                    source_type="WEB",
                                )
                                count += 1
                        st.success(f"Se cargaron {count} reseñas web exitosamente.")
            except Exception as e:
                st.error(f"Error al leer el archivo: {e}")

    # --- Section 2: Internal surveys upload ---
    with st.expander("Encuestas Internas", expanded=True):
        survey_file = st.file_uploader(
            "Subir archivo CSV o Excel de encuestas internas",
            type=["csv", "xlsx", "xls"],
            key="survey_upload",
        )
        if survey_file is not None:
            try:
                if survey_file.name.endswith(".csv"):
                    survey_df_upload = pd.read_csv(survey_file)
                else:
                    survey_df_upload = pd.read_excel(survey_file)
                st.dataframe(survey_df_upload.head(10))
                columns_s = [""] + list(survey_df_upload.columns)
                col_id_encuesta = st.selectbox(
                    "Columna para ID_Encuesta", columns_s, key="survey_id"
                )
                col_fecha_s = st.selectbox(
                    "Columna para Fecha", columns_s, key="survey_fecha"
                )
                col_nps = st.selectbox(
                    "Columna para NPS", columns_s, key="survey_nps"
                )
                col_csat = st.selectbox(
                    "Columna para CSAT", columns_s, key="survey_csat"
                )
                col_llegada = st.selectbox(
                    "Columna para Llegada", columns_s, key="survey_llegada"
                )
                col_comentario_s = st.selectbox(
                    "Columna para Comentario", columns_s, key="survey_comentario"
                )
                if st.button("Cargar Encuestas"):
                    if not col_comentario_s:
                        st.error(
                            "Debe seleccionar al menos la columna de Comentario."
                        )
                    else:
                        count = 0
                        with st.spinner("Cargando encuestas..."):
                            for _, row in survey_df_upload.iterrows():
                                text = (
                                    str(row[col_comentario_s])
                                    if col_comentario_s
                                    else ""
                                )
                                rating = (
                                    float(row[col_csat])
                                    if col_csat and pd.notna(row.get(col_csat))
                                    else None
                                )
                                date = (
                                    str(row[col_fecha_s])
                                    if col_fecha_s and pd.notna(row.get(col_fecha_s))
                                    else None
                                )
                                source_name = (
                                    str(row[col_id_encuesta])
                                    if col_id_encuesta
                                    and pd.notna(row.get(col_id_encuesta))
                                    else "SURVEY"
                                )
                                db.insert_feedback(
                                    text=text,
                                    rating=rating,
                                    date=date,
                                    source_name=source_name,
                                    source_type="SURVEY",
                                )
                                count += 1
                        st.success(
                            f"Se cargaron {count} encuestas exitosamente."
                        )
            except Exception as e:
                st.error(f"Error al leer el archivo: {e}")

    # --- Section 3: Sample data ---
    with st.expander("Datos de Ejemplo", expanded=False):
        if st.button("Cargar Datos de Ejemplo"):
            web_path = os.path.join("data", "web_reviews_sample.csv")
            survey_path = os.path.join("data", "internal_surveys_sample.csv")
            loaded = 0
            with st.spinner("Cargando datos de ejemplo..."):
                # Web reviews
                if os.path.exists(web_path):
                    web_sample = pd.read_csv(web_path)
                    for _, row in web_sample.iterrows():
                        text = str(row.get("Comentario", ""))
                        rating = (
                            float(row["Calificacion"])
                            if pd.notna(row.get("Calificacion"))
                            else None
                        )
                        date = (
                            str(row["Fecha"])
                            if pd.notna(row.get("Fecha"))
                            else None
                        )
                        source_name = (
                            str(row["Fuente"])
                            if pd.notna(row.get("Fuente"))
                            else "WEB"
                        )
                        db.insert_feedback(
                            text=text,
                            rating=rating,
                            date=date,
                            source_name=source_name,
                            source_type="WEB",
                        )
                        loaded += 1
                else:
                    st.warning("No se encontró el archivo de reseñas web de ejemplo.")

                # Internal surveys
                if os.path.exists(survey_path):
                    survey_sample = pd.read_csv(survey_path)
                    for _, row in survey_sample.iterrows():
                        text = str(row.get("Comentario", ""))
                        rating = (
                            float(row["CSAT"])
                            if pd.notna(row.get("CSAT"))
                            else None
                        )
                        date = (
                            str(row["Fecha"])
                            if pd.notna(row.get("Fecha"))
                            else None
                        )
                        source_name = (
                            str(row["ID_Encuesta"])
                            if pd.notna(row.get("ID_Encuesta"))
                            else "SURVEY"
                        )
                        db.insert_feedback(
                            text=text,
                            rating=rating,
                            date=date,
                            source_name=source_name,
                            source_type="SURVEY",
                        )
                        loaded += 1
                else:
                    st.warning(
                        "No se encontró el archivo de encuestas de ejemplo."
                    )
            st.success(f"Se cargaron {loaded} registros de ejemplo.")

    # --- Status ---
    st.divider()
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.metric("Total de Registros", db.count_feedback())
    with col_s2:
        st.metric("Registros Procesados", db.count_processed())

# ======================== TAB 2 – Procesamiento NLP ========================
with tab2:
    st.header("Procesamiento NLP")

    if not api_key:
        st.warning(
            "Debe ingresar una API Key de OpenAI en la barra lateral para "
            "poder analizar los registros."
        )
    else:
        pending = db.get_pending_records()
        st.info(f"Registros pendientes de análisis: {len(pending)}")

        if st.button("Analizar Registros Pendientes"):
            pending = db.get_pending_records()
            if not pending:
                st.info("No hay registros pendientes de análisis.")
            else:
                processor = NLPProcessor(api_key)
                progress_bar = st.progress(0, text="Iniciando análisis...")

                def _progress_callback(current, total):
                    pct = current / total if total > 0 else 0
                    progress_bar.progress(
                        pct,
                        text=f"Analizando registro {current} de {total}...",
                    )

                with st.spinner("Procesando registros con NLP..."):
                    results = processor.analyze_batch(
                        pending, db, progress_callback=_progress_callback
                    )

                progress_bar.progress(1.0, text="Análisis completado.")
                col_r1, col_r2, col_r3 = st.columns(3)
                with col_r1:
                    st.metric("Total", results.get("total", 0))
                with col_r2:
                    st.metric("Exitosos", results.get("success", 0))
                with col_r3:
                    st.metric("Fallidos", results.get("failed", 0))

    st.divider()
    st.subheader("Registro de Actividad")
    logs = db.get_all_logs()
    if logs:
        logs_df = pd.DataFrame(logs)
        st.dataframe(logs_df, use_container_width=True)
    else:
        st.info("No hay registros de actividad aún.")

# ============================ TAB 3 – Dashboard ===========================
with tab3:
    st.header("Dashboard de Análisis")

    processed_count = db.count_processed()
    if processed_count == 0:
        st.warning(
            "No hay registros procesados. Cargue datos y ejecute el "
            "procesamiento NLP primero."
        )
    else:
        all_data = db.get_all_feedback_with_analysis()
        df_all = pd.DataFrame(all_data)
        df_success = df_all[df_all["status"] == "SUCCESS"].copy()

        if df_success.empty:
            st.warning("No hay registros con análisis exitoso.")
        else:
            calculator = KPICalculator(df_success)
            survey_df = _load_survey_df()

            raw_kpis = calculator.get_all_kpis(survey_df=survey_df)

            # ---- KPI cards ----
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                st.metric("CSAT", f"{raw_kpis.get('csat', 0) or 0:.1f}%")
            with k2:
                st.metric("CES", f"{raw_kpis.get('ces', 0) or 0:.2f}")
            with k3:
                nps_val = raw_kpis.get("nps")
                st.metric(
                    "NPS",
                    f"{nps_val:.1f}" if nps_val is not None else "N/A",
                )
            with k4:
                sat_lleg = raw_kpis.get("satisfaction_llegada")
                st.metric(
                    "Sat. Llegada",
                    f"{sat_lleg:.1f}%"
                    if sat_lleg is not None
                    else "N/A",
                )
            with k5:
                st.metric(
                    "Inconsistencias",
                    f"{raw_kpis.get('inconsistency_rate', 0) or 0:.1f}%",
                )

            st.divider()

            # ---- Charts ----
            # 1. Sentiment distribution (overall)
            sent_dist = calculator.sentiment_distribution()
            fig_sent = create_sentiment_chart(
                sent_dist, "Distribución de Sentimiento (General)"
            )
            st.plotly_chart(fig_sent, use_container_width=True)

            # 2. Topic distribution (overall)
            topic_dist = calculator.topic_distribution()
            fig_topic = create_topic_chart(
                topic_dist, "Distribución de Temas (General)"
            )
            st.plotly_chart(fig_topic, use_container_width=True)

            # 3. Sentiment by source
            sent_by_source = calculator.sentiment_by_source()
            fig_sent_source = create_sentiment_comparison_chart(sent_by_source)
            st.plotly_chart(fig_sent_source, use_container_width=True)

            # 4. Monthly volume
            monthly = calculator.monthly_volume()
            fig_monthly = create_monthly_volume_chart(monthly)
            st.plotly_chart(fig_monthly, use_container_width=True)

            # 5. Gap Analysis
            st.divider()
            st.subheader("Análisis de Brechas (WEB vs Encuestas)")
            gap_data = calculator.gap_analysis()

            # Web vs Survey sentiment comparison chart
            gap_labels = sorted(
                set(
                    list(gap_data["web_sentiment"].keys())
                    + list(gap_data["survey_sentiment"].keys())
                )
            )
            fig_gap = go.Figure()
            fig_gap.add_trace(
                go.Bar(
                    name="WEB",
                    x=gap_labels,
                    y=[gap_data["web_sentiment"].get(l, 0) for l in gap_labels],
                )
            )
            fig_gap.add_trace(
                go.Bar(
                    name="Encuestas",
                    x=gap_labels,
                    y=[
                        gap_data["survey_sentiment"].get(l, 0)
                        for l in gap_labels
                    ],
                )
            )
            fig_gap.update_layout(
                barmode="group",
                title="Comparación de Sentimiento: WEB vs Encuestas (%)",
                yaxis_title="Porcentaje",
                template="plotly_white",
            )
            st.plotly_chart(fig_gap, use_container_width=True)

            # Display gaps
            if gap_data["gaps"]:
                st.markdown("**Brechas identificadas:**")
                for g in gap_data["gaps"]:
                    st.markdown(f"- {g}")
            else:
                st.info(
                    "No se identificaron brechas significativas entre fuentes."
                )

            # Top topics
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown("**Temas principales (WEB):**")
                if gap_data["web_top_topics"]:
                    for t in gap_data["web_top_topics"]:
                        st.markdown(f"- {t}")
                else:
                    st.info("Sin datos.")
            with col_t2:
                st.markdown("**Temas principales (Encuestas):**")
                if gap_data["survey_top_topics"]:
                    for t in gap_data["survey_top_topics"]:
                        st.markdown(f"- {t}")
                else:
                    st.info("Sin datos.")

# ========================== TAB 4 – Exportación ============================
with tab4:
    st.header("Exportación de Reporte PDF")

    processed_count_exp = db.count_processed()
    if processed_count_exp == 0:
        st.warning(
            "No hay registros procesados. Cargue datos y ejecute el "
            "procesamiento NLP antes de exportar."
        )
    else:
        if st.button("Generar Reporte PDF"):
            with st.spinner("Generando reporte PDF..."):
                # Fetch data
                all_data_exp = db.get_all_feedback_with_analysis()
                df_exp = pd.DataFrame(all_data_exp)
                df_exp_success = df_exp[df_exp["status"] == "SUCCESS"].copy()

                if df_exp_success.empty:
                    st.error("No hay registros con análisis exitoso.")
                else:
                    calculator_exp = KPICalculator(df_exp_success)
                    survey_df_exp = _load_survey_df()

                    # --- KPIs ---
                    raw_kpis_exp = calculator_exp.get_all_kpis(
                        survey_df=survey_df_exp
                    )
                    pdf_kpis = {
                        "csat": raw_kpis_exp.get("csat", 0) or 0,
                        "ces": raw_kpis_exp.get("ces", 0) or 0,
                        "nps": raw_kpis_exp.get("nps", 0) or 0,
                        "arrival_satisfaction": raw_kpis_exp.get(
                            "satisfaction_llegada", 0
                        )
                        or 0,
                        "inconsistency_rate": raw_kpis_exp.get(
                            "inconsistency_rate", 0
                        )
                        or 0,
                    }

                    # --- Gap analysis ---
                    raw_gap = calculator_exp.gap_analysis()

                    # Build structured gaps for PDF
                    pdf_gaps = []
                    web_s = raw_gap["web_sentiment"]
                    survey_s = raw_gap["survey_sentiment"]
                    all_sents = set(
                        list(web_s.keys()) + list(survey_s.keys())
                    )
                    for sent in sorted(all_sents):
                        w = web_s.get(sent, 0)
                        s = survey_s.get(sent, 0)
                        diff = w - s
                        if abs(diff) >= 5.0:
                            pdf_gaps.append(
                                {
                                    "metric": f"Sentimiento {sent}",
                                    "difference": round(diff, 1),
                                    "description": f"WEB: {w:.1f}%, Encuestas: {s:.1f}%",
                                }
                            )

                    # Build dominant_topics for PDF
                    web_topic_dist = calculator_exp.topic_distribution("WEB")
                    survey_topic_dist = calculator_exp.topic_distribution(
                        "SURVEY"
                    )

                    pdf_gap_data = {
                        "web_sentiment_pct": raw_gap["web_sentiment"],
                        "survey_sentiment_pct": raw_gap["survey_sentiment"],
                        "dominant_topics": {
                            "web": web_topic_dist.to_dict()
                            if not web_topic_dist.empty
                            else {},
                            "survey": survey_topic_dist.to_dict()
                            if not survey_topic_dist.empty
                            else {},
                        },
                        "gaps": pdf_gaps,
                    }

                    # Sentiment/topic counts as dicts for PDF
                    web_sentiment_counts = calculator_exp.sentiment_distribution(
                        "WEB"
                    ).to_dict()
                    web_topics_counts = calculator_exp.topic_distribution(
                        "WEB"
                    ).to_dict()
                    survey_sentiment_counts = (
                        calculator_exp.sentiment_distribution(
                            "SURVEY"
                        ).to_dict()
                    )
                    survey_topics_counts = calculator_exp.topic_distribution(
                        "SURVEY"
                    ).to_dict()

                    # --- Create Plotly chart figures for PDF ---
                    web_sent_series = calculator_exp.sentiment_distribution(
                        "WEB"
                    )
                    survey_sent_series = (
                        calculator_exp.sentiment_distribution("SURVEY")
                    )
                    web_topic_series = calculator_exp.topic_distribution("WEB")
                    survey_topic_series = calculator_exp.topic_distribution(
                        "SURVEY"
                    )

                    chart_dict = {
                        "web_sentiment_fig": create_sentiment_chart(
                            web_sent_series,
                            "Sentimiento - Reseñas Web",
                        ),
                        "web_topics_fig": create_topic_chart(
                            web_topic_series,
                            "Temas - Reseñas Web",
                        ),
                        "survey_sentiment_fig": create_sentiment_chart(
                            survey_sent_series,
                            "Sentimiento - Encuestas",
                        ),
                        "survey_topics_fig": create_topic_chart(
                            survey_topic_series,
                            "Temas - Encuestas",
                        ),
                    }

                    # --- Generate PDF ---
                    output_path = "reporte_hotel.pdf"
                    pdf_gen = PDFGenerator(hotel_name, output_path=output_path)
                    pdf_path = pdf_gen.generate_report(
                        pdf_kpis,
                        pdf_gap_data,
                        web_sentiment_counts,
                        web_topics_counts,
                        survey_sentiment_counts,
                        survey_topics_counts,
                        charts=chart_dict,
                    )

                    st.success(f"Reporte generado exitosamente: {pdf_path}")

                    # Offer download
                    if os.path.exists(pdf_path):
                        with open(pdf_path, "rb") as f:
                            pdf_bytes = f.read()
                        st.download_button(
                            label="Descargar Reporte PDF",
                            data=pdf_bytes,
                            file_name="reporte_hotel.pdf",
                            mime="application/pdf",
                        )
                    else:
                        st.error(
                            "No se pudo encontrar el archivo PDF generado."
                        )
