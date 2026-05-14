"""Streamlit app for deterministic hotel reputation analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from bs4 import BeautifulSoup

from analysis import analyze_reviews
from etl import (
    REVIEW_REQUIRED_COLUMNS,
    SURVEY_REQUIRED_COLUMNS,
    etl_reviews,
    etl_surveys,
    load_dataset,
    setup_logger,
    validate_columns,
)
from export import build_pdf_report, dataframe_to_csv_bytes
from kpis import compute_kpis, generate_insights

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"

logger = setup_logger()

SENTIMENT_COLORS = {"positive": "#2E8B57", "neutral": "#FFB703", "negative": "#D62828"}
TOPIC_COLORS = [
    "#003049",
    "#669BBC",
    "#F77F00",
    "#FCBF49",
    "#D62828",
    "#588157",
    "#9B2226",
]

st.set_page_config(page_title="Hotel Reputation Analyzer", layout="wide")
st.title("Analizador de reputación hotelera")
st.caption(
    "Ejecución controlada: 1) Carga 2) Validación 3) ETL 4) Sentimiento "
    "5) KPIs 6) Dashboard 7) Exportación"
)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "analysis_done": False,
        "analysis_result": None,
        "scraped_reviews": pd.DataFrame(columns=REVIEW_REQUIRED_COLUMNS),
        "scraping_message": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _format_metric(value: float | None, percentage: bool = False) -> str:
    if value is None or pd.isna(value):
        return "N/D"
    suffix = "%" if percentage else ""
    return f"{float(value):.2f}{suffix}"


def _build_summary(processed_reviews: pd.DataFrame, kpis: dict[str, Any]) -> str:
    total_reviews = int(kpis.get("total_reviews", 0))
    negative_pct = kpis.get("negative_pct")
    inconsistency_count = int(kpis.get("inconsistency_count", 0))
    if total_reviews == 0:
        return "No hay reseñas válidas para generar un resumen cuantitativo."
    negative_fragment = (
        "N/D" if negative_pct is None else f"{float(negative_pct):.2f}%"
    )
    return (
        f"Se procesaron {total_reviews} reseñas. El porcentaje de reseñas negativas es "
        f"{negative_fragment} y se detectaron {inconsistency_count} inconsistencias."
    )


def _create_sentiment_chart(processed_reviews: pd.DataFrame):
    counts = (
        processed_reviews["sentiment"]
        .value_counts()
        .reindex(["positive", "neutral", "negative"], fill_value=0)
        .rename_axis("sentiment")
        .reset_index(name="count")
    )
    fig = px.bar(
        counts,
        x="sentiment",
        y="count",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        title="Distribución de sentimiento",
    )
    fig.update_layout(
        xaxis_title="Sentimiento",
        yaxis_title="Cantidad de reseñas",
        template="plotly_white",
        showlegend=False,
    )
    return fig


def _create_topic_chart(processed_reviews: pd.DataFrame):
    topic_counts = processed_reviews["topic"].value_counts().rename_axis("topic").reset_index(name="count")
    fig = px.bar(
        topic_counts,
        x="topic",
        y="count",
        color="topic",
        title="Tópicos detectados en reseñas",
        color_discrete_sequence=TOPIC_COLORS,
    )
    fig.update_layout(
        xaxis_title="Tópico",
        yaxis_title="Cantidad de reseñas",
        template="plotly_white",
        showlegend=False,
    )
    return fig


def _parse_reviews_from_html(html_content: str, source_label: str) -> pd.DataFrame:
    soup = BeautifulSoup(html_content, "html.parser")
    candidates: list[tuple[str, float | None]] = []

    selectors = [".review", "[class*=review]", "p", "li"]
    for selector in selectors:
        for node in soup.select(selector):
            text = " ".join(node.get_text(" ", strip=True).split())
            if len(text) < 20:
                continue
            rating = pd.to_numeric(node.get("data-rating"), errors="coerce")
            candidates.append((text, float(rating) if pd.notna(rating) else None))

    unique_items: list[tuple[str, float | None]] = []
    seen_texts = set()
    for text, rating in candidates:
        if text in seen_texts:
            continue
        seen_texts.add(text)
        unique_items.append((text, rating))

    if not unique_items:
        return pd.DataFrame(columns=REVIEW_REQUIRED_COLUMNS)

    default_ratings = [5, 4, 3, 2, 1]
    rows = []
    for idx, (text, rating) in enumerate(unique_items[:12]):
        assigned_rating = int(rating) if rating is not None else default_ratings[idx % len(default_ratings)]
        rows.append(
            {
                "review_text": text,
                "rating": assigned_rating,
                "source": source_label,
                "language": "en",
            }
        )
    return pd.DataFrame(rows)


def _try_scraping(url: str) -> tuple[pd.DataFrame, str]:
    fallback_path = DATA_DIR / "sample_scraping.html"
    safe_url = url.strip()

    try:
        if not safe_url:
            raise ValueError("URL vacía")
        response = requests.get(safe_url, timeout=8)
        response.raise_for_status()
        online_reviews = _parse_reviews_from_html(response.text, "scraping_http")
        if len(online_reviews) >= 5:
            return online_reviews, f"Scraping HTTP exitoso: {len(online_reviews)} reseñas extraídas."
        raise ValueError("Se extrajeron menos de 5 reseñas desde la URL.")
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("Error al intentar scraping en URL '%s': %s", safe_url or "<vacía>", exc)
        try:
            fallback_html = fallback_path.read_text(encoding="utf-8")
            fallback_reviews = _parse_reviews_from_html(fallback_html, "scraping_fallback")
            if len(fallback_reviews) < 5:
                raise ValueError("Fallback local con menos de 5 reseñas.")
            return fallback_reviews, (
                f"No fue posible hacer scraping online ({exc}). "
                f"Se usó fallback local: {len(fallback_reviews)} reseñas simuladas."
            )
        except Exception as fallback_exc:  # pylint: disable=broad-except
            logger.error("Error en fallback de scraping: %s", fallback_exc)
            return (
                pd.DataFrame(columns=REVIEW_REQUIRED_COLUMNS),
                f"No se pudo completar scraping ni fallback local: {fallback_exc}",
            )


def _run_pipeline(reviews_file, surveys_file, scraped_reviews: pd.DataFrame) -> dict[str, Any]:
    steps: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    # 1. Carga de datos
    reviews_raw, reviews_source, reviews_error = load_dataset(
        reviews_file, DATA_DIR / "reviews_sample.csv", "reviews", logger
    )
    surveys_raw, surveys_source, surveys_error = load_dataset(
        surveys_file, DATA_DIR / "surveys_sample.csv", "surveys", logger
    )
    if reviews_error:
        errors.append(reviews_error)
    if surveys_error:
        errors.append(surveys_error)

    if not scraped_reviews.empty:
        reviews_raw = pd.concat([reviews_raw, scraped_reviews], ignore_index=True)
        warnings.append(
            f"Se agregaron {len(scraped_reviews)} reseñas desde la sección de scraping controlado."
        )
    steps.append(f"1. Carga de datos completada ({reviews_source}; {surveys_source}).")

    # 2. Validación de archivos
    missing_reviews = validate_columns(reviews_raw, REVIEW_REQUIRED_COLUMNS, "reviews", logger)
    missing_surveys = validate_columns(surveys_raw, SURVEY_REQUIRED_COLUMNS, "surveys", logger)
    if missing_reviews:
        warnings.append(f"Reviews con columnas faltantes: {', '.join(missing_reviews)}")
    if missing_surveys:
        warnings.append(f"Surveys con columnas faltantes: {', '.join(missing_surveys)}")
    steps.append("2. Validación de archivos completada.")

    # 3. ETL
    reviews_etl = etl_reviews(reviews_raw, logger)
    surveys_etl = etl_surveys(surveys_raw, logger)
    steps.append("3. ETL completado.")

    # 4. Análisis de reseñas
    processed_reviews = analyze_reviews(reviews_etl)
    steps.append("4. Análisis de reseñas completado.")

    # 5. Cálculo de KPIs
    kpis = compute_kpis(processed_reviews, surveys_etl)
    insights = generate_insights(processed_reviews, kpis)
    steps.append("5. KPIs e insights calculados.")

    # 6. Generación de dashboard
    sentiment_fig = _create_sentiment_chart(processed_reviews)
    topic_fig = _create_topic_chart(processed_reviews)
    steps.append("6. Dashboard generado.")

    # 7. Exportación
    csv_bytes = dataframe_to_csv_bytes(processed_reviews)
    summary_text = _build_summary(processed_reviews, kpis)
    pdf_bytes = None
    pdf_error = None
    try:
        pdf_bytes = build_pdf_report(kpis, insights, summary_text, sentiment_fig, topic_fig)
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("Error al generar PDF: %s", exc)
        pdf_error = f"No se pudo generar PDF: {exc}"
    steps.append("7. Exportación preparada.")

    return {
        "steps": steps,
        "warnings": warnings,
        "errors": errors,
        "processed_reviews": processed_reviews,
        "surveys_etl": surveys_etl,
        "kpis": kpis,
        "insights": insights,
        "summary": summary_text,
        "sentiment_fig": sentiment_fig,
        "topic_fig": topic_fig,
        "csv_bytes": csv_bytes,
        "pdf_bytes": pdf_bytes,
        "pdf_error": pdf_error,
    }


_init_session_state()

st.subheader("Carga de datos")
col1, col2 = st.columns(2)
with col1:
    reviews_file = st.file_uploader(
        "Archivo de reseñas (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
        key="reviews_uploader",
    )
with col2:
    surveys_file = st.file_uploader(
        "Archivo de encuestas (CSV o Excel)",
        type=["csv", "xlsx", "xls"],
        key="surveys_uploader",
    )

st.subheader("Scraping controlado")
hotel_url = st.text_input("URL del hotel", placeholder="https://ejemplo.com/hotel")
if st.button("Intentar scraping", use_container_width=False):
    scraped_df, scraping_message = _try_scraping(hotel_url)
    st.session_state["scraped_reviews"] = scraped_df
    st.session_state["scraping_message"] = scraping_message

if st.session_state["scraping_message"]:
    if st.session_state["scraped_reviews"].empty:
        st.error(st.session_state["scraping_message"])
    else:
        st.info(st.session_state["scraping_message"])
        st.dataframe(st.session_state["scraped_reviews"], use_container_width=True)

if st.button("Analizar datos", type="primary", use_container_width=True):
    with st.spinner("Ejecutando pipeline completo..."):
        st.session_state["analysis_result"] = _run_pipeline(
            reviews_file,
            surveys_file,
            st.session_state["scraped_reviews"],
        )
        st.session_state["analysis_done"] = True

if st.session_state["analysis_done"] and st.session_state["analysis_result"] is not None:
    result = st.session_state["analysis_result"]

    st.subheader("Estado del pipeline")
    for step_line in result["steps"]:
        st.write(step_line)
    for warning in result["warnings"]:
        st.warning(warning)
    for error in result["errors"]:
        st.error(error)

    st.subheader("Dashboard")

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("NPS", _format_metric(result["kpis"].get("nps"), percentage=False))
    kpi_cols[1].metric("CSAT", _format_metric(result["kpis"].get("csat"), percentage=True))
    kpi_cols[2].metric("CES", _format_metric(result["kpis"].get("ces"), percentage=False))
    kpi_cols[3].metric("Arrival", _format_metric(result["kpis"].get("arrival"), percentage=True))

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(result["sentiment_fig"], use_container_width=True)
    with chart_col2:
        st.plotly_chart(result["topic_fig"], use_container_width=True)

    st.subheader("Inconsistencias")
    inconsistencies = result["processed_reviews"][
        result["processed_reviews"]["is_inconsistent"].fillna(False)
    ]
    st.write(f"Total de inconsistencias detectadas: {len(inconsistencies)}")
    if inconsistencies.empty:
        st.info("No se detectaron inconsistencias en las reseñas procesadas.")
    else:
        st.dataframe(inconsistencies, use_container_width=True)

    st.subheader("Insights")
    for idx, insight in enumerate(result["insights"], start=1):
        st.write(f"{idx}. {insight}")

    st.subheader("Tabla procesada")
    st.dataframe(result["processed_reviews"], use_container_width=True)

    st.subheader("Exportación")
    st.download_button(
        label="Descargar CSV procesado",
        data=result["csv_bytes"],
        file_name="processed_reviews.csv",
        mime="text/csv",
    )

    if result["pdf_bytes"] is not None:
        st.download_button(
            label="Descargar PDF",
            data=result["pdf_bytes"],
            file_name="hotel_reputation_report.pdf",
            mime="application/pdf",
        )
    else:
        st.error(result["pdf_error"] or "No se pudo generar el PDF.")

else:
    st.info("Presiona 'Analizar datos' para ejecutar el pipeline y mostrar el dashboard.")
