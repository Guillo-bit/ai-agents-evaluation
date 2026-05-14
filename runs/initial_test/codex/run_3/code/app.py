from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from bs4 import BeautifulSoup

from analysis import analyze_reviews
from etl import LOGGER, load_data_with_fallback, run_etl, validate_input_columns
from export import build_pdf_report, export_processed_csv
from kpis import compute_kpis

st.set_page_config(page_title="Reputación Hotelera", layout="wide")


def extract_reviews_from_html(html_text: str) -> list[str]:
    soup = BeautifulSoup(html_text, "html.parser")
    candidate_texts: list[str] = []
    selectors = [".review", "[class*=review]", "article", "blockquote", "li", "p"]

    for selector in selectors:
        for element in soup.select(selector):
            raw_text = element.get_text(" ", strip=True)
            cleaned_text = " ".join(raw_text.split())
            if len(cleaned_text) >= 15:
                candidate_texts.append(cleaned_text)

    unique_reviews: list[str] = []
    seen: set[str] = set()
    for text in candidate_texts:
        lowered = text.lower()
        if lowered not in seen:
            seen.add(lowered)
            unique_reviews.append(text)

    return unique_reviews


def attempt_scraping(url: str, fallback_path: str | Path = "data/sample_scraping.html") -> tuple[pd.DataFrame, str]:
    fallback_reviews = [
        "Good room and friendly staff at reception.",
        "The breakfast was poor and service was slow.",
        "Clean room, nice bed and perfect comfort.",
        "Terrible wait during checkin and rude service.",
        "Great value for price and amazing location.",
    ]
    scraped_reviews: list[str] = []
    user_message = ""
    used_fallback = False

    if url.strip():
        try:
            response = requests.get(url.strip(), timeout=8)
            response.raise_for_status()
            scraped_reviews = extract_reviews_from_html(response.text)
            if len(scraped_reviews) < 5:
                raise ValueError("No se extrajeron suficientes reseñas de la página")
            user_message = f"Scraping exitoso: se extrajeron {len(scraped_reviews)} reseñas."
        except Exception as exc:
            LOGGER.error("Error de scraping para URL '%s': %s", url, exc)
            user_message = (
                f"No se pudo completar scraping desde la URL ({exc}). "
                "Se usará el archivo local de respaldo."
            )
            used_fallback = True
    else:
        user_message = "No se ingresó URL. Se usará el archivo local de respaldo."
        used_fallback = True

    if used_fallback:
        fallback_file = Path(fallback_path)
        try:
            html_text = fallback_file.read_text(encoding="utf-8")
            scraped_reviews = extract_reviews_from_html(html_text)
        except Exception as exc:
            LOGGER.error("Error al leer fallback de scraping '%s': %s", fallback_file, exc)
            scraped_reviews = []
            user_message = (
                "Falló el scraping y también el archivo de respaldo. "
                "La app continúa sin reseñas de scraping."
            )

    if len(scraped_reviews) < 5:
        current_reviews = {item.lower() for item in scraped_reviews}
        for text in fallback_reviews:
            if text.lower() not in current_reviews:
                scraped_reviews.append(text)
                current_reviews.add(text.lower())
            if len(scraped_reviews) >= 5:
                break

    scraped_reviews = scraped_reviews[:10]
    scraped_df = pd.DataFrame(
        {
            "review_text": scraped_reviews,
            "rating": [pd.NA] * len(scraped_reviews),
            "source": ["scraping"] * len(scraped_reviews),
            "language": ["unknown"] * len(scraped_reviews),
        }
    )
    return scraped_df, user_message


def build_sentiment_figure(processed_reviews: pd.DataFrame):
    sentiment_order = ["positive", "neutral", "negative"]
    sentiment_counts = (
        processed_reviews["sentiment"]
        .value_counts(dropna=False)
        .reindex(sentiment_order, fill_value=0)
        .reset_index()
    )
    sentiment_counts.columns = ["sentiment", "count"]
    return px.bar(
        sentiment_counts,
        x="sentiment",
        y="count",
        color="sentiment",
        color_discrete_map={
            "positive": "#2A9D8F",
            "neutral": "#8D99AE",
            "negative": "#E76F51",
        },
        title="Distribución de Sentimiento",
    )


def build_topic_figure(processed_reviews: pd.DataFrame):
    topic_counts = processed_reviews["topic"].value_counts(dropna=False).reset_index()
    topic_counts.columns = ["topic", "count"]
    return px.bar(
        topic_counts,
        x="topic",
        y="count",
        color="topic",
        color_discrete_sequence=[
            "#264653",
            "#2A9D8F",
            "#E9C46A",
            "#F4A261",
            "#E76F51",
            "#5E548E",
            "#577590",
        ],
        title="Distribución de Tópicos",
    )


def generate_insights(processed_reviews: pd.DataFrame, kpis: dict[str, float | int | None]) -> list[str]:
    insights: list[str] = []

    if processed_reviews.empty:
        insights.append("No hay reseñas procesadas para calcular porcentaje de negativas.")
        insights.append("No hay reseñas procesadas para identificar tópico dominante.")
        insights.append("No hay reseñas procesadas para evaluar inconsistencias.")
    else:
        sentiment_valid = processed_reviews["sentiment"].dropna()
        if sentiment_valid.empty:
            insights.append("No hay datos suficientes para calcular porcentaje de negativas.")
        else:
            negative_pct = round((sentiment_valid.eq("negative").mean()) * 100, 2)
            insights.append(f"El {negative_pct}% de las reseñas analizadas tiene sentimiento negativo.")

        topic_valid = processed_reviews["topic"].dropna()
        if topic_valid.empty:
            insights.append("No hay datos suficientes para determinar el tópico dominante.")
        else:
            dominant_topic = topic_valid.value_counts().idxmax()
            dominant_count = int(topic_valid.value_counts().max())
            insights.append(
                f"El tópico dominante es '{dominant_topic}' con {dominant_count} menciones."
            )

        inconsistent_count = int(processed_reviews["is_inconsistent"].sum())
        total_reviews = int(len(processed_reviews))
        inconsistent_pct = round((inconsistent_count / total_reviews) * 100, 2) if total_reviews else 0.0
        insights.append(
            f"Se detectaron {inconsistent_count} inconsistencias ({inconsistent_pct}% del total)."
        )

    nps_value = kpis.get("nps")
    if nps_value is None:
        insights.append("No hay datos válidos para calcular NPS.")
    else:
        nps_status = "crítico"
        if nps_value >= 50:
            nps_status = "excelente"
        elif nps_value >= 0:
            nps_status = "moderado"
        insights.append(f"El NPS es {nps_value:.2f}, lo que indica un nivel {nps_status} de lealtad.")

    while len(insights) < 4:
        insights.append("No hay datos suficientes para generar este insight.")
    return insights[:4]


def build_summary(processed_reviews: pd.DataFrame, kpis: dict[str, float | int | None]) -> str:
    total_reviews = int(len(processed_reviews))
    negative_count = int((processed_reviews["sentiment"] == "negative").sum()) if total_reviews else 0
    inconsistent_count = int(processed_reviews["is_inconsistent"].sum()) if total_reviews else 0
    nps_text = "sin datos" if kpis.get("nps") is None else f"{kpis['nps']:.2f}"
    return (
        f"Se analizaron {total_reviews} reseñas procesadas, con {negative_count} negativas y "
        f"{inconsistent_count} inconsistencias detectadas. El NPS calculado fue {nps_text}."
    )


def format_metric(value: float | int | None, as_percent: bool = False) -> str:
    if value is None:
        return "Sin datos"
    if as_percent:
        return f"{value:.2f}%"
    return f"{value:.2f}"


if "analysis_complete" not in st.session_state:
    st.session_state.analysis_complete = False
if "scraped_reviews_df" not in st.session_state:
    st.session_state.scraped_reviews_df = pd.DataFrame()
if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None

st.title("App de Análisis de Reputación Hotelera")
st.write(
    "Carga tus archivos CSV/Excel o usa datos de ejemplo. El análisis se ejecuta "
    "solo al presionar el botón **Analizar datos**."
)

st.subheader("1) Carga de datos")
reviews_file = st.file_uploader(
    "Archivo de reseñas (CSV o Excel)", type=["csv", "xlsx", "xls"], key="reviews_upload"
)
surveys_file = st.file_uploader(
    "Archivo de encuestas (CSV o Excel)", type=["csv", "xlsx", "xls"], key="surveys_upload"
)

st.subheader("2) Scraping controlado")
hotel_url = st.text_input("URL del hotel", placeholder="https://ejemplo.com/hotel")
if st.button("Intentar scraping"):
    scraping_df, scraping_message = attempt_scraping(hotel_url)
    st.session_state.scraped_reviews_df = scraping_df
    if "exitoso" in scraping_message.lower():
        st.success(scraping_message)
    else:
        st.warning(scraping_message)
    st.info(f"Reseñas listas desde scraping/fallback: {len(scraping_df)}")

st.subheader("3) Ejecutar pipeline")
if st.button("Analizar datos", type="primary"):
    progress_bar = st.progress(0)
    status_box = st.empty()

    try:
        # 1. Carga de datos (UI)
        status_box.info("1/7 Carga de datos")
        reviews_raw, surveys_raw, load_messages, source_info = load_data_with_fallback(
            reviews_file, surveys_file
        )
        progress_bar.progress(14)
        for message in load_messages:
            st.info(message)
        st.caption(
            f"Origen reviews: {source_info.get('reviews', 'desconocido')} | "
            f"Origen surveys: {source_info.get('surveys', 'desconocido')}"
        )

        if not st.session_state.scraped_reviews_df.empty:
            reviews_raw = pd.concat(
                [reviews_raw, st.session_state.scraped_reviews_df], ignore_index=True
            )
            st.info(
                f"Se añadieron {len(st.session_state.scraped_reviews_df)} reseñas del scraping/fallback."
            )

        # 2. Validación de archivos
        status_box.info("2/7 Validación de archivos")
        validation_result = validate_input_columns(reviews_raw, surveys_raw)
        progress_bar.progress(28)
        if validation_result["reviews_missing"]:
            st.warning(
                "Columnas faltantes en reviews: "
                + ", ".join(validation_result["reviews_missing"])
                + ". Se crearán como NULL en ETL."
            )
        if validation_result["surveys_missing"]:
            st.warning(
                "Columnas faltantes en surveys: "
                + ", ".join(validation_result["surveys_missing"])
                + ". Se crearán como NULL en ETL."
            )

        # 3. ETL
        status_box.info("3/7 ETL")
        reviews_clean, surveys_clean = run_etl(reviews_raw, surveys_raw)
        progress_bar.progress(42)

        # 4. Análisis de reseñas
        status_box.info("4/7 Análisis de reseñas")
        reviews_processed = analyze_reviews(reviews_clean)
        progress_bar.progress(57)

        # 5. Cálculo de KPIs
        status_box.info("5/7 Cálculo de KPI")
        kpis = compute_kpis(surveys_clean)
        progress_bar.progress(71)

        # 6. Generación de dashboard
        status_box.info("6/7 Generación de dashboard")
        sentiment_fig = build_sentiment_figure(reviews_processed)
        topics_fig = build_topic_figure(reviews_processed)
        insights = generate_insights(reviews_processed, kpis)
        summary = build_summary(reviews_processed, kpis)
        progress_bar.progress(85)

        # 7. Exportación
        status_box.info("7/7 Preparación de exportación")
        csv_bytes = export_processed_csv(reviews_processed)
        progress_bar.progress(100)

        st.session_state.analysis_complete = True
        st.session_state.reviews_processed = reviews_processed
        st.session_state.surveys_clean = surveys_clean
        st.session_state.kpis = kpis
        st.session_state.insights = insights
        st.session_state.summary = summary
        st.session_state.sentiment_fig = sentiment_fig
        st.session_state.topics_fig = topics_fig
        st.session_state.csv_bytes = csv_bytes
        st.session_state.pdf_bytes = None

        status_box.success("Análisis completado correctamente.")
    except Exception as exc:  # pragma: no cover - ejecución interactiva
        LOGGER.exception("Fallo en pipeline principal: %s", exc)
        st.error(f"Error durante el pipeline de análisis: {exc}")
        st.session_state.analysis_complete = False

if st.session_state.analysis_complete:
    st.subheader("Dashboard")
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("NPS", format_metric(st.session_state.kpis.get("nps"), as_percent=True))
    kpi_cols[1].metric("CSAT", format_metric(st.session_state.kpis.get("csat"), as_percent=True))
    kpi_cols[2].metric("CES", format_metric(st.session_state.kpis.get("ces"), as_percent=False))
    kpi_cols[3].metric("Arrival", format_metric(st.session_state.kpis.get("arrival"), as_percent=True))

    chart_col_1, chart_col_2 = st.columns(2)
    with chart_col_1:
        st.plotly_chart(st.session_state.sentiment_fig, use_container_width=True)
    with chart_col_2:
        st.plotly_chart(st.session_state.topics_fig, use_container_width=True)

    st.subheader("Insights")
    for idx, insight in enumerate(st.session_state.insights, start=1):
        st.write(f"{idx}. {insight}")

    st.subheader("Inconsistencias")
    inconsistent_reviews = st.session_state.reviews_processed[
        st.session_state.reviews_processed["is_inconsistent"]
    ]
    if inconsistent_reviews.empty:
        st.info("No se detectaron inconsistencias para las reglas definidas.")
    else:
        st.dataframe(
            inconsistent_reviews[
                ["review_text", "rating", "sentiment", "topic", "source", "language"]
            ],
            use_container_width=True,
        )

    st.subheader("Tabla procesada")
    st.dataframe(st.session_state.reviews_processed, use_container_width=True)

    st.subheader("Exportación")
    st.download_button(
        "Descargar CSV procesado",
        data=st.session_state.csv_bytes,
        file_name="dataset_procesado.csv",
        mime="text/csv",
    )

    if st.button("Generar PDF"):
        try:
            st.session_state.pdf_bytes = build_pdf_report(
                kpis=st.session_state.kpis,
                insights=st.session_state.insights,
                summary=st.session_state.summary,
                sentiment_fig=st.session_state.sentiment_fig,
                topics_fig=st.session_state.topics_fig,
            )
            st.success("PDF generado correctamente.")
        except Exception as exc:
            LOGGER.error("Error al generar PDF: %s", exc)
            st.error(str(exc))

    if st.session_state.pdf_bytes is not None:
        st.download_button(
            "Descargar reporte PDF",
            data=st.session_state.pdf_bytes,
            file_name="reporte_reputacion.pdf",
            mime="application/pdf",
        )
else:
    st.info("El dashboard aparecerá después de presionar 'Analizar datos'.")
