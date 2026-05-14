"""Hotel Reputation Analyzer - Streamlit Application."""
from __future__ import annotations

import logging
import os
import streamlit as st
import pandas as pd
import plotly.express as px

from etl import read_file, load_sample, clean_reviews, clean_surveys
from analysis import analyse_reviews, generate_insights
from kpis import calculate_all_kpis
from export import (
    dataframe_to_csv_bytes,
    generate_pdf,
    create_sentiment_chart,
    create_topic_chart,
)

# ---------------------------------------------------------------------------
# Logging setup — always write to app.log
# ---------------------------------------------------------------------------
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.log")
file_handler = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
app_logger = logging.getLogger("app")
app_logger.setLevel(logging.DEBUG)
if not app_logger.handlers:
    app_logger.addHandler(file_handler)

# ---------------------------------------------------------------------------
# Scraping helpers
# ---------------------------------------------------------------------------

def _try_scrape(url: str) -> pd.DataFrame | None:
    """Attempt live scraping; return DataFrame or None."""
    import requests
    from bs4 import BeautifulSoup

    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        reviews = []
        for div in soup.select(".review, [class*=review]"):
            text_el = div.select_one(".review-text, [class*=review-text], p")
            rating_el = div.select_one(".review-rating, [class*=rating]")
            source_el = div.select_one(".review-source, [class*=source]")
            if text_el:
                reviews.append({
                    "review_text": text_el.get_text(strip=True),
                    "rating": int(rating_el.get_text(strip=True)) if rating_el else None,
                    "source": source_el.get_text(strip=True) if source_el else "web",
                    "language": "en",
                })
        if reviews:
            return pd.DataFrame(reviews)
    except Exception as exc:
        app_logger.warning("Live scraping failed for '%s': %s", url, exc)
    return None


def _scrape_fallback() -> pd.DataFrame:
    """Parse the local sample HTML file."""
    from bs4 import BeautifulSoup

    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample_scraping.html")
    try:
        with open(html_path, encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        reviews = []
        for div in soup.select(".review"):
            text_el = div.select_one(".review-text")
            rating_el = div.select_one(".review-rating")
            source_el = div.select_one(".review-source")
            if text_el:
                reviews.append({
                    "review_text": text_el.get_text(strip=True),
                    "rating": int(rating_el.get_text(strip=True)) if rating_el else None,
                    "source": source_el.get_text(strip=True) if source_el else "fallback",
                    "language": "en",
                })
        app_logger.info("Fallback scraping: extracted %d reviews from local HTML", len(reviews))
        return pd.DataFrame(reviews)
    except Exception as exc:
        app_logger.error("Fallback scraping failed: %s", exc)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Hotel Reputation Analyzer", layout="wide")
st.title("Hotel Reputation Analyzer")

# --- File upload section ---
st.header("1. Carga de datos")
col_rev, col_sur = st.columns(2)
with col_rev:
    reviews_file = st.file_uploader("Archivo de resenas (CSV / Excel)", type=["csv", "xlsx", "xls"], key="rev")
with col_sur:
    surveys_file = st.file_uploader("Archivo de encuestas (CSV / Excel)", type=["csv", "xlsx", "xls"], key="sur")

# --- Analyse button ---
st.header("2. Analisis")
analyse_clicked = st.button("Analizar datos", type="primary")

# --- Scraping section ---
st.header("3. Scraping")
scrape_url = st.text_input("URL del hotel (opcional)")
scrape_clicked = st.button("Intentar scraping")

# Handle scraping
if scrape_clicked:
    scraped_df = None
    if scrape_url.strip():
        with st.spinner("Intentando scraping..."):
            scraped_df = _try_scrape(scrape_url.strip())
        if scraped_df is not None and not scraped_df.empty:
            st.success(f"Scraping exitoso: {len(scraped_df)} resenas extraidas.")
            st.dataframe(scraped_df)
        else:
            st.warning("No se pudieron extraer resenas de la URL. Cargando datos de ejemplo local...")
            scraped_df = _scrape_fallback()
            if not scraped_df.empty:
                st.info(f"Se cargaron {len(scraped_df)} resenas desde el archivo HTML local.")
                st.dataframe(scraped_df)
            else:
                st.error("No se pudo cargar el fallback de scraping.")
    else:
        st.info("No se proporciono URL. Cargando datos de ejemplo local...")
        scraped_df = _scrape_fallback()
        if not scraped_df.empty:
            st.info(f"Se cargaron {len(scraped_df)} resenas desde el archivo HTML local.")
            st.dataframe(scraped_df)

# --- Main analysis pipeline (only on button click) ---
if analyse_clicked:
    app_logger.info("=== Analysis pipeline started ===")

    # Step 1 & 2: Load and validate
    base_dir = os.path.dirname(os.path.abspath(__file__))

    if reviews_file is not None:
        reviews_raw = read_file(reviews_file)
        if reviews_raw is None:
            st.error("Error al leer el archivo de resenas. Revise el formato.")
            st.stop()
    else:
        st.info("No se cargo archivo de resenas. Usando datos de ejemplo.")
        reviews_raw = load_sample(os.path.join(base_dir, "data", "reviews_sample.csv"))

    if surveys_file is not None:
        surveys_raw = read_file(surveys_file)
        if surveys_raw is None:
            st.error("Error al leer el archivo de encuestas. Revise el formato.")
            st.stop()
    else:
        st.info("No se cargo archivo de encuestas. Usando datos de ejemplo.")
        surveys_raw = load_sample(os.path.join(base_dir, "data", "surveys_sample.csv"))

    # Step 3: ETL
    reviews_clean = clean_reviews(reviews_raw)
    surveys_clean = clean_surveys(surveys_raw)
    app_logger.info("ETL complete: %d reviews, %d surveys", len(reviews_clean), len(surveys_clean))

    # Step 4: Analysis
    reviews_analysed = analyse_reviews(reviews_clean)
    app_logger.info("Analysis complete")

    # Step 5: KPIs
    kpis = calculate_all_kpis(surveys_clean)
    app_logger.info("KPIs: %s", kpis)

    # Step 6: Dashboard
    st.header("Dashboard")

    # KPI cards
    st.subheader("KPIs")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("NPS", kpis["nps"] if kpis["nps"] is not None else "N/A")
    k2.metric("CSAT (%)", kpis["csat"] if kpis["csat"] is not None else "N/A")
    k3.metric("CES (promedio)", kpis["ces"] if kpis["ces"] is not None else "N/A")
    k4.metric("Arrival (%)", kpis["arrival"] if kpis["arrival"] is not None else "N/A")

    # Charts
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        fig_sent = create_sentiment_chart(reviews_analysed)
        if fig_sent:
            st.plotly_chart(fig_sent, use_container_width=True)
    with col_c2:
        fig_topic = create_topic_chart(reviews_analysed)
        if fig_topic:
            st.plotly_chart(fig_topic, use_container_width=True)

    # Inconsistencies
    st.subheader("Inconsistencias detectadas")
    inconsistent = reviews_analysed[reviews_analysed["inconsistency"] == True]
    if not inconsistent.empty:
        st.warning(f"Se encontraron {len(inconsistent)} resenas inconsistentes.")
        st.dataframe(inconsistent[["review_text", "rating", "sentiment", "topic"]].reset_index(drop=True))
    else:
        st.success("No se encontraron inconsistencias.")

    # Processed table
    st.subheader("Datos procesados")
    st.dataframe(reviews_analysed.reset_index(drop=True))

    # Step 6b: Insights
    st.header("Insights")
    insights = generate_insights(reviews_analysed, kpis)
    for insight in insights:
        st.markdown(f"- {insight}")

    # Step 7: Export
    st.header("4. Exportacion")

    # CSV download
    csv_bytes = dataframe_to_csv_bytes(reviews_analysed)
    st.download_button(
        label="Descargar CSV procesado",
        data=csv_bytes,
        file_name="reviews_processed.csv",
        mime="text/csv",
    )

    # PDF download
    try:
        with st.spinner("Generando PDF..."):
            pdf_bytes = generate_pdf(reviews_analysed, kpis, insights)
        st.download_button(
            label="Descargar Reporte PDF",
            data=pdf_bytes,
            file_name="hotel_reputation_report.pdf",
            mime="application/pdf",
        )
    except Exception as exc:
        app_logger.error("PDF generation failed: %s", exc)
        st.error(f"Error al generar PDF: {exc}")

    app_logger.info("=== Analysis pipeline finished ===")
