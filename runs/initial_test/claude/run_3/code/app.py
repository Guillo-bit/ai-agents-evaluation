"""Hotel Reputation Analysis - Streamlit Application."""

import logging
import os

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from bs4 import BeautifulSoup

from etl import load_file, clean_reviews, clean_surveys
from analysis import process_reviews, generate_insights
from kpis import compute_all_kpis
from export import export_csv, export_pdf

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
LOG_FILE = "app.log"
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    force=True,
)
logger = logging.getLogger("hotel_reputation")
logger.info("Application started")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Hotel Reputation Analysis", layout="wide")
st.title("Hotel Reputation Analysis")
st.markdown("Analyze hotel reputation from reviews and surveys.")

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False

# ---------------------------------------------------------------------------
# 1. Data Upload
# ---------------------------------------------------------------------------
st.header("1. Upload Data")
st.markdown("Upload CSV or Excel files. If no files are uploaded, sample data will be used.")

col1, col2 = st.columns(2)
with col1:
    reviews_file = st.file_uploader("Reviews file (CSV/Excel)", type=["csv", "xlsx", "xls"], key="reviews_upload")
with col2:
    surveys_file = st.file_uploader("Surveys file (CSV/Excel)", type=["csv", "xlsx", "xls"], key="surveys_upload")

# ---------------------------------------------------------------------------
# 2. Analyze button
# ---------------------------------------------------------------------------
st.header("2. Run Analysis")

if st.button("Analizar datos", type="primary"):
    st.session_state.analyzed = False

    # --- Load reviews ---
    reviews_df = None
    if reviews_file is not None:
        reviews_df = load_file(uploaded_file=reviews_file)
        if reviews_df is None:
            st.error("Failed to read reviews file. Check app.log for details.")
            logger.error("User-uploaded reviews file could not be parsed.")
    if reviews_df is None:
        sample_path = os.path.join(DATA_DIR, "reviews_sample.csv")
        if os.path.exists(sample_path):
            reviews_df = load_file(file_path=sample_path)
            st.info("Using sample reviews data.")
            logger.info("Loaded sample reviews from %s", sample_path)
        else:
            st.warning("No reviews data available.")
            logger.warning("No reviews file uploaded and no sample found.")

    # --- Load surveys ---
    surveys_df = None
    if surveys_file is not None:
        surveys_df = load_file(uploaded_file=surveys_file)
        if surveys_df is None:
            st.error("Failed to read surveys file. Check app.log for details.")
            logger.error("User-uploaded surveys file could not be parsed.")
    if surveys_df is None:
        sample_path = os.path.join(DATA_DIR, "surveys_sample.csv")
        if os.path.exists(sample_path):
            surveys_df = load_file(file_path=sample_path)
            st.info("Using sample surveys data.")
            logger.info("Loaded sample surveys from %s", sample_path)
        else:
            st.warning("No surveys data available.")
            logger.warning("No surveys file uploaded and no sample found.")

    # --- ETL ---
    if reviews_df is not None:
        reviews_df = clean_reviews(reviews_df)
    if surveys_df is not None:
        surveys_df = clean_surveys(surveys_df)

    # --- Analysis ---
    if reviews_df is not None:
        reviews_df = process_reviews(reviews_df)

    # --- KPIs ---
    kpis = compute_all_kpis(surveys_df)

    # --- Insights ---
    insights = generate_insights(reviews_df, kpis)

    # --- Store in session ---
    st.session_state.reviews_df = reviews_df
    st.session_state.surveys_df = surveys_df
    st.session_state.kpis = kpis
    st.session_state.insights = insights
    st.session_state.analyzed = True
    logger.info("Analysis pipeline completed successfully")

# ---------------------------------------------------------------------------
# 3. Dashboard (only after analysis)
# ---------------------------------------------------------------------------
if st.session_state.analyzed:
    reviews_df = st.session_state.reviews_df
    surveys_df = st.session_state.surveys_df
    kpis = st.session_state.kpis
    insights = st.session_state.insights

    st.header("3. Dashboard")

    # --- KPI cards ---
    st.subheader("Key Performance Indicators")
    kpi_cols = st.columns(4)
    kpi_labels = [("NPS", "nps"), ("CSAT (%)", "csat"), ("CES (avg)", "ces"), ("Arrival (%)", "arrival")]
    for col, (label, key) in zip(kpi_cols, kpi_labels):
        val = kpis.get(key)
        col.metric(label, val if val is not None else "N/A")

    # --- Charts ---
    if reviews_df is not None and len(reviews_df) > 0:
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("Sentiment Distribution")
            sent_counts = reviews_df["sentiment"].value_counts().reset_index()
            sent_counts.columns = ["Sentiment", "Count"]
            color_map = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#95a5a6"}
            fig_sent = px.bar(
                sent_counts, x="Sentiment", y="Count",
                color="Sentiment", color_discrete_map=color_map,
            )
            fig_sent.update_layout(plot_bgcolor="white", showlegend=False)
            st.plotly_chart(fig_sent, use_container_width=True)

        with chart_col2:
            st.subheader("Topic Distribution")
            topic_counts = reviews_df["topic"].value_counts().reset_index()
            topic_counts.columns = ["Topic", "Count"]
            fig_topic = px.pie(
                topic_counts, names="Topic", values="Count",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_topic.update_layout(plot_bgcolor="white")
            st.plotly_chart(fig_topic, use_container_width=True)

        # --- Inconsistencies ---
        st.subheader("Inconsistencies")
        incon_df = reviews_df[reviews_df["inconsistency"] == True]
        if len(incon_df) > 0:
            st.warning(f"{len(incon_df)} inconsistent reviews detected.")
            st.dataframe(incon_df[["review_text", "rating", "sentiment", "topic"]].reset_index(drop=True))
        else:
            st.success("No inconsistencies detected.")

        # --- Processed table ---
        st.subheader("Processed Reviews")
        st.dataframe(reviews_df.reset_index(drop=True))

    # --- Insights ---
    st.subheader("Insights")
    for i, insight in enumerate(insights, 1):
        st.markdown(f"**{i}.** {insight}")

    # --- Export ---
    st.header("4. Export")
    exp_col1, exp_col2 = st.columns(2)

    with exp_col1:
        if reviews_df is not None:
            csv_bytes = export_csv(reviews_df)
            st.download_button("Download CSV", data=csv_bytes, file_name="processed_reviews.csv", mime="text/csv")

    with exp_col2:
        try:
            pdf_bytes = export_pdf(reviews_df, kpis, insights)
            st.download_button("Download PDF Report", data=pdf_bytes, file_name="hotel_report.pdf", mime="application/pdf")
        except Exception as e:
            st.error(f"PDF generation failed: {e}")
            logger.error("PDF export error: %s", e)

# ---------------------------------------------------------------------------
# 5. Scraping section
# ---------------------------------------------------------------------------
st.header("5. Web Scraping")
st.markdown("Attempt to scrape reviews from a hotel URL.")

scraping_url = st.text_input("Hotel URL", placeholder="https://example.com/hotel-reviews")

if st.button("Intentar scraping"):
    scraped_reviews = []

    if scraping_url.strip():
        try:
            st.info(f"Attempting to fetch: {scraping_url}")
            logger.info("Scraping attempt: %s", scraping_url)
            resp = requests.get(scraping_url.strip(), timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            # Try generic extraction
            for tag in soup.find_all(["p", "div", "span"], class_=lambda c: c and "review" in str(c).lower()):
                text = tag.get_text(strip=True)
                if len(text) > 20:
                    scraped_reviews.append({"review_text": text, "rating": None, "source": "web_scraping", "language": "unknown"})
            if scraped_reviews:
                st.success(f"Scraped {len(scraped_reviews)} reviews from URL.")
                logger.info("Scraped %d reviews from URL", len(scraped_reviews))
            else:
                st.warning("No reviews found at the URL. Loading fallback data.")
                logger.warning("No reviews extracted from URL, using fallback")
        except Exception as e:
            st.warning(f"Scraping failed: {e}. Loading fallback data.")
            logger.warning("Scraping failed: %s", e)

    if not scraped_reviews:
        # Fallback: load local sample HTML
        fallback_path = os.path.join(DATA_DIR, "sample_scraping.html")
        if os.path.exists(fallback_path):
            try:
                with open(fallback_path, "r", encoding="utf-8") as f:
                    soup = BeautifulSoup(f.read(), "html.parser")
                for div in soup.find_all("div", class_="review"):
                    text_tag = div.find("p", class_="review-text")
                    rating_tag = div.find("span", class_="rating")
                    source_tag = div.find("span", class_="source")
                    if text_tag:
                        scraped_reviews.append({
                            "review_text": text_tag.get_text(strip=True),
                            "rating": int(rating_tag.get_text(strip=True)) if rating_tag else None,
                            "source": source_tag.get_text(strip=True) if source_tag else "unknown",
                            "language": "en",
                        })
                st.info(f"Loaded {len(scraped_reviews)} reviews from fallback HTML file.")
                logger.info("Loaded %d reviews from fallback HTML", len(scraped_reviews))
            except Exception as e:
                st.error(f"Fallback loading failed: {e}")
                logger.error("Fallback HTML loading failed: %s", e)
        else:
            st.error("No fallback HTML file found.")
            logger.error("Fallback file not found: %s", fallback_path)

    if scraped_reviews:
        scraped_df = pd.DataFrame(scraped_reviews)
        st.subheader("Scraped Reviews")
        st.dataframe(scraped_df)
