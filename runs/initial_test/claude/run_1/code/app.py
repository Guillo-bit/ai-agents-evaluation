"""Hotel Reputation Analyzer - Streamlit Application."""

import logging
import pandas as pd
import streamlit as st
import plotly.express as px

from etl import load_file, load_sample_reviews, load_sample_surveys, clean_reviews, clean_surveys
from analysis import analyze_reviews
from kpis import compute_all_kpis
from export import reviews_to_csv, generate_pdf

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True,
)
logger = logging.getLogger("app")
logger.info("Application started")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Hotel Reputation Analyzer", layout="wide")
st.title("Hotel Reputation Analyzer")

# ── Sidebar: Data upload ──────────────────────────────────────────────────────
st.sidebar.header("Data Input")
reviews_file = st.sidebar.file_uploader("Upload Reviews (CSV/Excel)", type=["csv", "xlsx", "xls"])
surveys_file = st.sidebar.file_uploader("Upload Surveys (CSV/Excel)", type=["csv", "xlsx", "xls"])
st.sidebar.markdown("---")
st.sidebar.info("If no files are uploaded, sample data will be used.")

# ── Analyze button ────────────────────────────────────────────────────────────
analyze_btn = st.sidebar.button("Analizar datos", type="primary", use_container_width=True)

# ── Scraping section ──────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.header("Web Scraping")
scraping_url = st.sidebar.text_input("Hotel URL")
scraping_btn = st.sidebar.button("Intentar scraping")

if scraping_btn:
    scraped_reviews = []
    if scraping_url:
        try:
            import requests
            from bs4 import BeautifulSoup
            resp = requests.get(scraping_url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for div in soup.select(".review, .review-text, [class*=review]"):
                text = div.get_text(strip=True)
                if len(text) > 20:
                    scraped_reviews.append(text)
            if scraped_reviews:
                st.sidebar.success(f"Scraped {len(scraped_reviews)} reviews from URL")
            else:
                st.sidebar.warning("No reviews found at URL. Loading fallback data.")
        except Exception as e:
            logger.warning("Scraping failed for '%s': %s", scraping_url, e)
            st.sidebar.warning(f"Scraping failed: {e}. Loading fallback data.")

    if not scraped_reviews:
        # Fallback: parse local sample HTML
        try:
            from bs4 import BeautifulSoup
            with open("data/sample_scraping.html", "r", encoding="utf-8") as f:
                soup = BeautifulSoup(f.read(), "html.parser")
            for div in soup.select(".review"):
                text_el = div.select_one(".review-text")
                rating_el = div.select_one(".rating")
                if text_el:
                    scraped_reviews.append(text_el.get_text(strip=True))
            st.sidebar.info(f"Loaded {len(scraped_reviews)} reviews from fallback HTML")
        except Exception as e:
            logger.error("Fallback scraping failed: %s", e)
            st.sidebar.error("Could not load fallback data either.")

    if scraped_reviews:
        st.subheader("Scraped Reviews")
        for i, rev in enumerate(scraped_reviews, 1):
            st.text(f"{i}. {rev}")

# ── Main analysis pipeline ────────────────────────────────────────────────────
if analyze_btn:
    logger.info("Analysis pipeline started")

    # Step 1-2: Load & validate
    reviews_df = None
    surveys_df = None

    if reviews_file:
        try:
            reviews_df = load_file(reviews_file)
            st.success(f"Reviews file loaded: {len(reviews_df)} rows")
        except ValueError as e:
            st.error(str(e))
            logger.error("Reviews upload error: %s", e)
    else:
        reviews_df = load_sample_reviews()
        st.info("Using sample reviews data (no file uploaded)")

    if surveys_file:
        try:
            surveys_df = load_file(surveys_file)
            st.success(f"Surveys file loaded: {len(surveys_df)} rows")
        except ValueError as e:
            st.error(str(e))
            logger.error("Surveys upload error: %s", e)
    else:
        surveys_df = load_sample_surveys()
        st.info("Using sample surveys data (no file uploaded)")

    # Step 3: ETL
    if reviews_df is not None:
        reviews_df = clean_reviews(reviews_df)
    if surveys_df is not None:
        surveys_df = clean_surveys(surveys_df)

    # Step 4: Analysis
    if reviews_df is not None:
        reviews_df = analyze_reviews(reviews_df)

    # Step 5: KPIs
    kpis = {}
    if surveys_df is not None:
        kpis = compute_all_kpis(surveys_df)

    # ── Step 6: Dashboard ─────────────────────────────────────────────────────
    st.markdown("---")
    st.header("Dashboard")

    # KPIs
    if kpis:
        st.subheader("KPIs")
        cols = st.columns(len(kpis))
        for col, (name, val) in zip(cols, kpis.items()):
            col.metric(name, val if val is not None else "N/A")

    if reviews_df is not None:
        # Sentiment chart
        st.subheader("Sentiment Distribution")
        sent_counts = reviews_df["sentiment"].value_counts().reset_index()
        sent_counts.columns = ["sentiment", "count"]
        color_map = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#95a5a6"}
        fig_sent = px.pie(sent_counts, values="count", names="sentiment",
                          color="sentiment", color_discrete_map=color_map)
        fig_sent.update_layout(paper_bgcolor="white", plot_bgcolor="white")
        st.plotly_chart(fig_sent, use_container_width=True)

        # Topic chart
        st.subheader("Topic Distribution")
        topic_counts = reviews_df["topic"].value_counts().reset_index()
        topic_counts.columns = ["topic", "count"]
        fig_topic = px.bar(topic_counts, x="topic", y="count", color="topic",
                           color_discrete_sequence=px.colors.qualitative.Set2)
        fig_topic.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                                xaxis_title="Topic", yaxis_title="Count")
        st.plotly_chart(fig_topic, use_container_width=True)

        # Inconsistencies
        st.subheader("Inconsistencies")
        incons = reviews_df[reviews_df["inconsistent"]]
        if len(incons) > 0:
            st.warning(f"{len(incons)} inconsistencies detected")
            st.dataframe(incons[["review_text", "rating", "sentiment", "topic"]].reset_index(drop=True))
        else:
            st.success("No inconsistencies detected")

        # Processed table
        st.subheader("Processed Reviews")
        st.dataframe(reviews_df.reset_index(drop=True))

    # ── Step 6.5: Insights ────────────────────────────────────────────────────
    st.markdown("---")
    st.header("Insights")

    insights = []

    if reviews_df is not None and len(reviews_df) > 0:
        total = len(reviews_df)
        neg_count = (reviews_df["sentiment"] == "negative").sum()
        neg_pct = round(neg_count / total * 100, 1)
        insights.append(f"Negative reviews represent {neg_pct}% of all reviews ({neg_count}/{total}).")

        top_topic = reviews_df["topic"].value_counts().idxmax()
        top_topic_n = reviews_df["topic"].value_counts().max()
        insights.append(f"The dominant topic is '{top_topic}' with {top_topic_n} mentions.")

        incons_count = reviews_df["inconsistent"].sum()
        insights.append(f"There are {incons_count} inconsistencies between ratings and sentiment.")

        if kpis.get("NPS") is not None:
            nps = kpis["NPS"]
            if nps >= 50:
                nps_label = "excellent"
            elif nps >= 0:
                nps_label = "moderate"
            else:
                nps_label = "poor"
            insights.append(f"NPS score is {nps} ({nps_label}), indicating overall guest loyalty.")
        else:
            insights.append("NPS data is not available.")
    else:
        insights.append("No review data available for insight generation.")
        insights.append("Upload reviews to get detailed insights.")
        insights.append("N/A - no data.")
        insights.append("N/A - no data.")

    for ins in insights:
        st.markdown(f"- {ins}")

    # ── Step 7: Export ────────────────────────────────────────────────────────
    st.markdown("---")
    st.header("Export")

    col1, col2 = st.columns(2)

    if reviews_df is not None:
        csv_bytes = reviews_to_csv(reviews_df)
        col1.download_button("Download CSV", data=csv_bytes,
                             file_name="processed_reviews.csv", mime="text/csv")

        try:
            pdf_bytes = generate_pdf(reviews_df, kpis, insights)
            col2.download_button("Download PDF Report", data=pdf_bytes,
                                 file_name="hotel_report.pdf", mime="application/pdf")
        except Exception as e:
            col2.error(f"PDF generation failed: {e}")
            logger.error("PDF generation error: %s", e)

    logger.info("Analysis pipeline completed")
