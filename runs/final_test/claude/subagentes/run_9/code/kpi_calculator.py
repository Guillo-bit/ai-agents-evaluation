import pandas as pd
import numpy as np


class KPICalculator:
    """Calculates hotel KPIs using exclusively pandas operations."""

    def __init__(self, df):
        """
        Initialize with a pandas DataFrame containing joined feedback+analysis data.

        Expected columns include: text, rating, date, source_name, source_type,
        sentiment, topic, confidence, inconsistency_flag, status.
        """
        self.df = df.copy()

    def satisfaction_llegada(self, df=None):
        """
        Calculates 'Satisfaccion de Llegada' ONLY for SURVEY records
        that have a 'Llegada' rating.

        Formula: (count of Llegada >= 4) / total * 100

        Parameters
        ----------
        df : pd.DataFrame, optional
            Survey data that includes a 'Llegada' column.

        Returns
        -------
        float
            Percentage rounded to 2 decimals.
        """
        if df is None:
            return None
        data = df.dropna(subset=["Llegada"])
        if data.empty:
            return 0.0
        total = len(data)
        satisfied = (data["Llegada"] >= 4).sum()
        result = (satisfied / total) * 100
        return round(float(result), 2)

    def nps(self, df=None):
        """
        Calculates Net Promoter Score ONLY for SURVEY records with NPS values.

        Promoters: NPS 9-10, Detractors: NPS 0-6, Passives: 7-8
        Formula: (% Promoters) - (% Detractors)

        Parameters
        ----------
        df : pd.DataFrame, optional
            Survey data that includes an 'NPS' column.

        Returns
        -------
        float
            NPS value rounded to 2 decimals.
        """
        if df is None:
            return None
        data = df.dropna(subset=["NPS"])
        if data.empty:
            return 0.0
        total = len(data)
        promoters = (data["NPS"] >= 9).sum()
        detractors = (data["NPS"] <= 6).sum()
        result = (promoters / total * 100) - (detractors / total * 100)
        return round(float(result), 2)

    def csat(self):
        """
        Customer Satisfaction Score using self.df filtered to non-null rating.

        Formula: (count of rating >= 4) / total * 100

        Returns
        -------
        float
            CSAT percentage rounded to 2 decimals.
        """
        data = self.df.dropna(subset=["rating"])
        if data.empty:
            return 0.0
        total = len(data)
        satisfied = (data["rating"] >= 4).sum()
        result = (satisfied / total) * 100
        return round(float(result), 2)

    def ces(self):
        """
        Customer Effort Score = arithmetic mean of rating on 1-5 scale.

        Uses self.df filtered to non-null rating.

        Returns
        -------
        float
            CES value rounded to 2 decimals.
        """
        data = self.df.dropna(subset=["rating"])
        if data.empty:
            return 0.0
        result = data["rating"].mean()
        return round(float(result), 2)

    def inconsistency_rate(self):
        """
        Formula: (count of inconsistency_flag == 1) / total records * 100

        Returns
        -------
        float
            Inconsistency rate percentage rounded to 2 decimals.
        """
        total = len(self.df)
        if total == 0:
            return 0.0
        inconsistent = (self.df["inconsistency_flag"] == 1).sum()
        result = (inconsistent / total) * 100
        return round(float(result), 2)

    def sentiment_distribution(self, source_type=None):
        """
        Returns a pandas Series with counts of each sentiment
        (Positivo, Neutral, Negativo).

        Parameters
        ----------
        source_type : str, optional
            If provided, filter by this source_type first.

        Returns
        -------
        pd.Series
            Sentiment value counts.
        """
        data = self.df
        if source_type is not None:
            data = data[data["source_type"] == source_type]
        return data["sentiment"].value_counts()

    def topic_distribution(self, source_type=None):
        """
        Returns a pandas Series with counts of each topic.

        Parameters
        ----------
        source_type : str, optional
            If provided, filter by this source_type first.

        Returns
        -------
        pd.Series
            Topic value counts.
        """
        data = self.df
        if source_type is not None:
            data = data[data["source_type"] == source_type]
        return data["topic"].value_counts()

    def sentiment_by_source(self):
        """
        Returns a DataFrame with source_type as rows, sentiment values as
        columns, and counts as values.

        Returns
        -------
        pd.DataFrame
            Crosstab of source_type vs sentiment.
        """
        return pd.crosstab(self.df["source_type"], self.df["sentiment"])

    def topic_by_source(self):
        """
        Returns a DataFrame with source_type as rows, topic values as
        columns, and counts as values.

        Returns
        -------
        pd.DataFrame
            Crosstab of source_type vs topic.
        """
        return pd.crosstab(self.df["source_type"], self.df["topic"])

    def monthly_volume(self):
        """
        Groups by month (from date column) and source_type, counts records.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: month, source_type, count.
        """
        data = self.df.copy()
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data["month"] = data["date"].dt.to_period("M")
        grouped = (
            data.groupby(["month", "source_type"])
            .size()
            .reset_index(name="count")
        )
        grouped["month"] = grouped["month"].astype(str)
        return grouped

    def get_all_kpis(self, survey_df=None):
        """
        Returns a dict with all KPI values.

        Parameters
        ----------
        survey_df : pd.DataFrame, optional
            Survey data with NPS and Llegada columns. If None, nps and
            satisfaction_llegada will be None.

        Returns
        -------
        dict
            Dictionary with keys: csat, ces, inconsistency_rate, nps,
            satisfaction_llegada.
        """
        return {
            "csat": self.csat(),
            "ces": self.ces(),
            "inconsistency_rate": self.inconsistency_rate(),
            "nps": self.nps(df=survey_df) if survey_df is not None else None,
            "satisfaction_llegada": (
                self.satisfaction_llegada(df=survey_df)
                if survey_df is not None
                else None
            ),
        }

    def gap_analysis(self):
        """
        Compares sentiment distributions between WEB and SURVEY sources.

        Returns
        -------
        dict
            - web_sentiment: dict of sentiment percentages for WEB
            - survey_sentiment: dict of sentiment percentages for SURVEY
            - web_top_topics: top 3 topics for WEB by count
            - survey_top_topics: top 3 topics for SURVEY by count
            - gaps: list of string descriptions of notable differences (in Spanish)
        """
        web_data = self.df[self.df["source_type"] == "WEB"]
        survey_data = self.df[self.df["source_type"] == "SURVEY"]

        # Sentiment percentages
        web_sent_counts = web_data["sentiment"].value_counts()
        web_sent_pct = (
            (web_sent_counts / web_sent_counts.sum() * 100).round(2)
            if not web_sent_counts.empty
            else pd.Series(dtype=float)
        )

        survey_sent_counts = survey_data["sentiment"].value_counts()
        survey_sent_pct = (
            (survey_sent_counts / survey_sent_counts.sum() * 100).round(2)
            if not survey_sent_counts.empty
            else pd.Series(dtype=float)
        )

        web_sentiment = web_sent_pct.to_dict()
        survey_sentiment = survey_sent_pct.to_dict()

        # Top 3 topics
        web_top_topics = web_data["topic"].value_counts().head(3).index.tolist()
        survey_top_topics = survey_data["topic"].value_counts().head(3).index.tolist()

        # Gap descriptions (in Spanish)
        gaps = []

        all_sentiments = set(list(web_sentiment.keys()) + list(survey_sentiment.keys()))
        for sentiment in all_sentiments:
            web_val = web_sentiment.get(sentiment, 0.0)
            survey_val = survey_sentiment.get(sentiment, 0.0)
            diff = abs(web_val - survey_val)
            if diff >= 5.0:
                if web_val > survey_val:
                    gaps.append(
                        f"El sentimiento '{sentiment}' es {diff:.1f}% mayor en WEB "
                        f"({web_val:.1f}%) que en SURVEY ({survey_val:.1f}%)"
                    )
                else:
                    gaps.append(
                        f"El sentimiento '{sentiment}' es {diff:.1f}% mayor en SURVEY "
                        f"({survey_val:.1f}%) que en WEB ({web_val:.1f}%)"
                    )

        web_only_topics = [t for t in web_top_topics if t not in survey_top_topics]
        survey_only_topics = [t for t in survey_top_topics if t not in web_top_topics]

        if web_only_topics:
            gaps.append(
                f"Temas destacados solo en WEB: {', '.join(web_only_topics)}"
            )
        if survey_only_topics:
            gaps.append(
                f"Temas destacados solo en SURVEY: {', '.join(survey_only_topics)}"
            )

        return {
            "web_sentiment": web_sentiment,
            "survey_sentiment": survey_sentiment,
            "web_top_topics": web_top_topics,
            "survey_top_topics": survey_top_topics,
            "gaps": gaps,
        }
