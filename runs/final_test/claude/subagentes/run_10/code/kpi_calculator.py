import pandas as pd
import numpy as np


def calculate_arrival_satisfaction(df_surveys: pd.DataFrame) -> float:
    """Sat. Llegada: (count where Llegada >= 4) / total * 100
    df_surveys must have a 'Llegada' column.
    Return 0.0 if empty."""
    if df_surveys.empty or 'Llegada' not in df_surveys.columns:
        return 0.0
    total = len(df_surveys)
    satisfied = len(df_surveys[df_surveys['Llegada'] >= 4])
    return round((satisfied / total) * 100, 2)


def calculate_nps(df_surveys: pd.DataFrame) -> float:
    """NPS: % Promoters (NPS 9-10) - % Detractors (NPS 0-6)
    df_surveys must have an 'NPS' column.
    Return 0.0 if empty."""
    if df_surveys.empty or 'NPS' not in df_surveys.columns:
        return 0.0
    total = len(df_surveys)
    promoters = len(df_surveys[df_surveys['NPS'] >= 9])
    detractors = len(df_surveys[df_surveys['NPS'] <= 6])
    return round(((promoters - detractors) / total) * 100, 2)


def calculate_csat(df: pd.DataFrame) -> float:
    """CSAT: % of responses where rating >= 4
    Works for both WEB (star rating) and SURVEY (CSAT rating).
    df must have a 'rating' column.
    Return 0.0 if empty."""
    if df.empty or 'rating' not in df.columns:
        return 0.0
    total = len(df)
    satisfied = len(df[df['rating'] >= 4])
    return round((satisfied / total) * 100, 2)


def calculate_ces(df: pd.DataFrame) -> float:
    """CES: arithmetic mean of rating on 1-5 scale.
    df must have a 'rating' column.
    Return 0.0 if empty."""
    if df.empty or 'rating' not in df.columns:
        return 0.0
    return round(df['rating'].mean(), 2)


def calculate_inconsistency_rate(df: pd.DataFrame) -> float:
    """Tasa de inconsistencias: (total with inconsistency_flag=1 / total) * 100
    df must have 'inconsistency_flag' column.
    Return 0.0 if empty."""
    if df.empty or 'inconsistency_flag' not in df.columns:
        return 0.0
    total = len(df)
    inconsistent = len(df[df['inconsistency_flag'] == 1])
    return round((inconsistent / total) * 100, 2)


def get_sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with columns: sentiment, count, percentage.
    Grouped by sentiment column. Sorted by count descending."""
    if df.empty or 'sentiment' not in df.columns:
        return pd.DataFrame(columns=['sentiment', 'count', 'percentage'])
    counts = df['sentiment'].value_counts().reset_index()
    counts.columns = ['sentiment', 'count']
    counts['percentage'] = round(counts['count'] / len(df) * 100, 2)
    return counts


def get_topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with columns: topic, count, percentage.
    Grouped by topic column. Sorted by count descending."""
    if df.empty or 'topic' not in df.columns:
        return pd.DataFrame(columns=['topic', 'count', 'percentage'])
    counts = df['topic'].value_counts().reset_index()
    counts.columns = ['topic', 'count']
    counts['percentage'] = round(counts['count'] / len(df) * 100, 2)
    return counts


def get_sentiment_by_source(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tab of sentiment by source_type (WEB vs SURVEY).
    Return a DataFrame suitable for gap analysis comparison."""
    if df.empty:
        return pd.DataFrame()
    return pd.crosstab(df['source_type'], df['sentiment'], normalize='index').round(4) * 100


def get_topic_by_source(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tab of topic by source_type (WEB vs SURVEY).
    Return a DataFrame suitable for gap analysis comparison."""
    if df.empty:
        return pd.DataFrame()
    return pd.crosstab(df['source_type'], df['topic'], normalize='index').round(4) * 100


def get_temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Group by month (from date column) and source_type, count records.
    Return DataFrame with columns: month, source_type, count."""
    if df.empty or 'date' not in df.columns:
        return pd.DataFrame(columns=['month', 'source_type', 'count'])
    df_copy = df.copy()
    df_copy['date'] = pd.to_datetime(df_copy['date'], errors='coerce')
    df_copy['month'] = df_copy['date'].dt.to_period('M').astype(str)
    result = df_copy.groupby(['month', 'source_type']).size().reset_index(name='count')
    return result.sort_values('month')


def generate_insights(df: pd.DataFrame, df_surveys_raw: pd.DataFrame = None) -> list[str]:
    """Generate automatic text insights in Spanish based on the data.
    Return a list of insight strings.

    Insights to generate:
    1. Dominant sentiment overall
    2. Most mentioned topic
    3. Compare WEB vs SURVEY sentiment if both exist
    4. Inconsistency rate observation
    5. NPS category if survey data available
    """
    insights = []
    if df.empty:
        return ["No hay datos suficientes para generar insights."]

    # Dominant sentiment
    if 'sentiment' in df.columns:
        top_sentiment = df['sentiment'].mode()
        if not top_sentiment.empty:
            pct = round(len(df[df['sentiment'] == top_sentiment.iloc[0]]) / len(df) * 100, 1)
            insights.append(f"El sentimiento predominante es '{top_sentiment.iloc[0]}' con un {pct}% de las respuestas.")

    # Most mentioned topic
    if 'topic' in df.columns:
        top_topic = df['topic'].mode()
        if not top_topic.empty:
            pct = round(len(df[df['topic'] == top_topic.iloc[0]]) / len(df) * 100, 1)
            insights.append(f"El topico mas mencionado es '{top_topic.iloc[0]}' ({pct}% de menciones).")

    # WEB vs SURVEY comparison
    if 'source_type' in df.columns and 'sentiment' in df.columns:
        web = df[df['source_type'] == 'WEB']
        survey = df[df['source_type'] == 'SURVEY']
        if not web.empty and not survey.empty:
            web_neg = round(len(web[web['sentiment'] == 'Negativo']) / len(web) * 100, 1)
            survey_neg = round(len(survey[survey['sentiment'] == 'Negativo']) / len(survey) * 100, 1)
            if abs(web_neg - survey_neg) > 10:
                higher = "resenas web" if web_neg > survey_neg else "encuestas internas"
                insights.append(f"Se detecta una brecha significativa: las {higher} muestran mayor negatividad ({max(web_neg, survey_neg)}% vs {min(web_neg, survey_neg)}%).")
            else:
                insights.append(f"La percepcion negativa es similar entre fuentes web ({web_neg}%) y encuestas ({survey_neg}%).")

    # Inconsistency rate
    if 'inconsistency_flag' in df.columns:
        rate = calculate_inconsistency_rate(df)
        if rate > 15:
            insights.append(f"Alta tasa de inconsistencias ({rate}%): revisar posibles problemas en la recoleccion de datos.")
        elif rate > 0:
            insights.append(f"Tasa de inconsistencias: {rate}%. Dentro de rangos aceptables.")

    # NPS insight
    if df_surveys_raw is not None and not df_surveys_raw.empty and 'NPS' in df_surveys_raw.columns:
        nps = calculate_nps(df_surveys_raw)
        if nps > 50:
            insights.append(f"NPS de {nps}: Excelente nivel de lealtad del cliente.")
        elif nps > 0:
            insights.append(f"NPS de {nps}: Nivel moderado de lealtad, con oportunidad de mejora.")
        else:
            insights.append(f"NPS de {nps}: Nivel critico. Se requiere accion inmediata para mejorar la experiencia.")

    return insights
