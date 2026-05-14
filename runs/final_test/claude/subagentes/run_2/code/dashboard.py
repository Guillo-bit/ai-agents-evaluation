import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from kpi_calculator import (
    get_all_data_df, get_web_data_df, get_survey_data_df,
    calc_all_kpis, get_temporal_data, get_gap_analysis,
    calc_sentiment_distribution, calc_topic_distribution
)

TEMPLATE = "plotly_white"
COLOR_POSITIVE = "#2ecc71"
COLOR_NEUTRAL = "#f39c12"
COLOR_NEGATIVE = "#e74c3c"
SENTIMENT_COLORS = {"Positivo": COLOR_POSITIVE, "Neutral": COLOR_NEUTRAL, "Negativo": COLOR_NEGATIVE}


def fig_sentiment_pie(df, title="Distribución de Sentimiento"):
    """Pie chart for sentiment distribution."""
    if df.empty or "sentiment" not in df.columns:
        return go.Figure().update_layout(title=title, template=TEMPLATE)

    counts = df["sentiment"].value_counts().reset_index()
    counts.columns = ["Sentimiento", "Cantidad"]

    fig = px.pie(
        counts, names="Sentimiento", values="Cantidad",
        color="Sentimiento",
        color_discrete_map=SENTIMENT_COLORS,
        title=title,
        template=TEMPLATE
    )
    fig.update_traces(textinfo="percent+label")
    return fig


def fig_topic_bar(df, title="Distribución por Tópico"):
    """Bar chart for topic distribution."""
    if df.empty or "topic" not in df.columns:
        return go.Figure().update_layout(title=title, template=TEMPLATE)

    counts = df["topic"].value_counts().reset_index()
    counts.columns = ["Tópico", "Cantidad"]

    fig = px.bar(
        counts, x="Tópico", y="Cantidad",
        color="Tópico",
        title=title,
        template=TEMPLATE
    )
    fig.update_layout(showlegend=False)
    return fig


def fig_sentiment_by_topic(df, title="Sentimiento por Tópico"):
    """Stacked bar chart: sentiment breakdown per topic."""
    if df.empty or "topic" not in df.columns or "sentiment" not in df.columns:
        return go.Figure().update_layout(title=title, template=TEMPLATE)

    cross = pd.crosstab(df["topic"], df["sentiment"])
    for s in ["Positivo", "Neutral", "Negativo"]:
        if s not in cross.columns:
            cross[s] = 0
    cross = cross[["Positivo", "Neutral", "Negativo"]]

    fig = go.Figure()
    for sent in ["Positivo", "Neutral", "Negativo"]:
        fig.add_trace(go.Bar(
            name=sent,
            x=cross.index,
            y=cross[sent],
            marker_color=SENTIMENT_COLORS[sent]
        ))

    fig.update_layout(
        barmode="stack",
        title=title,
        xaxis_title="Tópico",
        yaxis_title="Cantidad",
        template=TEMPLATE
    )
    return fig


def fig_temporal_evolution(title="Evolución Temporal del Volumen de Feedback"):
    """Line chart showing volume over time by source type."""
    temporal = get_temporal_data()
    if temporal.empty:
        return go.Figure().update_layout(title=title, template=TEMPLATE)

    fig = px.line(
        temporal, x="date", y="count", color="source_type",
        title=title,
        labels={"date": "Fecha", "count": "Cantidad", "source_type": "Fuente"},
        template=TEMPLATE,
        markers=True
    )
    return fig


def fig_gap_analysis_sentiment():
    """Grouped bar chart comparing web vs survey sentiment."""
    gap = get_gap_analysis()

    sentiments = ["Positivo", "Neutral", "Negativo"]
    web_vals = [gap["web_sentiment"].get(s, 0) for s in sentiments]
    survey_vals = [gap["survey_sentiment"].get(s, 0) for s in sentiments]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Web", x=sentiments, y=web_vals, marker_color="#3498db"))
    fig.add_trace(go.Bar(name="Encuestas", x=sentiments, y=survey_vals, marker_color="#e67e22"))

    fig.update_layout(
        barmode="group",
        title="Comparativa de Sentimiento: Web vs Encuestas",
        xaxis_title="Sentimiento",
        yaxis_title="Porcentaje (%)",
        template=TEMPLATE
    )
    return fig


def fig_gap_analysis_topics():
    """Grouped bar chart comparing web vs survey topics."""
    gap = get_gap_analysis()

    all_topics = sorted(set(list(gap["web_topics"].keys()) + list(gap["survey_topics"].keys())))
    if not all_topics:
        return go.Figure().update_layout(title="Comparativa de Tópicos", template=TEMPLATE)

    web_vals = [gap["web_topics"].get(t, 0) for t in all_topics]
    survey_vals = [gap["survey_topics"].get(t, 0) for t in all_topics]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Web", x=all_topics, y=web_vals, marker_color="#3498db"))
    fig.add_trace(go.Bar(name="Encuestas", x=all_topics, y=survey_vals, marker_color="#e67e22"))

    fig.update_layout(
        barmode="group",
        title="Comparativa de Tópicos: Web vs Encuestas",
        xaxis_title="Tópico",
        yaxis_title="Porcentaje (%)",
        template=TEMPLATE
    )
    return fig


def fig_confidence_histogram(df, title="Distribución de Confianza del Modelo"):
    """Histogram of confidence scores."""
    if df.empty or "confidence" not in df.columns:
        return go.Figure().update_layout(title=title, template=TEMPLATE)

    fig = px.histogram(
        df, x="confidence", nbins=20,
        title=title,
        labels={"confidence": "Confianza", "count": "Cantidad"},
        template=TEMPLATE,
        color_discrete_sequence=["#9b59b6"]
    )
    return fig


def fig_rating_distribution(df, title="Distribución de Calificaciones"):
    """Bar chart of rating distribution."""
    if df.empty or "rating" not in df.columns:
        return go.Figure().update_layout(title=title, template=TEMPLATE)

    counts = df["rating"].value_counts().sort_index().reset_index()
    counts.columns = ["Calificación", "Cantidad"]

    fig = px.bar(
        counts, x="Calificación", y="Cantidad",
        title=title,
        template=TEMPLATE,
        color_discrete_sequence=["#1abc9c"]
    )
    return fig


def generate_insights():
    """Generate automatic text insights based on data analysis."""
    gap = get_gap_analysis()
    kpis = calc_all_kpis()
    insights = []

    # Sentiment gap insight
    web_pos = gap["web_sentiment"].get("Positivo", 0)
    survey_pos = gap["survey_sentiment"].get("Positivo", 0)
    if web_pos > survey_pos + 10:
        insights.append(
            f"La percepción pública (Web) es significativamente más positiva ({web_pos}%) "
            f"que la retroalimentación interna ({survey_pos}%). Esto podría indicar que "
            f"los huéspedes expresan más satisfacción en plataformas públicas."
        )
    elif survey_pos > web_pos + 10:
        insights.append(
            f"Las encuestas internas muestran mayor satisfacción ({survey_pos}%) "
            f"que las reseñas web ({web_pos}%). Los huéspedes podrían ser más críticos "
            f"en plataformas públicas."
        )
    else:
        insights.append(
            f"La percepción web ({web_pos}% positivo) y las encuestas internas "
            f"({survey_pos}% positivo) están alineadas, indicando coherencia en la experiencia."
        )

    # Topic gap insight
    for topic, gap_val in gap.get("gap_topics", {}).items():
        if abs(gap_val) > 15:
            direction = "más mencionado en reseñas web" if gap_val > 0 else "más mencionado en encuestas internas"
            insights.append(
                f"El tópico '{topic}' está {direction} (brecha de {abs(gap_val)}%). "
                f"Se recomienda investigar esta discrepancia."
            )

    # Inconsistency insight
    web_inc = kpis.get("web", {}).get("inconsistency_rate", 0)
    survey_inc = kpis.get("survey", {}).get("inconsistency_rate", 0)
    total_inc = kpis.get("general", {}).get("inconsistency_rate", 0)
    if total_inc > 10:
        insights.append(
            f"La tasa de inconsistencias es del {total_inc}% (Web: {web_inc}%, Encuestas: {survey_inc}%). "
            f"Se recomienda revisar los registros marcados para validar la calidad de los datos."
        )

    # Negative sentiment alert
    web_neg = gap["web_sentiment"].get("Negativo", 0)
    survey_neg = gap["survey_sentiment"].get("Negativo", 0)
    if web_neg > 40 or survey_neg > 40:
        source = "reseñas web" if web_neg > survey_neg else "encuestas internas"
        val = max(web_neg, survey_neg)
        insights.append(
            f"⚠ Alerta: El {val}% de las {source} tienen sentimiento negativo. "
            f"Se requiere atención inmediata en las áreas identificadas."
        )

    if not insights:
        insights.append("Los indicadores se encuentran dentro de rangos normales. Se recomienda monitoreo continuo.")

    return insights
