import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


SENTIMENT_COLORS = {
    "Positivo": "#2ecc71",
    "Neutral": "#f39c12",
    "Negativo": "#e74c3c",
}


def fig_sentiment_pie(df: pd.DataFrame) -> go.Figure:
    fig = px.pie(
        df,
        names="sentiment",
        values="count",
        title="Distribución de Sentimiento",
        color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
    )
    fig.update_layout(template="plotly_white", width=700, height=500)
    return fig


def fig_topic_bar(df: pd.DataFrame) -> go.Figure:
    df_sorted = df.sort_values("count", ascending=True)
    fig = px.bar(
        df_sorted,
        x="count",
        y="topic",
        orientation="h",
        title="Distribución por Tópico",
        color_discrete_sequence=["#3498db"],
    )
    fig.update_layout(
        template="plotly_white",
        width=800,
        height=500,
        yaxis_title="Tópico",
        xaxis_title="Cantidad",
    )
    return fig


def fig_sentiment_by_source(df: pd.DataFrame) -> go.Figure:
    sentiments = [col for col in df.columns if col in SENTIMENT_COLORS]
    fig = go.Figure()
    for sentiment in sentiments:
        if sentiment in df.columns:
            fig.add_trace(
                go.Bar(
                    x=df.index,
                    y=df[sentiment],
                    name=sentiment,
                    marker_color=SENTIMENT_COLORS[sentiment],
                )
            )
    fig.update_layout(
        template="plotly_white",
        barmode="group",
        title="Sentimiento por Fuente (Web vs Encuestas)",
        xaxis_title="Fuente",
        yaxis_title="Cantidad",
        width=800,
        height=500,
    )
    return fig


def fig_topic_by_source(df: pd.DataFrame) -> go.Figure:
    topics = [col for col in df.columns]
    fig = go.Figure()
    for topic in topics:
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df[topic],
                name=topic,
            )
        )
    fig.update_layout(
        template="plotly_white",
        barmode="group",
        title="Tópicos por Fuente (Web vs Encuestas)",
        xaxis_title="Fuente",
        yaxis_title="Cantidad",
        width=900,
        height=500,
    )
    return fig


def fig_monthly_volume(df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        df,
        x="month",
        y="count",
        color="source_type",
        title="Volumen Mensual de Feedback",
        markers=True,
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Mes",
        yaxis_title="Cantidad",
        width=900,
        height=500,
    )
    return fig


def fig_confidence_histogram(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df,
        x="confidence",
        nbins=20,
        title="Distribución de Confianza del Modelo",
        color_discrete_sequence=["#9b59b6"],
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Confianza",
        yaxis_title="Frecuencia",
        width=800,
        height=500,
    )
    return fig


def fig_gap_comparison(gap_data: dict) -> go.Figure:
    sentiments = list(gap_data["web_sentiment"].keys())
    web_values = [gap_data["web_sentiment"][s] for s in sentiments]
    survey_values = [gap_data["survey_sentiment"][s] for s in sentiments]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=sentiments,
            y=web_values,
            name="Web",
            marker_color="#3498db",
        )
    )
    fig.add_trace(
        go.Bar(
            x=sentiments,
            y=survey_values,
            name="Encuestas",
            marker_color="#e67e22",
        )
    )
    fig.update_layout(
        template="plotly_white",
        barmode="group",
        title="Análisis de Brechas: Web vs Encuestas",
        xaxis_title="Sentimiento",
        yaxis_title="Porcentaje (%)",
        width=800,
        height=500,
    )
    return fig
