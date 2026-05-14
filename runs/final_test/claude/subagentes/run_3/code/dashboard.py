import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


SENTIMENT_COLORS = {
    "Positivo": "#2ecc71",
    "Neutral": "#f39c12",
    "Negativo": "#e74c3c",
}


def _empty_figure(message: str = "Sin datos") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        annotations=[
            dict(
                text=message,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=20),
            )
        ],
    )
    return fig


def fig_sentiment_by_source(df: pd.DataFrame) -> go.Figure:
    if df is None or df.empty:
        return _empty_figure()

    grouped = (
        df.groupby(["source_type", "sentiment"])
        .size()
        .reset_index(name="count")
    )

    fig = px.bar(
        grouped,
        x="source_type",
        y="count",
        color="sentiment",
        barmode="group",
        color_discrete_map=SENTIMENT_COLORS,
        template="plotly_white",
        title="Distribución de Sentimiento por Fuente",
        labels={
            "source_type": "Fuente",
            "count": "Cantidad",
            "sentiment": "Sentimiento",
        },
    )
    fig.update_layout(margin=dict(l=40, r=40, t=60, b=40))
    return fig


def fig_topics_by_source(df: pd.DataFrame) -> go.Figure:
    if df is None or df.empty:
        return _empty_figure()

    grouped = (
        df.groupby(["topic", "source_type"])
        .size()
        .reset_index(name="count")
    )

    fig = px.bar(
        grouped,
        x="topic",
        y="count",
        color="source_type",
        barmode="group",
        template="plotly_white",
        title="Distribución de Tópicos por Fuente",
        labels={
            "topic": "Tópico",
            "count": "Cantidad",
            "source_type": "Fuente",
        },
    )
    fig.update_layout(margin=dict(l=40, r=40, t=60, b=40))
    return fig


def fig_sentiment_pie(df: pd.DataFrame, source_filter: str = None) -> go.Figure:
    if df is None or df.empty:
        return _empty_figure()

    data = df.copy()
    if source_filter is not None:
        data = data[data["source_type"] == source_filter]

    if data.empty:
        return _empty_figure()

    counts = data["sentiment"].value_counts().reset_index()
    counts.columns = ["sentiment", "count"]

    colors = [SENTIMENT_COLORS.get(s, "#999999") for s in counts["sentiment"]]

    title = (
        f"Sentimiento - {source_filter}" if source_filter else "Sentimiento General"
    )

    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts["sentiment"],
                values=counts["count"],
                marker=dict(colors=colors),
            )
        ]
    )
    fig.update_layout(
        template="plotly_white",
        title=title,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def fig_temporal_volume(df: pd.DataFrame) -> go.Figure:
    if df is None or df.empty:
        return _empty_figure()

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"])

    if data.empty:
        return _empty_figure()

    data["month"] = data["date"].dt.to_period("M").dt.to_timestamp()

    grouped = (
        data.groupby(["month", "source_type"])
        .size()
        .reset_index(name="count")
    )

    fig = px.line(
        grouped,
        x="month",
        y="count",
        color="source_type",
        template="plotly_white",
        title="Evolución Temporal del Volumen de Feedback",
        labels={
            "month": "Fecha",
            "count": "Volumen",
            "source_type": "Fuente",
        },
    )
    fig.update_layout(margin=dict(l=40, r=40, t=60, b=40))
    return fig


def fig_inconsistencies(df: pd.DataFrame) -> go.Figure:
    if df is None or df.empty:
        return _empty_figure()

    data = df[df["inconsistency_flag"] == 1]

    if data.empty:
        return _empty_figure()

    grouped = (
        data.groupby("source_type")
        .size()
        .reset_index(name="count")
    )

    fig = px.bar(
        grouped,
        x="source_type",
        y="count",
        template="plotly_white",
        title="Inconsistencias Detectadas por Fuente",
        labels={
            "source_type": "Fuente",
            "count": "Cantidad",
        },
    )
    fig.update_traces(marker_color="#e74c3c")
    fig.update_layout(margin=dict(l=40, r=40, t=60, b=40))
    return fig


def fig_confidence_distribution(df: pd.DataFrame) -> go.Figure:
    if df is None or df.empty:
        return _empty_figure()

    fig = px.histogram(
        df,
        x="confidence",
        color="source_type",
        template="plotly_white",
        title="Distribución de Confianza del Modelo",
        labels={
            "confidence": "Confianza",
            "source_type": "Fuente",
            "count": "Cantidad",
        },
    )
    fig.update_layout(
        yaxis_title="Cantidad",
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def fig_gap_analysis(df: pd.DataFrame) -> go.Figure:
    if df is None or df.empty:
        return _empty_figure()

    grouped = (
        df.groupby(["source_type", "sentiment"])
        .size()
        .reset_index(name="count")
    )

    totals = grouped.groupby("source_type")["count"].transform("sum")
    grouped["percentage"] = (grouped["count"] / totals * 100).round(2)

    fig = px.bar(
        grouped,
        x="sentiment",
        y="percentage",
        color="source_type",
        barmode="group",
        template="plotly_white",
        title="Gap Analysis: Sentimiento Web vs. Encuestas",
        labels={
            "sentiment": "Sentimiento",
            "percentage": "Porcentaje (%)",
            "source_type": "Fuente",
        },
    )
    fig.update_layout(margin=dict(l=40, r=40, t=60, b=40))
    return fig
