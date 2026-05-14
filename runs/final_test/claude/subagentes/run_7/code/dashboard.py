"""
Módulo de visualización para el dashboard de análisis de feedback hotelero.
Genera gráficos Plotly con etiquetas, títulos y texto en español.
"""

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd


def plot_sentiment_distribution(analysis_df, source_type=None):
    """
    Gráfico de barras con la distribución de sentimiento.

    Args:
        analysis_df: DataFrame con columna 'sentiment'.
        source_type: Si se proporciona, filtra por source_type antes de graficar.

    Returns:
        go.Figure con el gráfico de barras.
    """
    df = analysis_df.copy()
    title_suffix = ""
    if source_type is not None:
        df = df[df["source_type"] == source_type]
        title_suffix = f" ({source_type})"

    sentiment_counts = df["sentiment"].value_counts().reindex(
        ["Positivo", "Neutral", "Negativo"], fill_value=0
    )

    color_map = {
        "Positivo": "#2ecc71",
        "Neutral": "#f39c12",
        "Negativo": "#e74c3c",
    }
    colors = [color_map[s] for s in sentiment_counts.index]

    fig = go.Figure(
        data=[
            go.Bar(
                x=sentiment_counts.index,
                y=sentiment_counts.values,
                marker_color=colors,
            )
        ]
    )

    fig.update_layout(
        title=f"Distribución de Sentimiento{title_suffix}",
        xaxis_title="Sentimiento",
        yaxis_title="Cantidad",
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40),
    )

    return fig


def plot_topic_distribution(analysis_df, source_type=None):
    """
    Gráfico de barras horizontal con la distribución por tópico,
    ordenado de mayor a menor.

    Args:
        analysis_df: DataFrame con columna 'topic'.
        source_type: Si se proporciona, filtra por source_type antes de graficar.

    Returns:
        go.Figure con el gráfico de barras horizontal.
    """
    df = analysis_df.copy()
    title_suffix = ""
    if source_type is not None:
        df = df[df["source_type"] == source_type]
        title_suffix = f" ({source_type})"

    topic_counts = df["topic"].value_counts().sort_values(ascending=True)

    fig = go.Figure(
        data=[
            go.Bar(
                x=topic_counts.values,
                y=topic_counts.index,
                orientation="h",
                marker_color="#3498db",
            )
        ]
    )

    fig.update_layout(
        title=f"Distribución por Tópico{title_suffix}",
        xaxis_title="Cantidad",
        yaxis_title="Tópico",
        template="plotly_white",
        margin=dict(l=120, r=40, t=60, b=40),
    )

    return fig


def plot_sentiment_by_topic(analysis_df):
    """
    Gráfico de barras agrupado: tópico en el eje X, color por sentimiento.

    Args:
        analysis_df: DataFrame con columnas 'topic' y 'sentiment'.

    Returns:
        go.Figure con el gráfico de barras agrupado.
    """
    df = analysis_df.copy()

    grouped = (
        df.groupby(["topic", "sentiment"])
        .size()
        .reset_index(name="count")
    )

    color_map = {
        "Positivo": "#2ecc71",
        "Neutral": "#f39c12",
        "Negativo": "#e74c3c",
    }

    fig = px.bar(
        grouped,
        x="topic",
        y="count",
        color="sentiment",
        color_discrete_map=color_map,
        barmode="group",
        template="plotly_white",
        labels={
            "topic": "Tópico",
            "count": "Cantidad",
            "sentiment": "Sentimiento",
        },
    )

    fig.update_layout(
        title="Sentimiento por Tópico",
        xaxis_title="Tópico",
        yaxis_title="Cantidad",
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40),
    )

    return fig


def plot_temporal_evolution(analysis_df):
    """
    Gráfico de líneas mostrando el volumen de registros a lo largo del tiempo,
    con una línea por cada source_type.

    Args:
        analysis_df: DataFrame con columnas 'date' y 'source_type'.

    Returns:
        go.Figure con el gráfico de líneas.
    """
    df = analysis_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    grouped = (
        df.groupby([df["date"].dt.date, "source_type"])
        .size()
        .reset_index(name="count")
    )
    grouped.rename(columns={grouped.columns[0]: "date"}, inplace=True)

    fig = px.line(
        grouped,
        x="date",
        y="count",
        color="source_type",
        template="plotly_white",
        labels={
            "date": "Fecha",
            "count": "Cantidad",
            "source_type": "Fuente",
        },
    )

    fig.update_layout(
        title="Evolución Temporal de Volumen",
        xaxis_title="Fecha",
        yaxis_title="Cantidad",
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40),
    )

    return fig


def plot_gap_analysis(gap_data):
    """
    Gráfico de barras agrupado comparando porcentajes de WEB vs SURVEY
    para cada sentimiento.

    Args:
        gap_data: dict con estructura:
            {"Positivo": {"WEB": %, "SURVEY": %},
             "Neutral": {"WEB": %, "SURVEY": %},
             "Negativo": {"WEB": %, "SURVEY": %}}

    Returns:
        go.Figure con el gráfico de brechas.
    """
    sentiments = list(gap_data.keys())
    web_values = [gap_data[s].get("WEB", 0) for s in sentiments]
    survey_values = [gap_data[s].get("SURVEY", 0) for s in sentiments]

    fig = go.Figure(
        data=[
            go.Bar(
                name="WEB",
                x=sentiments,
                y=web_values,
                marker_color="#3498db",
            ),
            go.Bar(
                name="SURVEY",
                x=sentiments,
                y=survey_values,
                marker_color="#e67e22",
            ),
        ]
    )

    fig.update_layout(
        title="Análisis de Brechas: Web vs. Encuestas",
        xaxis_title="Sentimiento",
        yaxis_title="Porcentaje (%)",
        barmode="group",
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40),
    )

    return fig


def plot_confidence_distribution(analysis_df):
    """
    Histograma de los valores de confianza del modelo.

    Args:
        analysis_df: DataFrame con columna 'confidence'.

    Returns:
        go.Figure con el histograma.
    """
    fig = go.Figure(
        data=[
            go.Histogram(
                x=analysis_df["confidence"],
                nbinsx=20,
                marker_color="#9b59b6",
            )
        ]
    )

    fig.update_layout(
        title="Distribución de Confianza del Modelo",
        xaxis_title="Confianza",
        yaxis_title="Frecuencia",
        template="plotly_white",
        margin=dict(l=40, r=40, t=60, b=40),
    )

    return fig


def plot_kpi_gauges(kpis):
    """
    Crea una figura con 5 indicadores de gauge para los KPIs hoteleros.

    Args:
        kpis: dict con claves: sat_llegada, nps, csat, ces, inconsistency_rate

    Returns:
        go.Figure con los 5 indicadores de gauge.
    """
    fig = make_subplots(
        rows=1,
        cols=5,
        specs=[[{"type": "indicator"}] * 5],
        subplot_titles=[
            "Sat. Llegada",
            "NPS",
            "CSAT",
            "CES",
            "Inconsistencias",
        ],
    )

    # Sat. Llegada: 0-100 (green >70, yellow >40, red otherwise)
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=kpis.get("sat_llegada", 0),
            gauge=dict(
                axis=dict(range=[0, 100]),
                bar=dict(color="darkblue"),
                steps=[
                    dict(range=[0, 40], color="#e74c3c"),
                    dict(range=[40, 70], color="#f39c12"),
                    dict(range=[70, 100], color="#2ecc71"),
                ],
            ),
        ),
        row=1,
        col=1,
    )

    # NPS: -100 to 100 (green >50, yellow >0, red otherwise)
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=kpis.get("nps", 0),
            gauge=dict(
                axis=dict(range=[-100, 100]),
                bar=dict(color="darkblue"),
                steps=[
                    dict(range=[-100, 0], color="#e74c3c"),
                    dict(range=[0, 50], color="#f39c12"),
                    dict(range=[50, 100], color="#2ecc71"),
                ],
            ),
        ),
        row=1,
        col=2,
    )

    # CSAT: 0-100 (green >70, yellow >40, red otherwise)
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=kpis.get("csat", 0),
            gauge=dict(
                axis=dict(range=[0, 100]),
                bar=dict(color="darkblue"),
                steps=[
                    dict(range=[0, 40], color="#e74c3c"),
                    dict(range=[40, 70], color="#f39c12"),
                    dict(range=[70, 100], color="#2ecc71"),
                ],
            ),
        ),
        row=1,
        col=3,
    )

    # CES: 1-5 (green >3.5, yellow >2.5, red otherwise)
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=kpis.get("ces", 0),
            gauge=dict(
                axis=dict(range=[1, 5]),
                bar=dict(color="darkblue"),
                steps=[
                    dict(range=[1, 2.5], color="#e74c3c"),
                    dict(range=[2.5, 3.5], color="#f39c12"),
                    dict(range=[3.5, 5], color="#2ecc71"),
                ],
            ),
        ),
        row=1,
        col=4,
    )

    # Inconsistencias: 0-100 (INVERTED: green <10, yellow <25, red otherwise)
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=kpis.get("inconsistency_rate", 0),
            gauge=dict(
                axis=dict(range=[0, 100]),
                bar=dict(color="darkblue"),
                steps=[
                    dict(range=[0, 10], color="#2ecc71"),
                    dict(range=[10, 25], color="#f39c12"),
                    dict(range=[25, 100], color="#e74c3c"),
                ],
            ),
        ),
        row=1,
        col=5,
    )

    fig.update_layout(
        title="KPIs Hoteleros",
        template="plotly_white",
        height=350,
        margin=dict(l=30, r=30, t=80, b=30),
    )

    return fig
