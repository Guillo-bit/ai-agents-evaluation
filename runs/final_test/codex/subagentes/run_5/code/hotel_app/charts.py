"""Figuras Plotly para visualizaciones de dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from hotel_app.analytics import get_dashboard_tables


def _empty_figure(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        title=title,
        xaxis_title="",
        yaxis_title="",
        annotations=[
            {
                "text": "Sin datos disponibles",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 14},
            }
        ],
    )
    return fig


def fig_sentiment_by_source(df_joined: pd.DataFrame) -> go.Figure:
    """Grafica de sentimientos por fuente (WEB/SURVEY)."""
    tables = get_dashboard_tables(df_joined)
    data = tables.get("sentimientos_por_fuente", pd.DataFrame()).copy()
    if data.empty:
        return _empty_figure("Sentimientos por fuente")

    order = ["Positivo", "Neutral", "Negativo"]
    data["sentimiento"] = pd.Categorical(data["sentimiento"], categories=order, ordered=True)
    data = data.sort_values(["sentimiento", "fuente"])

    fig = px.bar(
        data,
        x="sentimiento",
        y="total",
        color="fuente",
        barmode="group",
        text="total",
        template="plotly_white",
        title="Sentimientos por fuente",
        labels={"sentimiento": "Sentimiento", "total": "Volumen", "fuente": "Fuente"},
    )
    fig.update_layout(legend_title="Fuente")
    return fig


def fig_topics_by_source(df_joined: pd.DataFrame) -> go.Figure:
    """Grafica de topicos por fuente (WEB/SURVEY)."""
    tables = get_dashboard_tables(df_joined)
    data = tables.get("topicos_por_fuente", pd.DataFrame()).copy()
    if data.empty:
        return _empty_figure("Topicos por fuente")

    data = data.sort_values(["topico", "fuente"])
    fig = px.bar(
        data,
        x="topico",
        y="total",
        color="fuente",
        barmode="group",
        text="total",
        template="plotly_white",
        title="Topicos por fuente",
        labels={"topico": "Topico", "total": "Volumen", "fuente": "Fuente"},
    )
    fig.update_layout(legend_title="Fuente", xaxis_tickangle=-25)
    return fig


def fig_volume_timeline(df_joined: pd.DataFrame) -> go.Figure:
    """Grafica de volumen temporal por fecha y fuente."""
    tables = get_dashboard_tables(df_joined)
    data = tables.get("volumen_temporal", pd.DataFrame()).copy()
    if data.empty:
        return _empty_figure("Volumen temporal")

    data["fecha"] = pd.to_datetime(data["fecha"], errors="coerce")
    data = data.dropna(subset=["fecha"]).sort_values(["fecha", "fuente"])
    if data.empty:
        return _empty_figure("Volumen temporal")

    fig = px.line(
        data,
        x="fecha",
        y="total",
        color="fuente",
        markers=True,
        template="plotly_white",
        title="Volumen de feedback por fecha",
        labels={"fecha": "Fecha", "total": "Volumen", "fuente": "Fuente"},
    )
    fig.update_layout(legend_title="Fuente")
    return fig
