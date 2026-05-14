import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from plotly.subplots import make_subplots

import kpi_calculator

# ---------------------------------------------------------------------------
# Color constants
# ---------------------------------------------------------------------------
SENTIMENT_COLORS = {
    "Positivo": "#2ecc71",
    "Neutral": "#f39c12",
    "Negativo": "#e74c3c",
}

SOURCE_COLORS = {
    "WEB": "#e74c3c",
    "SURVEY": "#3498db",
}

TOPIC_COLOR = "#3498db"
TEMPLATE = "plotly_white"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _empty_figure(message: str = "No hay datos disponibles") -> go.Figure:
    """Return a blank figure with an annotation when there is no data."""
    fig = go.Figure()
    fig.update_layout(
        template=TEMPLATE,
        annotations=[
            dict(
                text=message,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16),
            )
        ],
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


# ---------------------------------------------------------------------------
# 1. Sentiment pie chart
# ---------------------------------------------------------------------------
def create_sentiment_pie(df, source_type=None, title=None):
    """Create a pie chart showing the sentiment distribution.

    Parameters
    ----------
    df : pd.DataFrame
        Feedback data with at least a ``sentiment`` column.
    source_type : str | None
        Optional filter (``"WEB"`` or ``"SURVEY"``).
    title : str | None
        Custom chart title.

    Returns
    -------
    go.Figure
    """
    if df is None or df.empty:
        return _empty_figure("No hay datos para el gráfico de sentimiento")

    dist = kpi_calculator.get_sentiment_distribution(df, source_type)

    if not dist:
        return _empty_figure("No hay datos para el gráfico de sentimiento")

    if title is None:
        title = "Distribución de Sentimiento"
        if source_type:
            title += f" ({source_type})"

    labels = list(dist.keys())
    values = list(dist.values())
    colors = [SENTIMENT_COLORS.get(label, "#95a5a6") for label in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                marker=dict(colors=colors),
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(template=TEMPLATE, title_text=title)
    return fig


# ---------------------------------------------------------------------------
# 2. Topic bar chart
# ---------------------------------------------------------------------------
def create_topic_bar(df, source_type=None, title=None):
    """Create a horizontal bar chart of topic distribution.

    Parameters
    ----------
    df : pd.DataFrame
        Feedback data with at least a ``topic`` column.
    source_type : str | None
        Optional filter.
    title : str | None
        Custom chart title.

    Returns
    -------
    go.Figure
    """
    if df is None or df.empty:
        return _empty_figure("No hay datos para el gráfico de tópicos")

    dist = kpi_calculator.get_topic_distribution(df, source_type)

    if not dist:
        return _empty_figure("No hay datos para el gráfico de tópicos")

    sorted_items = sorted(dist.items(), key=lambda x: x[1])
    sorted_labels = [item[0] for item in sorted_items]
    sorted_values = [item[1] for item in sorted_items]

    if title is None:
        title = "Distribución por Tópico"
        if source_type:
            title += f" ({source_type})"

    fig = go.Figure(
        data=[
            go.Bar(
                x=sorted_values,
                y=sorted_labels,
                orientation="h",
                marker_color=TOPIC_COLOR,
            )
        ]
    )
    fig.update_layout(
        template=TEMPLATE,
        title_text=title,
        xaxis_title="Cantidad",
        yaxis_title="Tópico",
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Temporal evolution chart
# ---------------------------------------------------------------------------
def create_temporal_chart(df):
    """Create a line chart showing feedback volume over time by source.

    Parameters
    ----------
    df : pd.DataFrame
        Feedback data with date and source_type columns.

    Returns
    -------
    go.Figure
    """
    if df is None or df.empty:
        return _empty_figure("No hay datos para el gráfico temporal")

    temporal = kpi_calculator.get_temporal_evolution(df)

    if temporal is None or temporal.empty:
        return _empty_figure("No hay datos para el gráfico temporal")

    fig = go.Figure()

    for source in ["WEB", "SURVEY"]:
        source_data = temporal[temporal["source_type"] == source]
        if not source_data.empty:
            fig.add_trace(
                go.Scatter(
                    x=source_data["month"],
                    y=source_data["count"],
                    mode="lines+markers",
                    name=source,
                    line=dict(color=SOURCE_COLORS.get(source, "#95a5a6")),
                )
            )

    fig.update_layout(
        template=TEMPLATE,
        title_text="Evolución Temporal de Volumen de Feedback",
        xaxis_title="Fecha",
        yaxis_title="Cantidad",
    )
    return fig


# ---------------------------------------------------------------------------
# 4. Gap analysis chart
# ---------------------------------------------------------------------------
def create_gap_analysis_chart(df):
    """Create a grouped bar chart comparing WEB vs SURVEY sentiment percentages.

    Parameters
    ----------
    df : pd.DataFrame
        Feedback data with sentiment and source_type columns.

    Returns
    -------
    go.Figure
    """
    if df is None or df.empty:
        return _empty_figure("No hay datos para el análisis de brechas")

    gap = kpi_calculator.get_gap_analysis(df)

    if gap is None or gap.empty:
        return _empty_figure("No hay datos para el análisis de brechas")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=gap["sentiment"],
            y=gap["web_pct"],
            name="WEB",
            marker_color=SOURCE_COLORS.get("WEB", "#95a5a6"),
        )
    )
    fig.add_trace(
        go.Bar(
            x=gap["sentiment"],
            y=gap["survey_pct"],
            name="SURVEY",
            marker_color=SOURCE_COLORS.get("SURVEY", "#95a5a6"),
        )
    )

    fig.update_layout(
        template=TEMPLATE,
        title_text="Análisis de Brechas: Web vs. Encuestas",
        barmode="group",
        xaxis_title="Sentimiento",
        yaxis_title="Porcentaje (%)",
    )
    return fig


# ---------------------------------------------------------------------------
# 5. KPI indicator cards
# ---------------------------------------------------------------------------
def create_kpi_cards(kpis):
    """Create a figure with indicator gauges for the main KPIs.

    Parameters
    ----------
    kpis : dict
        Dictionary of KPI values as returned by
        ``kpi_calculator.get_all_kpis``.

    Returns
    -------
    go.Figure
    """
    if not kpis:
        return _empty_figure("No hay KPIs disponibles")

    # Define the KPI cards configuration
    cards = [
        {
            "title": "Sat. Llegada",
            "key": "sat_llegada",
            "suffix": "%",
            "range": [0, 100],
        },
        {
            "title": "NPS",
            "key": "nps",
            "suffix": "",
            "range": [-100, 100],
        },
        {
            "title": "CSAT",
            "key": "csat",
            "suffix": "%",
            "range": [0, 100],
        },
        {
            "title": "CES",
            "key": "ces",
            "suffix": "",
            "range": [1, 5],
        },
        {
            "title": "Inconsistencias",
            "key": "inconsistency_rate",
            "suffix": "%",
            "range": [0, 100],
        },
    ]

    # Determine grid layout: up to 3 columns
    n = len(cards)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols

    fig = go.Figure()

    for idx, card in enumerate(cards):
        row = idx // cols
        col = idx % cols

        value = kpis.get(card["key"], 0)
        if value is None:
            value = 0

        # Position each indicator in a grid cell
        x_start = col / cols
        x_end = (col + 1) / cols
        y_start = 1 - (row + 1) / rows
        y_end = 1 - row / rows

        number_suffix = card["suffix"] if card["suffix"] else None

        fig.add_trace(
            go.Indicator(
                mode="number",
                value=value,
                title={"text": card["title"]},
                number={"suffix": number_suffix},
                domain={
                    "x": [x_start + 0.02, x_end - 0.02],
                    "y": [y_start + 0.02, y_end - 0.02],
                },
            )
        )

    fig.update_layout(
        template=TEMPLATE,
        title_text="Indicadores Clave (KPIs)",
    )
    return fig


# ---------------------------------------------------------------------------
# 6. Sentiment comparison (side-by-side pies)
# ---------------------------------------------------------------------------
def create_sentiment_comparison(df):
    """Create side-by-side sentiment pie charts for WEB and SURVEY.

    Parameters
    ----------
    df : pd.DataFrame
        Feedback data with sentiment and source_type columns.

    Returns
    -------
    go.Figure
    """
    if df is None or df.empty:
        return _empty_figure("No hay datos para la comparativa de sentimiento")

    dist_web = kpi_calculator.get_sentiment_distribution(df, "WEB")
    dist_survey = kpi_calculator.get_sentiment_distribution(df, "SURVEY")

    if not dist_web and not dist_survey:
        return _empty_figure("No hay datos para la comparativa de sentimiento")

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "pie"}, {"type": "pie"}]],
        subplot_titles=["WEB", "SURVEY"],
    )

    if dist_web:
        labels_web = list(dist_web.keys())
        values_web = list(dist_web.values())
        colors_web = [SENTIMENT_COLORS.get(l, "#95a5a6") for l in labels_web]
        fig.add_trace(
            go.Pie(
                labels=labels_web,
                values=values_web,
                marker=dict(colors=colors_web),
                textinfo="label+percent",
                name="WEB",
            ),
            row=1,
            col=1,
        )

    if dist_survey:
        labels_survey = list(dist_survey.keys())
        values_survey = list(dist_survey.values())
        colors_survey = [
            SENTIMENT_COLORS.get(l, "#95a5a6") for l in labels_survey
        ]
        fig.add_trace(
            go.Pie(
                labels=labels_survey,
                values=values_survey,
                marker=dict(colors=colors_survey),
                textinfo="label+percent",
                name="SURVEY",
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        template=TEMPLATE,
        title_text="Comparativa de Sentimiento: Web vs. Encuestas",
    )
    return fig
