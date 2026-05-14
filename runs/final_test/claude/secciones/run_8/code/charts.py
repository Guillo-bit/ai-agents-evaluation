"""Gráficas Plotly para el dashboard y el PDF."""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

COLORS = {
    "Positivo": "#2ecc71",
    "Neutral": "#f39c12",
    "Negativo": "#e74c3c",
}

TOPIC_COLORS = px.colors.qualitative.Set2


def sentiment_pie(data: dict, title: str = "Distribución de Sentimiento") -> go.Figure:
    labels = list(data.keys())
    values = list(data.values())
    colors = [COLORS.get(l, "#95a5a6") for l in labels]

    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values,
        marker=dict(colors=colors),
        textinfo="label+percent",
        hole=0.4,
    )])
    fig.update_layout(title=title, template="plotly_white", height=400)
    return fig


def sentiment_comparison_bar(sent_web: dict, sent_survey: dict) -> go.Figure:
    sentiments = ["Positivo", "Neutral", "Negativo"]
    total_web = max(sum(sent_web.values()), 1)
    total_survey = max(sum(sent_survey.values()), 1)

    pct_web = [round(sent_web.get(s, 0) / total_web * 100, 1) for s in sentiments]
    pct_survey = [round(sent_survey.get(s, 0) / total_survey * 100, 1) for s in sentiments]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Web", x=sentiments, y=pct_web, marker_color="#3498db"))
    fig.add_trace(go.Bar(name="Encuestas", x=sentiments, y=pct_survey, marker_color="#9b59b6"))
    fig.update_layout(
        barmode="group",
        title="Sentimiento: Web vs Encuestas (%)",
        yaxis_title="Porcentaje",
        template="plotly_white",
        height=400,
    )
    return fig


def topic_bar(data: dict, title: str = "Distribución de Tópicos") -> go.Figure:
    if not data:
        fig = go.Figure()
        fig.update_layout(title=title, template="plotly_white")
        return fig

    sorted_items = sorted(data.items(), key=lambda x: x[1], reverse=True)
    topics = [item[0] for item in sorted_items]
    counts = [item[1] for item in sorted_items]

    fig = go.Figure(data=[go.Bar(
        x=topics, y=counts,
        marker_color=TOPIC_COLORS[:len(topics)],
    )])
    fig.update_layout(title=title, yaxis_title="Cantidad", template="plotly_white", height=400)
    return fig


def topic_comparison_bar(topic_gaps: list[dict]) -> go.Figure:
    if not topic_gaps:
        return go.Figure()

    df = pd.DataFrame(topic_gaps)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Web", x=df["topic"], y=df["web"], marker_color="#3498db"))
    fig.add_trace(go.Bar(name="Encuestas", x=df["topic"], y=df["survey"], marker_color="#9b59b6"))
    fig.update_layout(
        barmode="group",
        title="Tópicos: Web vs Encuestas",
        yaxis_title="Cantidad",
        template="plotly_white",
        height=400,
    )
    return fig


def timeline_chart(df: pd.DataFrame) -> go.Figure:
    if df.empty or "date" not in df.columns:
        return go.Figure()

    df_copy = df.copy()
    df_copy["date"] = pd.to_datetime(df_copy["date"], errors="coerce")
    df_copy = df_copy.dropna(subset=["date"])

    if df_copy.empty:
        return go.Figure()

    grouped = df_copy.groupby([pd.Grouper(key="date", freq="W"), "source_type"]).size().reset_index(name="count")

    fig = go.Figure()
    for src in ["WEB", "SURVEY"]:
        subset = grouped[grouped["source_type"] == src]
        name = "Reseñas Web" if src == "WEB" else "Encuestas"
        color = "#3498db" if src == "WEB" else "#9b59b6"
        fig.add_trace(go.Scatter(
            x=subset["date"], y=subset["count"],
            mode="lines+markers", name=name,
            line=dict(color=color, width=2),
        ))

    fig.update_layout(
        title="Evolución Temporal de Volumen",
        xaxis_title="Fecha",
        yaxis_title="Cantidad de Registros",
        template="plotly_white",
        height=400,
    )
    return fig


def inconsistency_gauge(rate: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=rate,
        title={"text": "Tasa de Inconsistencias (%)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#e74c3c"},
            "steps": [
                {"range": [0, 10], "color": "#2ecc71"},
                {"range": [10, 25], "color": "#f39c12"},
                {"range": [25, 100], "color": "#e74c3c"},
            ],
        },
        number={"suffix": "%"},
    ))
    fig.update_layout(template="plotly_white", height=300)
    return fig
