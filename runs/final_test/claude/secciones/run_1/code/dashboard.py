"""Funciones de visualización Plotly para el dashboard interactivo."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


SENTIMENT_COLORS = {"Positivo": "#4caf50", "Neutral": "#ff9800", "Negativo": "#f44336"}
TEMPLATE = "plotly_white"


def fig_sentiment_pie(df: pd.DataFrame, title: str = "Distribución de Sentimiento") -> go.Figure:
    processed = df[df["sentiment"].notna()]
    if len(processed) == 0:
        return _empty_fig("Sin datos de sentimiento")
    counts = processed["sentiment"].value_counts().reset_index()
    counts.columns = ["Sentimiento", "Conteo"]
    fig = px.pie(
        counts, values="Conteo", names="Sentimiento",
        color="Sentimiento", color_discrete_map=SENTIMENT_COLORS,
        template=TEMPLATE, title=title,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def fig_topic_bar(df: pd.DataFrame, title: str = "Distribución de Tópicos") -> go.Figure:
    processed = df[df["topic"].notna()]
    if len(processed) == 0:
        return _empty_fig("Sin datos de tópicos")
    counts = processed["topic"].value_counts().reset_index()
    counts.columns = ["Tópico", "Conteo"]
    fig = px.bar(
        counts, x="Tópico", y="Conteo", color="Tópico",
        template=TEMPLATE, title=title, text="Conteo",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), showlegend=False)
    return fig


def fig_sentiment_by_source(df: pd.DataFrame) -> go.Figure:
    processed = df[df["sentiment"].notna()]
    if len(processed) == 0:
        return _empty_fig("Sin datos para comparativa")
    ct = pd.crosstab(processed["source_type"], processed["sentiment"])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

    fig = go.Figure()
    for sent in ["Positivo", "Neutral", "Negativo"]:
        if sent in ct_pct.columns:
            fig.add_trace(go.Bar(
                name=sent, x=ct_pct.index.tolist(), y=ct_pct[sent].tolist(),
                marker_color=SENTIMENT_COLORS[sent],
            ))
    fig.update_layout(
        barmode="group", template=TEMPLATE,
        title_text="Sentimiento por Fuente (Web vs. Encuestas)",
        yaxis_title="Porcentaje (%)",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def fig_timeline(df: pd.DataFrame) -> go.Figure:
    processed = df[df["date"].notna()].copy()
    if len(processed) == 0:
        return _empty_fig("Sin datos temporales")
    processed["date"] = pd.to_datetime(processed["date"], errors="coerce")
    processed = processed.dropna(subset=["date"])
    if len(processed) == 0:
        return _empty_fig("Sin fechas válidas")

    processed["month"] = processed["date"].dt.to_period("M").astype(str)
    monthly = processed.groupby(["month", "source_type"]).size().reset_index(name="Conteo")
    fig = px.line(
        monthly, x="month", y="Conteo", color="source_type",
        template=TEMPLATE, title="Evolución Temporal del Volumen de Registros",
        labels={"month": "Mes", "Conteo": "Cantidad", "source_type": "Fuente"},
        markers=True,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def fig_topic_sentiment_heatmap(df: pd.DataFrame) -> go.Figure:
    processed = df[df["sentiment"].notna() & df["topic"].notna()]
    if len(processed) == 0:
        return _empty_fig("Sin datos para heatmap")
    ct = pd.crosstab(processed["topic"], processed["sentiment"])
    for s in ["Positivo", "Neutral", "Negativo"]:
        if s not in ct.columns:
            ct[s] = 0
    ct = ct[["Positivo", "Neutral", "Negativo"]]
    fig = px.imshow(
        ct.values, x=ct.columns.tolist(), y=ct.index.tolist(),
        color_continuous_scale="RdYlGn", template=TEMPLATE,
        title="Heatmap: Tópico × Sentimiento",
        labels={"x": "Sentimiento", "y": "Tópico", "color": "Conteo"},
        text_auto=True,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def generate_insights(df_all: pd.DataFrame, df_web: pd.DataFrame, df_survey: pd.DataFrame) -> list[str]:
    insights = []
    processed = df_all[df_all["sentiment"].notna()]
    if len(processed) == 0:
        return ["No hay datos procesados para generar insights."]

    total = len(processed)
    pos = (processed["sentiment"] == "Positivo").sum()
    neg = (processed["sentiment"] == "Negativo").sum()
    pct_pos = round(pos / total * 100, 1)
    pct_neg = round(neg / total * 100, 1)

    if pct_pos > 60:
        insights.append(f"La percepción general es mayoritariamente positiva ({pct_pos}%), lo que indica una buena experiencia del huésped.")
    elif pct_neg > 40:
        insights.append(f"Se detecta un nivel preocupante de insatisfacción ({pct_neg}% negativo). Se requiere atención inmediata.")
    else:
        insights.append(f"La percepción es mixta: {pct_pos}% positivo y {pct_neg}% negativo. Hay oportunidades claras de mejora.")

    neg_df = processed[processed["sentiment"] == "Negativo"]
    if len(neg_df) > 0 and "topic" in neg_df.columns:
        top_neg = neg_df["topic"].value_counts()
        if len(top_neg) > 0:
            insights.append(f"El área con más comentarios negativos es '{top_neg.index[0]}' ({top_neg.iloc[0]} menciones).")

    web_proc = df_web[df_web["sentiment"].notna()]
    survey_proc = df_survey[df_survey["sentiment"].notna()]
    if len(web_proc) > 0 and len(survey_proc) > 0:
        neg_web = round((web_proc["sentiment"] == "Negativo").sum() / len(web_proc) * 100, 1)
        neg_survey = round((survey_proc["sentiment"] == "Negativo").sum() / len(survey_proc) * 100, 1)
        if abs(neg_web - neg_survey) > 10:
            if neg_web > neg_survey:
                insights.append(f"La reputación online ({neg_web}% negativo) es peor que la percepción interna ({neg_survey}%). Los huéspedes expresan más su insatisfacción públicamente.")
            else:
                insights.append(f"Las encuestas internas ({neg_survey}% negativo) revelan más insatisfacción que las reseñas web ({neg_web}%). Los huéspedes son más honestos en encuestas privadas.")

    inconsistencies = processed["inconsistency_flag"].fillna(0).astype(int).sum() if "inconsistency_flag" in processed.columns else 0
    if inconsistencies > 0:
        pct_inc = round(inconsistencies / total * 100, 1)
        insights.append(f"Se detectaron {inconsistencies} inconsistencias ({pct_inc}%) entre calificaciones numéricas y sentimiento textual.")

    return insights


def _empty_fig(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font_size=14)
    fig.update_layout(template=TEMPLATE, margin=dict(l=20, r=20, t=20, b=20))
    return fig
