"""Calculo de KPIs y tablas de soporte para dashboard/reportes."""

from __future__ import annotations

from typing import Any

import pandas as pd

_SENTIMENT_MAP = {
    "positivo": "Positivo",
    "positive": "Positivo",
    "neutral": "Neutral",
    "neutro": "Neutral",
    "negativo": "Negativo",
    "negative": "Negativo",
}


def _safe_df(df_joined: pd.DataFrame | None) -> pd.DataFrame:
    if isinstance(df_joined, pd.DataFrame):
        return df_joined.copy()
    return pd.DataFrame()


def _series(df: pd.DataFrame, column: str) -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series(pd.NA, index=df.index, dtype="object")


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(_series(df, column), errors="coerce")


def _source_type(df: pd.DataFrame) -> pd.Series:
    source = _series(df, "source_type").astype("string").str.strip().str.upper()
    return source.fillna("WEB")


def _normalize_sentiment(df: pd.DataFrame) -> pd.Series:
    sentiment = _series(df, "sentiment").astype("string").str.strip().str.lower()
    mapped = sentiment.map(_SENTIMENT_MAP)
    return mapped.where(mapped.notna(), pd.NA)


def _normalize_topic(df: pd.DataFrame) -> pd.Series:
    topic = _series(df, "topic").astype("string").str.strip()
    topic = topic.replace({"": pd.NA})
    return topic.where(topic.notna(), pd.NA)


def _analysis_mask(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype="bool", index=df.index)

    status = _series(df, "analysis_status").astype("string").str.strip().str.upper()
    has_status = status.notna() & status.ne("")
    if bool(has_status.any()):
        return status.isin(["SUCCESS", "DONE"]).fillna(False)

    inconsistency = _numeric(df, "inconsistency_flag")
    sentiment = _normalize_sentiment(df)
    topic = _normalize_topic(df)
    return (inconsistency.notna() | sentiment.notna() | topic.notna()).fillna(False)


def _percentage(numerator_mask: pd.Series, base_mask: pd.Series) -> float | None:
    base = int(base_mask.sum())
    if base <= 0:
        return None
    numerator = int((numerator_mask & base_mask).sum())
    return (numerator / base) * 100


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 2)


def _dominant_topic(df: pd.DataFrame) -> str:
    topic = _normalize_topic(df).dropna()
    if topic.empty:
        return "Sin datos"

    counts = topic.value_counts()
    max_count = counts.max()
    top_topics = sorted(counts[counts.eq(max_count)].index.tolist())
    return top_topics[0] if top_topics else "Sin datos"


def _compute_subset_kpis(df: pd.DataFrame) -> dict[str, Any]:
    source = _source_type(df)

    llegada = _numeric(df, "llegada")
    llegada_base = llegada.notna()
    sat_llegada_pct = _percentage(llegada.ge(4), llegada_base)

    nps = _numeric(df, "nps")
    nps_base = nps.between(0, 10, inclusive="both")
    nps_value = None
    if int(nps_base.sum()) > 0:
        promoters_pct = ((nps.ge(9) & nps_base).sum() / nps_base.sum()) * 100
        detractors_pct = ((nps.le(6) & nps_base).sum() / nps_base.sum()) * 100
        nps_value = promoters_pct - detractors_pct

    csat = _numeric(df, "csat")
    csat_base = csat.between(1, 5, inclusive="both")
    csat_pct = _percentage(csat.ge(4), csat_base)

    rating = _numeric(df, "rating")
    survey_rating = rating.where(source.eq("SURVEY")).clip(lower=1, upper=5)
    ces = None
    if int(survey_rating.notna().sum()) > 0:
        ces = float(survey_rating.mean())

    analysis_base = _analysis_mask(df)
    inconsistency = _numeric(df, "inconsistency_flag")
    inconsistency_rate = _percentage(inconsistency.eq(1), analysis_base)

    sentiment = _normalize_sentiment(df)
    sentiment_base = sentiment.notna()
    pos_pct = _percentage(sentiment.eq("Positivo"), sentiment_base)
    neg_pct = _percentage(sentiment.eq("Negativo"), sentiment_base)
    neu_pct = _percentage(sentiment.eq("Neutral"), sentiment_base)

    return {
        "sat_llegada_pct": _round(sat_llegada_pct),
        "nps": _round(nps_value),
        "csat_pct": _round(csat_pct),
        "ces": _round(ces),
        "tasa_inconsistencias_pct": _round(inconsistency_rate),
        "sentimiento_positivo_pct": _round(pos_pct),
        "sentimiento_negativo_pct": _round(neg_pct),
        "sentimiento_neutral_pct": _round(neu_pct),
        "topico_dominante": _dominant_topic(df),
        "total_registros": int(len(df)),
        "total_con_analisis": int(analysis_base.sum()),
    }


def compute_kpis(df_joined: pd.DataFrame) -> dict[str, Any]:
    """Calcula KPIs globales y por fuente usando exclusivamente operaciones pandas."""
    df = _safe_df(df_joined)
    source = _source_type(df)

    web_df = df[source.eq("WEB")]
    survey_df = df[source.eq("SURVEY")]

    general = _compute_subset_kpis(df)
    by_source = {
        "WEB": _compute_subset_kpis(web_df),
        "SURVEY": _compute_subset_kpis(survey_df),
    }

    return {
        "sat_llegada_pct": general["sat_llegada_pct"],
        "nps": general["nps"],
        "csat_pct": general["csat_pct"],
        "ces": general["ces"],
        "tasa_inconsistencias_pct": general["tasa_inconsistencias_pct"],
        "general": general,
        "por_fuente": by_source,
        "total_registros": int(len(df)),
    }


def build_gap_analysis(df_joined: pd.DataFrame) -> pd.DataFrame:
    """Compara WEB vs SURVEY en sentimiento, tópico dominante e inconsistencias."""
    kpis = compute_kpis(df_joined)
    web = kpis.get("por_fuente", {}).get("WEB", {})
    survey = kpis.get("por_fuente", {}).get("SURVEY", {})

    def _gap(a: Any, b: Any) -> float | None:
        if a is None or b is None:
            return None
        try:
            return round(float(a) - float(b), 2)
        except (TypeError, ValueError):
            return None

    topic_web = web.get("topico_dominante", "Sin datos")
    topic_survey = survey.get("topico_dominante", "Sin datos")
    if topic_web == "Sin datos" or topic_survey == "Sin datos":
        topic_comment = "Datos insuficientes para comparar."
    elif topic_web == topic_survey:
        topic_comment = "Coinciden en el mismo tópico dominante."
    else:
        topic_comment = "Existen focos distintos entre reputación y operación."

    rows = [
        {
            "Indicador": "Sentimiento positivo (%)",
            "WEB": web.get("sentimiento_positivo_pct"),
            "SURVEY": survey.get("sentimiento_positivo_pct"),
            "Brecha WEB-SURVEY": _gap(
                web.get("sentimiento_positivo_pct"), survey.get("sentimiento_positivo_pct")
            ),
            "Comentario": "Brecha en percepción favorable.",
        },
        {
            "Indicador": "Sentimiento negativo (%)",
            "WEB": web.get("sentimiento_negativo_pct"),
            "SURVEY": survey.get("sentimiento_negativo_pct"),
            "Brecha WEB-SURVEY": _gap(
                web.get("sentimiento_negativo_pct"), survey.get("sentimiento_negativo_pct")
            ),
            "Comentario": "Brecha en percepción desfavorable.",
        },
        {
            "Indicador": "Sentimiento neutral (%)",
            "WEB": web.get("sentimiento_neutral_pct"),
            "SURVEY": survey.get("sentimiento_neutral_pct"),
            "Brecha WEB-SURVEY": _gap(
                web.get("sentimiento_neutral_pct"), survey.get("sentimiento_neutral_pct")
            ),
            "Comentario": "Nivel de respuestas sin polarización.",
        },
        {
            "Indicador": "Tópico dominante",
            "WEB": topic_web,
            "SURVEY": topic_survey,
            "Brecha WEB-SURVEY": "Difieren" if topic_web != topic_survey else "Coinciden",
            "Comentario": topic_comment,
        },
        {
            "Indicador": "Tasa de inconsistencias (%)",
            "WEB": web.get("tasa_inconsistencias_pct"),
            "SURVEY": survey.get("tasa_inconsistencias_pct"),
            "Brecha WEB-SURVEY": _gap(
                web.get("tasa_inconsistencias_pct"), survey.get("tasa_inconsistencias_pct")
            ),
            "Comentario": "Incoherencia entre score y sentimiento textual.",
        },
    ]

    return pd.DataFrame(rows)


def generate_insights_text(df_joined: pd.DataFrame, kpis: dict[str, Any]) -> list[str]:
    """Genera conclusiones automáticas en español con foco comparativo WEB/SURVEY."""
    df = _safe_df(df_joined)
    if df.empty:
        return ["No hay datos suficientes para generar insights comparativos entre WEB y SURVEY."]

    computed_kpis = kpis if isinstance(kpis, dict) and kpis else compute_kpis(df)
    source = _source_type(df)

    web_count = int(source.eq("WEB").sum())
    survey_count = int(source.eq("SURVEY").sum())
    total = int(len(df))

    web = computed_kpis.get("por_fuente", {}).get("WEB", {})
    survey = computed_kpis.get("por_fuente", {}).get("SURVEY", {})

    insights: list[str] = []
    insights.append(
        f"Volumen analizado: {total} registros ({web_count} WEB, {survey_count} SURVEY)."
    )

    web_pos = web.get("sentimiento_positivo_pct")
    survey_pos = survey.get("sentimiento_positivo_pct")
    if web_pos is not None and survey_pos is not None:
        diff_pos = round(float(web_pos) - float(survey_pos), 2)
        if diff_pos >= 5:
            insights.append(
                f"La reputación WEB muestra +{diff_pos} pp de sentimiento positivo frente a SURVEY."
            )
        elif diff_pos <= -5:
            insights.append(
                f"SURVEY supera a WEB en sentimiento positivo por {abs(diff_pos)} pp."
            )
        else:
            insights.append(
                f"La brecha de sentimiento positivo entre WEB y SURVEY es baja ({diff_pos} pp)."
            )

    web_inc = web.get("tasa_inconsistencias_pct")
    survey_inc = survey.get("tasa_inconsistencias_pct")
    if web_inc is not None and survey_inc is not None:
        if float(web_inc) > float(survey_inc):
            insights.append(
                "WEB presenta mayor tasa de inconsistencias; conviene auditar calidad de reseñas y scoring."
            )
        elif float(survey_inc) > float(web_inc):
            insights.append(
                "SURVEY presenta mayor tasa de inconsistencias; revisar diseño y limpieza de encuestas."
            )
        else:
            insights.append("WEB y SURVEY mantienen niveles similares de inconsistencias.")

    topic_web = web.get("topico_dominante", "Sin datos")
    topic_survey = survey.get("topico_dominante", "Sin datos")
    if topic_web != "Sin datos" and topic_survey != "Sin datos":
        if topic_web == topic_survey:
            insights.append(f"Ambas fuentes convergen en el tópico dominante: {topic_web}.")
        else:
            insights.append(
                f"WEB prioriza '{topic_web}' y SURVEY prioriza '{topic_survey}', señalando brecha operativa."
            )

    survey_nps = survey.get("nps")
    survey_csat = survey.get("csat_pct")
    survey_ces = survey.get("ces")
    if survey_nps is not None and survey_csat is not None and survey_ces is not None:
        insights.append(
            "En operación interna (SURVEY), "
            f"NPS={survey_nps}, CSAT={survey_csat}% y CES={survey_ces}."
        )

    survey_sat_llegada = survey.get("sat_llegada_pct")
    if survey_sat_llegada is not None:
        insights.append(f"Satisfacción de llegada (SURVEY): {survey_sat_llegada}%.")

    if not insights:
        return ["No se encontraron señales suficientes para concluir brechas entre WEB y SURVEY."]
    return insights


def get_dashboard_tables(df_joined: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Construye tablas base para dashboard: sentimientos, tópicos y volumen temporal."""
    df = _safe_df(df_joined)
    source = _source_type(df)

    sentiment_df = pd.DataFrame({"fuente": source, "sentimiento": _normalize_sentiment(df)})
    sentiment_df = sentiment_df.dropna(subset=["sentimiento"])
    if sentiment_df.empty:
        sentiment_table = pd.DataFrame(
            columns=["fuente", "sentimiento", "total", "porcentaje_fuente"]
        )
    else:
        sentiment_table = (
            sentiment_df.groupby(["fuente", "sentimiento"], dropna=False)
            .size()
            .reset_index(name="total")
            .sort_values(["fuente", "total", "sentimiento"], ascending=[True, False, True])
        )
        totals = sentiment_table.groupby("fuente")["total"].transform("sum")
        sentiment_table["porcentaje_fuente"] = ((sentiment_table["total"] / totals) * 100).round(2)

    topics_df = pd.DataFrame({"fuente": source, "topico": _normalize_topic(df)})
    topics_df = topics_df.dropna(subset=["topico"])
    if topics_df.empty:
        topic_table = pd.DataFrame(columns=["fuente", "topico", "total", "porcentaje_fuente"])
    else:
        topic_table = (
            topics_df.groupby(["fuente", "topico"], dropna=False)
            .size()
            .reset_index(name="total")
            .sort_values(["fuente", "total", "topico"], ascending=[True, False, True])
        )
        totals = topic_table.groupby("fuente")["total"].transform("sum")
        topic_table["porcentaje_fuente"] = ((topic_table["total"] / totals) * 100).round(2)

    parsed_dates = pd.to_datetime(_series(df, "date"), errors="coerce")
    temporal_df = pd.DataFrame({"fecha": parsed_dates.dt.normalize(), "fuente": source})
    temporal_df = temporal_df.dropna(subset=["fecha"])
    if temporal_df.empty:
        temporal_table = pd.DataFrame(columns=["fecha", "fuente", "total"])
    else:
        temporal_table = (
            temporal_df.groupby(["fecha", "fuente"], dropna=False)
            .size()
            .reset_index(name="total")
            .sort_values(["fecha", "fuente"], ascending=[True, True])
        )
        temporal_table["fecha"] = temporal_table["fecha"].dt.strftime("%Y-%m-%d")

    return {
        "sentimientos_por_fuente": sentiment_table.reset_index(drop=True),
        "topicos_por_fuente": topic_table.reset_index(drop=True),
        "volumen_temporal": temporal_table.reset_index(drop=True),
        "sentimientos": sentiment_table.reset_index(drop=True),
        "topicos": topic_table.reset_index(drop=True),
        "temporal": temporal_table.reset_index(drop=True),
    }
