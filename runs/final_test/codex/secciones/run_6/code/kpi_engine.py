import numpy as np
import pandas as pd


def prepare_analysis_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")

    numeric_cols = ["rating", "nps", "csat", "arrival", "ces", "confidence", "inconsistency_flag"]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["source_type"] = out["source_type"].fillna("").astype(str).str.upper()
    out = out.sort_values(by=["date", "id"], ascending=True)
    return out


def _percent(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float((numerator / denominator) * 100)


def _nps(nps_series: pd.Series) -> float:
    valid = pd.to_numeric(nps_series, errors="coerce").dropna()
    if valid.empty:
        return float("nan")

    promoters = _percent((valid >= 9).sum(), len(valid))
    detractors = _percent((valid <= 6).sum(), len(valid))
    return promoters - detractors


def _sat_arrival(arrival_series: pd.Series) -> float:
    valid = pd.to_numeric(arrival_series, errors="coerce").dropna()
    if valid.empty:
        return float("nan")
    return _percent((valid >= 4).sum(), len(valid))


def _csat(csat_series: pd.Series) -> float:
    valid = pd.to_numeric(csat_series, errors="coerce").dropna()
    if valid.empty:
        return float("nan")
    return _percent((valid >= 4).sum(), len(valid))


def _ces(ces_series: pd.Series) -> float:
    valid = pd.to_numeric(ces_series, errors="coerce").dropna()
    if valid.empty:
        return float("nan")
    return float(valid.mean())


def _inconsistency_rate(series: pd.Series) -> float:
    valid = pd.to_numeric(series, errors="coerce").fillna(0)
    if len(valid) == 0:
        return 0.0
    return _percent((valid == 1).sum(), len(valid))


def compute_kpis_by_source(df: pd.DataFrame) -> pd.DataFrame:
    prepared = prepare_analysis_dataframe(df)
    if prepared.empty:
        return pd.DataFrame(
            columns=[
                "Fuente",
                "Registros",
                "Sat. Llegada (%)",
                "NPS",
                "CSAT (%)",
                "CES (1-5)",
                "Inconsistencias (%)",
            ]
        )

    rows = []
    for source, group in prepared.groupby("source_type", dropna=False):
        source_label = source or "UNKNOWN"

        nps_value = _nps(group["nps"]) if "nps" in group else float("nan")

        csat_series = group["csat"] if "csat" in group and group["csat"].notna().any() else group["rating"]
        csat_value = _csat(csat_series)

        arrival_value = _sat_arrival(group["arrival"]) if "arrival" in group else float("nan")

        ces_series = group["ces"] if "ces" in group and group["ces"].notna().any() else group["rating"]
        ces_value = _ces(ces_series)

        inconsistency_value = _inconsistency_rate(group["inconsistency_flag"]) if "inconsistency_flag" in group else 0.0

        rows.append(
            {
                "Fuente": source_label,
                "Registros": int(len(group)),
                "Sat. Llegada (%)": round(arrival_value, 2) if not np.isnan(arrival_value) else np.nan,
                "NPS": round(nps_value, 2) if not np.isnan(nps_value) else np.nan,
                "CSAT (%)": round(csat_value, 2) if not np.isnan(csat_value) else np.nan,
                "CES (1-5)": round(ces_value, 2) if not np.isnan(ces_value) else np.nan,
                "Inconsistencias (%)": round(inconsistency_value, 2),
            }
        )

    return pd.DataFrame(rows).sort_values(by="Fuente", ascending=True)


def compute_global_metrics(df: pd.DataFrame) -> dict[str, float]:
    prepared = prepare_analysis_dataframe(df)
    if prepared.empty:
        return {
            "total_registros": 0,
            "tasa_inconsistencias": 0.0,
            "nps_global": 0.0,
            "csat_global": 0.0,
            "sat_llegada_global": 0.0,
            "ces_global": 0.0,
        }

    nps_value = _nps(prepared["nps"]) if "nps" in prepared else float("nan")
    csat_series = prepared["csat"] if "csat" in prepared and prepared["csat"].notna().any() else prepared["rating"]
    arrival_value = _sat_arrival(prepared["arrival"]) if "arrival" in prepared else float("nan")
    ces_series = prepared["ces"] if "ces" in prepared and prepared["ces"].notna().any() else prepared["rating"]

    metrics = {
        "total_registros": int(len(prepared)),
        "tasa_inconsistencias": round(_inconsistency_rate(prepared["inconsistency_flag"]), 2),
        "nps_global": round(0.0 if np.isnan(nps_value) else nps_value, 2),
        "csat_global": round(_csat(csat_series), 2),
        "sat_llegada_global": round(0.0 if np.isnan(arrival_value) else arrival_value, 2),
        "ces_global": round(_ces(ces_series), 2),
    }
    return metrics


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    prepared = prepare_analysis_dataframe(df)
    if prepared.empty or "sentiment" not in prepared:
        return pd.DataFrame(columns=["source_type", "sentiment", "count"])

    sentiment_df = (
        prepared.dropna(subset=["sentiment"])
        .groupby(["source_type", "sentiment"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(by=["source_type", "count"], ascending=[True, False])
    )
    return sentiment_df


def topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    prepared = prepare_analysis_dataframe(df)
    if prepared.empty or "topic" not in prepared:
        return pd.DataFrame(columns=["source_type", "topic", "count"])

    topic_df = (
        prepared.dropna(subset=["topic"])
        .groupby(["source_type", "topic"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(by=["source_type", "count"], ascending=[True, False])
    )
    return topic_df


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    prepared = prepare_analysis_dataframe(df)
    if prepared.empty:
        return pd.DataFrame(columns=["date", "source_type", "count"])

    vol_df = (
        prepared.dropna(subset=["date"])
        .assign(date=lambda x: x["date"].dt.date.astype(str))
        .groupby(["date", "source_type"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(by=["date", "source_type"], ascending=True)
    )
    return vol_df


def build_gap_analysis(df: pd.DataFrame) -> dict[str, str]:
    prepared = prepare_analysis_dataframe(df)
    if prepared.empty or "sentiment" not in prepared:
        return {
            "resumen": "No hay datos suficientes para el diagnóstico de brechas.",
            "brecha_principal": "Sin brecha identificable por falta de registros analizados.",
        }

    def _positive_rate(source: str) -> float:
        group = prepared[prepared["source_type"] == source]
        if group.empty:
            return 0.0
        total = len(group)
        positive = (group["sentiment"] == "Positivo").sum()
        return round(_percent(positive, total), 2)

    web_pos = _positive_rate("WEB")
    survey_pos = _positive_rate("SURVEY")

    web_neg_topic = (
        prepared[(prepared["source_type"] == "WEB") & (prepared["sentiment"] == "Negativo")]["topic"]
        .value_counts(dropna=True)
        .head(1)
    )
    survey_neg_topic = (
        prepared[(prepared["source_type"] == "SURVEY") & (prepared["sentiment"] == "Negativo")]["topic"]
        .value_counts(dropna=True)
        .head(1)
    )

    web_topic_text = web_neg_topic.index[0] if not web_neg_topic.empty else "sin predominio"
    survey_topic_text = survey_neg_topic.index[0] if not survey_neg_topic.empty else "sin predominio"

    gap_delta = round(web_pos - survey_pos, 2)
    if gap_delta > 5:
        gap_statement = (
            f"La percepción pública (WEB) es {abs(gap_delta):.2f} puntos más positiva que la interna (SURVEY)."
        )
    elif gap_delta < -5:
        gap_statement = (
            f"La percepción interna (SURVEY) es {abs(gap_delta):.2f} puntos más positiva que la pública (WEB)."
        )
    else:
        gap_statement = "Las percepciones WEB y SURVEY están relativamente alineadas en sentimiento positivo."

    resumen = (
        f"Positivo WEB: {web_pos:.2f}% | Positivo SURVEY: {survey_pos:.2f}% | "
        f"Tópico negativo WEB: {web_topic_text} | Tópico negativo SURVEY: {survey_topic_text}."
    )

    return {
        "resumen": resumen,
        "brecha_principal": gap_statement,
    }


def build_recommendations(df: pd.DataFrame) -> list[str]:
    prepared = prepare_analysis_dataframe(df)
    if prepared.empty:
        return [
            "Consolidar la captura de datos en todas las fuentes para generar una línea base confiable.",
            "Implementar una rutina semanal de revisión de comentarios y encuestas.",
            "Establecer responsables por tópico crítico (staff, limpieza, comida, precio).",
            "Definir metas trimestrales de NPS/CSAT y seguimiento en comité operativo.",
        ]

    neg_topics = (
        prepared[prepared["sentiment"] == "Negativo"]["topic"].value_counts(dropna=True).head(2).index.tolist()
    )
    top_neg_1 = neg_topics[0] if len(neg_topics) > 0 else "Limpieza"
    top_neg_2 = neg_topics[1] if len(neg_topics) > 1 else "Staff"

    return [
        f"Diseñar un plan de choque de 30 días para reducir incidencias en {top_neg_1}.",
        f"Crear protocolos de servicio y capacitación focalizada para mejorar {top_neg_2}.",
        "Implementar alertas tempranas por inconsistencias rating-sentimiento para auditoría operativa.",
        "Realizar seguimiento quincenal de KPIs (NPS, CSAT, Sat. Llegada y CES) con acciones correctivas documentadas.",
    ]


def generate_automatic_insights(df: pd.DataFrame) -> list[str]:
    prepared = prepare_analysis_dataframe(df)
    if prepared.empty:
        return ["Aún no hay datos procesados para generar insights automáticos."]

    kpi_table = compute_kpis_by_source(prepared)
    gap = build_gap_analysis(prepared)

    insights = []
    insights.append(gap["resumen"])
    insights.append(gap["brecha_principal"])

    if not kpi_table.empty:
        for _, row in kpi_table.iterrows():
            fuente = row["Fuente"]
            inconsist = row["Inconsistencias (%)"]
            csat = row["CSAT (%)"]
            insights.append(
                f"{fuente}: CSAT {csat if pd.notna(csat) else 'N/D'}% e inconsistencias {inconsist:.2f}%."
            )

    return insights
