"""Cálculo de KPIs hoteleros exclusivamente con pandas."""

import pandas as pd


def compute_kpis(df: pd.DataFrame, source_type: str | None = None) -> dict:
    """Calcula KPIs a partir del DataFrame unificado con análisis.

    Parámetros:
        df: DataFrame con columnas de unified_feedback + processed_analysis.
        source_type: 'WEB', 'SURVEY' o None (ambas).
    """
    if source_type:
        df = df[df["source_type"] == source_type].copy()

    if df.empty:
        return {
            "satisfaccion_llegada": 0.0,
            "nps": 0.0,
            "csat": 0.0,
            "ces": 0.0,
            "tasa_inconsistencias": 0.0,
            "total_registros": 0,
            "sentimiento_positivo_pct": 0.0,
            "sentimiento_negativo_pct": 0.0,
            "sentimiento_neutral_pct": 0.0,
        }

    total = len(df)

    # Satisfacción de Llegada: solo encuestas con columna Llegada
    sat_llegada = 0.0
    if "llegada" in [c.lower() for c in df.columns]:
        llegada_col = [c for c in df.columns if c.lower() == "llegada"]
        if llegada_col:
            llegada_vals = pd.to_numeric(df[llegada_col[0]], errors="coerce").dropna()
            if len(llegada_vals) > 0:
                sat_llegada = (llegada_vals >= 4).sum() / len(llegada_vals) * 100

    # NPS: solo encuestas con columna NPS
    nps_val = 0.0
    if "nps" in [c.lower() for c in df.columns]:
        nps_col = [c for c in df.columns if c.lower() == "nps"]
        if nps_col:
            nps_vals = pd.to_numeric(df[nps_col[0]], errors="coerce").dropna()
            if len(nps_vals) > 0:
                promotores = (nps_vals >= 9).sum() / len(nps_vals) * 100
                detractores = (nps_vals <= 6).sum() / len(nps_vals) * 100
                nps_val = promotores - detractores

    # CSAT: % de respuestas >= 4 en rating
    csat_val = 0.0
    ratings = pd.to_numeric(df["rating"], errors="coerce").dropna()
    if len(ratings) > 0:
        csat_val = (ratings >= 4).sum() / len(ratings) * 100

    # CES: promedio aritmético escala 1-5
    ces_val = 0.0
    if len(ratings) > 0:
        ces_val = ratings.mean()

    # Tasa de inconsistencias
    tasa_inc = 0.0
    if "inconsistency_flag" in df.columns:
        processed = df[df["status"].notna()]
        if len(processed) > 0:
            tasa_inc = processed["inconsistency_flag"].sum() / len(processed) * 100

    # Sentimiento
    processed_df = df[df["sentiment"].notna()]
    total_proc = len(processed_df)
    if total_proc > 0:
        sent_pos = (processed_df["sentiment"] == "Positivo").sum() / total_proc * 100
        sent_neg = (processed_df["sentiment"] == "Negativo").sum() / total_proc * 100
        sent_neu = (processed_df["sentiment"] == "Neutral").sum() / total_proc * 100
    else:
        sent_pos = sent_neg = sent_neu = 0.0

    return {
        "satisfaccion_llegada": round(sat_llegada, 1),
        "nps": round(nps_val, 1),
        "csat": round(csat_val, 1),
        "ces": round(ces_val, 2),
        "tasa_inconsistencias": round(tasa_inc, 1),
        "total_registros": total,
        "sentimiento_positivo_pct": round(sent_pos, 1),
        "sentimiento_negativo_pct": round(sent_neg, 1),
        "sentimiento_neutral_pct": round(sent_neu, 1),
    }


def compute_kpis_from_surveys(df_surveys: pd.DataFrame) -> dict:
    """KPIs específicos de encuestas (NPS, CSAT, Llegada) desde el CSV original."""
    if df_surveys.empty:
        return {"satisfaccion_llegada": 0.0, "nps": 0.0, "csat_survey": 0.0, "ces_survey": 0.0}

    result = {}

    # Llegada
    if "Llegada" in df_surveys.columns:
        vals = pd.to_numeric(df_surveys["Llegada"], errors="coerce").dropna()
        result["satisfaccion_llegada"] = round((vals >= 4).sum() / len(vals) * 100, 1) if len(vals) > 0 else 0.0
    else:
        result["satisfaccion_llegada"] = 0.0

    # NPS
    if "NPS" in df_surveys.columns:
        vals = pd.to_numeric(df_surveys["NPS"], errors="coerce").dropna()
        if len(vals) > 0:
            prom = (vals >= 9).sum() / len(vals) * 100
            det = (vals <= 6).sum() / len(vals) * 100
            result["nps"] = round(prom - det, 1)
        else:
            result["nps"] = 0.0
    else:
        result["nps"] = 0.0

    # CSAT de encuestas
    if "CSAT" in df_surveys.columns:
        vals = pd.to_numeric(df_surveys["CSAT"], errors="coerce").dropna()
        result["csat_survey"] = round((vals >= 4).sum() / len(vals) * 100, 1) if len(vals) > 0 else 0.0
    else:
        result["csat_survey"] = 0.0

    # CES de encuestas
    if "CSAT" in df_surveys.columns:
        vals = pd.to_numeric(df_surveys["CSAT"], errors="coerce").dropna()
        result["ces_survey"] = round(vals.mean(), 2) if len(vals) > 0 else 0.0
    else:
        result["ces_survey"] = 0.0

    return result


def topic_distribution(df: pd.DataFrame, source_type: str | None = None) -> pd.DataFrame:
    """Distribución de tópicos por fuente."""
    if source_type:
        df = df[df["source_type"] == source_type]
    processed = df[df["topic"].notna()]
    if processed.empty:
        return pd.DataFrame(columns=["topic", "count", "pct"])
    counts = processed.groupby("topic").size().reset_index(name="count")
    counts["pct"] = (counts["count"] / counts["count"].sum() * 100).round(1)
    return counts.sort_values("count", ascending=False)


def sentiment_distribution(df: pd.DataFrame, source_type: str | None = None) -> pd.DataFrame:
    """Distribución de sentimiento por fuente."""
    if source_type:
        df = df[df["source_type"] == source_type]
    processed = df[df["sentiment"].notna()]
    if processed.empty:
        return pd.DataFrame(columns=["sentiment", "count", "pct"])
    counts = processed.groupby("sentiment").size().reset_index(name="count")
    counts["pct"] = (counts["count"] / counts["count"].sum() * 100).round(1)
    return counts.sort_values("count", ascending=False)


def temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Volumen temporal agrupado por mes y source_type."""
    processed = df[df["sentiment"].notna()].copy()
    if processed.empty:
        return pd.DataFrame(columns=["month", "source_type", "count"])
    processed["month"] = pd.to_datetime(processed["date"], errors="coerce").dt.to_period("M").astype(str)
    grouped = processed.groupby(["month", "source_type"]).size().reset_index(name="count")
    return grouped.sort_values("month")
