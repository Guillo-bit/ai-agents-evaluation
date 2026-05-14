"""Cálculo de KPIs hoteleros exclusivamente con pandas."""

import pandas as pd


def compute_kpis(df: pd.DataFrame) -> dict:
    """Calcula KPIs a partir del DataFrame unificado con análisis.

    Espera columnas: rating, source_type, sentiment, inconsistency_flag.
    Para encuestas se espera que el DataFrame completo (con NPS, CSAT, Llegada)
    se pase por separado si es necesario.
    """
    result = {}
    total = len(df)
    if total == 0:
        return {
            "total_registros": 0,
            "sentimiento_positivo_pct": 0.0,
            "sentimiento_neutral_pct": 0.0,
            "sentimiento_negativo_pct": 0.0,
            "tasa_inconsistencias": 0.0,
            "rating_promedio": 0.0,
        }

    processed = df[df["sentiment"].notna()]
    n_proc = len(processed)

    if n_proc > 0:
        result["sentimiento_positivo_pct"] = round(
            (processed["sentiment"] == "Positivo").sum() / n_proc * 100, 1
        )
        result["sentimiento_neutral_pct"] = round(
            (processed["sentiment"] == "Neutral").sum() / n_proc * 100, 1
        )
        result["sentimiento_negativo_pct"] = round(
            (processed["sentiment"] == "Negativo").sum() / n_proc * 100, 1
        )
    else:
        result["sentimiento_positivo_pct"] = 0.0
        result["sentimiento_neutral_pct"] = 0.0
        result["sentimiento_negativo_pct"] = 0.0

    result["total_registros"] = total

    if "inconsistency_flag" in df.columns:
        flags = df["inconsistency_flag"].fillna(0).infer_objects(copy=False).astype(int)
        result["tasa_inconsistencias"] = round(flags.sum() / total * 100, 1)
    else:
        result["tasa_inconsistencias"] = 0.0

    ratings = df["rating"].dropna()
    result["rating_promedio"] = round(ratings.mean(), 2) if len(ratings) > 0 else 0.0

    return result


def compute_nps(df_survey: pd.DataFrame, nps_col: str = "nps") -> float:
    """NPS = % Promotores (9-10) - % Detractores (0-6)."""
    if nps_col not in df_survey.columns or len(df_survey) == 0:
        return 0.0
    vals = df_survey[nps_col].dropna()
    total = len(vals)
    if total == 0:
        return 0.0
    promoters = (vals >= 9).sum()
    detractors = (vals <= 6).sum()
    return round((promoters / total - detractors / total) * 100, 1)


def compute_csat(df_survey: pd.DataFrame, csat_col: str = "csat") -> float:
    """CSAT = % de respuestas >= 4."""
    if csat_col not in df_survey.columns or len(df_survey) == 0:
        return 0.0
    vals = df_survey[csat_col].dropna()
    total = len(vals)
    if total == 0:
        return 0.0
    satisfied = (vals >= 4).sum()
    return round(satisfied / total * 100, 1)


def compute_ces(df_survey: pd.DataFrame, ces_col: str = "ces") -> float:
    """CES = Promedio aritmético escala 1-5."""
    if ces_col not in df_survey.columns or len(df_survey) == 0:
        return 0.0
    vals = df_survey[ces_col].dropna()
    if len(vals) == 0:
        return 0.0
    return round(vals.mean(), 2)


def compute_sat_llegada(df_survey: pd.DataFrame, llegada_col: str = "llegada") -> float:
    """Sat. Llegada = (conteo >= 4) / total * 100."""
    if llegada_col not in df_survey.columns or len(df_survey) == 0:
        return 0.0
    vals = df_survey[llegada_col].dropna()
    total = len(vals)
    if total == 0:
        return 0.0
    satisfied = (vals >= 4).sum()
    return round(satisfied / total * 100, 1)


def compute_topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Distribución de tópicos con conteo y porcentaje."""
    if "topic" not in df.columns or len(df) == 0:
        return pd.DataFrame(columns=["Tópico", "Conteo", "Porcentaje"])
    processed = df[df["topic"].notna()]
    if len(processed) == 0:
        return pd.DataFrame(columns=["Tópico", "Conteo", "Porcentaje"])
    counts = processed["topic"].value_counts().reset_index()
    counts.columns = ["Tópico", "Conteo"]
    counts["Porcentaje"] = round(counts["Conteo"] / len(processed) * 100, 1)
    return counts


def compute_sentiment_by_source(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla cruzada sentimiento × source_type."""
    if len(df) == 0 or "sentiment" not in df.columns:
        return pd.DataFrame()
    processed = df[df["sentiment"].notna()]
    if len(processed) == 0:
        return pd.DataFrame()
    ct = pd.crosstab(processed["source_type"], processed["sentiment"])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    return ct_pct.round(1)
