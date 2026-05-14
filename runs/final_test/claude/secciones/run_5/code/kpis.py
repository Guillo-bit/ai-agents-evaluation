"""Cálculo de KPIs hoteleros exclusivamente con pandas."""

import pandas as pd
import database as db


def get_analysis_dataframe() -> pd.DataFrame:
    rows = db.fetch_all_feedback_with_analysis()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def get_feedback_dataframe() -> pd.DataFrame:
    rows = db.fetch_feedback_only()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def calc_sat_llegada(df_surveys: pd.DataFrame) -> float | None:
    """Satisfacción de Llegada: % de registros con arrival_rating >= 4."""
    if df_surveys.empty or "arrival_rating" not in df_surveys.columns:
        return None
    valid = df_surveys["arrival_rating"].dropna()
    if valid.empty:
        return None
    favorable = (valid >= 4).sum()
    return round(float(favorable / len(valid) * 100), 1)


def calc_nps(df_surveys: pd.DataFrame) -> float | None:
    """NPS: % Promotores (9-10) - % Detractores (0-6) usando nps_score."""
    if df_surveys.empty or "nps_score" not in df_surveys.columns:
        return None
    valid = df_surveys["nps_score"].dropna()
    if valid.empty:
        return None
    total = len(valid)
    promoters = (valid >= 9).sum()
    detractors = (valid <= 6).sum()
    return round(float((promoters - detractors) / total * 100), 1)


def calc_csat(df: pd.DataFrame) -> float | None:
    """CSAT: % de respuestas con rating >= 4."""
    if df.empty or "rating" not in df.columns:
        return None
    total = len(df)
    if total == 0:
        return None
    satisfied = (df["rating"] >= 4).sum()
    return round(float(satisfied / total * 100), 1)


def calc_ces(df: pd.DataFrame) -> float | None:
    """CES: promedio aritmético escala 1-5."""
    if df.empty or "rating" not in df.columns:
        return None
    ratings = df["rating"].dropna()
    if ratings.empty:
        return None
    return round(float(ratings.mean()), 2)


def calc_inconsistency_rate(df: pd.DataFrame) -> float | None:
    """Tasa de inconsistencias: total con flag / total * 100."""
    if df.empty or "inconsistency_flag" not in df.columns:
        return None
    total = len(df)
    if total == 0:
        return None
    inconsistent = (df["inconsistency_flag"] == 1).sum()
    return round(float(inconsistent / total * 100), 1)


def compute_all_kpis() -> dict:
    """Calcula todos los KPIs y los devuelve organizados."""
    df = get_analysis_dataframe()
    if df.empty:
        return {}

    processed = df[df["status"] == "SUCCESS"].copy()
    web = processed[processed["source_type"] == "WEB"].copy()
    survey = processed[processed["source_type"] == "SURVEY"].copy()

    return {
        "general": {
            "total_registros": len(df),
            "procesados": len(processed),
            "csat_global": calc_csat(processed),
            "ces_global": calc_ces(processed),
            "tasa_inconsistencias": calc_inconsistency_rate(processed),
        },
        "web": {
            "total": len(web),
            "csat": calc_csat(web),
            "ces": calc_ces(web),
            "tasa_inconsistencias": calc_inconsistency_rate(web),
        },
        "survey": {
            "total": len(survey),
            "nps": calc_nps(survey),
            "sat_llegada": calc_sat_llegada(survey),
            "csat": calc_csat(survey),
            "ces": calc_ces(survey),
            "tasa_inconsistencias": calc_inconsistency_rate(survey),
        },
    }


def get_sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "sentiment" not in df.columns:
        return pd.DataFrame()
    processed = df[df["status"] == "SUCCESS"]
    return processed.groupby(["source_type", "sentiment"]).size().reset_index(name="count")


def get_topic_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "topic" not in df.columns:
        return pd.DataFrame()
    processed = df[df["status"] == "SUCCESS"]
    return processed.groupby(["source_type", "topic"]).size().reset_index(name="count")


def get_temporal_volume(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()
    processed = df[df["status"] == "SUCCESS"].copy()
    processed["month"] = processed["date"].dt.to_period("M").astype(str)
    return processed.groupby(["month", "source_type"]).size().reset_index(name="count")


def generate_gap_analysis(kpis: dict) -> list[str]:
    """Genera insights de brechas entre WEB y SURVEY."""
    insights = []
    web = kpis.get("web", {})
    survey = kpis.get("survey", {})

    web_csat = web.get("csat")
    survey_csat = survey.get("csat")
    if web_csat is not None and survey_csat is not None:
        diff = round(web_csat - survey_csat, 1)
        if abs(diff) > 5:
            if diff > 0:
                insights.append(
                    f"El CSAT web ({web_csat}%) supera al de encuestas ({survey_csat}%) por {abs(diff)} puntos. "
                    "Los huéspedes expresan mayor satisfacción públicamente que en canales internos."
                )
            else:
                insights.append(
                    f"El CSAT de encuestas ({survey_csat}%) supera al web ({web_csat}%) por {abs(diff)} puntos. "
                    "La percepción interna es más favorable que la imagen pública."
                )
        else:
            insights.append(
                f"El CSAT web ({web_csat}%) y de encuestas ({survey_csat}%) están alineados (diferencia: {abs(diff)} pts)."
            )

    web_ces = web.get("ces")
    survey_ces = survey.get("ces")
    if web_ces is not None and survey_ces is not None:
        diff = round(web_ces - survey_ces, 2)
        if abs(diff) > 0.3:
            better = "web" if diff > 0 else "encuestas"
            insights.append(
                f"El CES promedio es mayor en {better} (Web: {web_ces}, Encuestas: {survey_ces}). "
                "Esto sugiere diferencias en la percepción del esfuerzo según el canal."
            )

    web_inc = web.get("tasa_inconsistencias")
    survey_inc = survey.get("tasa_inconsistencias")
    if web_inc is not None and survey_inc is not None:
        if web_inc > 10 or survey_inc > 10:
            insights.append(
                f"Tasa de inconsistencias elevada (Web: {web_inc}%, Encuestas: {survey_inc}%). "
                "Se recomienda revisar la calibración de las escalas numéricas."
            )

    if not insights:
        insights.append("No se detectaron brechas significativas entre fuentes web y encuestas internas.")

    return insights


def generate_recommendations(kpis: dict, df: pd.DataFrame) -> list[str]:
    """Genera 4 recomendaciones estratégicas basadas en los datos."""
    recommendations = []
    processed = df[df["status"] == "SUCCESS"] if "status" in df.columns else df

    if not processed.empty and "topic" in processed.columns:
        neg = processed[processed["sentiment"] == "Negativo"]
        if not neg.empty:
            top_neg_topic = neg["topic"].value_counts().index[0]
            count = neg["topic"].value_counts().iloc[0]
            recommendations.append(
                f"1. Priorizar mejoras en '{top_neg_topic}': concentra {count} menciones negativas. "
                "Se sugiere un plan de acción específico con indicadores de seguimiento mensual."
            )

    survey_kpis = kpis.get("survey", {})
    nps = survey_kpis.get("nps")
    if nps is not None:
        if nps < 0:
            recommendations.append(
                f"2. Activar programa de recuperación de detractores: NPS actual es {nps}. "
                "Implementar encuesta de seguimiento post-estancia y protocolo de respuesta en 24h."
            )
        elif nps < 50:
            recommendations.append(
                f"2. Fortalecer programa de fidelización: NPS de {nps} indica margen de mejora. "
                "Considerar programa de beneficios para convertir pasivos en promotores."
            )
        else:
            recommendations.append(
                f"2. Capitalizar el alto NPS ({nps}): aprovechar promotores como embajadores. "
                "Implementar programa de referidos y solicitar reseñas públicas activamente."
            )

    inc_rate = kpis.get("general", {}).get("tasa_inconsistencias")
    if inc_rate is not None and inc_rate > 5:
        recommendations.append(
            f"3. Revisar protocolo de recolección de feedback: tasa de inconsistencias del {inc_rate}%. "
            "Las discrepancias entre calificación numérica y texto sugieren confusión en las escalas."
        )
    else:
        recommendations.append(
            "3. Mantener la calidad del proceso de retroalimentación: la coherencia entre "
            "calificaciones numéricas y comentarios textuales es adecuada."
        )

    web_kpis = kpis.get("web", {})
    web_csat = web_kpis.get("csat")
    if web_csat is not None and web_csat < 60:
        recommendations.append(
            f"4. Gestión de reputación online urgente: CSAT web de {web_csat}%. "
            "Implementar protocolo de respuesta a reseñas negativas en plataformas públicas dentro de 48h."
        )
    else:
        recommendations.append(
            "4. Continuar monitoreando la reputación online y responder proactivamente a todas las reseñas, "
            "tanto positivas como negativas, para fortalecer la imagen de marca."
        )

    return recommendations[:4]
