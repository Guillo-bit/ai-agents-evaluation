"""
Modulo de calculo de KPIs hoteleros.

Calcula indicadores clave de rendimiento (KPIs) a partir de DataFrames
de feedback y encuestas, utilizando exclusivamente pandas para las operaciones
de agregacion y calculo.
"""

import pandas as pd


def calculate_arrival_satisfaction(surveys_df: pd.DataFrame) -> float:
    """Calcula el porcentaje de satisfaccion en la llegada.

    Utiliza la columna 'Llegada' (escala 1-5). Se consideran satisfechos
    aquellos registros con valor >= 4.

    Args:
        surveys_df: DataFrame de encuestas con columna 'Llegada'.

    Returns:
        Porcentaje de satisfaccion redondeado a 1 decimal. Retorna 0.0
        si el DataFrame esta vacio o no contiene la columna requerida.
    """
    if surveys_df.empty or "Llegada" not in surveys_df.columns:
        return 0.0

    total = len(surveys_df)
    satisfechos = (surveys_df["Llegada"] >= 4).sum()
    return round(satisfechos / total * 100, 1)


def calculate_nps(surveys_df: pd.DataFrame) -> float:
    """Calcula el Net Promoter Score (NPS).

    Utiliza la columna 'NPS' (escala 0-10).
    Promotores: NPS >= 9 (valores 9 y 10).
    Detractores: NPS <= 6 (valores 0 a 6).
    Formula: (% Promotores) - (% Detractores).

    Args:
        surveys_df: DataFrame de encuestas con columna 'NPS'.

    Returns:
        Valor NPS redondeado a 1 decimal. Retorna 0.0 si el DataFrame
        esta vacio o no contiene la columna requerida.
    """
    if surveys_df.empty or "NPS" not in surveys_df.columns:
        return 0.0

    total = len(surveys_df)
    promotores = (surveys_df["NPS"] >= 9).sum()
    detractores = (surveys_df["NPS"] <= 6).sum()
    nps = (promotores / total * 100) - (detractores / total * 100)
    return round(nps, 1)


def calculate_csat(surveys_df: pd.DataFrame) -> float:
    """Calcula el Customer Satisfaction Score (CSAT).

    Utiliza la columna 'CSAT' (escala 1-5). Se consideran satisfechos
    aquellos registros con valor >= 4.

    Args:
        surveys_df: DataFrame de encuestas con columna 'CSAT'.

    Returns:
        Porcentaje CSAT redondeado a 1 decimal. Retorna 0.0 si el DataFrame
        esta vacio o no contiene la columna requerida.
    """
    if surveys_df.empty or "CSAT" not in surveys_df.columns:
        return 0.0

    total = len(surveys_df)
    satisfechos = (surveys_df["CSAT"] >= 4).sum()
    return round(satisfechos / total * 100, 1)


def calculate_ces(surveys_df: pd.DataFrame) -> float:
    """Calcula el Customer Effort Score (CES).

    Utiliza la columna 'Llegada' (escala 1-5) como proxy del esfuerzo
    percibido por el cliente. Se calcula la media aritmetica.

    Args:
        surveys_df: DataFrame de encuestas con columna 'Llegada'.

    Returns:
        Media aritmetica redondeada a 2 decimales. Retorna 0.0 si el
        DataFrame esta vacio o no contiene la columna requerida.
    """
    if surveys_df.empty or "Llegada" not in surveys_df.columns:
        return 0.0

    return round(surveys_df["Llegada"].mean(), 2)


def calculate_inconsistency_rate(analysis_df: pd.DataFrame) -> float:
    """Calcula la tasa de inconsistencias detectadas en el analisis.

    Utiliza la columna 'inconsistency_flag' (valores 0 o 1).
    Formula: (suma de flags) / total * 100.

    Args:
        analysis_df: DataFrame de analisis con columna 'inconsistency_flag'.

    Returns:
        Porcentaje de inconsistencias redondeado a 1 decimal. Retorna 0.0
        si el DataFrame esta vacio o no contiene la columna requerida.
    """
    if analysis_df.empty or "inconsistency_flag" not in analysis_df.columns:
        return 0.0

    total = len(analysis_df)
    inconsistencias = analysis_df["inconsistency_flag"].sum()
    return round(inconsistencias / total * 100, 1)


def calculate_all_kpis(analysis_df: pd.DataFrame, surveys_df: pd.DataFrame) -> dict:
    """Calcula todos los KPIs del hotel y los retorna en un diccionario.

    Invoca cada funcion de calculo individual y agrupa los resultados.

    Args:
        analysis_df: DataFrame de analisis procesado (del JOIN de
            unified_feedback con processed_analysis).
        surveys_df: DataFrame de encuestas con columnas originales
            (ID_Encuesta, Fecha, NPS, CSAT, Llegada, Comentario).

    Returns:
        Diccionario con claves: 'sat_llegada', 'nps', 'csat', 'ces',
        'inconsistency_rate' y sus valores numericos correspondientes.
    """
    return {
        "sat_llegada": calculate_arrival_satisfaction(surveys_df),
        "nps": calculate_nps(surveys_df),
        "csat": calculate_csat(surveys_df),
        "ces": calculate_ces(surveys_df),
        "inconsistency_rate": calculate_inconsistency_rate(analysis_df),
    }


def get_sentiment_distribution(
    analysis_df: pd.DataFrame, source_type: str = None
) -> pd.DataFrame:
    """Obtiene la distribucion de sentimientos en los registros de analisis.

    Agrupa por sentimiento y cuenta las ocurrencias. Opcionalmente filtra
    por tipo de fuente.

    Args:
        analysis_df: DataFrame de analisis con columnas 'sentiment' y
            'source_type'.
        source_type: Tipo de fuente para filtrar (ej. 'WEB', 'SURVEY').
            Si es None, se consideran todos los registros.

    Returns:
        DataFrame con columnas 'sentiment' y 'count'. Retorna un DataFrame
        vacio con esas columnas si no hay datos.
    """
    if analysis_df.empty or "sentiment" not in analysis_df.columns:
        return pd.DataFrame(columns=["sentiment", "count"])

    df = analysis_df.copy()
    if source_type is not None and "source_type" in df.columns:
        df = df[df["source_type"] == source_type]

    if df.empty:
        return pd.DataFrame(columns=["sentiment", "count"])

    result = (
        df.groupby("sentiment")
        .size()
        .reset_index(name="count")
    )
    return result


def get_topic_distribution(
    analysis_df: pd.DataFrame, source_type: str = None
) -> pd.DataFrame:
    """Obtiene la distribucion de topicos en los registros de analisis.

    Agrupa por topico y cuenta las ocurrencias. Opcionalmente filtra
    por tipo de fuente.

    Args:
        analysis_df: DataFrame de analisis con columnas 'topic' y
            'source_type'.
        source_type: Tipo de fuente para filtrar (ej. 'WEB', 'SURVEY').
            Si es None, se consideran todos los registros.

    Returns:
        DataFrame con columnas 'topic' y 'count'. Retorna un DataFrame
        vacio con esas columnas si no hay datos.
    """
    if analysis_df.empty or "topic" not in analysis_df.columns:
        return pd.DataFrame(columns=["topic", "count"])

    df = analysis_df.copy()
    if source_type is not None and "source_type" in df.columns:
        df = df[df["source_type"] == source_type]

    if df.empty:
        return pd.DataFrame(columns=["topic", "count"])

    result = (
        df.groupby("topic")
        .size()
        .reset_index(name="count")
    )
    return result


def get_temporal_evolution(analysis_df: pd.DataFrame) -> pd.DataFrame:
    """Obtiene la evolucion temporal de registros por fecha y tipo de fuente.

    Agrupa por fecha y tipo de fuente, contando los registros en cada
    combinacion.

    Args:
        analysis_df: DataFrame de analisis con columnas 'date' y
            'source_type'.

    Returns:
        DataFrame con columnas 'date', 'source_type' y 'count'. Retorna
        un DataFrame vacio con esas columnas si no hay datos.
    """
    if analysis_df.empty:
        return pd.DataFrame(columns=["date", "source_type", "count"])

    required_cols = {"date", "source_type"}
    if not required_cols.issubset(analysis_df.columns):
        return pd.DataFrame(columns=["date", "source_type", "count"])

    result = (
        analysis_df.groupby(["date", "source_type"])
        .size()
        .reset_index(name="count")
    )
    return result


def get_gap_analysis(analysis_df: pd.DataFrame) -> dict:
    """Compara la distribucion de sentimientos entre fuentes WEB y SURVEY.

    Para cada sentimiento (Positivo, Neutral, Negativo), calcula el
    porcentaje correspondiente en cada tipo de fuente, permitiendo
    identificar brechas entre la percepcion online y las encuestas.

    Args:
        analysis_df: DataFrame de analisis con columnas 'sentiment' y
            'source_type'.

    Returns:
        Diccionario anidado con la estructura:
        {"Positivo": {"WEB": %, "SURVEY": %}, "Neutral": {...}, "Negativo": {...}}.
        Los porcentajes se redondean a 1 decimal. Si no hay datos para
        un tipo de fuente, el porcentaje sera 0.0.
    """
    sentimientos = ["Positivo", "Neutral", "Negativo"]
    resultado = {s: {"WEB": 0.0, "SURVEY": 0.0} for s in sentimientos}

    if analysis_df.empty:
        return resultado

    required_cols = {"sentiment", "source_type"}
    if not required_cols.issubset(analysis_df.columns):
        return resultado

    for source in ["WEB", "SURVEY"]:
        df_source = analysis_df[analysis_df["source_type"] == source]
        total = len(df_source)
        if total == 0:
            continue
        counts = df_source["sentiment"].value_counts()
        for sentimiento in sentimientos:
            count = counts.get(sentimiento, 0)
            resultado[sentimiento][source] = round(count / total * 100, 1)

    return resultado


def generate_insights(kpis: dict, gap_analysis: dict) -> list:
    """Genera insights automaticos en espanol basados en los KPIs y el analisis de brechas.

    Produce al menos 4 insights que cubren: interpretacion del NPS,
    nivel de CSAT, tasa de inconsistencias y brecha entre web y encuestas.

    Args:
        kpis: Diccionario de KPIs generado por calculate_all_kpis.
        gap_analysis: Diccionario de analisis de brechas generado por
            get_gap_analysis.

    Returns:
        Lista de cadenas de texto en espanol con los insights generados.
    """
    insights = []

    # Insight sobre NPS
    nps = kpis.get("nps", 0.0)
    if nps >= 50:
        insights.append(
            f"El NPS es {nps}, lo que indica un nivel excelente de lealtad "
            f"del cliente. Los huespedes son promotores activos del hotel."
        )
    elif nps >= 0:
        insights.append(
            f"El NPS es {nps}, un valor moderado. Existe oportunidad de "
            f"mejora para convertir huespedes pasivos en promotores."
        )
    else:
        insights.append(
            f"El NPS es {nps}, un valor negativo que indica mayor proporcion "
            f"de detractores. Se requieren acciones correctivas urgentes."
        )

    # Insight sobre CSAT
    csat = kpis.get("csat", 0.0)
    if csat >= 80:
        insights.append(
            f"El CSAT alcanza {csat}%, reflejando alta satisfaccion general "
            f"con el servicio del hotel."
        )
    elif csat >= 60:
        insights.append(
            f"El CSAT es {csat}%, un nivel aceptable pero con margen de "
            f"mejora en la experiencia del huesped."
        )
    else:
        insights.append(
            f"El CSAT es {csat}%, por debajo del umbral recomendado. "
            f"Se deben revisar los principales puntos de dolor del cliente."
        )

    # Insight sobre tasa de inconsistencias
    inconsistency = kpis.get("inconsistency_rate", 0.0)
    if inconsistency <= 5:
        insights.append(
            f"La tasa de inconsistencias es {inconsistency}%, lo que sugiere "
            f"alta coherencia entre las calificaciones numericas y los comentarios."
        )
    elif inconsistency <= 15:
        insights.append(
            f"La tasa de inconsistencias es {inconsistency}%, un nivel moderado. "
            f"Algunos huespedes muestran discrepancia entre su puntuacion y su comentario."
        )
    else:
        insights.append(
            f"La tasa de inconsistencias es {inconsistency}%, un nivel elevado. "
            f"Muchos huespedes expresan opiniones que no coinciden con sus calificaciones."
        )

    # Insight sobre brecha web vs encuestas
    gap_positivo_web = gap_analysis.get("Positivo", {}).get("WEB", 0.0)
    gap_positivo_survey = gap_analysis.get("Positivo", {}).get("SURVEY", 0.0)
    diferencia = round(abs(gap_positivo_web - gap_positivo_survey), 1)

    if gap_positivo_web > gap_positivo_survey:
        insights.append(
            f"Las resenas web tienen {diferencia}% mas sentimiento positivo que "
            f"las encuestas internas ({gap_positivo_web}% vs {gap_positivo_survey}%). "
            f"Los huespedes tienden a ser mas positivos en plataformas publicas."
        )
    elif gap_positivo_survey > gap_positivo_web:
        insights.append(
            f"Las encuestas internas tienen {diferencia}% mas sentimiento positivo "
            f"que las resenas web ({gap_positivo_survey}% vs {gap_positivo_web}%). "
            f"Los huespedes son mas criticos en plataformas publicas."
        )
    else:
        insights.append(
            "No hay brecha significativa en sentimiento positivo entre "
            "resenas web y encuestas internas, lo que indica consistencia "
            "en la percepcion del huesped."
        )

    return insights
