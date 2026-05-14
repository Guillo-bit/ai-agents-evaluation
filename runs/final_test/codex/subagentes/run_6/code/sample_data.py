"""Utilidades para crear y reutilizar datos de ejemplo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    DEFAULT_DATE_FORMAT,
    DEFAULT_ENCODING,
    INTERNAL_SURVEYS_SAMPLE_CSV,
    WEB_REVIEWS_SAMPLE_CSV,
    initialize_determinism,
)

WEB_SAMPLE_SIZE = 25
SURVEY_SAMPLE_SIZE = 25


def ensure_data_directory(data_dir: str | Path = DATA_DIR) -> Path:
    """Garantiza que exista la carpeta de datos."""
    path = Path(data_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_tabular_file(file_path: str | Path, **kwargs) -> pd.DataFrame:
    """Lee archivos tabulares CSV o Excel."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path, **kwargs)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, **kwargs)

    raise ValueError(
        f"Formato no soportado para '{path.name}'. Use CSV, XLSX o XLS."
    )


def normalize_date_column(
    dataframe: pd.DataFrame,
    column_name: str = "Fecha",
    output_format: str = DEFAULT_DATE_FORMAT,
) -> pd.DataFrame:
    """Normaliza una columna de fecha al formato solicitado."""
    if column_name not in dataframe.columns:
        raise ValueError(f"La columna '{column_name}' no existe en el DataFrame.")

    normalized = dataframe.copy()
    parsed_dates = pd.to_datetime(normalized[column_name], errors="coerce", dayfirst=True)
    normalized[column_name] = parsed_dates.dt.strftime(output_format)
    normalized.loc[parsed_dates.isna(), column_name] = np.nan
    return normalized


def _build_web_reviews_dataframe() -> pd.DataFrame:
    """Construye 25 reviews web deterministas con sentimientos mixtos."""
    initialize_determinism()

    fuentes = ["Google", "TripAdvisor", "Booking", "Expedia", "Facebook"]
    autores = [
        "Ana P.",
        "Luis M.",
        "Carla R.",
        "David T.",
        "Elena V.",
        "Fabian C.",
        "Gabriela S.",
        "Hector N.",
        "Ines Q.",
        "Jorge L.",
        "Karen B.",
        "Leo F.",
        "Marta G.",
        "Nicolas A.",
        "Olga D.",
        "Pablo H.",
        "Rosa I.",
        "Sergio J.",
        "Tamara K.",
        "Ulises O.",
        "Valeria U.",
        "Walter X.",
        "Ximena Y.",
        "Yadira Z.",
        "Zoe E.",
    ]
    calificaciones = np.array(
        [5, 4, 2, 1, 3, 5, 4, 2, 1, 5, 4, 3, 2, 1, 5, 4, 3, 2, 1, 5, 4, 3, 2, 1, 5],
        dtype=int,
    )
    etiquetas = [
        "positivo",
        "positivo",
        "negativo",
        "negativo",
        "neutral",
        "inconsistente_alto",
        "positivo",
        "inconsistente_bajo",
        "negativo",
        "positivo",
        "inconsistente_alto",
        "neutral",
        "negativo",
        "inconsistente_bajo",
        "positivo",
        "positivo",
        "neutral",
        "negativo",
        "inconsistente_bajo",
        "inconsistente_alto",
        "positivo",
        "neutral",
        "negativo",
        "inconsistente_bajo",
        "positivo",
    ]

    comentarios = {
        "positivo": [
            "Excelente ubicacion y personal atento.",
            "Habitacion limpia y desayuno completo.",
            "El check-in fue rapido y sin filas.",
            "Muy buena relacion precio-calidad.",
            "Dormi bien y el ambiente fue tranquilo.",
        ],
        "negativo": [
            "Ruido toda la noche y mala limpieza.",
            "El aire acondicionado no funciono.",
            "Personal distante y tiempos muy largos.",
            "La habitacion tenia olor a humedad.",
            "No cumplieron con lo ofrecido en la reserva.",
        ],
        "neutral": [
            "Cumple lo basico, sin destacar.",
            "Servicio correcto con algunos retrasos.",
            "Experiencia normal, ni buena ni mala.",
            "Instalaciones aceptables para una noche.",
            "No hubo sorpresas, todo estandar.",
        ],
        "inconsistente_alto": [
            "Puse cinco estrellas por un cupon, pero el cuarto estaba sucio.",
            "Calificacion alta solo por el precio; servicio lento y bano descuidado.",
            "Le di cuatro por error, en realidad la experiencia fue mala.",
        ],
        "inconsistente_bajo": [
            "Marque baja calificacion por equivocacion, la estadia fue muy buena.",
            "Todo salio excelente, pero deje dos estrellas por confundir la app.",
            "Servicio impecable; mi nota baja no refleja la experiencia.",
        ],
    }

    fechas = pd.date_range(start="2025-01-03", periods=WEB_SAMPLE_SIZE, freq="4D")
    rows: list[dict[str, object]] = []

    for index in range(WEB_SAMPLE_SIZE):
        etiqueta = etiquetas[index]
        comment_pool = comentarios[etiqueta]
        rows.append(
            {
                "Fuente": fuentes[index % len(fuentes)],
                "Autor": autores[index],
                "Fecha": fechas[index],
                "Calificación": int(calificaciones[index]),
                "Comentario": comment_pool[index % len(comment_pool)],
            }
        )

    dataframe = pd.DataFrame(
        rows,
        columns=["Fuente", "Autor", "Fecha", "Calificación", "Comentario"],
    )
    return normalize_date_column(dataframe, column_name="Fecha")


def _build_internal_surveys_dataframe() -> pd.DataFrame:
    """Construye 25 encuestas internas deterministas con inconsistencias."""
    initialize_determinism()

    nps_values = np.array(
        [10, 9, 3, 2, 7, 10, 8, 1, 4, 9, 10, 6, 2, 1, 8, 9, 7, 3, 0, 10, 8, 6, 2, 1, 9],
        dtype=int,
    )
    csat_values = np.array(
        [5, 4, 2, 1, 3, 5, 4, 1, 2, 4, 5, 3, 1, 2, 4, 5, 3, 2, 1, 5, 4, 3, 2, 1, 4],
        dtype=int,
    )
    llegadas = np.array(
        [5, 4, 2, 1, 4, 5, 5, 4, 2, 4, 2, 4, 1, 5, 4, 5, 4, 2, 1, 5, 4, 3, 2, 1, 4],
        dtype=int,
    )
    etiquetas = [
        "positivo",
        "positivo",
        "negativo",
        "negativo",
        "neutral",
        "inconsistente_alto",
        "positivo",
        "inconsistente_bajo",
        "negativo",
        "positivo",
        "inconsistente_alto",
        "neutral",
        "negativo",
        "inconsistente_bajo",
        "positivo",
        "positivo",
        "neutral",
        "negativo",
        "inconsistente_bajo",
        "inconsistente_alto",
        "positivo",
        "neutral",
        "negativo",
        "inconsistente_bajo",
        "positivo",
    ]
    comentarios = {
        "positivo": [
            "Check-in agil y equipo muy amable.",
            "El proceso fue claro y rapido.",
            "Recibi ayuda inmediata cuando la necesite.",
            "Buena experiencia general con la llegada.",
            "El equipo resolvio mis dudas de forma efectiva.",
        ],
        "negativo": [
            "Nadie respondio en recepcion por varios minutos.",
            "Demasiada espera para asignar habitacion.",
            "Informacion incompleta y trato poco cordial.",
            "Hubo errores repetidos en el registro.",
            "La llegada fue desorganizada y lenta.",
        ],
        "neutral": [
            "Experiencia aceptable, con tiempos variables.",
            "Servicio correcto pero mejorable.",
            "Nada grave, aunque tampoco destaco.",
            "Proceso promedio para temporada alta.",
            "Cumplio lo esperado sin mas.",
        ],
        "inconsistente_alto": [
            "Di NPS alto por politica interna, pero el servicio fue deficiente.",
            "La nota alta no coincide: hubo demoras y trato frio.",
            "Puntue alto por compromiso del area, aunque tuve muchos problemas.",
        ],
        "inconsistente_bajo": [
            "Marque NPS bajo por error, en realidad todo estuvo excelente.",
            "La calificacion baja fue accidental; atencion impecable.",
            "Pese a la nota, la experiencia fue muy positiva.",
        ],
    }

    fechas = pd.date_range(start="2025-02-01", periods=SURVEY_SAMPLE_SIZE, freq="3D")
    rows: list[dict[str, object]] = []

    for index in range(SURVEY_SAMPLE_SIZE):
        etiqueta = etiquetas[index]
        comment_pool = comentarios[etiqueta]
        rows.append(
            {
                "ID": f"INT-{index + 1:03d}",
                "Fecha": fechas[index],
                "NPS": int(nps_values[index]),
                "CSAT": int(csat_values[index]),
                "Llegada": int(llegadas[index]),
                "Comentario": comment_pool[index % len(comment_pool)],
            }
        )

    dataframe = pd.DataFrame(
        rows,
        columns=["ID", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"],
    )
    return normalize_date_column(dataframe, column_name="Fecha")


def ensure_sample_data_files(data_dir: str | Path = DATA_DIR) -> dict[str, Path]:
    """Crea y/o reutiliza archivos de ejemplo sin sobrescribir."""
    directory = ensure_data_directory(data_dir)
    web_path = directory / WEB_REVIEWS_SAMPLE_CSV.name
    survey_path = directory / INTERNAL_SURVEYS_SAMPLE_CSV.name

    if not web_path.exists():
        web_df = _build_web_reviews_dataframe()
        web_df.to_csv(web_path, index=False, encoding=DEFAULT_ENCODING)

    if not survey_path.exists():
        survey_df = _build_internal_surveys_dataframe()
        survey_df.to_csv(survey_path, index=False, encoding=DEFAULT_ENCODING)

    return {
        "web_reviews_sample": web_path,
        "internal_surveys_sample": survey_path,
    }
