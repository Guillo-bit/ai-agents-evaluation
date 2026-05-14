"""Generación determinista de datos de ejemplo para la aplicación."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .config import (
    INTERNAL_SURVEYS_SAMPLE_PATH,
    WEB_REVIEWS_SAMPLE_PATH,
    ensure_data_dir,
    initialize_seeds,
)


def _build_web_reviews(size: int = 25) -> pd.DataFrame:
    """Construye un DataFrame de reseñas web con mezcla de sentimientos."""
    fuentes = ["Booking", "Google", "TripAdvisor", "Expedia", "Hotels.com"]
    comentarios_positivos = [
        "Excelente atención del personal y habitaciones impecables.",
        "Muy buena relación calidad-precio, volveríamos sin duda.",
        "Check-in rápido y instalaciones cómodas.",
        "Desayuno variado y servicio amable.",
        "Hotel bien ubicado y limpio.",
    ]
    comentarios_neutros = [
        "La estadía fue correcta, sin nada destacable.",
        "Servicio aceptable, pero podría mejorar en tiempos.",
        "Habitación funcional, experiencia promedio.",
        "Cumple con lo esperado para una noche.",
        "Todo bien, aunque sin sorpresas.",
    ]
    comentarios_negativos = [
        "El cuarto estaba sucio y el personal fue poco amable.",
        "Muy mala experiencia en recepción, larga espera.",
        "Comida fría y poca variedad.",
        "Ruido constante en la noche, descanso deficiente.",
        "Precio alto para el nivel de servicio recibido.",
    ]

    indices_alto_negativo = {4, 12, 20}
    indices_bajo_positivo = {8, 16, 24}
    fecha_inicio = date(2025, 1, 1)
    registros: list[dict[str, object]] = []

    for i in range(size):
        fecha_registro = (fecha_inicio + timedelta(days=i)).isoformat()
        fuente = fuentes[i % len(fuentes)]
        autor = f"Usuario {i + 1:02d}"

        if i in indices_alto_negativo:
            calificacion = 5
            comentario = comentarios_negativos[i % len(comentarios_negativos)]
        elif i in indices_bajo_positivo:
            calificacion = 1
            comentario = comentarios_positivos[i % len(comentarios_positivos)]
        elif i % 3 == 0:
            calificacion = 5
            comentario = comentarios_positivos[i % len(comentarios_positivos)]
        elif i % 3 == 1:
            calificacion = 3
            comentario = comentarios_neutros[i % len(comentarios_neutros)]
        else:
            calificacion = 2
            comentario = comentarios_negativos[i % len(comentarios_negativos)]

        registros.append(
            {
                "Fuente": fuente,
                "Autor": autor,
                "Fecha": fecha_registro,
                "Calificación": calificacion,
                "Comentario": comentario,
            }
        )

    df_reviews = pd.DataFrame(registros)
    return df_reviews.sort_values("Fecha", ascending=True).reset_index(drop=True)


def _build_internal_surveys(size: int = 25) -> pd.DataFrame:
    """Construye un DataFrame de encuestas internas con inconsistencias explícitas."""
    comentarios_positivos = [
        "Todo el proceso fue ágil y el equipo muy cordial.",
        "Me sentí bien atendido durante toda la estadía.",
        "Servicio excelente en llegada y salida.",
        "Operación interna eficiente, sin contratiempos.",
        "Muy conforme con la experiencia general.",
    ]
    comentarios_neutros = [
        "Experiencia aceptable, con algunos retrasos menores.",
        "Cumplieron con lo básico, sin destacar.",
        "Atención estándar y tiempos regulares.",
        "Servicio funcional, puede mejorar.",
        "Proceso correcto pero algo lento en llegada.",
    ]
    comentarios_negativos = [
        "La llegada fue caótica y hubo poca comunicación.",
        "Mala coordinación interna, tiempos de espera largos.",
        "Resolución lenta de incidencias en recepción.",
        "Faltó limpieza y orden en áreas comunes.",
        "No cumplieron expectativas en atención.",
    ]

    indices_alto_negativo = {5, 13, 21}
    indices_bajo_positivo = {9, 17, 23}
    fecha_inicio = date(2025, 1, 1)
    registros: list[dict[str, object]] = []

    for i in range(size):
        fecha_registro = (fecha_inicio + timedelta(days=i)).isoformat()
        encuesta_id = f"ENC-{i + 1:03d}"

        if i in indices_alto_negativo:
            nps = 10
            csat = 5
            llegada = 5
            comentario = comentarios_negativos[i % len(comentarios_negativos)]
        elif i in indices_bajo_positivo:
            nps = 1
            csat = 1
            llegada = 1
            comentario = comentarios_positivos[i % len(comentarios_positivos)]
        elif i % 3 == 0:
            nps = 9
            csat = 5
            llegada = 4
            comentario = comentarios_positivos[i % len(comentarios_positivos)]
        elif i % 3 == 1:
            nps = 7
            csat = 3
            llegada = 3
            comentario = comentarios_neutros[i % len(comentarios_neutros)]
        else:
            nps = 4
            csat = 2
            llegada = 2
            comentario = comentarios_negativos[i % len(comentarios_negativos)]

        registros.append(
            {
                "ID": encuesta_id,
                "Fecha": fecha_registro,
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "Comentario": comentario,
            }
        )

    df_surveys = pd.DataFrame(registros)
    return df_surveys.sort_values("Fecha", ascending=True).reset_index(drop=True)


def generate_web_reviews_sample(path: Path = WEB_REVIEWS_SAMPLE_PATH) -> bool:
    """Genera CSV de reseñas web si no existe."""
    if path.exists():
        return False
    df_reviews = _build_web_reviews(size=25)
    df_reviews.to_csv(path, index=False, encoding="utf-8")
    return True


def generate_internal_surveys_sample(path: Path = INTERNAL_SURVEYS_SAMPLE_PATH) -> bool:
    """Genera CSV de encuestas internas si no existe."""
    if path.exists():
        return False
    df_surveys = _build_internal_surveys(size=25)
    df_surveys.to_csv(path, index=False, encoding="utf-8")
    return True


def ensure_sample_data() -> tuple[Path, Path]:
    """Asegura la existencia de ambos archivos CSV de muestra."""
    initialize_seeds()
    ensure_data_dir()
    generate_web_reviews_sample()
    generate_internal_surveys_sample()
    return WEB_REVIEWS_SAMPLE_PATH, INTERNAL_SURVEYS_SAMPLE_PATH
