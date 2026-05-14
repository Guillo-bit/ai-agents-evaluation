"""Generacion de datos de ejemplo para ingestion inicial."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import asegurar_directorio_data


NOMBRE_ARCHIVO_WEB = "web_reviews_sample.csv"
NOMBRE_ARCHIVO_ENCUESTAS = "internal_surveys_sample.csv"


def _construir_reviews_ejemplo() -> pd.DataFrame:
    """Construye 25 reseñas web deterministas."""
    registros = [
        ("Google", "Ana Ruiz", "2026-01-01", 5, "Excelente ubicacion y personal amable."),
        ("Booking", "Carlos Mena", "2026-01-02", 4, "Desayuno variado y check-in rapido."),
        ("TripAdvisor", "Lucia Perez", "2026-01-03", 2, "La habitacion tenia olor a humedad."),
        ("Expedia", "Diego Flores", "2026-01-04", 1, "Muy ruidoso durante toda la noche."),
        ("Google", "Mariana Vega", "2026-01-05", 5, "Pese a las cinco estrellas, el bano estaba sucio."),
        ("Booking", "Jorge Cedeno", "2026-01-06", 3, "Servicio correcto, pero nada memorable."),
        ("TripAdvisor", "Elena Salas", "2026-01-07", 4, "Buena limpieza y cama comoda."),
        ("Expedia", "Pedro Arias", "2026-01-08", 2, "El aire acondicionado no funciono."),
        ("Google", "Sofia Naranjo", "2026-01-09", 5, "Me encanto la vista y la atencion."),
        ("Booking", "Raul Ponce", "2026-01-10", 1, "Aunque puse una estrella, el staff fue muy atento."),
        ("TripAdvisor", "Paula Torres", "2026-01-11", 3, "Comida aceptable, podria mejorar."),
        ("Expedia", "Andres Yanez", "2026-01-12", 4, "Proceso de salida rapido y sin filas."),
        ("Google", "Camila Rojas", "2026-01-13", 2, "Precio alto para lo que ofrece."),
        ("Booking", "Martin Lara", "2026-01-14", 5, "Reservamos suite y nos dieron habitacion pequena."),
        ("TripAdvisor", "Natalia Ortiz", "2026-01-15", 4, "Instalaciones modernas y bien cuidadas."),
        ("Expedia", "Felipe Bravo", "2026-01-16", 3, "Buen hotel, pero wifi inestable."),
        ("Google", "Daniela Moya", "2026-01-17", 5, "Todo impecable, repetiria sin dudar."),
        ("Booking", "Hugo Cobo", "2026-01-18", 2, "No habia agua caliente por la manana."),
        ("TripAdvisor", "Valeria Paz", "2026-01-19", 4, "Personal cordial y solucionaron un cambio."),
        ("Expedia", "Emilio Valle", "2026-01-20", 1, "Sorprendentemente el desayuno fue excelente."),
        ("Google", "Andrea Leal", "2026-01-21", 3, "Ubicacion centrica, habitaciones pequenas."),
        ("Booking", "Julian Pozo", "2026-01-22", 4, "Check-in rapido y cama muy comoda."),
        ("TripAdvisor", "Maria Jaramillo", "2026-01-23", 5, "Cinco estrellas, pero habia moho en la ducha."),
        ("Expedia", "Ivan Merino", "2026-01-24", 2, "Recepcion lenta y poca empatia."),
        ("Google", "Patricia Diaz", "2026-01-25", 4, "Buena relacion calidad-precio."),
    ]
    return pd.DataFrame(
        registros,
        columns=["Fuente", "Autor", "Fecha", "Calificación", "Comentario"],
    )


def _construir_encuestas_ejemplo() -> pd.DataFrame:
    """Construye 25 encuestas internas deterministas."""
    registros = [
        ("ENC-001", "2026-01-01", 10, 5, 5, "Llegada rapida y personal muy profesional."),
        ("ENC-002", "2026-01-02", 9, 5, 4, "Puntue alto, pero la habitacion llego sucia."),
        ("ENC-003", "2026-01-03", 2, 2, 1, "El check-in fue lento y poco claro."),
        ("ENC-004", "2026-01-04", 1, 1, 2, "Aunque la nota es baja, la recepcion fue excelente."),
        ("ENC-005", "2026-01-05", 8, 4, 4, "Buena experiencia general con pequenos retrasos."),
        ("ENC-006", "2026-01-06", 6, 3, 3, "Servicio correcto, sin destacar."),
        ("ENC-007", "2026-01-07", 10, 5, 5, "Todo impecable y sin fricciones."),
        ("ENC-008", "2026-01-08", 4, 2, 2, "La limpieza del bano no fue adecuada."),
        ("ENC-009", "2026-01-09", 7, 4, 4, "Buena atencion en recepcion."),
        ("ENC-010", "2026-01-10", 0, 1, 1, "A pesar de todo, el desayuno estuvo delicioso."),
        ("ENC-011", "2026-01-11", 9, 5, 5, "Atencion excelente de inicio a fin."),
        ("ENC-012", "2026-01-12", 3, 2, 2, "Demasiada espera para entregar la llave."),
        ("ENC-013", "2026-01-13", 8, 4, 5, "Llegada fluida y equipo amable."),
        ("ENC-014", "2026-01-14", 5, 3, 3, "Promedio, sin aspectos criticos."),
        ("ENC-015", "2026-01-15", 10, 5, 5, "Puntue 10, aunque la habitacion olia mal."),
        ("ENC-016", "2026-01-16", 2, 1, 2, "El proceso digital de check-in fallo dos veces."),
        ("ENC-017", "2026-01-17", 9, 4, 4, "Muy buen trato y tiempos razonables."),
        ("ENC-018", "2026-01-18", 6, 3, 3, "Experiencia neutra, sin sorpresas."),
        ("ENC-019", "2026-01-19", 7, 4, 4, "Recepcion resolvio dudas de forma clara."),
        ("ENC-020", "2026-01-20", 1, 1, 1, "La llegada fue confusa y tardia."),
        ("ENC-021", "2026-01-21", 9, 5, 5, "Excelente primera impresion."),
        ("ENC-022", "2026-01-22", 4, 2, 2, "Nota baja, pero el personal de noche ayudo bastante."),
        ("ENC-023", "2026-01-23", 8, 4, 4, "Buen servicio y seguimiento."),
        ("ENC-024", "2026-01-24", 3, 2, 2, "No se respetaron preferencias de habitacion."),
        ("ENC-025", "2026-01-25", 10, 5, 5, "Atencion sobresaliente en toda la estancia."),
    ]
    return pd.DataFrame(
        registros,
        columns=["ID", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"],
    )


def asegurar_datos_ejemplo() -> dict[str, Path]:
    """Asegura datos de ejemplo en data/ sin sobrescribir archivos existentes."""
    ruta_data = asegurar_directorio_data()
    ruta_web = ruta_data / NOMBRE_ARCHIVO_WEB
    ruta_encuestas = ruta_data / NOMBRE_ARCHIVO_ENCUESTAS

    if not ruta_web.exists():
        _construir_reviews_ejemplo().to_csv(ruta_web, index=False, encoding="utf-8-sig")
    if not ruta_encuestas.exists():
        _construir_encuestas_ejemplo().to_csv(
            ruta_encuestas,
            index=False,
            encoding="utf-8-sig",
        )

    return {
        "web_reviews_sample.csv": ruta_web,
        "internal_surveys_sample.csv": ruta_encuestas,
    }
