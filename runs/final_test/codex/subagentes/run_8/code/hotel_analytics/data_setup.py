"""Generacion de datos de ejemplo para pruebas locales."""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR



def _build_reviews_sample(total_rows: int = 25) -> pd.DataFrame:
    """Genera un conjunto de reviews web con mezcla de sentimientos."""
    fuentes = ["Booking", "Google", "Tripadvisor", "Expedia", "Despegar"]
    autores = [
        "Ana", "Luis", "Carla", "Mateo", "Sofia", "Diego", "Elena", "Pablo", "Rocio",
        "Martin", "Laura", "Jorge", "Valentina", "Nicolas", "Daniela",
    ]
    comentarios_positivos = [
        "Excelente atencion del personal y habitacion impecable.",
        "Muy buena experiencia, volveria sin dudar.",
        "Desayuno variado y ubicacion perfecta.",
        "Check-in rapido y cama muy comoda.",
        "Todo funciono bien durante la estadia.",
    ]
    comentarios_negativos = [
        "Habitacion con olor fuerte y mala limpieza.",
        "El ruido nocturno no me dejo descansar.",
        "El servicio fue lento y poco atento.",
        "Tuve problemas con el agua caliente.",
        "La relacion calidad-precio me parecio mala.",
    ]
    comentarios_neutros = [
        "La estadia fue aceptable, con detalles por mejorar.",
        "No estuvo mal, pero esperaba mas por el precio.",
        "Experiencia promedio, sin nada destacable.",
    ]

    # Inconsistencias forzadas: rating alto con comentario negativo y viceversa.
    inconsistencias = {
        4: "alto_negativo",
        11: "bajo_positivo",
        18: "alto_negativo",
        23: "bajo_positivo",
    }

    base_date = date(2025, 1, 5)
    rows: list[dict[str, object]] = []

    for i in range(total_rows):
        idx = i + 1
        fecha = base_date + timedelta(days=i * 3 + int(np.random.randint(0, 2)))
        fuente = random.choice(fuentes)
        autor = f"{random.choice(autores)}_{idx:02d}"

        inconsistencia = inconsistencias.get(i)
        if inconsistencia == "alto_negativo":
            rating = int(np.random.choice([4, 5]))
            comentario = random.choice(comentarios_negativos)
        elif inconsistencia == "bajo_positivo":
            rating = int(np.random.choice([1, 2]))
            comentario = random.choice(comentarios_positivos)
        else:
            sentimiento = np.random.choice(["positivo", "negativo", "neutro"], p=[0.45, 0.4, 0.15])
            if sentimiento == "positivo":
                rating = int(np.random.choice([4, 5]))
                comentario = random.choice(comentarios_positivos)
            elif sentimiento == "negativo":
                rating = int(np.random.choice([1, 2]))
                comentario = random.choice(comentarios_negativos)
            else:
                rating = 3
                comentario = random.choice(comentarios_neutros)

        rows.append(
            {
                "Fuente": fuente,
                "Autor": autor,
                "Fecha": fecha.isoformat(),
                "Calificacion": rating,
                "Comentario": comentario,
            }
        )

    df = pd.DataFrame(rows).sort_values("Fecha").reset_index(drop=True)
    return df.rename(columns={"Calificacion": "Calificación"})



def _build_surveys_sample(total_rows: int = 25) -> pd.DataFrame:
    """Genera encuestas internas de ejemplo con inconsistencias explicitas."""
    comentarios_positivos = [
        "El proceso de llegada fue agil y sin fricciones.",
        "Personal muy amable, experiencia general excelente.",
        "Todo claro y rapido, quedo satisfecho.",
        "Buen seguimiento durante toda la estancia.",
    ]
    comentarios_negativos = [
        "La llegada fue desordenada y demoraron en atender.",
        "No resolvieron mis dudas en recepcion.",
        "El proceso fue confuso y poco eficiente.",
        "Senti poca coordinacion del equipo de atencion.",
    ]
    comentarios_mixtos = [
        "En general bien, aunque hubo pequenos retrasos.",
        "Servicio correcto, pero con margen de mejora.",
        "Experiencia aceptable, esperaba mas rapidez.",
    ]

    escala_llegada = [1, 2, 3, 4, 5]

    inconsistencias = {
        6: "alto_negativo",
        14: "bajo_positivo",
        20: "alto_negativo",
    }

    base_date = date(2025, 2, 1)
    rows: list[dict[str, object]] = []

    for i in range(total_rows):
        idx = i + 1
        fecha = base_date + timedelta(days=i * 2 + int(np.random.randint(0, 2)))
        record_id = f"S-{idx:04d}"

        inconsistencia = inconsistencias.get(i)
        if inconsistencia == "alto_negativo":
            nps = int(np.random.choice([9, 10]))
            csat = 5
            comentario = random.choice(comentarios_negativos)
            llegada = 5
        elif inconsistencia == "bajo_positivo":
            nps = int(np.random.choice([0, 1, 2]))
            csat = 1
            comentario = random.choice(comentarios_positivos)
            llegada = 1
        else:
            sentimiento = np.random.choice(["positivo", "negativo", "mixto"], p=[0.4, 0.35, 0.25])
            if sentimiento == "positivo":
                nps = int(np.random.choice([8, 9, 10]))
                csat = int(np.random.choice([4, 5]))
                comentario = random.choice(comentarios_positivos)
                llegada = int(np.random.choice([4, 5]))
            elif sentimiento == "negativo":
                nps = int(np.random.choice([0, 1, 2, 3, 4]))
                csat = int(np.random.choice([1, 2]))
                comentario = random.choice(comentarios_negativos)
                llegada = int(np.random.choice([1, 2]))
            else:
                nps = int(np.random.choice([5, 6, 7]))
                csat = 3
                comentario = random.choice(comentarios_mixtos)
                llegada = int(np.random.choice(escala_llegada))

        rows.append(
            {
                "ID": record_id,
                "Fecha": fecha.isoformat(),
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "Comentario": comentario,
            }
        )

    return pd.DataFrame(rows).sort_values("Fecha").reset_index(drop=True)



def ensure_sample_data_files() -> dict[str, bool]:
    """Crea archivos de muestra solo cuando no existen."""
    random.seed(42)
    np.random.seed(42)

    data_dir = Path(DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)

    reviews_path = data_dir / "web_reviews_sample.csv"
    surveys_path = data_dir / "internal_surveys_sample.csv"

    created = {
        "web_reviews_sample.csv": False,
        "internal_surveys_sample.csv": False,
    }

    if not reviews_path.exists():
        reviews_df = _build_reviews_sample(total_rows=25)
        reviews_df.to_csv(reviews_path, index=False)
        created["web_reviews_sample.csv"] = True

    if not surveys_path.exists():
        surveys_df = _build_surveys_sample(total_rows=25)
        surveys_df.to_csv(surveys_path, index=False)
        created["internal_surveys_sample.csv"] = True

    return created
