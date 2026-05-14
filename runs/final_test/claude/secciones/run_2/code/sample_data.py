"""Generación determinista de datos de ejemplo: 25 reviews web + 25 encuestas."""

import os
import random
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
WEB_REVIEWS_PATH = os.path.join(DATA_DIR, "web_reviews_sample.csv")
SURVEYS_PATH = os.path.join(DATA_DIR, "internal_surveys_sample.csv")


def ensure_sample_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(WEB_REVIEWS_PATH):
        _generate_web_reviews()
    if not os.path.exists(SURVEYS_PATH):
        _generate_surveys()


def _generate_web_reviews():
    random.seed(42)
    np.random.seed(42)

    fuentes = ["TripAdvisor", "Google Maps", "Booking.com", "Expedia", "Yelp"]
    autores = [f"Usuario_{i}" for i in range(1, 26)]

    comentarios_positivos = [
        "Excelente estadía, el personal fue muy amable y atento en todo momento.",
        "La habitación estaba impecable, muy limpia y cómoda. Volveré sin duda.",
        "La comida del restaurante del hotel es espectacular, calidad gourmet.",
        "Muy buena relación calidad-precio, totalmente recomendable.",
        "Las instalaciones del spa son de primer nivel, una experiencia increíble.",
        "El proceso de check-in fue rapidísimo, muy eficiente.",
        "El personal de recepción nos ayudó con todo lo que necesitamos, servicio impecable.",
        "Habitación amplia, limpia y con una vista hermosa al mar.",
        "El desayuno buffet es variado y delicioso, todo muy fresco.",
        "Precio justo para la calidad ofrecida, excelente valor.",
    ]
    comentarios_negativos = [
        "Pésimo servicio, el personal fue grosero y desatento.",
        "La habitación estaba sucia, encontramos pelos en las sábanas.",
        "La comida del restaurante era terrible, todo frío y sin sabor.",
        "Demasiado caro para lo que ofrecen, no vale la pena.",
        "La piscina estaba fuera de servicio y el gimnasio muy descuidado.",
        "El check-in tardó más de 40 minutos, una vergüenza.",
        "Nunca respondieron a mis solicitudes, servicio inexistente.",
        "Baño con moho y toallas manchadas, inaceptable.",
    ]
    comentarios_neutros = [
        "Hotel correcto, nada especial pero cumple su función.",
        "Ubicación buena pero la habitación es algo pequeña.",
        "El servicio es aceptable, ni bueno ni malo.",
        "Comida estándar de hotel, sin sorpresas.",
        "Las instalaciones están algo antiguas pero funcionales.",
        "El check-out fue normal, sin problemas pero sin destacar.",
        "Relación calidad-precio justa, acorde a lo esperado.",
    ]

    rows = []
    dates = pd.date_range("2024-01-15", periods=25, freq="5D")

    for i in range(25):
        if i < 10:
            comment = comentarios_positivos[i % len(comentarios_positivos)]
            rating = random.choice([4, 5])
        elif i < 18:
            comment = comentarios_negativos[i - 10]
            rating = random.choice([1, 2])
        else:
            comment = comentarios_neutros[i - 18]
            rating = 3

        # Inconsistencias explícitas: rating alto + texto negativo (y viceversa)
        if i == 5:
            comment = "Pésimo servicio, el personal fue grosero y desatento."
            rating = 5
        if i == 15:
            comment = "Excelente estadía, el personal fue muy amable y atento en todo momento."
            rating = 1

        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[i],
            "Fecha": dates[i].strftime("%Y-%m-%d"),
            "Calificacion": rating,
            "Comentario": comment,
        })

    df = pd.DataFrame(rows)
    df.to_csv(WEB_REVIEWS_PATH, index=False, encoding="utf-8")


def _generate_surveys():
    random.seed(42)
    np.random.seed(42)

    comentarios_survey_pos = [
        "Todo perfecto desde la llegada, muy buena atención.",
        "La limpieza de la habitación fue excelente todos los días.",
        "El restaurante superó mis expectativas, comida de alta calidad.",
        "Buen precio para un hotel de esta categoría.",
        "Todas las instalaciones en perfecto estado, muy bien mantenido.",
        "El registro fue rápido y el personal muy profesional.",
        "Servicio de habitación impecable y puntual.",
        "Me encantó el desayuno, variado y muy bien preparado.",
    ]
    comentarios_survey_neg = [
        "El personal de la recepción fue antipático.",
        "Encontré la habitación con polvo y sin limpiar.",
        "La comida del buffet estaba fría y repetitiva.",
        "Precios excesivos para la calidad del servicio.",
        "El aire acondicionado no funcionaba correctamente.",
        "Esperé 30 minutos en la fila del check-in.",
        "No hubo respuesta cuando pedí toallas adicionales.",
        "El baño tenía problemas de fontanería.",
    ]
    comentarios_survey_neutros = [
        "Experiencia estándar, sin quejas pero sin sorpresas.",
        "Habitación correcta, podría mejorar la insonorización.",
        "Servicio aceptable en general.",
        "Comida normal, nada que destacar.",
        "Las áreas comunes están bien pero necesitan renovación.",
        "Check-in sin problemas, proceso normal.",
        "Precio acorde a la zona, ni caro ni barato.",
        "En general cumplió con lo básico.",
        "Nada fuera de lo común, hotel funcional.",
    ]

    rows = []
    dates = pd.date_range("2024-02-01", periods=25, freq="4D")

    for i in range(25):
        if i < 8:
            comment = comentarios_survey_pos[i]
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 16:
            comment = comentarios_survey_neg[i - 8]
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        else:
            comment = comentarios_survey_neutros[i - 16]
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3

        # Inconsistencias explícitas
        if i == 3:
            comment = "El personal de la recepción fue antipático."
            nps = 10
            csat = 5
            llegada = 5
        if i == 12:
            comment = "Todo perfecto desde la llegada, muy buena atención."
            nps = 2
            csat = 1
            llegada = 1

        rows.append({
            "ID_Encuesta": f"ENC-{i+1:03d}",
            "Fecha": dates[i].strftime("%Y-%m-%d"),
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comment,
        })

    df = pd.DataFrame(rows)
    df.to_csv(SURVEYS_PATH, index=False, encoding="utf-8")
