import random
import os
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)


def generate_sample_data():
    os.makedirs("data", exist_ok=True)

    reviews_path = "data/web_reviews_sample.csv"
    surveys_path = "data/internal_surveys_sample.csv"

    if not os.path.exists(reviews_path):
        _generate_web_reviews(reviews_path)
    if not os.path.exists(surveys_path):
        _generate_surveys(surveys_path)


def _generate_web_reviews(path: str):
    fuentes = ["Booking.com", "TripAdvisor", "Google Reviews", "Expedia"]
    autores = [f"Usuario_{i:02d}" for i in range(1, 26)]

    comentarios_positivos = [
        "Excelente estadía, el personal fue muy amable y atento en todo momento.",
        "Habitación impecable, muy cómoda y con una vista espectacular al mar.",
        "El desayuno buffet es variado y de gran calidad. Recomiendo el jugo natural.",
        "Ubicación perfecta, cerca de todo. El check-in fue rapidísimo.",
        "Las instalaciones del spa son de primer nivel. Volveré sin duda.",
        "Servicio de habitaciones impecable, siempre puntuales y amables.",
        "La piscina es hermosa y el área de descanso muy tranquila.",
        "Todo perfecto, desde la recepción hasta el restaurante. Muy profesionales.",
    ]
    comentarios_negativos = [
        "Pésima experiencia, la habitación estaba sucia y olía mal.",
        "El aire acondicionado no funcionaba y nadie vino a arreglarlo.",
        "Comida terrible en el restaurante, fría y sin sabor.",
        "El personal de recepción fue grosero y poco servicial.",
        "Demasiado caro para la calidad ofrecida. No vale lo que cobran.",
        "El check-out fue un desastre, tardaron 40 minutos en procesarlo.",
        "Habitación con cucarachas. Inaceptable para un hotel de esta categoría.",
        "Ruido insoportable toda la noche por obras en el piso de arriba.",
    ]
    comentarios_neutrales = [
        "Hotel correcto, nada especial pero cumple su función.",
        "La ubicación es buena pero las habitaciones necesitan renovación.",
        "Desayuno aceptable aunque podría tener más variedad.",
        "El personal es amable pero el servicio es algo lento.",
        "Relación calidad-precio justa. Ni bueno ni malo.",
    ]

    rows = []
    fechas_base = pd.date_range("2025-01-05", periods=25, freq="5D")

    for i in range(25):
        fuente = fuentes[i % len(fuentes)]
        autor = autores[i]
        fecha = fechas_base[i].strftime("%Y-%m-%d")

        if i < 10:
            comentario = comentarios_positivos[i % len(comentarios_positivos)]
            calificacion = random.choice([4, 5])
        elif i < 18:
            comentario = comentarios_negativos[i - 10]
            calificacion = random.choice([1, 2])
        elif i < 22:
            comentario = comentarios_neutrales[i - 18]
            calificacion = 3
        elif i == 22:
            comentario = "Pésima experiencia, todo mal desde que llegamos."
            calificacion = 5
        elif i == 23:
            comentario = "Increíble hotel, el mejor en el que me he hospedado."
            calificacion = 1
        else:
            comentario = "Comida horrible, nos enfermamos del estómago."
            calificacion = 4

        rows.append({
            "Fuente": fuente,
            "Autor": autor,
            "Fecha": fecha,
            "Calificacion": calificacion,
            "Comentario": comentario,
        })

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def _generate_surveys(path: str):
    comentarios_positivos = [
        "Muy satisfecho con la atención recibida durante mi estadía.",
        "El proceso de llegada fue rápido y eficiente.",
        "Personal muy capacitado y dispuesto a ayudar en todo.",
        "Las instalaciones están en excelente estado de conservación.",
        "Comida deliciosa en el restaurante del hotel.",
        "El servicio de limpieza es impecable, habitación siempre ordenada.",
        "Excelente relación calidad-precio, muy recomendable.",
        "Todo funcionó a la perfección, sin ningún inconveniente.",
    ]
    comentarios_negativos = [
        "El proceso de check-in fue lento y desorganizado.",
        "La limpieza de la habitación dejó mucho que desear.",
        "El personal no habla español, difícil comunicarse.",
        "Instalaciones deterioradas, necesitan mantenimiento urgente.",
        "La comida del buffet estaba fría y poco variada.",
        "Precio excesivo para lo que ofrecen, no lo recomiendo.",
        "Problemas con la facturación al momento del check-out.",
        "Ruido excesivo por la noche, imposible descansar.",
    ]
    comentarios_neutrales = [
        "Experiencia estándar, cumple con lo básico.",
        "Algunos aspectos buenos y otros a mejorar.",
        "El hotel es funcional pero le falta carácter.",
        "Servicio aceptable, sin quejas mayores.",
        "Normal para su categoría, nada destacable.",
    ]

    rows = []
    fechas_base = pd.date_range("2025-01-03", periods=25, freq="5D")

    for i in range(25):
        fecha = fechas_base[i].strftime("%Y-%m-%d")
        enc_id = f"ENC-2025-{i+1:04d}"

        if i < 10:
            comentario = comentarios_positivos[i % len(comentarios_positivos)]
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 18:
            comentario = comentarios_negativos[i - 10]
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        elif i < 22:
            comentario = comentarios_neutrales[i - 18]
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3
        elif i == 22:
            comentario = "Todo fue un desastre, no volvería jamás."
            nps = 10
            csat = 5
            llegada = 5
        elif i == 23:
            comentario = "Fantástica experiencia, superó mis expectativas."
            nps = 1
            csat = 1
            llegada = 1
        else:
            comentario = "Limpieza deplorable, encontré cabello en las sábanas."
            nps = 9
            csat = 5
            llegada = 4

        rows.append({
            "ID_Encuesta": enc_id,
            "Fecha": fecha,
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario,
        })

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
