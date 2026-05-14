"""Generación determinista de datos de prueba para reseñas web y encuestas."""

import os
import random
import pandas as pd

random.seed(42)

DATA_DIR = "data"
WEB_REVIEWS_PATH = os.path.join(DATA_DIR, "web_reviews_sample.csv")
SURVEYS_PATH = os.path.join(DATA_DIR, "internal_surveys_sample.csv")


def _generate_web_reviews() -> pd.DataFrame:
    fuentes = ["Google", "TripAdvisor", "Booking", "Expedia"]
    autores = [
        "María López", "Juan Pérez", "Ana García", "Carlos Ruiz", "Laura Martínez",
        "Pedro Sánchez", "Isabel Torres", "Miguel Ángel", "Rosa Díaz", "Fernando Gómez",
        "Lucía Herrera", "Pablo Moreno", "Carmen Jiménez", "Andrés Navarro", "Elena Vega",
        "Diego Romero", "Sofía Castillo", "Raúl Mendoza", "Patricia Flores", "Javier Ortega",
        "Claudia Ramos", "Tomás Delgado", "Valentina Reyes", "Hugo Vargas", "Daniela Peña",
    ]

    comentarios_positivos = [
        "Excelente servicio, el personal fue muy amable y atento en todo momento.",
        "La habitación estaba impecable, muy limpia y bien decorada.",
        "La comida del restaurante es espectacular, variedad y calidad.",
        "Muy buena relación calidad-precio, repetiría sin duda.",
        "Las instalaciones son modernas y están muy bien mantenidas.",
        "El check-in fue rapidísimo, en menos de 5 minutos estábamos en la habitación.",
        "Personal excepcional, siempre dispuesto a ayudar con una sonrisa.",
        "Desayuno buffet increíble, con opciones para todos los gustos.",
        "La piscina y el spa son de primera categoría, muy relajante.",
        "Ubicación perfecta, cerca de todo lo importante de la ciudad.",
    ]

    comentarios_negativos = [
        "El personal de recepción fue grosero y poco profesional.",
        "La habitación tenía manchas en las sábanas, inaceptable.",
        "La comida del buffet estaba fría y sin sabor.",
        "Demasiado caro para lo que ofrecen, no vale la pena.",
        "El aire acondicionado no funcionaba y nadie vino a arreglarlo.",
        "El check-out fue caótico, esperamos más de 40 minutos.",
        "El personal no hablaba español y fue difícil comunicarse.",
        "El restaurante cerró antes de la hora indicada, nos quedamos sin cenar.",
        "La piscina estaba sucia y el gimnasio fuera de servicio.",
        "Ruido constante desde la calle, imposible dormir bien.",
    ]

    comentarios_neutrales = [
        "El hotel cumple con lo básico, nada especial pero correcto.",
        "La ubicación es buena aunque el barrio es algo ruidoso.",
        "Habitación estándar, ni grande ni pequeña, funcional.",
        "El desayuno es aceptable pero podría mejorar la variedad.",
        "El personal es correcto aunque algo distante.",
    ]

    rows = []
    fechas_base = pd.date_range("2024-01-15", periods=25, freq="5D")

    for i in range(25):
        if i < 10:
            comentario = comentarios_positivos[i]
            calificacion = random.choice([4, 5])
        elif i < 20:
            comentario = comentarios_negativos[i - 10]
            calificacion = random.choice([1, 2])
        else:
            comentario = comentarios_neutrales[i - 20]
            calificacion = 3

        # Inconsistencias explícitas: rating alto con texto negativo y viceversa
        if i == 3:
            comentario = comentarios_negativos[0]
            calificacion = 5
        if i == 13:
            comentario = comentarios_positivos[0]
            calificacion = 1

        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[i],
            "Fecha": fechas_base[i].strftime("%Y-%m-%d"),
            "Calificacion": calificacion,
            "Comentario": comentario,
        })

    return pd.DataFrame(rows)


def _generate_surveys() -> pd.DataFrame:
    comentarios_positivos = [
        "Muy satisfecho con la atención recibida durante mi estadía.",
        "El proceso de llegada fue rápido y eficiente, excelente organización.",
        "Las habitaciones superaron mis expectativas en limpieza y confort.",
        "El servicio de room service fue puntual y de gran calidad.",
        "Instalaciones de primera, todo en perfecto estado.",
        "El personal del spa fue maravilloso, muy profesional.",
        "La experiencia gastronómica fue sobresaliente.",
        "Me encantó la decoración y el ambiente del hotel.",
        "El equipo de conserjería nos dio recomendaciones excelentes.",
        "Todo perfecto, desde la reserva hasta la salida.",
    ]

    comentarios_negativos = [
        "La espera en recepción fue excesiva, más de 30 minutos.",
        "La limpieza de la habitación dejó mucho que desear.",
        "El servicio de restaurante fue muy lento y desorganizado.",
        "El precio no se justifica con la calidad del servicio.",
        "El ascensor estuvo fuera de servicio durante toda mi estadía.",
        "El personal no resolvió mi queja sobre el ruido.",
        "La calefacción no funcionaba correctamente en la habitación.",
        "El minibar estaba vacío y nadie lo repuso.",
        "Las toallas estaban desgastadas y con mal olor.",
        "La facturación fue incorrecta y tardaron en corregirla.",
    ]

    comentarios_neutrales = [
        "Experiencia estándar, sin sorpresas positivas ni negativas.",
        "El hotel es funcional aunque le falta algo de personalidad.",
        "Servicio correcto pero mejorable en tiempos de respuesta.",
        "La habitación es adecuada para el precio pagado.",
        "El desayuno es básico pero suficiente.",
    ]

    rows = []
    fechas_base = pd.date_range("2024-01-20", periods=25, freq="5D")

    for i in range(25):
        if i < 10:
            comentario = comentarios_positivos[i]
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 20:
            comentario = comentarios_negativos[i - 10]
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        else:
            comentario = comentarios_neutrales[i - 20]
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3

        # Inconsistencias explícitas
        if i == 5:
            comentario = comentarios_negativos[0]
            nps = 10
            csat = 5
            llegada = 5
        if i == 15:
            comentario = comentarios_positivos[0]
            nps = 2
            csat = 1
            llegada = 1

        rows.append({
            "ID_Encuesta": f"ENC-{i + 1:03d}",
            "Fecha": fechas_base[i].strftime("%Y-%m-%d"),
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario,
        })

    return pd.DataFrame(rows)


def ensure_sample_data() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(WEB_REVIEWS_PATH):
        df = _generate_web_reviews()
        df.to_csv(WEB_REVIEWS_PATH, index=False)

    if not os.path.exists(SURVEYS_PATH):
        df = _generate_surveys()
        df.to_csv(SURVEYS_PATH, index=False)
