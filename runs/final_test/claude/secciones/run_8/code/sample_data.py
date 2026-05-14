"""Generación determinista de datos de prueba."""

import os
import random
import pandas as pd

random.seed(42)

WEB_PATH = "data/web_reviews_sample.csv"
SURVEY_PATH = "data/internal_surveys_sample.csv"


def _ensure_data_dir():
    os.makedirs("data", exist_ok=True)


def generate_web_reviews() -> pd.DataFrame:
    fuentes = ["Google", "TripAdvisor", "Booking", "Expedia"]
    autores = [
        "María G.", "Carlos R.", "Ana P.", "José L.", "Laura M.",
        "Pedro S.", "Sofía T.", "Diego V.", "Carmen H.", "Andrés F.",
        "Isabel N.", "Roberto K.", "Elena D.", "Miguel A.", "Patricia Q.",
        "Fernando B.", "Lucía C.", "Raúl E.", "Daniela O.", "Tomás W.",
        "Valeria U.", "Sergio I.", "Natalia J.", "Óscar X.", "Claudia Z.",
    ]

    comentarios_positivos = [
        "Excelente hotel, el personal fue muy amable y atento en todo momento.",
        "Las habitaciones estaban impecables y la comida del restaurante era deliciosa.",
        "Muy buena ubicación, cerca de todo. El check-in fue rapidísimo.",
        "Las instalaciones del spa son increíbles, volveré sin duda.",
        "Relación calidad-precio inmejorable, superó todas mis expectativas.",
        "El desayuno buffet es espectacular, gran variedad y todo fresco.",
        "Personal muy profesional, resolvieron cada solicitud al instante.",
        "La piscina y el gimnasio están en perfectas condiciones.",
    ]
    comentarios_negativos = [
        "Pésimo servicio, el personal fue grosero y no resolvió mi problema.",
        "La habitación estaba sucia y olía a humedad, muy decepcionante.",
        "La comida del restaurante era horrible y carísima para lo que ofrecían.",
        "El check-in tardó más de 40 minutos, una vergüenza total.",
        "Las instalaciones están muy deterioradas, nada que ver con las fotos.",
        "Demasiado caro para la calidad que ofrecen, no lo recomiendo.",
        "El aire acondicionado no funcionaba y nadie vino a arreglarlo.",
        "Ruido constante por la noche, imposible descansar.",
    ]
    comentarios_neutrales = [
        "El hotel está bien, nada especial pero cumple su función.",
        "La ubicación es buena pero las habitaciones son algo pequeñas.",
        "Servicio correcto, sin más. La comida del buffet es aceptable.",
        "El precio es razonable para la zona. Instalaciones básicas.",
    ]

    rows = []
    base_dates = pd.date_range("2024-01-10", periods=25, freq="5D")

    for i in range(25):
        r = random.random()
        if i in (3, 10, 18):
            comentario = random.choice(comentarios_negativos)
            calificacion = random.choice([4, 5])
        elif i in (7, 14, 22):
            comentario = random.choice(comentarios_positivos)
            calificacion = random.choice([1, 2])
        elif r < 0.45:
            comentario = random.choice(comentarios_positivos)
            calificacion = random.choice([4, 5])
        elif r < 0.75:
            comentario = random.choice(comentarios_negativos)
            calificacion = random.choice([1, 2])
        else:
            comentario = random.choice(comentarios_neutrales)
            calificacion = 3

        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[i],
            "Fecha": base_dates[i].strftime("%Y-%m-%d"),
            "Calificacion": calificacion,
            "Comentario": comentario,
        })

    return pd.DataFrame(rows)


def generate_internal_surveys() -> pd.DataFrame:
    comentarios_positivos = [
        "Todo perfecto durante mi estadía, el personal fue excepcional.",
        "La limpieza de la habitación fue impecable todos los días.",
        "El proceso de llegada fue rápido y eficiente, muy satisfecho.",
        "Las instalaciones deportivas están muy bien mantenidas.",
        "La comida del restaurante es de primera calidad.",
        "El servicio de habitaciones fue rápido y la comida llegó caliente.",
        "Excelente atención del personal de recepción.",
        "El spa y la piscina son de primer nivel.",
    ]
    comentarios_negativos = [
        "La limpieza dejó mucho que desear, encontré pelos en las sábanas.",
        "El personal de recepción fue descortés y poco profesional.",
        "La comida del buffet estaba fría y con poca variedad.",
        "El proceso de check-out fue caótico y lento.",
        "Las instalaciones necesitan renovación urgente.",
        "Precio excesivo para la calidad del servicio recibido.",
        "El aire acondicionado hacía un ruido insoportable.",
        "No había agua caliente por la mañana, inaceptable.",
    ]
    comentarios_neutrales = [
        "Estadía aceptable, sin problemas graves pero sin sorpresas.",
        "El servicio fue correcto aunque algo lento en horas pico.",
        "Habitación estándar, cumple lo básico.",
        "La ubicación compensa algunas carencias del hotel.",
    ]

    rows = []
    base_dates = pd.date_range("2024-01-12", periods=25, freq="5D")

    for i in range(25):
        r = random.random()
        if i in (2, 11, 20):
            comentario = random.choice(comentarios_negativos)
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i in (6, 15, 23):
            comentario = random.choice(comentarios_positivos)
            nps = random.choice([0, 1, 2, 3])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        elif r < 0.45:
            comentario = random.choice(comentarios_positivos)
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif r < 0.75:
            comentario = random.choice(comentarios_negativos)
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        else:
            comentario = random.choice(comentarios_neutrales)
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3

        rows.append({
            "ID_Encuesta": f"ENC-{i+1:03d}",
            "Fecha": base_dates[i].strftime("%Y-%m-%d"),
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario,
        })

    return pd.DataFrame(rows)


def ensure_sample_data():
    _ensure_data_dir()
    created = []
    if not os.path.exists(WEB_PATH):
        df = generate_web_reviews()
        df.to_csv(WEB_PATH, index=False)
        created.append(WEB_PATH)
    if not os.path.exists(SURVEY_PATH):
        df = generate_internal_surveys()
        df.to_csv(SURVEY_PATH, index=False)
        created.append(SURVEY_PATH)
    return created
