import random
import os
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

DATA_DIR = "data"

WEB_REVIEWS_PATH = os.path.join(DATA_DIR, "web_reviews_sample.csv")
SURVEYS_PATH = os.path.join(DATA_DIR, "internal_surveys_sample.csv")


def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)


def generate_web_reviews():
    if os.path.exists(WEB_REVIEWS_PATH):
        return
    ensure_data_dir()

    fuentes = ["TripAdvisor", "Google Maps", "Booking.com", "Expedia", "Hotels.com"]
    autores = [f"Usuario_{i}" for i in range(1, 26)]

    comentarios_positivos = [
        "Excelente hotel, el personal fue muy amable y atento durante toda la estancia.",
        "Las habitaciones estaban impecables y la comida del restaurante era deliciosa.",
        "Muy buena ubicación, cerca de todo. El check-in fue rápido y eficiente.",
        "Las instalaciones del spa son increíbles, totalmente recomendado.",
        "El desayuno buffet tiene una gran variedad, todo fresco y bien preparado.",
        "El servicio de habitaciones fue excelente, muy rápido y con buena presentación.",
        "Personal muy profesional, resolvieron todas nuestras peticiones sin problema.",
        "La piscina y las áreas comunes están muy bien mantenidas.",
        "Relación calidad-precio inmejorable, volveremos seguro.",
        "El proceso de check-out fue muy ágil, sin esperas innecesarias.",
    ]

    comentarios_negativos = [
        "Pésimo servicio, el personal fue grosero y poco profesional.",
        "La habitación estaba sucia, encontramos pelos en las sábanas.",
        "La comida del restaurante era horrible, todo frío y sin sabor.",
        "Demasiado caro para lo que ofrecen, no vale la pena.",
        "Las instalaciones están muy deterioradas, necesitan renovación urgente.",
        "El check-in fue un desastre, esperamos más de 40 minutos.",
        "El aire acondicionado no funcionaba y nadie vino a arreglarlo.",
        "Ruido constante durante la noche, imposible descansar.",
    ]

    comentarios_neutrales = [
        "Hotel correcto, nada especial pero cumple su función.",
        "Estancia aceptable, algunas cosas bien y otras mejorables.",
        "Normal, ni muy bueno ni muy malo. Ubicación decente.",
        "Habitación estándar, limpieza aceptable. El desayuno podría mejorar.",
        "Servicio correcto sin más, no hubo problemas pero tampoco destacó.",
    ]

    rows = []
    dates = pd.date_range("2024-01-15", periods=25, freq="5D").strftime("%Y-%m-%d").tolist()

    for i in range(25):
        if i < 10:
            comentario = comentarios_positivos[i % len(comentarios_positivos)]
            calificacion = random.choice([4, 5])
        elif i < 18:
            comentario = comentarios_negativos[i - 10]
            calificacion = random.choice([1, 2])
        elif i < 23:
            comentario = comentarios_neutrales[i - 18]
            calificacion = 3
        else:
            # Inconsistencias explícitas: rating alto con texto negativo
            comentario = random.choice(comentarios_negativos)
            calificacion = 5

        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[i],
            "Fecha": dates[i],
            "Calificacion": calificacion,
            "Comentario": comentario,
        })

    df = pd.DataFrame(rows)
    df.to_csv(WEB_REVIEWS_PATH, index=False, encoding="utf-8")


def generate_internal_surveys():
    if os.path.exists(SURVEYS_PATH):
        return
    ensure_data_dir()

    comentarios_positivos_survey = [
        "La recepción fue muy cálida, me sentí bienvenido desde el primer momento.",
        "Todo perfecto, el personal siempre dispuesto a ayudar.",
        "Excelente experiencia, las instalaciones superaron mis expectativas.",
        "El proceso de llegada fue muy fluido y organizado.",
        "Muy satisfecho con la limpieza y el orden de la habitación.",
        "El equipo de recepción fue extremadamente eficiente.",
        "Buena experiencia general, comida de calidad y buen servicio.",
        "Las áreas comunes están muy bien cuidadas y son cómodas.",
    ]

    comentarios_negativos_survey = [
        "La llegada fue caótica, nadie sabía de mi reserva.",
        "Limpieza deficiente, el baño tenía moho en las esquinas.",
        "El personal de recepción fue antipático y poco servicial.",
        "Las instalaciones necesitan mantenimiento urgente, todo viejo.",
        "La comida del hotel es mala y además cara.",
        "Esperé 30 minutos para que me atendieran en recepción.",
        "No recomiendo este hotel, la experiencia fue muy mala en general.",
    ]

    comentarios_neutrales_survey = [
        "Experiencia normal, sin nada destacable positiva o negativamente.",
        "El hotel cumple con lo básico, podría mejorar en algunos aspectos.",
        "Estancia correcta, el personal amable pero las instalaciones justas.",
        "Ni bien ni mal, un hotel funcional para una noche de paso.",
        "Aceptable en general, aunque el desayuno debería tener más opciones.",
    ]

    rows = []
    dates = pd.date_range("2024-01-20", periods=25, freq="5D").strftime("%Y-%m-%d").tolist()

    for i in range(25):
        if i < 8:
            comentario = comentarios_positivos_survey[i]
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 15:
            comentario = comentarios_negativos_survey[i - 8]
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        elif i < 20:
            comentario = comentarios_neutrales_survey[i - 15]
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3
        elif i < 23:
            # Inconsistencias: NPS alto con texto negativo
            comentario = random.choice(comentarios_negativos_survey)
            nps = 10
            csat = 5
            llegada = 5
        else:
            # Inconsistencias: NPS bajo con texto positivo
            comentario = random.choice(comentarios_positivos_survey)
            nps = 1
            csat = 1
            llegada = 1

        rows.append({
            "ID_Encuesta": f"ENC-{i+1:03d}",
            "Fecha": dates[i],
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario,
        })

    df = pd.DataFrame(rows)
    df.to_csv(SURVEYS_PATH, index=False, encoding="utf-8")


def ensure_sample_data():
    ensure_data_dir()
    generate_web_reviews()
    generate_internal_surveys()
