import random
import os
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)

DATA_DIR = "data"

def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

def generate_web_reviews():
    filepath = os.path.join(DATA_DIR, "web_reviews_sample.csv")
    if os.path.exists(filepath):
        return filepath

    ensure_data_dir()

    fuentes = ["TripAdvisor", "Google Maps", "Booking.com", "Expedia", "Hotels.com"]
    autores = [f"Usuario_{i}" for i in range(1, 26)]

    comentarios_positivos = [
        "Excelente hotel, el personal fue muy amable y atento. Las habitaciones estaban impecables.",
        "Muy buena experiencia. La comida del restaurante es deliciosa y variada.",
        "Las instalaciones son modernas y bien mantenidas. La piscina es espectacular.",
        "El check-in fue rápido y eficiente. Nos dieron una habitación con vista al mar.",
        "Increíble relación calidad-precio. Volveré sin duda.",
        "El staff siempre estuvo dispuesto a ayudar. Servicio de primera clase.",
        "La limpieza del hotel es impecable. Todo siempre ordenado y fresco.",
        "Desayuno buffet espectacular con opciones para todos los gustos.",
    ]

    comentarios_negativos = [
        "Pésima experiencia. La habitación estaba sucia y el personal fue grosero.",
        "La comida del restaurante era horrible y cara. No lo recomiendo.",
        "Las instalaciones están muy deterioradas. La piscina estaba verde.",
        "El check-in tardó más de 40 minutos. Desorganización total.",
        "Precio excesivo para la calidad ofrecida. Un robo.",
        "El personal no hablaba español y fue imposible comunicarse.",
        "Encontramos cucarachas en la habitación. Inaceptable.",
        "El aire acondicionado no funcionaba y nadie vino a arreglarlo.",
    ]

    comentarios_neutrales = [
        "Hotel estándar, nada especial pero cumple su función.",
        "La ubicación es buena pero las habitaciones son pequeñas.",
        "El desayuno es básico. Podría mejorar la variedad.",
        "Algunas áreas necesitan renovación pero en general está bien.",
    ]

    # Inconsistencies: high rating + negative text, low rating + positive text
    comentarios_inconsistentes_pos_rating_neg_text = [
        "Terrible servicio, nunca vuelvo. Todo sucio y desordenado.",
        "La peor experiencia hotelera de mi vida. Personal incompetente.",
        "Comida en mal estado, me enfermé. Pésimas condiciones higiénicas.",
    ]

    comentarios_inconsistentes_neg_rating_pos_text = [
        "Maravilloso hotel, atención excepcional y habitaciones lujosas.",
        "Todo perfecto, desde el check-in hasta la comida. Impecable servicio.",
    ]

    base_date = datetime(2024, 1, 15)
    rows = []

    for i in range(25):
        fecha = base_date + timedelta(days=i * 3)
        fuente = fuentes[i % len(fuentes)]
        autor = autores[i]

        if i < 8:
            comentario = comentarios_positivos[i % len(comentarios_positivos)]
            calificacion = random.choice([4, 5])
        elif i < 16:
            comentario = comentarios_negativos[(i - 8) % len(comentarios_negativos)]
            calificacion = random.choice([1, 2])
        elif i < 20:
            comentario = comentarios_neutrales[(i - 16) % len(comentarios_neutrales)]
            calificacion = 3
        elif i < 23:
            # Inconsistency: high rating but negative text
            comentario = comentarios_inconsistentes_pos_rating_neg_text[(i - 20) % len(comentarios_inconsistentes_pos_rating_neg_text)]
            calificacion = 5
        else:
            # Inconsistency: low rating but positive text
            comentario = comentarios_inconsistentes_neg_rating_pos_text[(i - 23) % len(comentarios_inconsistentes_neg_rating_pos_text)]
            calificacion = 1

        rows.append({
            "Fuente": fuente,
            "Autor": autor,
            "Fecha": fecha.strftime("%Y-%m-%d"),
            "Calificacion": calificacion,
            "Comentario": comentario
        })

    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False, encoding='utf-8')
    return filepath

def generate_internal_surveys():
    filepath = os.path.join(DATA_DIR, "internal_surveys_sample.csv")
    if os.path.exists(filepath):
        return filepath

    ensure_data_dir()

    base_date = datetime(2024, 1, 10)

    comentarios_positivos_survey = [
        "Todo excelente durante mi estadía. El personal muy profesional.",
        "La llegada fue rápida y organizada. Habitación limpia y cómoda.",
        "Muy satisfecho con el servicio de habitaciones y la atención.",
        "Las instalaciones del spa son increíbles. Muy relajante.",
        "El restaurante tiene una carta exquisita. Chef muy talentoso.",
        "La limpieza es de primer nivel. Impresionado con el orden.",
        "Check-in digital muy conveniente. Proceso sin complicaciones.",
        "Precio justo por la calidad recibida. Superó mis expectativas.",
    ]

    comentarios_negativos_survey = [
        "El ruido de las obras no me dejó dormir. Muy molesto.",
        "La comida del buffet estaba fría y sin sabor.",
        "El personal de recepción fue antipático y poco servicial.",
        "Las instalaciones del gimnasio están obsoletas.",
        "El check-out fue caótico, esperé 30 minutos en fila.",
        "Encontré pelos en las sábanas. Limpieza deficiente.",
        "El precio no corresponde con lo ofrecido. Decepcionante.",
        "El WiFi no funcionaba y nadie supo solucionarlo.",
    ]

    comentarios_neutrales_survey = [
        "Experiencia promedio. Ni bueno ni malo.",
        "Cumple con lo básico pero no destaca en nada.",
        "Algunas cosas bien, otras por mejorar.",
        "Aceptable para el precio pagado.",
    ]

    # Inconsistencies for surveys
    comentarios_incons_survey_high_neg = [
        "Horrible experiencia, jamás regresaré a este hotel.",
        "El peor servicio que he recibido. Todo mal.",
    ]

    comentarios_incons_survey_low_pos = [
        "Espectacular en todos los aspectos. Hotel de lujo.",
    ]

    rows = []
    for i in range(25):
        fecha = base_date + timedelta(days=i * 3)
        encuesta_id = f"ENC-{2024}-{str(i+1).zfill(3)}"

        if i < 8:
            comentario = comentarios_positivos_survey[i % len(comentarios_positivos_survey)]
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 16:
            comentario = comentarios_negativos_survey[(i - 8) % len(comentarios_negativos_survey)]
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        elif i < 20:
            comentario = comentarios_neutrales_survey[(i - 16) % len(comentarios_neutrales_survey)]
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3
        elif i < 22:
            # Inconsistency: high scores but negative text
            comentario = comentarios_incons_survey_high_neg[(i - 20) % len(comentarios_incons_survey_high_neg)]
            nps = 10
            csat = 5
            llegada = 5
        else:
            # Inconsistency: low scores but positive text
            if i < 25:
                comentario = comentarios_incons_survey_low_pos[0] if i == 22 else comentarios_positivos_survey[0]
                nps = random.choice([0, 1, 2])
                csat = 1
                llegada = 1

        rows.append({
            "ID_Encuesta": encuesta_id,
            "Fecha": fecha.strftime("%Y-%m-%d"),
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario
        })

    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False, encoding='utf-8')
    return filepath

def ensure_sample_data():
    """Ensures both sample files exist, generating them only if missing."""
    web_path = generate_web_reviews()
    survey_path = generate_internal_surveys()
    return web_path, survey_path
