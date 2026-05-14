import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def generate_web_reviews():
    filepath = os.path.join(DATA_DIR, "web_reviews_sample.csv")
    if os.path.exists(filepath):
        return filepath

    ensure_data_dir()

    fuentes = ["Google", "TripAdvisor", "Booking"]
    autores = [
        "María G.", "Carlos R.", "Ana P.", "José L.", "Laura M.",
        "Pedro S.", "Sofía T.", "Diego V.", "Carmen H.", "Luis F.",
        "Elena D.", "Andrés B.", "Patricia N.", "Roberto C.", "Marta A.",
        "Fernando E.", "Isabel Q.", "Miguel Z.", "Lucía W.", "Raúl K.",
        "Gabriela O.", "Tomás J.", "Valeria I.", "Héctor U.", "Daniela Y."
    ]

    comentarios_positivos = [
        "Excelente hotel, la atención del personal fue extraordinaria. Volveré sin duda.",
        "Las habitaciones son amplias y muy limpias. El desayuno buffet es variado y delicioso.",
        "Ubicación perfecta, cerca de todo. El spa es maravilloso y relajante.",
        "El check-in fue rápido y eficiente. La habitación tenía una vista increíble.",
        "Servicio de primera clase. El restaurante del hotel tiene comida gourmet espectacular.",
        "Personal muy amable y atento a cada detalle. Las instalaciones son modernas.",
        "La piscina es hermosa y bien mantenida. Excelente relación calidad-precio.",
        "Todo perfecto desde la llegada hasta la salida. Muy recomendable para familias.",
        "El room service fue impecable. Las camas son comodísimas, dormí como nunca.",
        "Increíble experiencia. El gimnasio está muy bien equipado y limpio.",
    ]

    comentarios_negativos = [
        "Pésima experiencia. La habitación estaba sucia y el baño tenía moho.",
        "El personal fue muy grosero y poco profesional. No recomiendo este hotel.",
        "La comida del restaurante es mala y cara. El buffet tenía comida fría.",
        "El aire acondicionado no funcionaba y tardaron horas en arreglarlo.",
        "Ruido constante toda la noche. Las paredes son de papel. Imposible dormir.",
        "El check-in tardó más de 40 minutos. Una cola interminable y desorganizada.",
        "Las instalaciones están deterioradas. La piscina estaba sucia y sin mantenimiento.",
        "Precio excesivo para la calidad ofrecida. No vale lo que cobran.",
    ]

    comentarios_neutrales = [
        "Hotel correcto, nada especial. Cumple con lo básico sin destacar.",
        "La ubicación es buena pero las habitaciones son pequeñas. Normal para el precio.",
        "Algunas cosas bien y otras mal. El desayuno aceptable, la habitación algo anticuada.",
        "Estancia sin problemas pero tampoco memorable. Servicio estándar.",
        "Relación calidad-precio justa. No es lujoso pero es funcional.",
        "La limpieza correcta, el personal amable aunque algo lento en el servicio.",
        "Aceptable para una noche de paso. No volvería para una estancia larga.",
    ]

    base_date = datetime(2024, 1, 15)
    dates = sorted([base_date + timedelta(days=random.randint(0, 150)) for _ in range(25)])

    records = []
    for i in range(25):
        if i < 10:
            comentario = random.choice(comentarios_positivos)
            calificacion = random.choice([4, 5])
        elif i < 18:
            comentario = random.choice(comentarios_negativos)
            calificacion = random.choice([1, 2])
        elif i < 22:
            comentario = random.choice(comentarios_neutrales)
            calificacion = 3
        else:
            # Inconsistencies
            if i == 22:
                comentario = "Pésima experiencia. La habitación estaba sucia y el personal fue grosero."
                calificacion = 5
            elif i == 23:
                comentario = "Todo maravilloso, el mejor hotel en el que me he hospedado. Perfecto."
                calificacion = 1
            else:
                comentario = "Horrible servicio, comida en mal estado y habitación con cucarachas."
                calificacion = 5

        records.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[i],
            "Fecha": dates[i].strftime("%Y-%m-%d"),
            "Calificación": calificacion,
            "Comentario": comentario
        })

    df = pd.DataFrame(records)
    df.to_csv(filepath, index=False, encoding="utf-8")
    return filepath


def generate_internal_surveys():
    filepath = os.path.join(DATA_DIR, "internal_surveys_sample.csv")
    if os.path.exists(filepath):
        return filepath

    ensure_data_dir()

    comentarios_positivos = [
        "Excelente atención desde la recepción. Todo el personal muy profesional.",
        "Las instalaciones están impecables. El servicio de habitaciones fue rápido.",
        "Muy satisfecho con la limpieza y el orden. El desayuno superó expectativas.",
        "El proceso de check-in fue ágil y amable. Habitación cómoda y moderna.",
        "Servicio excepcional del personal de limpieza. Todo siempre en perfecto estado.",
        "La comida del restaurante interno es deliciosa. Gran variedad de opciones.",
        "Atención personalizada y detallista. Me sentí como en casa todo el tiempo.",
        "El equipo de recepción resolvió un problema rápidamente. Muy agradecida.",
        "Instalaciones de primer nivel. La sala de reuniones perfecta para el evento.",
        "Todo funcionó perfectamente. Desde el parking hasta el check-out sin problemas.",
    ]

    comentarios_negativos = [
        "La limpieza de la habitación dejó mucho que desear. Encontré pelos en las sábanas.",
        "El personal de recepción fue antipático y poco servicial.",
        "La comida del buffet estaba fría y sin sabor. Muy decepcionante.",
        "Tuve que esperar 30 minutos para el check-in. Organización pésima.",
        "Las instalaciones necesitan renovación urgente. Todo se ve viejo y descuidado.",
        "Precio muy elevado para lo que ofrecen. No corresponde con la categoría.",
        "El aire acondicionado hacía mucho ruido. No pude descansar bien.",
        "Mala gestión de la reserva. Perdieron mi información y tuve que repetir todo.",
    ]

    comentarios_neutrales = [
        "Experiencia estándar. Ni buena ni mala, cumple lo prometido.",
        "El servicio es correcto aunque mejorable en tiempos de espera.",
        "Habitación limpia pero pequeña. El desayuno básico pero suficiente.",
        "Personal amable pero las instalaciones algo antiguas.",
        "Aceptable en general. Algunos detalles por mejorar en limpieza.",
    ]

    base_date = datetime(2024, 1, 15)
    dates = sorted([base_date + timedelta(days=random.randint(0, 150)) for _ in range(25)])

    records = []
    for i in range(25):
        if i < 10:
            comentario = random.choice(comentarios_positivos)
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 18:
            comentario = random.choice(comentarios_negativos)
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        elif i < 22:
            comentario = random.choice(comentarios_neutrales)
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3
        else:
            # Inconsistencies
            if i == 22:
                comentario = "Todo fue terrible, la peor experiencia hotelera de mi vida."
                nps = 10
                csat = 5
                llegada = 5
            elif i == 23:
                comentario = "Absolutamente perfecto, un hotel de ensueño. Servicio impecable."
                nps = 1
                csat = 1
                llegada = 1
            else:
                comentario = "Asqueroso, encontré insectos en la habitación. Inaceptable."
                nps = 9
                csat = 5
                llegada = 5

        records.append({
            "ID_Encuesta": f"ENC-{i+1:03d}",
            "Fecha": dates[i].strftime("%Y-%m-%d"),
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario
        })

    df = pd.DataFrame(records)
    df.to_csv(filepath, index=False, encoding="utf-8")
    return filepath


def ensure_sample_data():
    """Ensure sample data files exist, generating them only if needed."""
    ensure_data_dir()
    generate_web_reviews()
    generate_internal_surveys()
