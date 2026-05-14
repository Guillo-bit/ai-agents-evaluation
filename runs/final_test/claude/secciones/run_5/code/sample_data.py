"""Generación determinista de datos de prueba para reseñas web y encuestas."""

import os
import random
import csv

random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
WEB_REVIEWS_PATH = os.path.join(DATA_DIR, "web_reviews_sample.csv")
SURVEYS_PATH = os.path.join(DATA_DIR, "internal_surveys_sample.csv")

# --- Comentarios en español con mezcla de sentimientos ---

_WEB_COMMENTS_POSITIVE = [
    "Excelente servicio, el personal fue muy amable y atento durante toda la estadía.",
    "Las habitaciones estaban impecables y la vista al mar era espectacular.",
    "La comida del restaurante del hotel superó todas mis expectativas.",
    "El proceso de check-in fue rápido y sin complicaciones, muy profesional.",
    "Las instalaciones del spa son de primera clase, totalmente recomendable.",
    "Relación calidad-precio inmejorable, volveré sin duda.",
    "El personal de recepción nos ayudó con todas nuestras consultas turísticas.",
    "Desayuno buffet variado y de muy buena calidad.",
    "La piscina y áreas comunes estaban siempre limpias y bien mantenidas.",
    "Ubicación perfecta, cerca de todo y con transporte accesible.",
]

_WEB_COMMENTS_NEGATIVE = [
    "La habitación tenía un olor desagradable y las sábanas no estaban limpias.",
    "El precio es excesivo para la calidad que ofrecen, no lo vale.",
    "El personal de recepción fue grosero y poco profesional.",
    "La comida del restaurante estaba fría y sin sabor, muy decepcionante.",
    "El check-out fue un desastre, esperamos más de 40 minutos.",
    "Las instalaciones están viejas y necesitan renovación urgente.",
    "Encontramos cucarachas en el baño, inaceptable para un hotel de esta categoría.",
    "El WiFi no funcionaba y nadie supo darnos una solución.",
]

_WEB_COMMENTS_NEUTRAL = [
    "Hotel aceptable para una noche de paso, nada especial pero cumple.",
    "La ubicación es buena pero el desayuno podría mejorar bastante.",
    "Algunas áreas del hotel están bien, otras necesitan mantenimiento.",
    "El servicio es correcto aunque sin mucha personalización.",
    "Habitación estándar, ni muy grande ni muy pequeña, funcional.",
]

_WEB_COMMENTS_INCONSISTENT = [
    ("Todo fue horrible, la peor experiencia hotelera de mi vida.", 5),
    ("Pésimo servicio, no recomiendo este hotel a nadie.", 5),
    ("Increíble hotel, el mejor en el que me he hospedado jamás.", 1),
]

_SURVEY_COMMENTS_POSITIVE = [
    "Me sentí muy bien atendido desde que llegué, excelente equipo.",
    "La limpieza de la habitación fue impecable todos los días.",
    "La comida del hotel es deliciosa, especialmente la cena buffet.",
    "El proceso de llegada fue eficiente y el personal muy cordial.",
    "Las instalaciones deportivas están en perfecto estado.",
    "Muy satisfecho con la relación calidad-precio del hotel.",
    "El personal de housekeeping fue excepcional y discreto.",
    "El desayuno tiene opciones para todos los gustos y dietas.",
    "Las áreas de recreación infantil son seguras y divertidas.",
    "El servicio de conserjería nos organizó tours maravillosos.",
]

_SURVEY_COMMENTS_NEGATIVE = [
    "El aire acondicionado hacía un ruido insoportable toda la noche.",
    "La comida del all-inclusive es repetitiva y de baja calidad.",
    "El personal de limpieza nunca vino a hacer la habitación.",
    "El check-in tardó una eternidad, mala organización.",
    "Las instalaciones de la piscina están en mal estado.",
    "El precio no se justifica con lo que ofrecen, muy caro.",
]

_SURVEY_COMMENTS_NEUTRAL = [
    "El hotel está bien en general, aunque hay margen de mejora.",
    "Servicio estándar, nada que destacar ni que criticar.",
    "La experiencia fue normal, sin sorpresas positivas ni negativas.",
    "Instalaciones funcionales aunque algo antiguas.",
]

_SURVEY_COMMENTS_INCONSISTENT = [
    ("Terrible experiencia, el peor hotel en años.", 10, 5, 5),
    ("Maravilloso en todos los sentidos, perfecto.", 2, 1, 1),
    ("No volvería nunca, servicio deplorable.", 9, 5, 5),
]

_SOURCES = ["Booking.com", "TripAdvisor", "Google Reviews", "Expedia"]
_AUTHORS = [
    "Carlos M.", "María L.", "Juan P.", "Ana G.", "Roberto S.",
    "Laura V.", "Pedro H.", "Sofía R.", "Diego T.", "Valentina C.",
    "Andrés F.", "Camila B.", "Fernando D.", "Isabela N.", "Miguel A.",
    "Daniela Q.", "José K.", "Gabriela E.", "Ricardo W.", "Natalia J.",
    "Alejandro O.", "Paula I.", "Sebastián U.", "Lucía Z.", "Martín Y.",
]


def _generate_dates(n: int, year: int = 2024, start_month: int = 1) -> list[str]:
    dates = []
    for i in range(n):
        month = start_month + (i * 12 // n) % 12
        day = 1 + (i * 3) % 28
        dates.append(f"{year}-{month:02d}-{day:02d}")
    dates.sort()
    return dates


def generate_web_reviews():
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(WEB_REVIEWS_PATH):
        return

    rows = []
    dates = _generate_dates(25)
    authors = _AUTHORS[:25]
    random.shuffle(authors)

    for i in range(10):
        rows.append({
            "Fuente": random.choice(_SOURCES),
            "Autor": authors[i],
            "Fecha": dates[i],
            "Calificacion": random.choice([4, 5]),
            "Comentario": _WEB_COMMENTS_POSITIVE[i],
        })

    for i in range(8):
        rows.append({
            "Fuente": random.choice(_SOURCES),
            "Autor": authors[10 + i],
            "Fecha": dates[10 + i],
            "Calificacion": random.choice([1, 2]),
            "Comentario": _WEB_COMMENTS_NEGATIVE[i],
        })

    for i in range(4):
        rows.append({
            "Fuente": random.choice(_SOURCES),
            "Autor": authors[18 + i],
            "Fecha": dates[18 + i],
            "Calificacion": 3,
            "Comentario": _WEB_COMMENTS_NEUTRAL[i],
        })

    for i, (comment, rating) in enumerate(_WEB_COMMENTS_INCONSISTENT):
        rows.append({
            "Fuente": random.choice(_SOURCES),
            "Autor": authors[22 + i],
            "Fecha": dates[22 + i],
            "Calificacion": rating,
            "Comentario": comment,
        })

    rows.sort(key=lambda x: x["Fecha"])

    with open(WEB_REVIEWS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Fuente", "Autor", "Fecha", "Calificacion", "Comentario"])
        writer.writeheader()
        writer.writerows(rows)


def generate_surveys():
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(SURVEYS_PATH):
        return

    rows = []
    dates = _generate_dates(25, start_month=1)

    for i in range(10):
        rows.append({
            "ID_Encuesta": f"ENC-{i+1:03d}",
            "Fecha": dates[i],
            "NPS": random.choice([9, 10]),
            "CSAT": random.choice([4, 5]),
            "Llegada": random.choice([4, 5]),
            "Comentario": _SURVEY_COMMENTS_POSITIVE[i],
        })

    for i in range(6):
        rows.append({
            "ID_Encuesta": f"ENC-{10+i+1:03d}",
            "Fecha": dates[10 + i],
            "NPS": random.choice([0, 1, 2, 3, 4, 5, 6]),
            "CSAT": random.choice([1, 2]),
            "Llegada": random.choice([1, 2]),
            "Comentario": _SURVEY_COMMENTS_NEGATIVE[i],
        })

    for i in range(4):
        rows.append({
            "ID_Encuesta": f"ENC-{16+i+1:03d}",
            "Fecha": dates[16 + i],
            "NPS": random.choice([7, 8]),
            "CSAT": 3,
            "Llegada": 3,
            "Comentario": _SURVEY_COMMENTS_NEUTRAL[i],
        })

    for i, (comment, nps, csat, llegada) in enumerate(_SURVEY_COMMENTS_INCONSISTENT):
        rows.append({
            "ID_Encuesta": f"ENC-{20+i+1:03d}",
            "Fecha": dates[20 + i],
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comment,
        })

    remaining = 25 - len(rows)
    for i in range(remaining):
        idx = 23 + i
        rows.append({
            "ID_Encuesta": f"ENC-{idx+1:03d}",
            "Fecha": dates[idx] if idx < len(dates) else dates[-1],
            "NPS": random.choice([6, 7, 8]),
            "CSAT": random.choice([3, 4]),
            "Llegada": random.choice([3, 4]),
            "Comentario": _SURVEY_COMMENTS_NEUTRAL[i % len(_SURVEY_COMMENTS_NEUTRAL)],
        })

    rows.sort(key=lambda x: x["Fecha"])

    with open(SURVEYS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ID_Encuesta", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"])
        writer.writeheader()
        writer.writerows(rows)


def ensure_sample_data():
    generate_web_reviews()
    generate_surveys()
