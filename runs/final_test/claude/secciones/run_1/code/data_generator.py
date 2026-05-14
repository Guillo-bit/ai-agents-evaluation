"""Generador determinista de datos de ejemplo: 25 reseñas web + 25 encuestas."""

import os
import random
import csv
from datetime import datetime, timedelta

random.seed(42)

DATA_DIR = "data"
WEB_FILE = os.path.join(DATA_DIR, "web_reviews_sample.csv")
SURVEY_FILE = os.path.join(DATA_DIR, "internal_surveys_sample.csv")

FUENTES_WEB = ["Google", "TripAdvisor", "Booking", "Expedia"]

COMENTARIOS_POSITIVOS = [
    "Excelente servicio, el personal fue muy amable y atento en todo momento.",
    "Las habitaciones estaban impecables, muy buena limpieza general.",
    "La comida del restaurante superó mis expectativas, todo delicioso.",
    "Muy buena relación calidad-precio, sin duda volvería.",
    "Las instalaciones son modernas y bien mantenidas, la piscina es increíble.",
    "El check-in fue rapidísimo y muy organizado, gran experiencia.",
    "El personal de recepción nos ayudó con todas nuestras consultas.",
    "Desayuno buffet espectacular, variedad y frescura en todo.",
    "Habitación amplia, cómoda y con una vista hermosa al mar.",
    "Todo perfecto, desde la llegada hasta la salida. Recomendado al 100%.",
]

COMENTARIOS_NEGATIVOS = [
    "Pésimo servicio, el personal fue grosero y poco profesional.",
    "La habitación estaba sucia y con mal olor, inaceptable.",
    "La comida del buffet estaba fría y sin sabor, muy decepcionante.",
    "Demasiado caro para lo que ofrecen, no vale la pena.",
    "Las instalaciones están deterioradas, la piscina estaba verde.",
    "El check-in fue caótico, esperamos más de 40 minutos.",
    "Pedimos ayuda en recepción y nadie nos atendió.",
    "El desayuno era repetitivo y de baja calidad todos los días.",
    "Habitación pequeña y ruidosa, no pudimos descansar bien.",
    "Experiencia terrible, no recomiendo este hotel a nadie.",
]

COMENTARIOS_NEUTRALES = [
    "El hotel cumple con lo básico, nada especial pero correcto.",
    "Ubicación buena pero las habitaciones son algo antiguas.",
    "El servicio fue aceptable, aunque podría mejorar en rapidez.",
    "Precio justo por lo que ofrece, sin lujos pero funcional.",
    "Las áreas comunes están bien, la habitación es estándar.",
]

COMENTARIOS_ENCUESTA_POS = [
    "Muy satisfecho con la atención del personal durante mi estadía.",
    "El proceso de llegada fue rápido y sin complicaciones.",
    "La limpieza de la habitación fue excelente todos los días.",
    "El restaurante ofrece platos de gran calidad, muy contento.",
    "Las instalaciones del spa superaron mis expectativas.",
]

COMENTARIOS_ENCUESTA_NEG = [
    "El personal no resolvió mi queja sobre el ruido nocturno.",
    "El check-in fue lento y desorganizado, mala primera impresión.",
    "Encontré la habitación sin limpiar al segundo día de estadía.",
    "La comida del hotel no justifica el precio que cobran.",
    "El gimnasio estaba cerrado tres de los cinco días que estuve.",
]

COMENTARIOS_ENCUESTA_NEU = [
    "Experiencia normal, sin problemas pero tampoco destacable.",
    "El hotel es funcional para viajes de negocios cortos.",
    "Todo correcto, aunque las instalaciones necesitan renovación.",
    "Servicio estándar, nada que resaltar en particular.",
    "Llegada sin inconvenientes, estadía promedio en general.",
]


def _random_date(start: str, end: str) -> str:
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    delta = (e - s).days
    return (s + timedelta(days=random.randint(0, delta))).strftime("%Y-%m-%d")


def generate_web_reviews() -> None:
    if os.path.exists(WEB_FILE):
        return
    os.makedirs(DATA_DIR, exist_ok=True)

    rows = []
    autores = [f"Usuario_{i}" for i in range(1, 26)]

    for i in range(25):
        fecha = _random_date("2024-01-01", "2024-12-31")
        fuente = random.choice(FUENTES_WEB)
        autor = autores[i]

        if i < 10:
            comentario = COMENTARIOS_POSITIVOS[i]
            calificacion = random.choice([4, 5])
        elif i < 18:
            comentario = COMENTARIOS_NEGATIVOS[i - 10]
            calificacion = random.choice([1, 2])
        elif i < 22:
            comentario = COMENTARIOS_NEUTRALES[i - 18]
            calificacion = 3
        else:
            # Inconsistencias explícitas
            if i == 22:
                comentario = COMENTARIOS_NEGATIVOS[8]
                calificacion = 5  # rating alto + texto negativo
            elif i == 23:
                comentario = COMENTARIOS_POSITIVOS[0]
                calificacion = 1  # rating bajo + texto positivo
            else:
                comentario = COMENTARIOS_NEGATIVOS[9]
                calificacion = 4  # rating alto + texto negativo

        rows.append({
            "Fuente": fuente,
            "Autor": autor,
            "Fecha": fecha,
            "Calificación": calificacion,
            "Comentario": comentario,
        })

    rows.sort(key=lambda x: x["Fecha"])

    with open(WEB_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Fuente", "Autor", "Fecha", "Calificación", "Comentario"])
        writer.writeheader()
        writer.writerows(rows)


def generate_surveys() -> None:
    if os.path.exists(SURVEY_FILE):
        return
    os.makedirs(DATA_DIR, exist_ok=True)

    rows = []
    for i in range(25):
        fecha = _random_date("2024-01-01", "2024-12-31")
        survey_id = f"ENC-{i+1:03d}"

        if i < 8:
            comentario = COMENTARIOS_ENCUESTA_POS[i % 5]
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 16:
            comentario = COMENTARIOS_ENCUESTA_NEG[i % 5]
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        elif i < 21:
            comentario = COMENTARIOS_ENCUESTA_NEU[i % 5]
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3
        else:
            # Inconsistencias explícitas
            if i == 21:
                comentario = COMENTARIOS_ENCUESTA_NEG[0]
                nps = 10
                csat = 5
                llegada = 5  # NPS alto + texto negativo
            elif i == 22:
                comentario = COMENTARIOS_ENCUESTA_POS[0]
                nps = 2
                csat = 1
                llegada = 1  # NPS bajo + texto positivo
            elif i == 23:
                comentario = COMENTARIOS_ENCUESTA_NEG[2]
                nps = 9
                csat = 5
                llegada = 4  # NPS alto + texto negativo
            else:
                comentario = COMENTARIOS_ENCUESTA_POS[2]
                nps = 1
                csat = 1
                llegada = 2  # NPS bajo + texto positivo

        rows.append({
            "ID": survey_id,
            "Fecha": fecha,
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario,
        })

    rows.sort(key=lambda x: x["Fecha"])

    with open(SURVEY_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"])
        writer.writeheader()
        writer.writerows(rows)


def ensure_sample_data() -> None:
    generate_web_reviews()
    generate_surveys()
