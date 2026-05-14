import os
import random
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
WEB_REVIEWS_PATH = os.path.join(DATA_DIR, "web_reviews_sample.csv")
SURVEYS_PATH = os.path.join(DATA_DIR, "internal_surveys_sample.csv")

random.seed(42)
np.random.seed(42)

_POSITIVE_COMMENTS = [
    "Excelente servicio, el personal fue muy amable y atento en todo momento.",
    "La habitación estaba impecable y la vista al mar era espectacular.",
    "La comida del buffet era variada y de gran calidad, repetiremos sin duda.",
    "El proceso de check-in fue rapidísimo, en menos de 5 minutos estábamos en la habitación.",
    "Las instalaciones del spa son de primera clase, muy recomendable.",
    "Relación calidad-precio inmejorable para la zona donde se encuentra.",
    "El desayuno continental superó todas nuestras expectativas.",
    "Personal muy profesional, resolvieron un problema con la reserva al instante.",
    "La piscina y el gimnasio estaban en perfectas condiciones.",
    "Todo limpio y ordenado, se nota el cuidado por los detalles.",
]

_NEGATIVE_COMMENTS = [
    "Pésimo servicio, el personal de recepción fue grosero y desorganizado.",
    "La habitación tenía manchas en las sábanas y el baño olía mal.",
    "La comida del restaurante era insípida y las opciones muy limitadas.",
    "El check-out fue un desastre, nos cobraron de más y tardaron 40 minutos en resolverlo.",
    "Las instalaciones están muy deterioradas, la piscina estaba sucia.",
    "Demasiado caro para lo que ofrecen, no vale lo que cobran.",
    "El aire acondicionado no funcionaba y nadie vino a arreglarlo.",
    "Ruido constante por las noches, imposible descansar.",
    "El WiFi no funcionaba en la habitación, solo en el lobby.",
    "Encontramos cucarachas en el baño, inaceptable para un hotel de este precio.",
]

_NEUTRAL_COMMENTS = [
    "Hotel correcto, cumple con lo básico pero sin nada especial.",
    "La ubicación es buena pero la habitación es algo pequeña.",
    "Servicio estándar, ni bueno ni malo, simplemente cumple.",
    "Las instalaciones son antiguas pero funcionales.",
    "El desayuno es aceptable, aunque podría tener más variedad.",
]

_INCONSISTENT_HIGH_RATING_NEGATIVE = [
    "Terrible experiencia, no volvería nunca. Todo sucio y desordenado.",
    "El peor hotel en el que me he alojado, el personal fue irrespetuoso.",
    "Comida horrible y habitación con humedad. Una vergüenza de hotel.",
]

_INCONSISTENT_LOW_RATING_POSITIVE = [
    "Maravilloso hotel, el mejor servicio que he recibido en años.",
    "Increíble experiencia, todo perfecto desde el check-in hasta la salida.",
    "La mejor comida de hotel que he probado, el chef es excepcional.",
]

_SOURCES_WEB = ["TripAdvisor", "Google Reviews", "Booking.com", "Expedia", "Hotels.com"]
_AUTHORS = [
    "Carlos M.", "Ana G.", "Pedro L.", "María S.", "Juan R.",
    "Laura T.", "Diego F.", "Sofía P.", "Andrés V.", "Elena C.",
    "Roberto H.", "Carmen D.", "Luis N.", "Patricia O.", "Fernando B.",
    "Gabriela W.", "Miguel A.", "Valentina K.", "Alejandro Z.", "Isabella Q.",
    "Ricardo J.", "Daniela U.", "Javier I.", "Camila E.", "Tomás Y.",
]


def _generate_dates(n: int, start: str = "2024-01-15", end: str = "2024-06-30") -> list[str]:
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    dates = pd.date_range(start_dt, end_dt, periods=n)
    return [d.strftime("%Y-%m-%d") for d in sorted(dates)]


def generate_web_reviews() -> pd.DataFrame:
    if os.path.exists(WEB_REVIEWS_PATH):
        return pd.read_csv(WEB_REVIEWS_PATH)

    rows = []
    dates = _generate_dates(25)

    for i in range(25):
        if i < 10:
            comment = random.choice(_POSITIVE_COMMENTS)
            rating = random.choice([4, 5])
        elif i < 18:
            comment = random.choice(_NEGATIVE_COMMENTS)
            rating = random.choice([1, 2])
        elif i < 22:
            comment = random.choice(_NEUTRAL_COMMENTS)
            rating = 3
        elif i < 24:
            comment = random.choice(_INCONSISTENT_HIGH_RATING_NEGATIVE)
            rating = 5
        else:
            comment = random.choice(_INCONSISTENT_LOW_RATING_POSITIVE)
            rating = 1

        rows.append({
            "Fuente": random.choice(_SOURCES_WEB),
            "Autor": _AUTHORS[i],
            "Fecha": dates[i],
            "Calificacion": rating,
            "Comentario": comment,
        })

    df = pd.DataFrame(rows)
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(WEB_REVIEWS_PATH, index=False)
    return df


def generate_surveys() -> pd.DataFrame:
    if os.path.exists(SURVEYS_PATH):
        return pd.read_csv(SURVEYS_PATH)

    rows = []
    dates = _generate_dates(25, start="2024-02-01", end="2024-07-15")

    survey_comments_positive = [
        "Muy satisfecho con la atención durante mi estadía, el personal siempre dispuesto a ayudar.",
        "La limpieza de las áreas comunes y la habitación fue impecable.",
        "El proceso de llegada fue eficiente y sin complicaciones.",
        "Las instalaciones deportivas superaron mis expectativas.",
        "Excelente relación calidad-precio, lo recomendaría a colegas.",
        "El servicio de room service fue rápido y la comida deliciosa.",
        "Me encantó el spa y la atención personalizada que recibí.",
        "Todo funcionaba perfectamente, aire acondicionado, WiFi, agua caliente.",
        "El equipo de conserjería fue excepcional organizando mis excursiones.",
        "Desayuno variado con opciones saludables, muy bueno.",
    ]

    survey_comments_negative = [
        "La habitación no estaba lista a la hora prometida, tuve que esperar dos horas.",
        "El nivel de ruido por las obras cercanas hizo imposible descansar.",
        "La comida del restaurante principal dejó mucho que desear.",
        "El personal de recepción no supo resolver mi queja sobre el cargo extra.",
        "Las instalaciones de la piscina estaban en mal estado.",
        "El precio no se corresponde con la calidad del servicio recibido.",
        "Encontré el baño sucio al llegar, tuvieron que limpiarlo de nuevo.",
        "El WiFi era extremadamente lento, inadecuado para trabajo remoto.",
    ]

    survey_comments_neutral = [
        "Experiencia normal, sin quejas pero tampoco nada memorable.",
        "El hotel cumple su función, ubicación práctica para negocios.",
        "Servicio aceptable en general, algunas áreas de mejora.",
        "Habitación correcta, algo pequeña pero limpia.",
    ]

    inconsistent_survey_high_neg = [
        "Desastroso en todos los aspectos, el peor hotel de mi vida profesional.",
    ]
    inconsistent_survey_low_pos = [
        "Absolutamente encantado, servicio de lujo y atención impecable en todo momento.",
    ]

    for i in range(25):
        if i < 10:
            comment = random.choice(survey_comments_positive)
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 18:
            comment = random.choice(survey_comments_negative)
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        elif i < 22:
            comment = random.choice(survey_comments_neutral)
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3
        elif i < 24:
            comment = random.choice(inconsistent_survey_high_neg)
            nps = 10
            csat = 5
            llegada = 5
        else:
            comment = random.choice(inconsistent_survey_low_pos)
            nps = 1
            csat = 1
            llegada = 1

        rows.append({
            "ID_Encuesta": f"ENC-{i+1:03d}",
            "Fecha": dates[i],
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comment,
        })

    df = pd.DataFrame(rows)
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(SURVEYS_PATH, index=False)
    return df


def ensure_sample_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    generate_web_reviews()
    generate_surveys()
