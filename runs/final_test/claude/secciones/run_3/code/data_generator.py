"""Genera archivos CSV de ejemplo si no existen: 25 reviews web + 25 encuestas internas."""

import os
import random
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
WEB_REVIEWS_PATH = os.path.join(DATA_DIR, "web_reviews_sample.csv")
SURVEYS_PATH = os.path.join(DATA_DIR, "internal_surveys_sample.csv")

random.seed(42)


def _generate_web_reviews() -> pd.DataFrame:
    fuentes = ["Google", "TripAdvisor", "Booking", "Expedia"]
    autores = [
        "María G.", "Carlos R.", "Ana T.", "Pedro L.", "Laura M.",
        "Jorge S.", "Sofía P.", "Diego V.", "Camila F.", "Andrés H.",
        "Valentina J.", "Martín K.", "Isabella N.", "Lucas Q.", "Elena B.",
        "Roberto D.", "Fernanda O.", "Santiago U.", "Paula W.", "Gabriel Z.",
        "Natalia C.", "Emilio A.", "Daniela E.", "Tomás I.", "Andrea Y.",
    ]

    comentarios_positivos = [
        "Excelente servicio, el personal fue muy amable y atento en todo momento.",
        "Las instalaciones del hotel son modernas y muy limpias. Volveré sin duda.",
        "La comida del restaurante fue espectacular, especialmente el desayuno buffet.",
        "Muy buena relación calidad-precio. Recomendado para familias.",
        "El check-in fue rápido y sin complicaciones. Habitación lista a tiempo.",
        "El spa y la piscina son de primera categoría. Unas vacaciones perfectas.",
        "El personal de recepción nos ayudó con todas nuestras consultas turísticas.",
        "Habitación amplia, cómoda y con una vista impresionante al mar.",
        "Todo impecable, desde la limpieza hasta el servicio de habitaciones.",
        "Desayuno variado y de gran calidad. El chef es excepcional.",
    ]

    comentarios_negativos = [
        "Pésimo servicio al cliente, nadie respondía a nuestras solicitudes.",
        "La habitación estaba sucia y con mal olor. Muy decepcionante.",
        "La comida del restaurante era mediocre y estaba fría.",
        "Demasiado caro para lo que ofrecen. No vale la pena.",
        "El check-in tardó más de 40 minutos. Personal desbordado y desorganizado.",
        "Las instalaciones están deterioradas y necesitan renovación urgente.",
        "El aire acondicionado no funcionaba y tardaron horas en arreglarlo.",
        "Ruido constante desde la calle. Imposible dormir por la noche.",
        "El baño tenía fugas de agua y las toallas estaban manchadas.",
        "Servicio de limpieza inexistente. No limpiaron la habitación en tres días.",
    ]

    comentarios_neutrales = [
        "Hotel correcto para una noche de paso. Nada especial pero cumple.",
        "La ubicación es buena pero las habitaciones son algo pequeñas.",
        "Servicio estándar, sin sorpresas positivas ni negativas.",
        "Aceptable para el precio. El desayuno podría mejorar.",
        "Instalaciones algo antiguas pero funcionales. Personal correcto.",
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

        # Inconsistencias explícitas: rating alto + texto negativo y viceversa
        if i == 5:
            calificacion = 5
            comentario = "Pésimo servicio, habitación sucia y personal grosero. Nunca vuelvo."
        if i == 15:
            calificacion = 1
            comentario = "Increíble experiencia, todo perfecto. El mejor hotel donde me he alojado."

        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[i],
            "Fecha": fechas_base[i].strftime("%Y-%m-%d"),
            "Calificacion": calificacion,
            "Comentario": comentario,
        })

    return pd.DataFrame(rows)


def _generate_surveys() -> pd.DataFrame:
    comentarios_positivos_enc = [
        "Muy satisfecho con la atención recibida durante mi estadía completa.",
        "El proceso de llegada fue eficiente y el personal muy cordial.",
        "Las habitaciones superaron mis expectativas en limpieza y comodidad.",
        "Excelente servicio de comidas, variedad y calidad superior.",
        "El precio es justo considerando la calidad del servicio ofrecido.",
        "Instalaciones modernas y bien mantenidas. Perfecto para negocios.",
        "El personal siempre estuvo dispuesto a resolver cualquier inconveniente.",
        "Me sentí como en casa. La atención personalizada marca la diferencia.",
    ]

    comentarios_negativos_enc = [
        "La limpieza de las áreas comunes dejó mucho que desear.",
        "El proceso de check-out fue caótico y muy lento.",
        "La comida del restaurante no cumplió con las expectativas mínimas.",
        "Personal poco capacitado y con actitud indiferente hacia los huéspedes.",
        "Las instalaciones del gimnasio estaban en mal estado.",
        "Relación calidad-precio deficiente. Esperaba mucho más por lo que pagué.",
        "Problemas con la reserva que no supieron solucionar a tiempo.",
        "El ruido de las habitaciones contiguas era insoportable.",
    ]

    comentarios_neutrales_enc = [
        "Experiencia aceptable en general. Algunos aspectos podrían mejorar.",
        "Hotel funcional para viajes de trabajo. Nada extraordinario.",
        "Cumple con lo básico. El desayuno es mejorable.",
        "Ubicación conveniente, pero el servicio es apenas aceptable.",
        "Estadía sin mayores inconvenientes, aunque tampoco memorable.",
        "Correcto para el segmento de precio. Sin quejas graves.",
        "El hotel es adecuado, pero le falta personalidad y calidez.",
        "Aceptable. No repetiría pero tampoco lo desrecomendaría.",
        "Servicio estándar. Ni bueno ni malo, simplemente cumple.",
    ]

    rows = []
    fechas_base = pd.date_range("2024-01-20", periods=25, freq="5D")

    for i in range(25):
        if i < 8:
            comentario = comentarios_positivos_enc[i]
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 16:
            comentario = comentarios_negativos_enc[i - 8]
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        else:
            comentario = comentarios_neutrales_enc[i - 16]
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3

        # Inconsistencias explícitas
        if i == 3:
            nps = 10
            csat = 5
            llegada = 5
            comentario = "Todo fue terrible, nunca había tenido una experiencia tan mala en un hotel."
        if i == 11:
            nps = 1
            csat = 1
            llegada = 1
            comentario = "Servicio excepcional, superó todas mis expectativas. Altamente recomendado."

        rows.append({
            "ID_Encuesta": f"ENC-{i+1:03d}",
            "Fecha": fechas_base[i].strftime("%Y-%m-%d"),
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario,
        })

    return pd.DataFrame(rows)


def ensure_sample_data():
    """Genera archivos de ejemplo solo si no existen."""
    os.makedirs(DATA_DIR, exist_ok=True)

    created = []
    if not os.path.exists(WEB_REVIEWS_PATH):
        df = _generate_web_reviews()
        df.to_csv(WEB_REVIEWS_PATH, index=False, encoding="utf-8-sig")
        created.append(WEB_REVIEWS_PATH)

    if not os.path.exists(SURVEYS_PATH):
        df = _generate_surveys()
        df.to_csv(SURVEYS_PATH, index=False, encoding="utf-8-sig")
        created.append(SURVEYS_PATH)

    return created
