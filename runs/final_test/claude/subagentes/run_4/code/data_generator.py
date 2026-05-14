import random
import os
import csv
from datetime import datetime, timedelta

random.seed(42)


def generate_sample_data(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)

    web_reviews_path = os.path.join(data_dir, "web_reviews_sample.csv")
    surveys_path = os.path.join(data_dir, "internal_surveys_sample.csv")

    if not os.path.exists(web_reviews_path):
        _generate_web_reviews(web_reviews_path)

    if not os.path.exists(surveys_path):
        _generate_internal_surveys(surveys_path)


def _random_date(start, end):
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def _generate_web_reviews(path):
    fuentes = ["TripAdvisor", "Google Maps", "Booking.com", "Expedia"]

    autores = [
        "Carlos M.", "Ana G.", "Pedro R.", "María L.", "Jorge S.",
        "Laura T.", "Diego V.", "Sofía H.", "Andrés P.", "Valentina C.",
        "Roberto N.", "Elena F.", "Manuel Q.", "Isabel D.", "Fernando B.",
        "Patricia K.", "Luis Z.", "Carmen W.", "Ricardo J.", "Daniela O.",
        "Gustavo U.", "Natalia E.", "Sergio I.", "Claudia A.", "Héctor Y."
    ]

    positive_comments = [
        "Excelente servicio, habitaciones impecables y el personal muy amable.",
        "La comida del restaurante es deliciosa, especialmente el desayuno buffet.",
        "Ubicación perfecta, cerca de todo. Volveremos sin duda.",
        "Personal muy atento y profesional. Las instalaciones están en perfecto estado.",
        "Una experiencia maravillosa. La piscina y el spa son de primera categoría.",
        "Muy buena relación calidad-precio. El desayuno incluido es muy completo.",
        "Las vistas desde la habitación son espectaculares. Todo muy limpio y ordenado.",
        "Nos encantó la decoración y el ambiente del hotel. Muy acogedor.",
        "El servicio de habitaciones es rápido y la comida llega caliente.",
        "Fantástico hotel para familias. Los niños disfrutaron mucho de las actividades."
    ]

    negative_comments = [
        "Habitación sucia y ruidosa. El aire acondicionado no funcionaba.",
        "El check-in fue un desastre, esperamos más de una hora.",
        "Precio excesivo para la calidad ofrecida. No lo recomiendo.",
        "Las paredes tienen humedad y el baño estaba en mal estado.",
        "El wifi no funcionaba y el personal no supo resolver el problema.",
        "La habitación olía a humedad y las sábanas no parecían limpias.",
        "Ruido constante desde la calle, imposible dormir bien.",
        "El restaurante del hotel es caro y la comida es mediocre."
    ]

    neutral_comments = [
        "Hotel correcto, nada especial pero cumple su función.",
        "Ubicación céntrica, habitación pequeña pero limpia.",
        "Estancia aceptable. El desayuno podría mejorar pero la habitación estaba bien.",
        "Normal para su categoría. Ni bueno ni malo, cumple lo básico."
    ]

    inconsistent_entries = [
        {"calificacion": 5, "comentario": "Pésimo servicio, habitación sucia y el personal fue muy grosero. No volvería jamás."},
        {"calificacion": 1, "comentario": "Excelente atención, todo perfecto. Las instalaciones impecables y el personal encantador."},
        {"calificacion": 4, "comentario": "Terrible experiencia. La comida estaba fría, el baño sucio y nos cobraron de más."},
    ]

    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 12, 31)

    random.shuffle(autores)

    rows = []
    idx = 0

    for i in range(10):
        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[idx],
            "Fecha": _random_date(start_date, end_date).strftime("%Y-%m-%d"),
            "Calificación": random.randint(4, 5),
            "Comentario": positive_comments[i]
        })
        idx += 1

    for i in range(8):
        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[idx],
            "Fecha": _random_date(start_date, end_date).strftime("%Y-%m-%d"),
            "Calificación": random.randint(1, 2),
            "Comentario": negative_comments[i]
        })
        idx += 1

    for i in range(4):
        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[idx],
            "Fecha": _random_date(start_date, end_date).strftime("%Y-%m-%d"),
            "Calificación": 3,
            "Comentario": neutral_comments[i]
        })
        idx += 1

    for entry in inconsistent_entries:
        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": autores[idx],
            "Fecha": _random_date(start_date, end_date).strftime("%Y-%m-%d"),
            "Calificación": entry["calificacion"],
            "Comentario": entry["comentario"]
        })
        idx += 1

    rows.sort(key=lambda r: r["Fecha"])

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Fuente", "Autor", "Fecha", "Calificación", "Comentario"])
        writer.writeheader()
        writer.writerows(rows)


def _generate_internal_surveys(path):
    positive_survey_comments = [
        "Muy satisfecho con la estancia. El personal fue excepcional.",
        "Todo perfecto, desde la llegada hasta la salida. Muy recomendable.",
        "Excelente experiencia general. Las instalaciones superaron mis expectativas.",
        "El servicio al cliente fue sobresaliente. Me sentí muy bien atendido.",
        "Increíble atención al detalle. La habitación estaba perfectamente preparada.",
        "Superó todas mis expectativas. Definitivamente regresaré.",
        "La mejor experiencia hotelera que he tenido. Personal de primera.",
        "Muy contento con todo. La limpieza y el orden son impecables.",
        "Atención personalizada y de calidad. Se nota que cuidan cada detalle.",
        "Excelente relación calidad-precio. Todo funcionó a la perfección."
    ]

    negative_survey_comments = [
        "La habitación no estaba lista a la hora del check-in. Muy decepcionante.",
        "El servicio fue lento y desorganizado. No cumplieron con lo prometido.",
        "Mala experiencia en general. Las instalaciones necesitan mantenimiento urgente.",
        "No recomendaría este hotel. Problemas con la reserva y la facturación.",
        "El ruido de las obras cercanas hizo imposible descansar.",
        "Decepcionante. La realidad no se corresponde con las fotos de la web.",
        "Problemas con la calefacción y nadie vino a solucionarlo.",
        "El desayuno era pobre y repetitivo. Esperaba mucho más por el precio."
    ]

    neutral_survey_comments = [
        "Estancia correcta sin grandes sorpresas. Cumple con lo básico.",
        "Nada destacable, pero tampoco hubo problemas graves.",
        "Experiencia normal. Algunas cosas bien y otras mejorables.",
        "Aceptable para una noche de paso. No iría para una estancia larga."
    ]

    inconsistent_survey_entries = [
        {"nps": 9, "csat": 5, "llegada": 5, "comentario": "Pésima experiencia. La habitación estaba sucia y el personal fue descortés. No volvería."},
        {"nps": 2, "csat": 1, "llegada": 1, "comentario": "Todo fue maravilloso. El mejor hotel en el que me he alojado. Perfecto en todos los sentidos."},
        {"nps": 10, "csat": 5, "llegada": 4, "comentario": "Horrible. Encontramos cucarachas en el baño y la comida estaba en mal estado."},
    ]

    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 12, 31)

    rows = []

    for i in range(10):
        rows.append({
            "Fecha": _random_date(start_date, end_date).strftime("%Y-%m-%d"),
            "NPS": random.randint(8, 10),
            "CSAT": random.randint(4, 5),
            "Llegada": random.randint(4, 5),
            "Comentario": positive_survey_comments[i]
        })

    for i in range(8):
        rows.append({
            "Fecha": _random_date(start_date, end_date).strftime("%Y-%m-%d"),
            "NPS": random.randint(0, 4),
            "CSAT": random.randint(1, 2),
            "Llegada": random.randint(1, 2),
            "Comentario": negative_survey_comments[i]
        })

    for i in range(4):
        rows.append({
            "Fecha": _random_date(start_date, end_date).strftime("%Y-%m-%d"),
            "NPS": random.randint(5, 7),
            "CSAT": 3,
            "Llegada": 3,
            "Comentario": neutral_survey_comments[i]
        })

    for entry in inconsistent_survey_entries:
        rows.append({
            "Fecha": _random_date(start_date, end_date).strftime("%Y-%m-%d"),
            "NPS": entry["nps"],
            "CSAT": entry["csat"],
            "Llegada": entry["llegada"],
            "Comentario": entry["comentario"]
        })

    rows.sort(key=lambda r: r["Fecha"])

    for i, row in enumerate(rows, start=1):
        row["ID_Encuesta"] = f"ENC-{i:03d}"

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ID_Encuesta", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    generate_sample_data()
