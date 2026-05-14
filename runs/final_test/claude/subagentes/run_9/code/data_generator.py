import random
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

prompt_version = "v1.0"


def generate_sample_data(data_dir="data"):
    """Generate sample hotel feedback data for testing."""

    os.makedirs(data_dir, exist_ok=True)

    web_reviews_path = os.path.join(data_dir, "web_reviews_sample.csv")
    internal_surveys_path = os.path.join(data_dir, "internal_surveys_sample.csv")

    # If BOTH files already exist, return early without overwriting
    if os.path.exists(web_reviews_path) and os.path.exists(internal_surveys_path):
        return

    # --- Shared date generation helper ---
    start_date = datetime(2024, 1, 15)
    end_date = datetime(2024, 6, 30)
    total_days = (end_date - start_date).days

    def _random_dates(n):
        offsets = sorted([random.randint(0, total_days) for _ in range(n)])
        return [(start_date + timedelta(days=d)).strftime("%Y-%m-%d") for d in offsets]

    # --- Shared name pool ---
    nombres = [
        "Maria Garcia",
        "Carlos Lopez",
        "Ana Martinez",
        "Juan Rodriguez",
        "Laura Fernandez",
        "Pedro Sanchez",
        "Sofia Hernandez",
        "Diego Torres",
        "Valentina Ruiz",
        "Andres Morales",
        "Camila Diaz",
        "Roberto Jimenez",
        "Isabella Romero",
        "Fernando Alvarez",
        "Lucia Vargas",
    ]

    fuentes = ["TripAdvisor", "Google Maps", "Booking.com", "Expedia"]

    # =====================================================================
    # FILE 1: web_reviews_sample.csv
    # =====================================================================

    # Positive comment templates (~40%)
    positive_comments = [
        "Excelente servicio, todo perfecto. El personal fue muy amable.",
        "Habitacion limpia y comoda. La vista al mar es espectacular.",
        "Muy buena experiencia, el desayuno buffet es increible.",
        "El hotel supero todas mis expectativas. Altamente recomendado.",
        "Personal atento y profesional. Volvere sin duda.",
        "Las instalaciones son de primera calidad. Piscina hermosa.",
        "Increible relacion calidad-precio. Todo estuvo impecable.",
    ]

    # Neutral comment templates (~30%)
    neutral_comments = [
        "El hotel esta bien para el precio. Nada especial pero cumple.",
        "Ubicacion centrica, aunque la habitacion es algo pequena.",
        "Servicio correcto, sin mas. El wifi funciona a ratos.",
        "Instalaciones aceptables. El restaurante podria mejorar.",
        "Estancia normal, ni buena ni mala. Cumple lo basico.",
        "La habitacion estaba limpia pero la decoracion es anticuada.",
    ]

    # Negative comment templates (~30%)
    negative_comments = [
        "Terrible experiencia, no volveria. El ruido era insoportable.",
        "Pesimo servicio al cliente. Tuve que esperar una hora para el check-in.",
        "La habitacion estaba sucia y olia mal. Decepcionante.",
        "No recomiendo este hotel. La comida del restaurante es mala.",
        "Muy mala experiencia. El aire acondicionado no funcionaba.",
        "El peor hotel en el que me he alojado. Cucarachas en el bano.",
    ]

    n_reviews = 25
    fechas_reviews = _random_dates(n_reviews)

    # Build the reviews with controlled sentiment distribution and inconsistencies
    reviews_data = []
    for i in range(n_reviews):
        fuente = random.choice(fuentes)
        autor = random.choice(nombres)
        fecha = fechas_reviews[i]

        # Determine sentiment bucket
        r = random.random()
        if r < 0.40:
            sentiment = "positive"
        elif r < 0.70:
            sentiment = "neutral"
        else:
            sentiment = "negative"

        # Default: rating matches sentiment
        if sentiment == "positive":
            calificacion = random.randint(4, 5)
            comentario = random.choice(positive_comments)
        elif sentiment == "neutral":
            calificacion = random.randint(3, 4)
            comentario = random.choice(neutral_comments)
        else:
            calificacion = random.randint(1, 2)
            comentario = random.choice(negative_comments)

        reviews_data.append({
            "Fuente": fuente,
            "Autor": autor,
            "Fecha": fecha,
            "Calificacion": calificacion,
            "Comentario": comentario,
        })

    # Inject deliberate inconsistencies (at least 3)
    # Inconsistency 1: High rating but negative comment
    reviews_data[2]["Calificacion"] = 5
    reviews_data[2]["Comentario"] = "Terrible experiencia, no volveria. El ruido era insoportable."

    # Inconsistency 2: High rating but negative comment
    reviews_data[7]["Calificacion"] = 4
    reviews_data[7]["Comentario"] = "Pesimo servicio al cliente. Tuve que esperar una hora para el check-in."

    # Inconsistency 3: Low rating but positive comment
    reviews_data[12]["Calificacion"] = 1
    reviews_data[12]["Comentario"] = "Excelente servicio, todo perfecto. El personal fue muy amable."

    # Inconsistency 4: Low rating but positive comment
    reviews_data[18]["Calificacion"] = 2
    reviews_data[18]["Comentario"] = "El hotel supero todas mis expectativas. Altamente recomendado."

    df_reviews = pd.DataFrame(reviews_data)
    df_reviews.to_csv(web_reviews_path, index=False)

    # =====================================================================
    # FILE 2: internal_surveys_sample.csv
    # =====================================================================

    # Positive survey comment templates
    survey_positive = [
        "Todo estuvo excelente, muy satisfecho con la estancia.",
        "El personal es muy profesional y atento a los detalles.",
        "Superaron mis expectativas. El spa es de primer nivel.",
        "Muy contento con el servicio. La habitacion estaba impecable.",
        "Experiencia maravillosa, sin duda regresare pronto.",
        "El servicio de habitaciones fue rapido y la comida deliciosa.",
        "Fantastico hotel, el mejor en el que me he hospedado.",
    ]

    # Neutral survey comment templates
    survey_neutral = [
        "La estancia fue aceptable. Algunos detalles por mejorar.",
        "Servicio basico pero funcional. La ubicacion es conveniente.",
        "Nada fuera de lo comun. El desayuno podria tener mas variedad.",
        "Regular en general. El estacionamiento es muy pequeno.",
        "Cumple con lo ofrecido, aunque esperaba un poco mas.",
    ]

    # Negative survey comment templates
    survey_negative = [
        "Muy insatisfecho. La limpieza deja mucho que desear.",
        "El servicio fue lento y desorganizado. No volveria.",
        "Decepcionante. La habitacion no corresponde con las fotos.",
        "Pesima atencion en recepcion. Actitud poco profesional.",
        "No cumplieron con lo prometido. El ruido fue constante.",
        "La peor experiencia hotelera que he tenido. Inaceptable.",
    ]

    n_surveys = 25
    fechas_surveys = _random_dates(n_surveys)

    surveys_data = []
    for i in range(n_surveys):
        enc_id = f"ENC-{i + 1:03d}"
        fecha = fechas_surveys[i]

        r = random.random()
        if r < 0.40:
            sentiment = "positive"
        elif r < 0.70:
            sentiment = "neutral"
        else:
            sentiment = "negative"

        if sentiment == "positive":
            nps = random.randint(8, 10)
            csat = random.randint(4, 5)
            llegada = random.randint(4, 5)
            comentario = random.choice(survey_positive)
        elif sentiment == "neutral":
            nps = random.randint(5, 7)
            csat = random.randint(3, 4)
            llegada = random.randint(3, 4)
            comentario = random.choice(survey_neutral)
        else:
            nps = random.randint(0, 4)
            csat = random.randint(1, 2)
            llegada = random.randint(1, 3)
            comentario = random.choice(survey_negative)

        surveys_data.append({
            "ID_Encuesta": enc_id,
            "Fecha": fecha,
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario,
        })

    # Inject deliberate inconsistencies (at least 3)
    # Inconsistency 1: High CSAT but negative comment
    surveys_data[3]["CSAT"] = 5
    surveys_data[3]["Comentario"] = "Muy insatisfecho. La limpieza deja mucho que desear."

    # Inconsistency 2: High CSAT but negative comment
    surveys_data[9]["CSAT"] = 4
    surveys_data[9]["Comentario"] = "El servicio fue lento y desorganizado. No volveria."

    # Inconsistency 3: Low CSAT but positive comment
    surveys_data[15]["CSAT"] = 1
    surveys_data[15]["Comentario"] = "Todo estuvo excelente, muy satisfecho con la estancia."

    # Inconsistency 4: Low CSAT but positive comment
    surveys_data[20]["CSAT"] = 2
    surveys_data[20]["Comentario"] = "Superaron mis expectativas. El spa es de primer nivel."

    df_surveys = pd.DataFrame(surveys_data)
    df_surveys.to_csv(internal_surveys_path, index=False)


if __name__ == "__main__":
    generate_sample_data()
    print("Sample data generated successfully.")
