"""
Module for generating sample hotel review and survey data for testing.
"""

import os
import random

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

prompt_version = "v1.0"


def generate_sample_data(data_dir="data"):
    """Generate sample hotel review and survey CSV files for testing.

    Creates two CSV files in the specified directory:
      - web_reviews_sample.csv (25 rows of hotel reviews)
      - internal_surveys_sample.csv (25 rows of internal survey data)

    If the files already exist they are NOT overwritten.

    Parameters
    ----------
    data_dir : str
        Directory where the CSV files will be written. Created if it does not
        exist.
    """

    os.makedirs(data_dir, exist_ok=True)

    reviews_path = os.path.join(data_dir, "web_reviews_sample.csv")
    surveys_path = os.path.join(data_dir, "internal_surveys_sample.csv")

    # ------------------------------------------------------------------
    # FILE 1: web_reviews_sample.csv
    # ------------------------------------------------------------------
    if not os.path.exists(reviews_path):
        fuentes = ["TripAdvisor", "Google Maps", "Booking.com", "Expedia"]

        autores = [
            "María García",
            "Carlos López",
            "Ana Martínez",
            "José Rodríguez",
            "Laura Hernández",
            "Pedro Sánchez",
            "Lucía Fernández",
            "Miguel Torres",
            "Carmen Ruiz",
            "David Moreno",
            "Isabel Díaz",
            "Francisco Álvarez",
            "Elena Romero",
            "Javier Navarro",
            "Patricia Domínguez",
            "Roberto Jiménez",
        ]

        # --- Hardcoded comments by category ---

        positive_comments = [
            "Excelente servicio del personal, habitación impecable y desayuno variado.",
            "Una estancia maravillosa. La piscina y el jardín son preciosos, volveremos sin duda.",
            "Muy buena relación calidad-precio. Las vistas al mar desde la terraza son espectaculares.",
            "El personal muy amable y atento, nos ayudaron con todo lo que necesitamos.",
            "Habitación amplia y moderna, la cama era comodísima. Desayuno buffet excelente.",
            "Increíble experiencia. El restaurante del hotel tiene una carta excepcional.",
            "Todo perfecto, desde el check-in hasta el check-out. Muy recomendable.",
            "Las instalaciones están muy bien cuidadas y la ubicación es inmejorable.",
        ]

        negative_comments = [
            "Pésima limpieza, encontramos cucarachas en el baño. Inaceptable.",
            "El aire acondicionado no funcionaba y tardaron dos días en arreglarlo.",
            "Ruido insoportable por las obras del edificio de al lado, imposible descansar.",
            "La comida del restaurante era de muy baja calidad y carísima.",
            "Habitación diminuta y con olor a humedad. Las toallas estaban manchadas.",
            "El personal de recepción fue muy antipático y poco profesional.",
            "Nos cobraron extras que nunca consumimos, tuvimos que reclamar varias veces.",
            "La piscina estaba sucia y fuera de servicio la mitad de nuestra estancia.",
        ]

        neutral_comments = [
            "Hotel correcto para el precio, sin lujos pero cumple su función.",
            "Ubicación céntrica pero la habitación es algo pequeña. Aceptable para una noche.",
            "Ni bien ni mal, un hotel estándar para viajes de negocios.",
            "El desayuno es básico pero suficiente. La habitación estaba limpia.",
            "Relación calidad-precio justa. No destacaría nada en particular.",
            "Correcto para una escapada corta, aunque las instalaciones necesitan renovación.",
        ]

        # Inconsistent: high rating (>= 4) with clearly negative text
        inconsistent_high_rating = [
            ("Horrible experiencia, ruido toda la noche y personal grosero.", 5),
            ("No volvería jamás, la habitación olía fatal y las sábanas estaban sucias.", 4),
            ("Decepcionante en todos los sentidos, comida mala y servicio lento.", 5),
            ("El peor hotel en el que me he alojado, todo estaba roto y descuidado.", 4),
        ]

        # Inconsistent: low rating (<= 2) with clearly positive text
        inconsistent_low_rating = [
            ("Maravillosa estancia, el spa es increíble y la comida deliciosa.", 1),
            ("Excelente trato del personal y habitaciones de lujo, una joya de hotel.", 2),
            ("Todo fantástico, repetiríamos sin pensarlo. El mejor hotel de la zona.", 1),
            ("Servicio impecable, instalaciones de primera y ubicación perfecta.", 2),
        ]

        # Build the 25 rows deterministically
        dates_reviews = pd.date_range("2024-01-01", "2024-12-31", periods=25).strftime("%Y-%m-%d").tolist()
        random.shuffle(dates_reviews)

        rows = []

        # 4 inconsistent high-rating reviews
        for comment, rating in inconsistent_high_rating:
            rows.append({
                "Fuente": random.choice(fuentes),
                "Autor": random.choice(autores),
                "Fecha": dates_reviews.pop(),
                "Calificación": rating,
                "Comentario": comment,
            })

        # 4 inconsistent low-rating reviews
        for comment, rating in inconsistent_low_rating:
            rows.append({
                "Fuente": random.choice(fuentes),
                "Autor": random.choice(autores),
                "Fecha": dates_reviews.pop(),
                "Calificación": rating,
                "Comentario": comment,
            })

        # 8 positive (consistent) reviews
        for i in range(8):
            rows.append({
                "Fuente": random.choice(fuentes),
                "Autor": random.choice(autores),
                "Fecha": dates_reviews.pop(),
                "Calificación": random.choice([4, 5]),
                "Comentario": positive_comments[i],
            })

        # 5 negative (consistent) reviews
        for i in range(5):
            rows.append({
                "Fuente": random.choice(fuentes),
                "Autor": random.choice(autores),
                "Fecha": dates_reviews.pop(),
                "Calificación": random.choice([1, 2]),
                "Comentario": negative_comments[i],
            })

        # 4 neutral (consistent) reviews – fills remaining dates
        for i in range(4):
            rows.append({
                "Fuente": random.choice(fuentes),
                "Autor": random.choice(autores),
                "Fecha": dates_reviews.pop(),
                "Calificación": 3,
                "Comentario": neutral_comments[i],
            })

        df_reviews = pd.DataFrame(rows)
        df_reviews["Fecha"] = pd.to_datetime(df_reviews["Fecha"])
        df_reviews = df_reviews.sort_values("Fecha").reset_index(drop=True)
        df_reviews["Fecha"] = df_reviews["Fecha"].dt.strftime("%Y-%m-%d")
        df_reviews.to_csv(reviews_path, index=False)

    # ------------------------------------------------------------------
    # FILE 2: internal_surveys_sample.csv
    # ------------------------------------------------------------------
    if not os.path.exists(surveys_path):
        survey_comments_positive = [
            "Estancia excelente, el personal fue muy amable y servicial en todo momento.",
            "Muy satisfecho con la limpieza y el confort de la habitación.",
            "El proceso de check-in fue rápido y eficiente, gran primera impresión.",
            "Instalaciones de primera calidad, superó nuestras expectativas.",
            "Desayuno espectacular con opciones para todos los gustos.",
            "El servicio de habitaciones fue rápido y la comida estaba deliciosa.",
            "Nos encantó la decoración y el ambiente tranquilo del hotel.",
            "La atención al cliente es sobresaliente, resolvieron cada consulta al instante.",
        ]

        survey_comments_negative = [
            "La habitación no estaba lista a la hora del check-in, tuvimos que esperar una hora.",
            "El ruido del bar del hotel no nos dejó dormir hasta las 3 de la mañana.",
            "El baño tenía problemas de fontanería que nunca solucionaron.",
            "La calefacción no funcionaba y pasamos mucho frío durante la noche.",
            "El personal de limpieza entró sin llamar a la puerta, muy incómodo.",
            "La conexión wifi era pésima e inestable durante toda la estancia.",
        ]

        survey_comments_neutral = [
            "Hotel funcional para viaje de trabajo, sin nada especial que destacar.",
            "Correcto en general, aunque el parking es algo caro.",
            "Cumple con lo básico, la habitación estaba limpia pero era pequeña.",
            "Aceptable para el precio, aunque esperaba algo más del desayuno.",
        ]

        # Inconsistent surveys: high scores with negative text
        survey_inconsistent_high = [
            {"NPS": 9, "CSAT": 5, "Llegada": 5,
             "Comentario": "Terrible experiencia, no recomendaría este hotel a nadie."},
            {"NPS": 10, "CSAT": 5, "Llegada": 4,
             "Comentario": "Pésimo servicio, la habitación estaba sucia y el personal fue descortés."},
        ]

        # Inconsistent surveys: low scores with positive text
        survey_inconsistent_low = [
            {"NPS": 1, "CSAT": 1, "Llegada": 1,
             "Comentario": "Todo fue perfecto, desde las instalaciones hasta el servicio. Volveremos seguro."},
            {"NPS": 2, "CSAT": 1, "Llegada": 2,
             "Comentario": "Hotel magnífico, la mejor experiencia hotelera que hemos tenido."},
        ]

        dates_surveys = pd.date_range("2024-01-01", "2024-12-31", periods=25).strftime("%Y-%m-%d").tolist()
        random.shuffle(dates_surveys)

        survey_rows = []
        idx = 1

        # 2 inconsistent high-score surveys
        for item in survey_inconsistent_high:
            survey_rows.append({
                "ID_Encuesta": f"ENC-{idx:03d}",
                "Fecha": dates_surveys.pop(),
                "NPS": item["NPS"],
                "CSAT": item["CSAT"],
                "Llegada": item["Llegada"],
                "Comentario": item["Comentario"],
            })
            idx += 1

        # 2 inconsistent low-score surveys
        for item in survey_inconsistent_low:
            survey_rows.append({
                "ID_Encuesta": f"ENC-{idx:03d}",
                "Fecha": dates_surveys.pop(),
                "NPS": item["NPS"],
                "CSAT": item["CSAT"],
                "Llegada": item["Llegada"],
                "Comentario": item["Comentario"],
            })
            idx += 1

        # 8 positive (consistent) surveys
        for i in range(8):
            survey_rows.append({
                "ID_Encuesta": f"ENC-{idx:03d}",
                "Fecha": dates_surveys.pop(),
                "NPS": random.choice([8, 9, 10]),
                "CSAT": random.choice([4, 5]),
                "Llegada": random.choice([4, 5]),
                "Comentario": survey_comments_positive[i],
            })
            idx += 1

        # 6 negative (consistent) surveys
        for i in range(6):
            survey_rows.append({
                "ID_Encuesta": f"ENC-{idx:03d}",
                "Fecha": dates_surveys.pop(),
                "NPS": random.choice([0, 1, 2, 3]),
                "CSAT": random.choice([1, 2]),
                "Llegada": random.choice([1, 2]),
                "Comentario": survey_comments_negative[i],
            })
            idx += 1

        # 5 neutral (consistent) surveys
        for i in range(4):
            survey_rows.append({
                "ID_Encuesta": f"ENC-{idx:03d}",
                "Fecha": dates_surveys.pop(),
                "NPS": random.choice([5, 6, 7]),
                "CSAT": 3,
                "Llegada": 3,
                "Comentario": survey_comments_neutral[i],
            })
            idx += 1

        # 1 more neutral to reach 25 total (2+2+8+6+4 = 22, need 3 more)
        extra_neutral_comments = [
            "Sin quejas importantes, aunque la insonorización podría mejorar.",
            "Experiencia normal, ni buena ni mala. El restaurante es mejorable.",
            "El hotel está bien situado pero las habitaciones necesitan actualización.",
        ]
        for i in range(3):
            survey_rows.append({
                "ID_Encuesta": f"ENC-{idx:03d}",
                "Fecha": dates_surveys.pop(),
                "NPS": random.choice([5, 6, 7]),
                "CSAT": 3,
                "Llegada": 3,
                "Comentario": extra_neutral_comments[i],
            })
            idx += 1

        df_surveys = pd.DataFrame(survey_rows)
        df_surveys["Fecha"] = pd.to_datetime(df_surveys["Fecha"])
        df_surveys = df_surveys.sort_values("Fecha").reset_index(drop=True)
        df_surveys["Fecha"] = df_surveys["Fecha"].dt.strftime("%Y-%m-%d")

        # Reassign IDs after sorting so they match the chronological order
        df_surveys["ID_Encuesta"] = [f"ENC-{i+1:03d}" for i in range(len(df_surveys))]

        df_surveys.to_csv(surveys_path, index=False)


if __name__ == "__main__":
    generate_sample_data()
    print("Sample data generated successfully.")
