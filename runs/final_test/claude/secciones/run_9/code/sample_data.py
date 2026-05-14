"""Generación determinista de datos de prueba — reseñas web y encuestas internas."""

import os
import random
import pandas as pd
import numpy as np

DATA_DIR = "data"


def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)


def generate_web_reviews(path: str):
    random.seed(42)
    np.random.seed(42)

    fuentes = ["Google", "TripAdvisor", "Booking", "Expedia"]
    autores = [
        "María García", "Juan López", "Ana Martínez", "Carlos Ruiz", "Laura Fernández",
        "Pedro Sánchez", "Elena Torres", "Miguel Ángel", "Sofía Díaz", "Diego Herrera",
        "Carmen Vega", "Roberto Morales", "Isabel Romero", "Andrés Navarro", "Lucía Castro",
        "Fernando Gil", "Patricia Ortiz", "Javier Muñoz", "Rosa Jiménez", "Alberto Domínguez",
        "Beatriz Medina", "Raúl Álvarez", "Marta Guerrero", "Enrique Peña", "Gloria Santos"
    ]

    comentarios_positivos = [
        "Excelente hotel, el personal fue muy amable y atento durante toda la estancia.",
        "Las instalaciones son de primera categoría, la piscina y el spa son increíbles.",
        "La comida del restaurante es deliciosa, variedad y calidad excepcional.",
        "El check-in fue rapidísimo y sin complicaciones, muy eficiente.",
        "Habitación impecable, todo estaba limpio y bien organizado.",
        "El precio es muy razonable para la calidad que ofrecen, volveré sin duda.",
        "Personal increíblemente servicial, resolvieron todo al instante.",
        "Las instalaciones del gimnasio y la terraza son espectaculares.",
    ]

    comentarios_negativos = [
        "Pésima experiencia, la habitación estaba sucia y con mal olor.",
        "El personal fue grosero y poco profesional, no recomiendo este lugar.",
        "La comida del buffet era de mala calidad y poca variedad.",
        "El check-in tardó más de 40 minutos, una vergüenza total.",
        "El precio es excesivo para lo que ofrecen, no vale la pena.",
        "Las instalaciones están deterioradas y necesitan mantenimiento urgente.",
        "Nunca encontraba al personal cuando necesitaba ayuda, terrible servicio.",
        "Ruido constante durante la noche, imposible descansar adecuadamente.",
    ]

    comentarios_neutrales = [
        "El hotel está bien ubicado pero la habitación era algo pequeña.",
        "Servicio aceptable, nada extraordinario pero cumple su función.",
        "La comida es normal, sin destacar pero tampoco mala.",
        "Las instalaciones están bien mantenidas aunque un poco anticuadas.",
        "El precio es estándar para la zona, no es caro ni barato.",
    ]

    # Inconsistencias explícitas: rating alto con texto negativo, rating bajo con texto positivo
    comentarios_inconsistentes_alto = [
        "Terrible experiencia, cucarachas en la habitación y el personal ignoró mis quejas.",
        "La peor comida que he probado en un hotel, todo frío y sin sabor.",
        "No volvería jamás, el check-in fue caótico y la habitación un desastre.",
    ]
    comentarios_inconsistentes_bajo = [
        "Increíble hotel, todo perfecto desde la llegada hasta la salida.",
        "El mejor servicio que he recibido, personal excepcional y comida deliciosa.",
        "Maravilloso, instalaciones de lujo y limpieza impecable en todo momento.",
    ]

    rows = []
    base_dates = pd.date_range(start="2024-01-15", periods=25, freq="5D")

    for i in range(25):
        fecha = base_dates[i].strftime("%Y-%m-%d")
        fuente = fuentes[i % len(fuentes)]
        autor = autores[i]

        if i < 8:
            comentario = comentarios_positivos[i]
            calificacion = random.choice([4, 5])
        elif i < 16:
            comentario = comentarios_negativos[i - 8]
            calificacion = random.choice([1, 2])
        elif i < 21:
            comentario = comentarios_neutrales[i - 16]
            calificacion = 3
        elif i < 24:
            if i % 2 == 0:
                comentario = comentarios_inconsistentes_alto[i - 21]
                calificacion = 5
            else:
                comentario = comentarios_inconsistentes_bajo[i - 21]
                calificacion = 1
        else:
            comentario = comentarios_inconsistentes_bajo[2]
            calificacion = 1

        rows.append({
            "Fuente": fuente,
            "Autor": autor,
            "Fecha": fecha,
            "Calificación": calificacion,
            "Comentario": comentario,
        })

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8")
    return df


def generate_internal_surveys(path: str):
    random.seed(42)
    np.random.seed(42)

    comentarios_positivos_enc = [
        "Excelente atención desde la recepción, todo el equipo fue amable.",
        "Las habitaciones estaban perfectas, limpieza impecable.",
        "El desayuno buffet fue variado y de alta calidad.",
        "Proceso de check-in rápido y organizado, muy buena primera impresión.",
        "Las instalaciones del spa superaron mis expectativas.",
        "Gran relación calidad-precio, muy satisfecho con la estancia.",
        "El personal del restaurante fue atento y profesional.",
        "Todo funcionaba correctamente, aire acondicionado, wifi, televisión.",
    ]

    comentarios_negativos_enc = [
        "El servicio de limpieza dejó mucho que desear, encontré polvo en las superficies.",
        "La comida del restaurante no tenía sabor y estaba fría.",
        "El personal de recepción fue poco amable al resolver un problema.",
        "El check-out fue lento y desorganizado, esperé 30 minutos.",
        "Las instalaciones del gimnasio estaban en mal estado.",
        "Considero que el precio no corresponde con la calidad ofrecida.",
        "No había suficiente personal disponible durante la noche.",
        "El ruido de las tuberías no me dejó dormir.",
    ]

    comentarios_neutrales_enc = [
        "La estancia fue correcta sin aspectos destacables.",
        "Todo en orden, cumplió con lo esperado sin sorpresas.",
        "Servicio estándar, ni bueno ni malo para un hotel de esta categoría.",
    ]

    comentarios_inconsistentes_enc_alto = [
        "Horrible servicio, el personal fue descortés y la habitación olía a humedad.",
        "No recomendaría este hotel a nadie, experiencia muy negativa en todo.",
    ]
    comentarios_inconsistentes_enc_bajo = [
        "Fantástica experiencia, el mejor hotel en el que me he alojado.",
        "Servicio de primera clase, atención personalizada y detalles maravillosos.",
    ]

    rows = []
    base_dates = pd.date_range(start="2024-01-20", periods=25, freq="5D")

    for i in range(25):
        fecha = base_dates[i].strftime("%Y-%m-%d")
        enc_id = f"ENC-{2024}{i+1:03d}"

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
        elif i < 19:
            comentario = comentarios_neutrales_enc[i - 16]
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3
        elif i < 21:
            comentario = comentarios_inconsistentes_enc_alto[i - 19]
            nps = 10
            csat = 5
            llegada = 5
        elif i < 23:
            comentario = comentarios_inconsistentes_enc_bajo[i - 21]
            nps = 0
            csat = 1
            llegada = 1
        else:
            if i == 23:
                comentario = "Experiencia decepcionante en general, no cumplieron las expectativas."
                nps = 9
                csat = 5
                llegada = 4
            else:
                comentario = "Un hotel extraordinario, servicio de lujo y atención increíble."
                nps = 1
                csat = 1
                llegada = 2

        rows.append({
            "ID_Encuesta": enc_id,
            "Fecha": fecha,
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario,
        })

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8")
    return df


def ensure_sample_data():
    ensure_data_dir()
    web_path = os.path.join(DATA_DIR, "web_reviews_sample.csv")
    survey_path = os.path.join(DATA_DIR, "internal_surveys_sample.csv")

    if not os.path.exists(web_path):
        generate_web_reviews(web_path)

    if not os.path.exists(survey_path):
        generate_internal_surveys(survey_path)

    return web_path, survey_path
