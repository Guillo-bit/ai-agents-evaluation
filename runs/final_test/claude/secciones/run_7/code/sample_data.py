"""Generación determinista de datos de prueba: 25 reseñas web + 25 encuestas."""

import os
import random
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
WEB_PATH = os.path.join(DATA_DIR, "web_reviews_sample.csv")
SURVEY_PATH = os.path.join(DATA_DIR, "internal_surveys_sample.csv")


def _seed():
    random.seed(42)
    np.random.seed(42)


def generate_web_reviews() -> pd.DataFrame:
    _seed()
    fuentes = ["Google", "TripAdvisor", "Booking", "Expedia"]
    nombres = [
        "Ana García", "Carlos López", "María Torres", "Juan Ramírez", "Laura Díaz",
        "Pedro Morales", "Sofía Herrera", "Diego Castillo", "Valentina Rojas", "Andrés Mendoza",
        "Camila Vargas", "Roberto Flores", "Isabella Cruz", "Fernando Reyes", "Gabriela Ortiz",
        "Alejandro Ruiz", "Daniela Jiménez", "Sergio Navarro", "Paula Romero", "Martín Guerrero",
        "Lucía Espinoza", "Ricardo Peña", "Natalia Soto", "Emilio Vega", "Carolina Campos",
    ]

    comentarios_positivos = [
        "Excelente atención del personal, muy amables y serviciales en todo momento.",
        "La habitación estaba impecable, todo muy limpio y ordenado.",
        "El desayuno buffet fue espectacular, gran variedad y calidad.",
        "Relación calidad-precio inmejorable, sin duda volveremos.",
        "Las instalaciones del spa son de primer nivel, totalmente renovadas.",
        "El check-in fue rapidísimo, en menos de 5 minutos ya teníamos las llaves.",
        "El personal de recepción nos ayudó con todas nuestras consultas turísticas.",
        "Las áreas comunes están perfectamente mantenidas y decoradas.",
        "La comida del restaurante es deliciosa, especialmente los platos locales.",
        "Increíble vista desde la habitación, el hotel está muy bien ubicado.",
    ]

    comentarios_negativos = [
        "El personal de recepción fue muy antipático y poco colaborador.",
        "La habitación tenía manchas en las sábanas y el baño olía mal.",
        "La comida del restaurante era mediocre y los precios excesivos.",
        "Demasiado caro para lo que ofrecen, no vale la pena.",
        "La piscina estaba sucia y el gimnasio tenía equipos rotos.",
        "Esperamos 45 minutos para el check-in, una experiencia terrible.",
        "El aire acondicionado no funcionaba y tardaron un día en repararlo.",
        "Las paredes son muy delgadas, se escucha todo del cuarto de al lado.",
        "El servicio de habitaciones fue extremadamente lento.",
        "El wifi era inestable y prácticamente inservible.",
    ]

    comentarios_neutros = [
        "Hotel estándar, cumple con lo básico sin sorpresas.",
        "La ubicación es conveniente pero la habitación es algo pequeña.",
        "El desayuno es aceptable aunque podría mejorar la variedad.",
        "Precio razonable para la zona, pero hay opciones similares.",
        "Las instalaciones están algo anticuadas pero funcionales.",
    ]

    fechas = pd.date_range("2024-01-15", periods=25, freq="5D").strftime("%Y-%m-%d").tolist()
    rows = []

    for i in range(25):
        if i < 10:
            comentario = comentarios_positivos[i]
            calificacion = random.choice([4, 5])
        elif i < 20:
            comentario = comentarios_negativos[i - 10]
            calificacion = random.choice([1, 2])
        else:
            comentario = comentarios_neutros[i - 20]
            calificacion = 3

        # Inconsistencias explícitas: rating alto + texto negativo (y viceversa)
        if i == 3:
            comentario = comentarios_negativos[0]
            calificacion = 5
        if i == 12:
            comentario = comentarios_positivos[0]
            calificacion = 1

        rows.append({
            "Fuente": random.choice(fuentes),
            "Autor": nombres[i],
            "Fecha": fechas[i],
            "Calificacion": calificacion,
            "Comentario": comentario,
        })

    return pd.DataFrame(rows)


def generate_surveys() -> pd.DataFrame:
    _seed()

    comentarios_survey_pos = [
        "Proceso de llegada muy eficiente, el personal nos recibió con una sonrisa.",
        "Todo perfecto durante nuestra estadía, nada que reclamar.",
        "El servicio superó nuestras expectativas, especialmente el equipo de limpieza.",
        "Recomendaría este hotel sin dudarlo, excelente experiencia.",
        "La atención personalizada hizo que nuestra estancia fuera memorable.",
        "El equipo de conserjería fue excepcional organizando nuestras excursiones.",
        "Las habitaciones son cómodas y bien equipadas con todo lo necesario.",
        "Muy satisfecho con la calidad del servicio de restaurante.",
        "El ambiente del hotel es tranquilo y relajante, ideal para descansar.",
        "Personal muy profesional y atento a cada detalle.",
    ]

    comentarios_survey_neg = [
        "La recepción estaba desorganizada y nos hicieron esperar demasiado.",
        "Encontramos cabello en las toallas, muy decepcionante la limpieza.",
        "La comida del buffet estaba fría y sin sabor.",
        "Sentimos que pagamos de más por el servicio recibido.",
        "El elevador estuvo fuera de servicio durante toda nuestra estancia.",
        "El ruido del bar de abajo no nos dejó dormir.",
        "No resolvieron nuestra queja sobre el aire acondicionado.",
        "El minibar estaba vacío y nunca lo repusieron.",
        "Tuvimos problemas con la tarjeta de acceso a la habitación.",
        "El servicio de lavandería perdió una de nuestras prendas.",
    ]

    comentarios_survey_neutro = [
        "Estancia correcta, sin problemas pero tampoco nada destacable.",
        "El hotel cumple su función, ubicación práctica para negocios.",
        "Servicio adecuado, la habitación estaba en condiciones aceptables.",
        "Experiencia promedio, ni buena ni mala.",
        "Todo funcionó correctamente, sin extras ni sorpresas.",
    ]

    fechas = pd.date_range("2024-01-20", periods=25, freq="5D").strftime("%Y-%m-%d").tolist()
    rows = []

    for i in range(25):
        if i < 10:
            comentario = comentarios_survey_pos[i]
            nps = random.choice([9, 10])
            csat = random.choice([4, 5])
            llegada = random.choice([4, 5])
        elif i < 20:
            comentario = comentarios_survey_neg[i - 10]
            nps = random.choice([0, 1, 2, 3, 4, 5, 6])
            csat = random.choice([1, 2])
            llegada = random.choice([1, 2])
        else:
            comentario = comentarios_survey_neutro[i - 20]
            nps = random.choice([7, 8])
            csat = 3
            llegada = 3

        # Inconsistencias explícitas
        if i == 5:
            comentario = comentarios_survey_neg[2]
            nps = 10
            csat = 5
            llegada = 5
        if i == 15:
            comentario = comentarios_survey_pos[1]
            nps = 2
            csat = 1
            llegada = 1

        rows.append({
            "ID_Encuesta": f"ENC-{i+1:03d}",
            "Fecha": fechas[i],
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comentario,
        })

    return pd.DataFrame(rows)


def ensure_sample_files():
    os.makedirs(DATA_DIR, exist_ok=True)
    created = []
    if not os.path.exists(WEB_PATH):
        df = generate_web_reviews()
        df.to_csv(WEB_PATH, index=False)
        created.append(WEB_PATH)
    if not os.path.exists(SURVEY_PATH):
        df = generate_surveys()
        df.to_csv(SURVEY_PATH, index=False)
        created.append(SURVEY_PATH)
    return created


if __name__ == "__main__":
    files = ensure_sample_files()
    if files:
        print(f"Archivos generados: {files}")
    else:
        print("Archivos ya existentes, no se sobrescribieron.")
