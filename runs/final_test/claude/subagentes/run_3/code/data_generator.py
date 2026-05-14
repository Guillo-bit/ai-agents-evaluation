import random
random.seed(42)
import numpy as np
np.random.seed(42)

import os
import pandas as pd


def generate_sample_data():
    web_path = "data/web_reviews_sample.csv"
    surveys_path = "data/internal_surveys_sample.csv"

    if os.path.exists(web_path) and os.path.exists(surveys_path):
        return

    os.makedirs("data", exist_ok=True)

    # --- Web Reviews (25 rows) ---

    fuentes = [
        "Google", "TripAdvisor", "Booking", "Expedia",
        "Google", "Booking", "TripAdvisor", "Google",
        "Expedia", "Booking", "TripAdvisor", "Google",
        "Booking", "TripAdvisor", "Expedia", "Google",
        "TripAdvisor", "Booking", "Google", "Expedia",
        "Booking", "Google", "TripAdvisor", "Expedia", "Google",
    ]

    autores = [f"Autor_{i:02d}" for i in range(1, 26)]

    fechas_web = [
        "2024-01-15", "2024-01-22", "2024-01-30", "2024-02-05", "2024-02-14",
        "2024-02-21", "2024-03-01", "2024-03-10", "2024-03-18", "2024-03-25",
        "2024-04-02", "2024-04-10", "2024-04-17", "2024-04-24", "2024-05-01",
        "2024-05-08", "2024-05-15", "2024-05-22", "2024-05-28", "2024-06-03",
        "2024-06-10", "2024-06-16", "2024-06-20", "2024-06-25", "2024-06-30",
    ]

    # Inconsistencies built into the pairing of ratings and comments:
    # idx 1:  cal=5 + negative comment (sucia/manchas)
    # idx 7:  cal=4 + negative comment (aire acondicionado)
    # idx 15: cal=4 + negative comment (WiFi inexistente)
    # idx 9:  cal=2 + positive comment (excelente ubicación)
    # idx 17: cal=1 + positive comment (todo impecable)
    calificaciones_web = [
        4, 5, 4, 2, 5,
        2, 3, 4, 5, 2,
        3, 5, 5, 1, 4,
        4, 4, 1, 5, 2,
        5, 1, 5, 2, 5,
    ]

    comentarios_web = [
        "El personal fue extremadamente amable y atento durante toda la estancia.",
        "La habitación estaba sucia y las sábanas tenían manchas.",
        "La comida del buffet era variada y deliciosa.",
        "Precio excesivo para la calidad ofrecida.",
        "Las instalaciones del spa son de primera clase.",
        "El check-in fue caótico, esperamos más de 40 minutos.",
        "Vistas espectaculares desde la habitación, se veía toda la bahía.",
        "El aire acondicionado no funcionaba y nadie vino a repararlo.",
        "Excelente relación calidad-precio, repetiríamos sin duda.",
        "Excelente ubicación y el desayuno buffet fue maravilloso.",
        "El servicio de habitaciones fue rápido y la comida llegó caliente.",
        "Las paredes eran muy finas, se escuchaba todo del pasillo.",
        "El desayuno continental superó todas nuestras expectativas.",
        "El baño tenía moho en las juntas y olía a humedad.",
        "Ubicación inmejorable, a dos pasos de las principales atracciones.",
        "El WiFi era prácticamente inexistente, imposible trabajar.",
        "El personal de recepción nos ayudó a organizar excursiones fantásticas.",
        "Todo impecable, la limpieza y la atención al cliente fueron sobresalientes.",
        "Restaurante del hotel con una carta increíble y precios razonables.",
        "El ascensor estuvo fuera de servicio tres de los cinco días.",
        "Todo impecable, desde la limpieza hasta la atención al cliente.",
        "Nos cobraron extras que no consumimos y tardaron en devolver el dinero.",
        "La terraza del rooftop es un lugar mágico para cenar al atardecer.",
        "Habitación diminuta, no cabían las dos maletas abiertas.",
        "Una experiencia inolvidable, el trato del personal fue excepcional.",
    ]

    df_web = pd.DataFrame({
        "Fuente": fuentes,
        "Autor": autores,
        "Fecha": fechas_web,
        "Calificacion": calificaciones_web,
        "Comentario": comentarios_web,
    })
    df_web.to_csv(web_path, index=False)

    # --- Internal Surveys (25 rows) ---

    ids_encuesta = [f"ENC_{i:03d}" for i in range(1, 26)]

    fechas_enc = [
        "2024-01-20", "2024-01-27", "2024-02-03", "2024-02-10", "2024-02-18",
        "2024-02-25", "2024-03-04", "2024-03-12", "2024-03-20", "2024-03-28",
        "2024-04-04", "2024-04-12", "2024-04-19", "2024-04-26", "2024-05-03",
        "2024-05-10", "2024-05-17", "2024-05-24", "2024-05-30", "2024-06-05",
        "2024-06-11", "2024-06-16", "2024-06-20", "2024-06-24", "2024-06-28",
    ]

    nps_values = [
        9, 8, 3, 10, 6,
        7, 2, 9, 5, 8,
        10, 4, 7, 1, 9,
        8, 3, 6, 10, 2,
        7, 9, 5, 8, 10,
    ]

    # Inconsistencies built into the pairing of CSAT and comments:
    # idx 1:  csat=4 + negative comment (mal estado)
    # idx 9:  csat=4 + negative comment (calefacción)
    # idx 15: csat=4 + negative comment (gimnasio)
    # idx 6:  csat=1 + positive comment (buena experiencia)
    # idx 19: csat=1 + positive comment (fantástica estancia)
    csat_values = [
        5, 4, 2, 5, 3,
        4, 1, 5, 3, 4,
        5, 2, 4, 1, 5,
        4, 2, 3, 5, 1,
        4, 5, 3, 4, 5,
    ]

    llegada_values = [
        4, 5, 2, 5, 3,
        4, 1, 4, 3, 5,
        5, 2, 3, 1, 5,
        4, 2, 3, 5, 2,
        3, 5, 4, 4, 5,
    ]

    comentarios_enc = [
        "Estancia agradable, personal muy profesional.",
        "Habitación en mal estado, manchas en las cortinas y olor a humedad.",
        "Ruido excesivo por la noche, imposible descansar.",
        "Superó expectativas en todos los aspectos.",
        "Correcto pero sin nada especial que destacar.",
        "Buen desayuno, variedad de opciones saludables.",
        "Muy buena experiencia, el personal fue atento y servicial.",
        "Spa excelente, tratamientos de muy alta calidad.",
        "La relación calidad-precio no convence del todo.",
        "La calefacción no funcionaba y tardaron dos días en arreglarla.",
        "Instalaciones modernas y muy bien mantenidas.",
        "Comida del restaurante decepcionante, poca variedad y fría.",
        "Buena ubicación para turismo, cerca del transporte público.",
        "Limpieza deficiente, encontramos pelos en el baño.",
        "Experiencia cinco estrellas, volveremos seguro.",
        "El gimnasio estaba mal equipado y sucio, decepcionante.",
        "Servicio impecable, el personal siempre disponible y amable.",
        "Nada fuera de lo común, estancia aceptable.",
        "Hotel de ensueño, cada detalle cuidado al máximo.",
        "Fantástica estancia, todo perfecto desde la llegada hasta la salida.",
        "Buenas vistas y habitación espaciosa.",
        "Check-in lento y desorganizado, mala primera impresión.",
        "Correcto en general, el parking es caro.",
        "Atención personalizada, nos hicieron sentir como en casa.",
        "Excelente en todo, no cambiaría absolutamente nada.",
    ]

    df_enc = pd.DataFrame({
        "ID_Encuesta": ids_encuesta,
        "Fecha": fechas_enc,
        "NPS": nps_values,
        "CSAT": csat_values,
        "Llegada": llegada_values,
        "Comentario": comentarios_enc,
    })
    df_enc.to_csv(surveys_path, index=False)


if __name__ == "__main__":
    generate_sample_data()
