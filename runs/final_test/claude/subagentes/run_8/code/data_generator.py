import random
import os
import csv
import datetime

random.seed(42)

DATA_DIR = "data"

AUTHORS = [
    "Maria Garcia",
    "Juan Perez",
    "Carlos Lopez",
    "Ana Martinez",
    "Pedro Sanchez",
    "Laura Fernandez",
    "Miguel Rodriguez",
    "Sofia Hernandez",
    "Diego Torres",
    "Valentina Ruiz",
    "Andres Morales",
    "Camila Diaz",
    "Roberto Jimenez",
    "Isabella Romero",
    "Fernando Castillo",
    "Lucia Navarro",
    "Pablo Mendoza",
]

SOURCES = ["TripAdvisor", "Google Maps", "Booking.com"]

POSITIVE_COMMENTS = [
    "Excelente atencion del personal, muy amables y siempre dispuestos a ayudar en todo momento",
    "Las habitaciones estaban impecables, la limpieza fue sobresaliente durante toda la estadia",
    "El desayuno buffet es espectacular, gran variedad de platos frescos y deliciosos cada manana",
    "La piscina y el spa son de primera categoria, perfectos para relajarse despues de un dia largo",
    "Ubicacion inmejorable, cerca de todo lo turistico y con transporte accesible a pocos metros",
    "El servicio de habitaciones fue rapido y la comida llego caliente y bien presentada",
    "Las instalaciones del hotel son modernas y muy bien mantenidas, se nota la inversion",
    "El personal de recepcion nos ayudo con reservas de restaurantes y tours sin ningun problema",
    "Las vistas desde la habitacion eran impresionantes, un amanecer increible cada dia",
    "Nos encanto la experiencia, desde el check-in hasta el check-out todo fue perfecto y fluido",
    "El restaurante del hotel ofrece platos gourmet a precios razonables, una grata sorpresa",
    "La cama era comodisima y las almohadas de excelente calidad, dormi como nunca antes",
]

NEGATIVE_COMMENTS = [
    "El ruido de la calle era insoportable por las noches, imposible descansar adecuadamente",
    "La habitacion estaba sucia al llegar, habia polvo en los muebles y manchas en las sabanas",
    "El check-in fue lentisimo, esperamos mas de cuarenta minutos para obtener nuestra llave",
    "Demasiado caro para lo que ofrecen, no vale la pena pagar esos precios por este servicio",
    "El aire acondicionado no funcionaba bien y tardaron dos dias en arreglarlo sin disculparse",
    "La comida del restaurante era mediocre y repetitiva, esperabamos mucho mas por el precio",
    "El wifi era extremadamente lento e inestable, imposible trabajar o hacer videollamadas",
    "Las paredes son muy delgadas, se escuchaba todo del cuarto de al lado durante la noche",
    "El bano tenia filtraciones de agua y el personal tardo mucho en responder a nuestra queja",
    "No habia agua caliente por las mananas, tuvimos que ducharnos con agua fria dos veces",
]

NEUTRAL_COMMENTS = [
    "El hotel esta bien en general, aunque algunas areas necesitan renovacion y mantenimiento",
    "La ubicacion es buena pero la habitacion era mas pequena de lo esperado segun las fotos",
    "El desayuno estaba correcto pero sin nada especial, bastante basico para un hotel asi",
    "Buena relacion calidad-precio en temporada baja, en alta temporada no se si lo repetiria",
    "El personal amable pero las instalaciones algo anticuadas, podrian modernizar los banos",
    "Estadia aceptable, cumple con lo basico pero no supera las expectativas de ningun modo",
]

# Inconsistent reviews: high rating with negative text or low rating with positive text
INCONSISTENT_HIGH_RATING_NEGATIVE = [
    (5, "El ruido nocturno era terrible y la limpieza dejaba mucho que desear en la habitacion"),
    (4, "La comida era mala y el servicio muy lento, no recomendaria el restaurante para nada"),
    (5, "Habitacion sucia y personal poco atento, el aire acondicionado estaba descompuesto"),
]

INCONSISTENT_LOW_RATING_POSITIVE = [
    (1, "El personal fue muy amable y las instalaciones estaban en perfecto estado de limpieza"),
    (2, "Excelente desayuno y hermosas vistas al mar, la piscina es de las mejores que he visto"),
]

# Survey-specific comments (more direct/operational tone)
SURVEY_POSITIVE = [
    "Proceso de llegada eficiente, el personal nos guio a la habitacion de forma inmediata",
    "Limpieza diaria impecable, siempre encontramos la habitacion ordenada y con toallas frescas",
    "El servicio de conserjeria resolvio todas nuestras solicitudes en tiempo record sin fallas",
    "Buena senalizacion dentro del hotel, facil orientarse incluso en la primera visita al lugar",
    "Check-out agil y sin complicaciones, la factura estaba lista y sin errores en los cargos",
    "El mantenimiento respondio de inmediato cuando reportamos un problema con la regadera",
    "La gestion de reservas fue clara y eficiente, recibimos confirmacion al instante por correo",
    "El equipo de recepcion manejo nuestra solicitud de cambio de habitacion sin demoras",
    "Todas las amenidades funcionaban correctamente, minibar abastecido y toallas suficientes",
    "Excelente coordinacion del equipo para organizar nuestro traslado al aeropuerto a tiempo",
]

SURVEY_NEGATIVE = [
    "El proceso de check-in fue desorganizado, no encontraban nuestra reserva en el sistema",
    "Solicitamos mantenimiento para el bano y no vinieron en todo el dia, pesimo seguimiento",
    "La facturacion tenia errores y tardaron mucho en corregirla, generando molestia e incomodidad",
    "El estacionamiento estaba lleno y nadie nos aviso al hacer la reserva, muy mala comunicacion",
    "No habia personal en recepcion cuando llegamos a las diez de la noche, esperamos treinta minutos",
    "La limpieza de la habitacion fue insuficiente, encontramos restos de huespedes anteriores",
    "La informacion del sitio web no coincide con la realidad del hotel, fotos muy enganiosas",
    "El sistema de reservas fallo y tuvieron que reubicarnos en una habitacion de menor categoria",
]

SURVEY_NEUTRAL = [
    "El proceso fue estandar, nada fuera de lo comun pero tampoco hubo problemas destacables",
    "Llegada correcta aunque algo de espera, el personal se mostro cordial al atendernos",
    "Todo funciono razonablemente bien, hay detalles menores que podrian mejorar en la gestion",
    "El servicio cumple lo minimo esperado, no hay quejas graves pero tampoco destaca en nada",
]

SURVEY_INCONSISTENT_HIGH_NEGATIVE = [
    (10, 5, 5, "El proceso fue caotico, perdieron mi reserva y la habitacion estaba sin preparar"),
    (9, 5, 5, "Pesimo mantenimiento, el ascensor no funcionaba y las escaleras estaban sucias"),
    (10, 4, 5, "Mala organizacion en la recepcion, nos dieron llaves de una habitacion ya ocupada"),
]

SURVEY_INCONSISTENT_LOW_POSITIVE = [
    (1, 1, 1, "Atencion excepcional del personal, resolvieron todo al instante y con mucha amabilidad"),
    (2, 1, 2, "Instalaciones impecables, todo funcionaba perfectamente y el servicio fue de primera"),
]


def ensure_data_dir():
    """Create the data directory if it does not exist."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)


def _generate_sorted_dates(n, start_str="2024-01-01", end_str="2024-06-30"):
    """Generate n sorted random dates between start and end (inclusive)."""
    start = datetime.datetime.strptime(start_str, "%Y-%m-%d").date()
    end = datetime.datetime.strptime(end_str, "%Y-%m-%d").date()
    delta_days = (end - start).days
    dates = sorted(start + datetime.timedelta(days=random.randint(0, delta_days)) for _ in range(n))
    return [d.strftime("%Y-%m-%d") for d in dates]


def generate_web_reviews(filepath="data/web_reviews_sample.csv"):
    """Generate 25 sample web review rows and write them to a CSV file.

    If the file already exists, this function returns without overwriting it.
    """
    if os.path.exists(filepath):
        return

    rows = []

    # 10 positive reviews with ratings 4-5
    for i in range(10):
        rows.append({
            "rating": random.choice([4, 5]),
            "comment": POSITIVE_COMMENTS[i],
            "category": "positive",
        })

    # 8 negative reviews with ratings 1-2
    for i in range(8):
        rows.append({
            "rating": random.choice([1, 2]),
            "comment": NEGATIVE_COMMENTS[i],
            "category": "negative",
        })

    # 4 neutral reviews with rating 3
    for i in range(4):
        rows.append({
            "rating": 3,
            "comment": NEUTRAL_COMMENTS[i],
            "category": "neutral",
        })

    # 3 inconsistent reviews (high rating + negative text or low rating + positive text)
    for rating, comment in INCONSISTENT_HIGH_RATING_NEGATIVE:
        rows.append({
            "rating": rating,
            "comment": comment,
            "category": "inconsistent",
        })

    # We now have 10 + 8 + 4 + 3 = 25 rows

    # Generate sorted dates
    dates = _generate_sorted_dates(25)

    # Shuffle rows before assigning dates so dates stay sorted while content is mixed
    random.shuffle(rows)

    # Build final rows sorted by date
    final_rows = []
    for idx, row in enumerate(rows):
        final_rows.append({
            "Fuente": random.choice(SOURCES),
            "Autor": random.choice(AUTHORS),
            "Fecha": dates[idx],
            "Calificacion": row["rating"],
            "Comentario": row["comment"],
        })

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Fuente", "Autor", "Fecha", "Calificacion", "Comentario"])
        writer.writeheader()
        writer.writerows(final_rows)


def generate_internal_surveys(filepath="data/internal_surveys_sample.csv"):
    """Generate 25 sample internal survey rows and write them to a CSV file.

    If the file already exists, this function returns without overwriting it.
    """
    if os.path.exists(filepath):
        return

    rows = []

    # 10 positive surveys
    for i in range(10):
        nps = random.randint(8, 10)
        csat = random.choice([4, 5])
        llegada = random.choice([4, 5])
        rows.append({
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": SURVEY_POSITIVE[i],
            "category": "positive",
        })

    # 7 negative surveys
    for i in range(7):
        nps = random.randint(0, 4)
        csat = random.choice([1, 2])
        llegada = random.choice([1, 2])
        rows.append({
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": SURVEY_NEGATIVE[i],
            "category": "negative",
        })

    # 3 neutral surveys
    for i in range(3):
        nps = random.randint(5, 7)
        csat = 3
        llegada = 3
        rows.append({
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": SURVEY_NEUTRAL[i],
            "category": "neutral",
        })

    # 3 inconsistent (high scores + negative text)
    for nps, csat, llegada, comment in SURVEY_INCONSISTENT_HIGH_NEGATIVE:
        rows.append({
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comment,
            "category": "inconsistent",
        })

    # 2 inconsistent (low scores + positive text)
    for nps, csat, llegada, comment in SURVEY_INCONSISTENT_LOW_POSITIVE:
        rows.append({
            "NPS": nps,
            "CSAT": csat,
            "Llegada": llegada,
            "Comentario": comment,
            "category": "inconsistent",
        })

    # Total: 10 + 7 + 3 + 3 + 2 = 25 rows

    # Generate sorted dates
    dates = _generate_sorted_dates(25)

    # Shuffle rows before assigning dates
    random.shuffle(rows)

    # Build final rows
    final_rows = []
    for idx, row in enumerate(rows):
        final_rows.append({
            "ID_Encuesta": f"ENC-{idx + 1:03d}",
            "Fecha": dates[idx],
            "NPS": row["NPS"],
            "CSAT": row["CSAT"],
            "Llegada": row["Llegada"],
            "Comentario": row["Comentario"],
        })

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ID_Encuesta", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"])
        writer.writeheader()
        writer.writerows(final_rows)


def ensure_sample_data():
    """Create the data directory and generate all sample data files."""
    ensure_data_dir()
    generate_web_reviews()
    generate_internal_surveys()


if __name__ == "__main__":
    ensure_sample_data()
    print("Sample data generated successfully.")
