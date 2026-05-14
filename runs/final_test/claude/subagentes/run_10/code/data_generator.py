"""
Generates sample hotel review and survey data for testing.
Uses random.seed(42) for deterministic output.
"""

import os
import random
from datetime import datetime, timedelta

import pandas as pd

random.seed(42)


def generate_sample_data():
    """Generate web reviews and internal survey CSV files.

    If both files already exist, returns early without overwriting.
    Creates the data/ directory if it does not exist.
    """
    reviews_path = "data/web_reviews_sample.csv"
    surveys_path = "data/internal_surveys_sample.csv"

    # If both files already exist, do nothing
    if os.path.exists(reviews_path) and os.path.exists(surveys_path):
        return

    os.makedirs("data", exist_ok=True)

    # ------------------------------------------------------------------
    # Date generation helper: 25 dates spread across 2024-01-01 to
    # 2024-06-30, then sorted ascending.
    # ------------------------------------------------------------------
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 6, 30)
    total_days = (end_date - start_date).days

    def _sorted_dates(n=25):
        dates = [start_date + timedelta(days=random.randint(0, total_days)) for _ in range(n)]
        dates.sort()
        return [d.strftime("%Y-%m-%d") for d in dates]

    # ------------------------------------------------------------------
    # Web Reviews
    # ------------------------------------------------------------------
    fuentes = ["TripAdvisor", "Google Maps", "Booking.com", "Expedia"]

    # 25 unique comments with sentiment labels
    # "pos" = positive, "neg" = negative, "neu" = neutral
    review_pool = [
        ("Excelente servicio del personal, muy amables y atentos.", "pos"),
        ("Las habitaciones estaban impecables, todo muy limpio.", "pos"),
        ("La comida del restaurante es espectacular, variada y deliciosa.", "pos"),
        ("Muy buena ubicacion, cerca de todo lo importante de la ciudad.", "pos"),
        ("El desayuno buffet es increible, gran variedad y calidad.", "pos"),
        ("La piscina y el spa son de primera clase, muy relajante.", "pos"),
        ("El personal de recepcion fue muy eficiente y cordial.", "pos"),
        ("Las vistas desde la habitacion son impresionantes.", "pos"),
        ("Relacion calidad-precio inmejorable, volveria sin dudarlo.", "pos"),
        ("El servicio de habitaciones fue rapido y la comida exquisita.", "pos"),
        ("El personal fue muy grosero y descortes.", "neg"),
        ("La habitacion estaba sucia y con mal olor.", "neg"),
        ("La comida era terrible, sin sabor y fria.", "neg"),
        ("El aire acondicionado no funcionaba y nadie vino a repararlo.", "neg"),
        ("Demasiado ruido por la noche, imposible descansar.", "neg"),
        ("El bano tenia filtraciones y estaba en mal estado.", "neg"),
        ("El precio es demasiado alto para lo que ofrecen.", "neg"),
        ("El wifi no funcionaba y el personal no supo solucionarlo.", "neg"),
        ("El hotel esta bien ubicado, nada especial.", "neu"),
        ("La estadia fue normal, sin sorpresas.", "neu"),
        ("El hotel cumple con lo basico, ni mas ni menos.", "neu"),
        ("La decoracion es algo anticuada pero la cama era comoda.", "neu"),
        ("El check-in fue lento pero la habitacion estaba bien.", "neu"),
        ("El desayuno es aceptable, podria mejorar la variedad.", "neu"),
        ("Buena ubicacion pero las instalaciones necesitan renovacion.", "neu"),
    ]

    review_dates = _sorted_dates(25)
    autores = [f"Usuario_{i:02d}" for i in range(1, 26)]

    # Shuffle pool deterministically to assign rows
    indices = list(range(25))
    random.shuffle(indices)

    # Build base ratings aligned with sentiment
    comentarios = []
    calificaciones = []
    for idx in indices:
        comment, sentiment = review_pool[idx]
        comentarios.append(comment)
        if sentiment == "pos":
            calificaciones.append(random.choice([4, 5]))
        elif sentiment == "neg":
            calificaciones.append(random.choice([1, 2]))
        else:
            calificaciones.append(random.choice([3, 3, 4]))

    # Inject explicit inconsistencies (at least 4)
    # High rating + negative comment
    # Find negative-comment rows and force high ratings
    neg_indices = [i for i, (c, s) in enumerate(
        [(comentarios[j], review_pool[indices[j]][1]) for j in range(25)]
    ) if s == "neg"]
    pos_indices = [i for i, (c, s) in enumerate(
        [(comentarios[j], review_pool[indices[j]][1]) for j in range(25)]
    ) if s == "pos"]

    # High rating with clearly negative comment (2 inconsistencies)
    if len(neg_indices) >= 2:
        calificaciones[neg_indices[0]] = 5
        calificaciones[neg_indices[1]] = 4

    # Low rating with clearly positive comment (2 inconsistencies)
    if len(pos_indices) >= 2:
        calificaciones[pos_indices[0]] = 1
        calificaciones[pos_indices[1]] = 2

    reviews_df = pd.DataFrame({
        "Fuente": [random.choice(fuentes) for _ in range(25)],
        "Autor": autores,
        "Fecha": review_dates,
        "Calificacion": calificaciones,
        "Comentario": comentarios,
    })

    reviews_df.to_csv(reviews_path, index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # Internal Surveys
    # ------------------------------------------------------------------
    survey_comments = [
        ("Todo perfecto, el servicio fue excepcional en cada detalle.", "pos"),
        ("El personal fue muy atento y resolvio todas nuestras solicitudes.", "pos"),
        ("Las instalaciones estan en excelente estado, muy modernas.", "pos"),
        ("Me encanto la experiencia, superaron mis expectativas.", "pos"),
        ("El proceso de check-in fue rapido y sin complicaciones.", "pos"),
        ("La limpieza del hotel es impecable, se nota el cuidado.", "pos"),
        ("El restaurante del hotel tiene una carta deliciosa.", "pos"),
        ("Muy mala experiencia, no volveria jamas.", "neg"),
        ("El personal parecia desinteresado y poco profesional.", "neg"),
        ("Las instalaciones necesitan mantenimiento urgente.", "neg"),
        ("La habitacion no correspondia a lo que reservamos.", "neg"),
        ("El ruido de las obras cercanas arruino nuestra estancia.", "neg"),
        ("Esperaba mucho mas por el precio que pagamos.", "neg"),
        ("La experiencia fue aceptable, nada fuera de lo comun.", "neu"),
        ("El hotel cumple su funcion, esta bien para una noche.", "neu"),
        ("Servicio correcto, sin destacar en nada particular.", "neu"),
        ("La ubicacion es conveniente pero el hotel es basico.", "neu"),
        ("Algunas cosas bien y otras mejorables, experiencia mixta.", "neu"),
        ("El desayuno es sencillo pero suficiente.", "neu"),
        ("La habitacion era pequena pero limpia y ordenada.", "neu"),
        ("Buena atencion en recepcion, el resto del servicio regular.", "neu"),
        ("El gimnasio estaba bien equipado, el resto del hotel normal.", "neu"),
        ("No tuvimos problemas graves, pero tampoco fue memorable.", "neu"),
        ("La piscina estaba limpia, las habitaciones algo antiguas.", "neu"),
        ("Experiencia estandar, acorde a lo esperado por el precio.", "neu"),
    ]

    survey_dates = _sorted_dates(25)

    s_indices = list(range(25))
    random.shuffle(s_indices)

    survey_comentarios = []
    nps_values = []
    csat_values = []
    llegada_values = []

    for idx in s_indices:
        comment, sentiment = survey_comments[idx]
        survey_comentarios.append(comment)
        if sentiment == "pos":
            nps_values.append(random.randint(8, 10))
            csat_values.append(random.choice([4, 5]))
            llegada_values.append(random.choice([4, 5]))
        elif sentiment == "neg":
            nps_values.append(random.randint(0, 4))
            csat_values.append(random.choice([1, 2]))
            llegada_values.append(random.choice([1, 2, 3]))
        else:
            nps_values.append(random.randint(5, 7))
            csat_values.append(random.choice([3, 3, 4]))
            llegada_values.append(random.choice([3, 4]))

    # Inject inconsistencies (at least 4)
    s_neg_indices = [i for i, (c, s) in enumerate(
        [(survey_comentarios[j], survey_comments[s_indices[j]][1]) for j in range(25)]
    ) if s == "neg"]
    s_pos_indices = [i for i, (c, s) in enumerate(
        [(survey_comentarios[j], survey_comments[s_indices[j]][1]) for j in range(25)]
    ) if s == "pos"]

    # High CSAT with negative text (2 inconsistencies)
    if len(s_neg_indices) >= 2:
        csat_values[s_neg_indices[0]] = 5
        nps_values[s_neg_indices[0]] = 9
        csat_values[s_neg_indices[1]] = 4
        nps_values[s_neg_indices[1]] = 8

    # Low CSAT with positive text (2 inconsistencies)
    if len(s_pos_indices) >= 2:
        csat_values[s_pos_indices[0]] = 1
        nps_values[s_pos_indices[0]] = 2
        csat_values[s_pos_indices[1]] = 2
        nps_values[s_pos_indices[1]] = 3

    surveys_df = pd.DataFrame({
        "ID_Encuesta": [f"ENC_{i:03d}" for i in range(1, 26)],
        "Fecha": survey_dates,
        "NPS": nps_values,
        "CSAT": csat_values,
        "Llegada": llegada_values,
        "Comentario": survey_comentarios,
    })

    surveys_df.to_csv(surveys_path, index=False, encoding="utf-8")


if __name__ == "__main__":
    generate_sample_data()
    print("Sample data generated successfully.")
