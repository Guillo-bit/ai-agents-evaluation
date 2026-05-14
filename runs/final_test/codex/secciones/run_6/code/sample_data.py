from pathlib import Path

import pandas as pd

from config import SURVEY_SAMPLE_PATH, WEB_SAMPLE_PATH, initialize_environment


def _build_web_reviews() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=25, freq="D")
    sources = ["Booking", "Google", "TripAdvisor", "Expedia", "Hotels.com"]

    comments = [
        "Excelente atención del staff, muy atentos en todo momento.",
        "Habitación limpia y cómoda, volvería sin dudar.",
        "Buen desayuno, aunque la variedad podría mejorar.",
        "La ubicación es práctica para viajes de trabajo.",
        "El check-in fue rápido y sin complicaciones.",
        "Pésima experiencia, ruido toda la noche y mala limpieza.",
        "Instalaciones modernas y piscina muy cuidada.",
        "Precio algo elevado para lo que ofrece.",
        "Personal amable, pero la comida tardó demasiado.",
        "Todo correcto, sin destacar algo especial.",
        "Servicio impecable, superó mis expectativas.",
        "La habitación olía mal y el baño estaba sucio.",
        "Me encantó el desayuno y la atención del restaurante.",
        "Proceso de salida lento, se formó una fila larga.",
        "Buena relación calidad-precio.",
        "La cama fue incómoda y casi no pude dormir.",
        "Muy buena experiencia en general.",
        "El personal de recepción resolvió todo rápido.",
        "Nada grave, pero faltan detalles de mantenimiento.",
        "Hotel limpio y silencioso, ideal para descansar.",
        "Terrible servicio en recepción, muy poco amables.",
        "El gimnasio y áreas comunes están excelentes.",
        "Llegué cansado y el check-in fue un caos.",
        "Atención cálida y profesional en todo momento.",
        "Habitación correcta, pero el internet fue inestable.",
    ]

    ratings = [5, 5, 4, 4, 5, 5, 5, 3, 3, 3, 5, 1, 5, 2, 4, 2, 5, 4, 3, 5, 1, 5, 2, 5, 3]

    records = []
    for idx in range(25):
        records.append(
            {
                "Fuente": sources[idx % len(sources)],
                "Autor": f"Cliente_{idx + 1:02d}",
                "Fecha": dates[idx].strftime("%Y-%m-%d"),
                "Calificación": ratings[idx],
                "Comentario": comments[idx],
            }
        )
    return pd.DataFrame(records)


def _build_internal_surveys() -> pd.DataFrame:
    dates = pd.date_range("2025-01-03", periods=25, freq="D")

    comments = [
        "Recepción muy eficiente, me sentí bien atendido.",
        "Habitación limpia, pero el ruido del pasillo molestó.",
        "El desayuno fue excelente y variado.",
        "Buena llegada, proceso rápido.",
        "No recomendaría el hotel por la mala limpieza.",
        "Todo excelente, volvería pronto.",
        "Precio alto para lo ofrecido.",
        "Buena atención del staff durante toda la estancia.",
        "Check-out lento y poco organizado.",
        "Satisfecho con la experiencia general.",
        "Muy mala comida, sin sabor y fría.",
        "Instalaciones renovadas y cómodas.",
        "Problemas con el aire acondicionado.",
        "Gran experiencia de inicio a fin.",
        "Servicio regular, esperaba más.",
        "Agradezco la atención personalizada del equipo.",
        "La llegada fue confusa y tardada.",
        "Todo estuvo bien, sin contratiempos.",
        "No me gustó la limpieza del baño.",
        "Muy buena relación entre precio y calidad.",
        "Atención excelente, pero la habitación fue ruidosa.",
        "El equipo resolvió rápido un problema con la reserva.",
        "Experiencia negativa en restaurante.",
        "Muy conforme con el trato recibido.",
        "Sin sorpresas, servicio correcto.",
    ]

    nps_values = [10, 8, 9, 9, 2, 10, 5, 9, 4, 8, 3, 9, 4, 10, 7, 10, 3, 8, 2, 9, 8, 9, 2, 10, 7]
    csat_values = [5, 4, 5, 4, 1, 5, 2, 5, 2, 4, 1, 5, 2, 5, 3, 5, 2, 4, 1, 5, 4, 5, 1, 5, 3]
    arrival_values = [5, 4, 5, 5, 2, 5, 3, 4, 2, 4, 2, 5, 2, 5, 3, 5, 2, 4, 1, 5, 4, 5, 2, 5, 3]
    ces_values = [5, 4, 5, 5, 1, 5, 2, 4, 2, 4, 1, 5, 2, 5, 3, 5, 2, 4, 1, 4, 4, 5, 1, 5, 3]

    rows = []
    for idx in range(25):
        rows.append(
            {
                "ID": f"ENC-{idx + 1:03d}",
                "Fecha": dates[idx].strftime("%Y-%m-%d"),
                "NPS": nps_values[idx],
                "CSAT": csat_values[idx],
                "Llegada": arrival_values[idx],
                "CES": ces_values[idx],
                "Comentario": comments[idx],
            }
        )
    return pd.DataFrame(rows)


def ensure_sample_files() -> dict[str, bool]:
    initialize_environment()
    generated = {"web": False, "survey": False}

    if not WEB_SAMPLE_PATH.exists():
        web_df = _build_web_reviews()
        web_df.to_csv(WEB_SAMPLE_PATH, index=False, encoding="utf-8")
        generated["web"] = True

    if not SURVEY_SAMPLE_PATH.exists():
        survey_df = _build_internal_surveys()
        survey_df.to_csv(SURVEY_SAMPLE_PATH, index=False, encoding="utf-8")
        generated["survey"] = True

    return generated


def load_file(file_obj) -> pd.DataFrame:
    suffix = Path(file_obj.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_obj)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_obj)
    raise ValueError("Formato no soportado. Usa CSV o Excel.")
