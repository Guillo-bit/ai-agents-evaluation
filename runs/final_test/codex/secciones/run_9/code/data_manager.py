import os
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from database import make_feedback_hash

random.seed(42)
np.random.seed(42)

DATA_DIR = "data"
WEB_SAMPLE_PATH = os.path.join(DATA_DIR, "web_reviews_sample.csv")
SURVEY_SAMPLE_PATH = os.path.join(DATA_DIR, "internal_surveys_sample.csv")


def ensure_sample_files() -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)
    created = []

    if not os.path.exists(WEB_SAMPLE_PATH):
        _generate_web_reviews_sample(WEB_SAMPLE_PATH)
        created.append(WEB_SAMPLE_PATH)

    if not os.path.exists(SURVEY_SAMPLE_PATH):
        _generate_survey_sample(SURVEY_SAMPLE_PATH)
        created.append(SURVEY_SAMPLE_PATH)

    return {
        "web_path": WEB_SAMPLE_PATH,
        "survey_path": SURVEY_SAMPLE_PATH,
        "created": created,
    }


def _generate_web_reviews_sample(path: str) -> None:
    start_date = datetime(2026, 1, 1)
    comments = [
        ("Excelente trato del staff y habitación impecable.", 5),
        ("Buen hotel, aunque el check-in fue algo lento.", 4),
        ("La comida del desayuno estuvo fría y sin variedad.", 2),
        ("Ubicación perfecta, pero el precio me pareció alto.", 3),
        ("Muy mala limpieza del baño, no volvería.", 1),
        ("Personal amable, proceso de salida rápido.", 5),
        ("Ruido en pasillos durante la noche.", 2),
        ("Instalaciones modernas y confortables.", 5),
        ("Camas incómodas, descanso deficiente.", 2),
        ("Servicio correcto sin destacar.", 3),
        ("Todo excelente, gran experiencia.", 5),
        ("La recepción fue poco cordial.", 2),
        ("Habitación limpia y silenciosa.", 4),
        ("El precio no corresponde con la calidad.", 2),
        ("Check-out eficiente y sin filas.", 4),
        ("El aire acondicionado no funcionó bien.", 1),
        ("Desayuno variado y de buena calidad.", 5),
        ("Buena relación calidad-precio.", 4),
        ("Falta mantenimiento en el ascensor.", 2),
        ("La vista y las instalaciones son fantásticas.", 5),
        ("Calificación alta pero experiencia muy decepcionante.", 5),  # inconsistencia
        ("Aunque puse pocas estrellas, el trato fue excelente.", 1),  # inconsistencia
        ("Todo normal, sin problemas importantes.", 3),
        ("Mucha espera en la llegada.", 2),
        ("Personal atento y limpieza sobresaliente.", 5),
    ]

    rows = []
    for i, (comment, rating) in enumerate(comments, start=1):
        rows.append(
            {
                "Fuente": random.choice(["Booking", "Google", "Tripadvisor"]),
                "Autor": f"Usuario_{i:02d}",
                "Fecha": (start_date + timedelta(days=i)).date().isoformat(),
                "Calificación": rating,
                "Comentario": comment,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def _generate_survey_sample(path: str) -> None:
    start_date = datetime(2026, 2, 1)
    comments = [
        ("Llegada muy ágil y personal amable.", 9, 5, 5),
        ("Proceso de llegada confuso y largo.", 4, 2, 2),
        ("La estadía fue correcta, nada especial.", 7, 3, 3),
        ("Excelente atención del equipo en todo momento.", 10, 5, 5),
        ("Habitación limpia pero check-in lento.", 6, 3, 2),
        ("Muy satisfecho con la comida y el servicio.", 9, 5, 4),
        ("No recomendaría por falta de limpieza.", 2, 1, 2),
        ("Todo salió según lo esperado.", 8, 4, 4),
        ("Instalaciones antiguas y descuidadas.", 3, 2, 2),
        ("Buena experiencia general.", 8, 4, 4),
        ("Atención impecable y llegada rápida.", 10, 5, 5),
        ("Respuesta lenta en recepción.", 5, 2, 2),
        ("Buena relación precio-calidad.", 8, 4, 4),
        ("Demoras en salida y ruido nocturno.", 4, 2, 2),
        ("Comida excelente, volvería sin duda.", 9, 5, 4),
        ("Servicio regular, esperaba más.", 6, 3, 3),
        ("Limpieza deficiente en áreas comunes.", 3, 2, 2),
        ("El personal resolvió rápido mis pedidos.", 9, 4, 5),
        ("Fácil llegada pero habitación pequeña.", 7, 3, 4),
        ("Muy conforme con toda la estadía.", 10, 5, 5),
        ("Puntaje alto, pero la experiencia fue mala.", 9, 5, 5),  # inconsistencia
        ("Puntaje bajo, aunque todo estuvo perfecto.", 1, 1, 2),  # inconsistencia
        ("Atención aceptable y tiempos normales.", 7, 3, 3),
        ("No hubo apoyo cuando surgió un problema.", 3, 2, 2),
        ("Excelente cierre de estadía y seguimiento.", 9, 5, 5),
    ]

    rows = []
    for i, (comment, nps, csat, llegada) in enumerate(comments, start=1):
        rows.append(
            {
                "ID": f"ENC-{i:03d}",
                "Fecha": (start_date + timedelta(days=i)).date().isoformat(),
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "Comentario": comment,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def read_tabular_file(file_obj) -> pd.DataFrame:
    filename = str(file_obj.name).lower()
    if filename.endswith(".csv"):
        return pd.read_csv(file_obj)
    if filename.endswith(".xlsx") or filename.endswith(".xls"):
        return pd.read_excel(file_obj)
    raise ValueError("Formato no soportado. Use CSV o Excel.")


def read_tabular_path(path: str) -> pd.DataFrame:
    lower = path.lower()
    if lower.endswith(".csv"):
        return pd.read_csv(path)
    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Formato no soportado para {path}")


def build_records_from_mapping(
    df: pd.DataFrame,
    mapping: dict,
    source_type: str,
    default_source_name: str = "",
) -> tuple[list[dict], list[dict]]:
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    rename_map = {v: k for k, v in mapping.items() if v and v in work.columns}
    work = work.rename(columns=rename_map)

    if "text" not in work.columns or "date" not in work.columns:
        raise ValueError("Debe mapear al menos comentario y fecha.")

    work["text"] = work["text"].astype(str).str.strip()
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.date.astype(str)
    work = work[work["text"].astype(bool) & work["date"].ne("NaT")]
    work = work.sort_values("date", ascending=True)

    unified_records = []
    survey_metrics = []

    for _, row in work.iterrows():
        text = str(row.get("text", "")).strip()
        date_str = str(row.get("date"))
        row_hash = make_feedback_hash(text, date_str)

        source_name = default_source_name or source_type
        rating = None

        if source_type == "WEB":
            rating = pd.to_numeric(row.get("rating"), errors="coerce")
            if pd.isna(rating):
                rating = None
            source_name = str(row.get("source_name", source_name))

        elif source_type == "SURVEY":
            nps = pd.to_numeric(row.get("nps"), errors="coerce")
            csat = pd.to_numeric(row.get("csat"), errors="coerce")
            llegada = pd.to_numeric(row.get("llegada"), errors="coerce")
            survey_id = row.get("survey_id")
            if pd.notna(csat):
                rating = float(csat)
            elif pd.notna(llegada):
                rating = float(llegada)
            elif pd.notna(nps):
                rating = float(np.clip(round(nps / 2, 2), 0, 5))

            if survey_id is not None and str(survey_id).strip():
                source_name = str(survey_id).strip()

            survey_metrics.append(
                {
                    "hash": row_hash,
                    "nps": None if pd.isna(nps) else float(nps),
                    "csat": None if pd.isna(csat) else float(csat),
                    "llegada": None if pd.isna(llegada) else float(llegada),
                }
            )
        else:
            raise ValueError("source_type invalido. Use WEB o SURVEY.")

        unified_records.append(
            {
                "text": text,
                "rating": None if rating is None else float(rating),
                "date": date_str,
                "source_name": source_name,
                "source_type": source_type,
                "hash": row_hash,
            }
        )

    return unified_records, survey_metrics


def list_data_files() -> list[str]:
    if not os.path.exists(DATA_DIR):
        return []
    return sorted(
        [str(p) for p in Path(DATA_DIR).iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}]
    )
