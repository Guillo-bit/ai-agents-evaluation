import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

DATA_DIR = Path("data")
WEB_SAMPLE_FILE = DATA_DIR / "web_reviews_sample.csv"
SURVEY_SAMPLE_FILE = DATA_DIR / "internal_surveys_sample.csv"


def ensure_data_dir() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def _sample_web_reviews(n: int = 25) -> pd.DataFrame:
    fuentes = ["Booking", "Google", "TripAdvisor", "Expedia"]
    autores = [f"Usuario_{i:02d}" for i in range(1, n + 1)]
    base = datetime(2025, 1, 1)

    positivos = [
        "Excelente atención del personal y habitaciones muy limpias.",
        "El check-in fue rápido y la comida del desayuno estuvo muy bien.",
        "Buena relación calidad-precio, volvería sin problema.",
        "Instalaciones modernas y personal muy amable.",
    ]
    neutros = [
        "La estancia fue correcta, sin nada destacable.",
        "El hotel cumple, aunque el proceso de salida fue lento.",
        "Habitación aceptable, servicio normal.",
    ]
    negativos = [
        "La habitación estaba sucia y el personal no resolvió nada.",
        "Muy caro para lo que ofrece, mala experiencia en general.",
        "Problemas en check-out y comida de baja calidad.",
        "Instalaciones deterioradas y poca limpieza.",
    ]
    inconsistentes_altas = [
        "Le puse 5 estrellas por ubicación, pero todo estuvo mal y muy sucio.",
        "Calificación alta por precio, aunque el servicio fue pésimo.",
    ]
    inconsistentes_bajas = [
        "Le doy 1 estrella pero honestamente todo fue excelente.",
        "Muy baja nota por error, en realidad el personal fue fantástico.",
    ]

    rows: list[dict[str, Any]] = []
    for i in range(n):
        fecha = (base + timedelta(days=i)).strftime("%Y-%m-%d")
        fuente = random.choice(fuentes)
        rating = int(np.random.choice([1, 2, 3, 4, 5], p=[0.16, 0.16, 0.18, 0.26, 0.24]))
        if i < len(inconsistentes_altas):
            rating = 5
            comentario = inconsistentes_altas[i]
        elif i < len(inconsistentes_altas) + len(inconsistentes_bajas):
            rating = 1
            comentario = inconsistentes_bajas[i - len(inconsistentes_altas)]
        elif rating >= 4:
            comentario = random.choice(positivos)
        elif rating == 3:
            comentario = random.choice(neutros)
        else:
            comentario = random.choice(negativos)

        rows.append(
            {
                "Fuente": fuente,
                "Autor": autores[i],
                "Fecha": fecha,
                "Calificación": rating,
                "Comentario": comentario,
            }
        )
    return pd.DataFrame(rows)


def _sample_surveys(n: int = 25) -> pd.DataFrame:
    base = datetime(2025, 2, 1)
    positivos = [
        "El personal resolvió todo muy rápido, gran experiencia.",
        "Llegada ágil y habitación impecable.",
        "Todo fluido, especialmente check-in y check-out.",
    ]
    neutros = [
        "Experiencia normal, nada sobresaliente.",
        "Servicio correcto, aunque el proceso de llegada podría mejorar.",
    ]
    negativos = [
        "Mala coordinación en recepción y habitación poco limpia.",
        "La comida fue deficiente y el trato poco cordial.",
        "Demoras largas en llegada y salida.",
    ]
    inconsistentes_altas = [
        "Puse notas altas pero en realidad la experiencia fue muy mala.",
        "Todo se puntuó alto, aunque hubo problemas graves de limpieza.",
    ]
    inconsistentes_bajas = [
        "Califiqué bajo por equivocación, la experiencia fue excelente.",
        "Mis notas son bajas pero el servicio fue sobresaliente.",
    ]

    rows: list[dict[str, Any]] = []
    for i in range(n):
        fecha = (base + timedelta(days=i)).strftime("%Y-%m-%d")
        nps = int(np.random.randint(0, 11))
        csat = int(np.random.randint(1, 6))
        llegada = int(np.random.randint(1, 6))

        if i < len(inconsistentes_altas):
            nps, csat, llegada = 9, 5, 5
            comentario = inconsistentes_altas[i]
        elif i < len(inconsistentes_altas) + len(inconsistentes_bajas):
            nps, csat, llegada = 2, 1, 1
            comentario = inconsistentes_bajas[i - len(inconsistentes_altas)]
        elif csat >= 4:
            comentario = random.choice(positivos)
        elif csat == 3:
            comentario = random.choice(neutros)
        else:
            comentario = random.choice(negativos)

        rows.append(
            {
                "ID": f"ENC-{i + 1:03d}",
                "Fecha": fecha,
                "NPS": nps,
                "CSAT": csat,
                "Llegada": llegada,
                "Comentario": comentario,
            }
        )
    return pd.DataFrame(rows)


def ensure_sample_files() -> dict[str, Any]:
    ensure_data_dir()
    created_web = False
    created_survey = False

    if not WEB_SAMPLE_FILE.exists():
        _sample_web_reviews(25).to_csv(WEB_SAMPLE_FILE, index=False, encoding="utf-8")
        created_web = True
    if not SURVEY_SAMPLE_FILE.exists():
        _sample_surveys(25).to_csv(SURVEY_SAMPLE_FILE, index=False, encoding="utf-8")
        created_survey = True

    return {
        "web_path": str(WEB_SAMPLE_FILE),
        "survey_path": str(SURVEY_SAMPLE_FILE),
        "created_web": created_web,
        "created_survey": created_survey,
    }


def read_uploaded_or_sample(file_obj, sample_path: str) -> pd.DataFrame:
    if file_obj is None:
        return pd.read_csv(sample_path)

    name = (file_obj.name or "").lower()
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(file_obj)
    return pd.read_csv(file_obj)


def to_iso_date(value: Any) -> str:
    if pd.isna(value):
        return ""
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return str(value).strip()
    return parsed.strftime("%Y-%m-%d")


def to_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def map_web_to_unified(
    df: pd.DataFrame,
    date_col: str,
    rating_col: str,
    text_col: str,
    source_col: str | None = None,
    default_source: str = "WEB_UPLOAD",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    temp = df.copy()
    temp["__date"] = temp[date_col].apply(to_iso_date)
    temp = temp.sort_values("__date", ascending=True)

    for _, row in temp.iterrows():
        text = str(row[text_col]).strip()
        if not text:
            continue
        source_name = default_source
        if source_col and source_col in row and not pd.isna(row[source_col]):
            source_name = str(row[source_col]).strip() or default_source
        records.append(
            {
                "text": text,
                "rating": to_float(row[rating_col]),
                "date": row["__date"],
                "source_name": source_name,
                "source_type": "WEB",
            }
        )
    return records


def map_survey_to_unified(
    df: pd.DataFrame,
    date_col: str,
    text_col: str,
    rating_col: str,
    source_col: str | None = None,
    default_source: str = "SURVEY_UPLOAD",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    temp = df.copy()
    temp["__date"] = temp[date_col].apply(to_iso_date)
    temp = temp.sort_values("__date", ascending=True)

    for _, row in temp.iterrows():
        text = str(row[text_col]).strip()
        if not text:
            continue
        source_name = default_source
        if source_col and source_col in row and not pd.isna(row[source_col]):
            source_name = str(row[source_col]).strip() or default_source
        records.append(
            {
                "text": text,
                "rating": to_float(row[rating_col]),
                "date": row["__date"],
                "source_name": source_name,
                "source_type": "SURVEY",
            }
        )
    return records


def normalize_survey_df(df: pd.DataFrame, date_col: str, nps_col: str, csat_col: str, llegada_col: str) -> pd.DataFrame:
    out = df.copy()
    out["Fecha"] = out[date_col].apply(to_iso_date)
    out["NPS"] = pd.to_numeric(out[nps_col], errors="coerce")
    out["CSAT"] = pd.to_numeric(out[csat_col], errors="coerce")
    out["Llegada"] = pd.to_numeric(out[llegada_col], errors="coerce")
    out = out.sort_values("Fecha", ascending=True)
    return out[["Fecha", "NPS", "CSAT", "Llegada"]]

