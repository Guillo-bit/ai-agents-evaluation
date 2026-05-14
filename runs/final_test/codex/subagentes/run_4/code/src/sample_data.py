"""Creation of deterministic sample CSV files used by the pipeline."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .config import DATA_DIR

REVIEWS_FILE = Path(DATA_DIR) / "web_reviews_sample.csv"
SURVEYS_FILE = Path(DATA_DIR) / "internal_surveys_sample.csv"


def ensure_sample_files() -> dict[str, bool]:
    """Create sample CSV files only when they are missing."""
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    created: dict[str, bool] = {}

    if not REVIEWS_FILE.exists():
        _write_reviews_csv(REVIEWS_FILE)
        created[str(REVIEWS_FILE)] = True
    else:
        created[str(REVIEWS_FILE)] = False

    if not SURVEYS_FILE.exists():
        _write_surveys_csv(SURVEYS_FILE)
        created[str(SURVEYS_FILE)] = True
    else:
        created[str(SURVEYS_FILE)] = False

    return created


def _write_reviews_csv(path: Path) -> None:
    rows = _build_reviews_rows()
    fieldnames = ["Fuente", "Autor", "Fecha", "Calificaci\u00f3n", "Comentario"]
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_surveys_csv(path: Path) -> None:
    rows = _build_surveys_rows()
    fieldnames = ["ID", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"]
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_reviews_rows() -> list[dict[str, Any]]:
    rows = [
        {
            "Fuente": "Google",
            "Autor": "AnaM",
            "Fecha": "2026-01-01",
            "Calificaci\u00f3n": 5,
            "Comentario": "Excellent check-in, clean room, and quiet night.",
        },
        {
            "Fuente": "TripAdvisor",
            "Autor": "CarlosP",
            "Fecha": "2026-01-02",
            "Calificaci\u00f3n": 4,
            "Comentario": "Good location and friendly staff, breakfast was average.",
        },
        {
            "Fuente": "Booking",
            "Autor": "LuciaR",
            "Fecha": "2026-01-03",
            "Calificaci\u00f3n": 2,
            "Comentario": "Room smelled humid and wifi dropped many times.",
        },
        {
            "Fuente": "Google",
            "Autor": "MartinS",
            "Fecha": "2026-01-04",
            "Calificaci\u00f3n": 5,
            "Comentario": "Five stars, but honestly the bathroom was dirty and service was rude.",
        },
        {
            "Fuente": "Expedia",
            "Autor": "SofiaT",
            "Fecha": "2026-01-05",
            "Calificaci\u00f3n": 3,
            "Comentario": "Stay was acceptable, nothing special.",
        },
        {
            "Fuente": "Google",
            "Autor": "DiegoL",
            "Fecha": "2026-01-06",
            "Calificaci\u00f3n": 1,
            "Comentario": "Very noisy hallway and no hot water in the morning.",
        },
        {
            "Fuente": "TripAdvisor",
            "Autor": "ElenaC",
            "Fecha": "2026-01-07",
            "Calificaci\u00f3n": 4,
            "Comentario": "Comfortable bed and fast check-out.",
        },
        {
            "Fuente": "Booking",
            "Autor": "PabloN",
            "Fecha": "2026-01-08",
            "Calificaci\u00f3n": 1,
            "Comentario": "I marked one star, yet the team treated us great and the room was perfect.",
        },
        {
            "Fuente": "Google",
            "Autor": "IreneD",
            "Fecha": "2026-01-09",
            "Calificaci\u00f3n": 5,
            "Comentario": "Amazing rooftop view and great cocktails.",
        },
        {
            "Fuente": "Expedia",
            "Autor": "RaulV",
            "Fecha": "2026-01-10",
            "Calificaci\u00f3n": 2,
            "Comentario": "AC failed at night and support took too long.",
        },
        {
            "Fuente": "TripAdvisor",
            "Autor": "MonicaA",
            "Fecha": "2026-01-11",
            "Calificaci\u00f3n": 3,
            "Comentario": "Good cleaning but elevator wait was too long.",
        },
        {
            "Fuente": "Booking",
            "Autor": "TomasF",
            "Fecha": "2026-01-12",
            "Calificaci\u00f3n": 4,
            "Comentario": "Rated four, but the sheets were stained and I would not come back.",
        },
        {
            "Fuente": "Google",
            "Autor": "FernandaG",
            "Fecha": "2026-01-13",
            "Calificaci\u00f3n": 5,
            "Comentario": "Perfect stay for a weekend trip.",
        },
        {
            "Fuente": "Expedia",
            "Autor": "JoseH",
            "Fecha": "2026-01-14",
            "Calificaci\u00f3n": 2,
            "Comentario": "Front desk lost my reservation and parking was full.",
        },
        {
            "Fuente": "Booking",
            "Autor": "ValeriaI",
            "Fecha": "2026-01-15",
            "Calificaci\u00f3n": 4,
            "Comentario": "Nice lobby and stable wifi.",
        },
        {
            "Fuente": "Google",
            "Autor": "AndresJ",
            "Fecha": "2026-01-16",
            "Calificaci\u00f3n": 2,
            "Comentario": "Two stars, but breakfast was delicious and staff solved every request quickly.",
        },
        {
            "Fuente": "TripAdvisor",
            "Autor": "CamilaK",
            "Fecha": "2026-01-17",
            "Calificaci\u00f3n": 5,
            "Comentario": "Great pool, clean facilities, and smooth check-in.",
        },
        {
            "Fuente": "Booking",
            "Autor": "NicolasM",
            "Fecha": "2026-01-18",
            "Calificaci\u00f3n": 1,
            "Comentario": "Bad odor in corridor and loud street noise all night.",
        },
        {
            "Fuente": "Google",
            "Autor": "PatriciaO",
            "Fecha": "2026-01-19",
            "Calificaci\u00f3n": 3,
            "Comentario": "Average experience with mixed service quality.",
        },
        {
            "Fuente": "Expedia",
            "Autor": "RicardoQ",
            "Fecha": "2026-01-20",
            "Calificaci\u00f3n": 5,
            "Comentario": "Top rating despite cold water, broken lamp, and late housekeeping.",
        },
        {
            "Fuente": "TripAdvisor",
            "Autor": "DanielaU",
            "Fecha": "2026-01-21",
            "Calificaci\u00f3n": 4,
            "Comentario": "Very good value and quick response from concierge.",
        },
        {
            "Fuente": "Booking",
            "Autor": "EstebanW",
            "Fecha": "2026-01-22",
            "Calificaci\u00f3n": 2,
            "Comentario": "Small room and weak air flow.",
        },
        {
            "Fuente": "Google",
            "Autor": "GabrielaX",
            "Fecha": "2026-01-23",
            "Calificaci\u00f3n": 1,
            "Comentario": "Low score, but honestly everything was excellent and I slept very well.",
        },
        {
            "Fuente": "Expedia",
            "Autor": "HectorY",
            "Fecha": "2026-01-24",
            "Calificaci\u00f3n": 5,
            "Comentario": "Outstanding attention and spotless room.",
        },
        {
            "Fuente": "TripAdvisor",
            "Autor": "IsabelZ",
            "Fecha": "2026-01-25",
            "Calificaci\u00f3n": 3,
            "Comentario": "Check-in line was long but the rest was fine.",
        },
    ]
    if len(rows) != 25:
        raise RuntimeError("Expected exactly 25 review rows.")
    return rows


def _build_surveys_rows() -> list[dict[str, Any]]:
    rows = [
        {
            "ID": "ENC-001",
            "Fecha": "2026-02-01",
            "NPS": 9,
            "CSAT": 5,
            "Llegada": 5,
            "Comentario": "Fast process and clear communication.",
        },
        {
            "ID": "ENC-002",
            "Fecha": "2026-02-02",
            "NPS": 4,
            "CSAT": 2,
            "Llegada": 2,
            "Comentario": "Long wait at reception and room was not ready.",
        },
        {
            "ID": "ENC-003",
            "Fecha": "2026-02-03",
            "NPS": 10,
            "CSAT": 5,
            "Llegada": 5,
            "Comentario": "Everything felt premium and efficient.",
        },
        {
            "ID": "ENC-004",
            "Fecha": "2026-02-04",
            "NPS": 9,
            "CSAT": 5,
            "Llegada": 3,
            "Comentario": "High scores, but the room had mold smell and a broken shower.",
        },
        {
            "ID": "ENC-005",
            "Fecha": "2026-02-05",
            "NPS": 2,
            "CSAT": 1,
            "Llegada": 1,
            "Comentario": "Noisy floor and unhelpful support.",
        },
        {
            "ID": "ENC-006",
            "Fecha": "2026-02-06",
            "NPS": 1,
            "CSAT": 1,
            "Llegada": 3,
            "Comentario": "Low scores, but staff was kind and solved my issue quickly.",
        },
        {
            "ID": "ENC-007",
            "Fecha": "2026-02-07",
            "NPS": 8,
            "CSAT": 4,
            "Llegada": 3,
            "Comentario": "Good breakfast and clean common areas.",
        },
        {
            "ID": "ENC-008",
            "Fecha": "2026-02-08",
            "NPS": 3,
            "CSAT": 2,
            "Llegada": 2,
            "Comentario": "The AC failed again at midnight.",
        },
        {
            "ID": "ENC-009",
            "Fecha": "2026-02-09",
            "NPS": 7,
            "CSAT": 4,
            "Llegada": 4,
            "Comentario": "Reliable service with minor delays.",
        },
        {
            "ID": "ENC-010",
            "Fecha": "2026-02-10",
            "NPS": 10,
            "CSAT": 5,
            "Llegada": 3,
            "Comentario": "Perfect arrival and smooth checkout.",
        },
        {
            "ID": "ENC-011",
            "Fecha": "2026-02-11",
            "NPS": 9,
            "CSAT": 5,
            "Llegada": 2,
            "Comentario": "Great score, yet I found insects in the bathroom.",
        },
        {
            "ID": "ENC-012",
            "Fecha": "2026-02-12",
            "NPS": 0,
            "CSAT": 1,
            "Llegada": 1,
            "Comentario": "Zero NPS, but I actually enjoyed the room and would recommend it.",
        },
        {
            "ID": "ENC-013",
            "Fecha": "2026-02-13",
            "NPS": 6,
            "CSAT": 3,
            "Llegada": 3,
            "Comentario": "Average trip with mixed touchpoints.",
        },
        {
            "ID": "ENC-014",
            "Fecha": "2026-02-14",
            "NPS": 8,
            "CSAT": 4,
            "Llegada": 4,
            "Comentario": "Helpful agents and accurate billing.",
        },
        {
            "ID": "ENC-015",
            "Fecha": "2026-02-15",
            "NPS": 2,
            "CSAT": 2,
            "Llegada": 2,
            "Comentario": "Slow response and weak wifi.",
        },
        {
            "ID": "ENC-016",
            "Fecha": "2026-02-16",
            "NPS": 3,
            "CSAT": 2,
            "Llegada": 3,
            "Comentario": "Low scores, but breakfast quality was excellent and fresh.",
        },
        {
            "ID": "ENC-017",
            "Fecha": "2026-02-17",
            "NPS": 10,
            "CSAT": 5,
            "Llegada": 4,
            "Comentario": "Outstanding attention during all stay.",
        },
        {
            "ID": "ENC-018",
            "Fecha": "2026-02-18",
            "NPS": 9,
            "CSAT": 5,
            "Llegada": 3,
            "Comentario": "Top marks, however towels were dirty and hallway smelled bad.",
        },
        {
            "ID": "ENC-019",
            "Fecha": "2026-02-19",
            "NPS": 5,
            "CSAT": 3,
            "Llegada": 2,
            "Comentario": "Neutral perception overall.",
        },
        {
            "ID": "ENC-020",
            "Fecha": "2026-02-20",
            "NPS": 1,
            "CSAT": 1,
            "Llegada": 1,
            "Comentario": "One point, though front desk made me feel welcome and safe.",
        },
        {
            "ID": "ENC-021",
            "Fecha": "2026-02-21",
            "NPS": 8,
            "CSAT": 4,
            "Llegada": 3,
            "Comentario": "Strong service and quick fixes.",
        },
        {
            "ID": "ENC-022",
            "Fecha": "2026-02-22",
            "NPS": 4,
            "CSAT": 2,
            "Llegada": 2,
            "Comentario": "Room key failed three times.",
        },
        {
            "ID": "ENC-023",
            "Fecha": "2026-02-23",
            "NPS": 9,
            "CSAT": 5,
            "Llegada": 4,
            "Comentario": "High ratings despite loud maintenance noise at 6am.",
        },
        {
            "ID": "ENC-024",
            "Fecha": "2026-02-24",
            "NPS": 7,
            "CSAT": 4,
            "Llegada": 3,
            "Comentario": "Good stay with minor cleaning issues.",
        },
        {
            "ID": "ENC-025",
            "Fecha": "2026-02-25",
            "NPS": 2,
            "CSAT": 2,
            "Llegada": 3,
            "Comentario": "Score is low, but team was warm and breakfast was very good.",
        },
    ]
    if len(rows) != 25:
        raise RuntimeError("Expected exactly 25 survey rows.")
    return rows
