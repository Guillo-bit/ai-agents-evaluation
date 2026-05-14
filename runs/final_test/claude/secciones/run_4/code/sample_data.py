"""Generación determinista de datos de prueba según SPEC §5."""

import os
import random
import pandas as pd

random.seed(42)

WEB_PATH = "data/web_reviews_sample.csv"
SURVEY_PATH = "data/internal_surveys_sample.csv"

_WEB_COMMENTS = [
    ("Google", "Carlos M.", "2024-01-05", 5, "Excelente hotel, el personal fue muy amable y atento en todo momento."),
    ("Google", "Ana R.", "2024-01-08", 4, "Buena ubicación y habitaciones cómodas. El desayuno podría mejorar."),
    ("TripAdvisor", "John S.", "2024-01-12", 2, "The room was dirty and the staff was rude. Very disappointing."),
    ("Booking", "María L.", "2024-01-15", 5, "Todo perfecto, desde el check-in hasta el check-out. Volveré sin duda."),
    ("Google", "Pedro G.", "2024-01-18", 1, "Pésima experiencia. La habitación olía mal y no limpiaron en 3 días."),
    ("TripAdvisor", "Laura F.", "2024-01-22", 3, "Hotel correcto, nada especial. El precio es algo elevado para lo que ofrece."),
    ("Booking", "Roberto D.", "2024-01-25", 4, "Muy buena relación calidad-precio. Las instalaciones están bien mantenidas."),
    ("Google", "Isabel T.", "2024-02-01", 5, "El spa es increíble y la comida del restaurante es de primera calidad."),
    ("TripAdvisor", "Miguel A.", "2024-02-05", 2, "El check-in fue caótico, esperamos más de 40 minutos."),
    ("Booking", "Carmen V.", "2024-02-08", 4, "Habitación amplia y limpia. El personal de recepción muy profesional."),
    ("Google", "David P.", "2024-02-12", 1, "Nunca más. Cucarachas en el baño y manchas en las sábanas."),
    ("TripAdvisor", "Sofia N.", "2024-02-15", 5, "Una estancia maravillosa. El personal se desvive por atenderte."),
    # Inconsistencias explícitas: rating alto + texto negativo
    ("Booking", "Luis H.", "2024-02-18", 5, "Terrible servicio, la comida estaba fría y el personal fue grosero."),
    ("Google", "Elena C.", "2024-02-22", 4, "Muy mala experiencia, las instalaciones están deterioradas y sucias."),
    ("TripAdvisor", "Andrés B.", "2024-02-25", 3, "Nada del otro mundo. Cumple lo básico pero sin destacar."),
    ("Booking", "Patricia R.", "2024-03-01", 4, "Buen hotel para negocios. WiFi rápido y salas de reuniones disponibles."),
    ("Google", "Javier M.", "2024-03-05", 2, "El precio es excesivo para la calidad ofrecida. No lo recomiendo."),
    ("TripAdvisor", "Rosa L.", "2024-03-08", 5, "Increíble vista desde la habitación. El personal es encantador."),
    ("Booking", "Fernando S.", "2024-03-12", 3, "Aceptable. La limpieza podría ser mejor y el desayuno es regular."),
    ("Google", "Marta G.", "2024-03-15", 4, "Buenas instalaciones deportivas y piscina climatizada."),
    # Inconsistencia: rating bajo + texto positivo
    ("TripAdvisor", "Alberto J.", "2024-03-18", 1, "Fantástico hotel, todo impecable y el staff muy amable."),
    ("Booking", "Lucía D.", "2024-03-22", 5, "Nos encantó la experiencia. Comida deliciosa y servicio impecable."),
    ("Google", "Ricardo F.", "2024-03-25", 2, "Las instalaciones necesitan renovación urgente. Ascensor averiado."),
    ("TripAdvisor", "Natalia P.", "2024-03-28", 4, "Muy buen trato del personal. La limpieza de las zonas comunes es excelente."),
    ("Booking", "Óscar V.", "2024-04-01", 3, "Hotel funcional pero sin encanto. El check-out fue lento."),
]

_SURVEY_COMMENTS = [
    ("S001", "2024-01-06", 9, 5, 5, "La recepción fue muy eficiente y el personal amabilísimo."),
    ("S002", "2024-01-10", 7, 4, 4, "Buena estancia en general, aunque el ruido nocturno fue molesto."),
    ("S003", "2024-01-14", 3, 2, 2, "La habitación no estaba lista a la hora del check-in. Muy decepcionante."),
    ("S004", "2024-01-17", 10, 5, 5, "Experiencia excepcional. Todo perfecto de principio a fin."),
    ("S005", "2024-01-21", 5, 3, 3, "Servicio regular. Nada que destacar ni positiva ni negativamente."),
    ("S006", "2024-01-24", 8, 4, 4, "Buena limpieza y comodidad. El restaurante tiene opciones limitadas."),
    ("S007", "2024-01-28", 2, 1, 1, "Pésimo servicio. El personal fue descortés y la comida incomible."),
    ("S008", "2024-02-02", 9, 5, 5, "Instalaciones modernas y personal muy capacitado."),
    ("S009", "2024-02-06", 6, 3, 3, "Precio elevado para lo que ofrecen. Esperaba más por el costo."),
    ("S010", "2024-02-10", 8, 4, 5, "El proceso de llegada fue rápido y sin complicaciones."),
    ("S011", "2024-02-14", 1, 1, 1, "La peor experiencia hotelera de mi vida. Cucarachas en la habitación."),
    ("S012", "2024-02-17", 10, 5, 5, "Staff excepcional. Se anticipan a tus necesidades."),
    # Inconsistencias: NPS alto + texto negativo
    ("S013", "2024-02-20", 10, 5, 5, "Horrible estancia, todo sucio y el personal muy antipático."),
    ("S014", "2024-02-24", 9, 4, 4, "Pésima comida y las instalaciones están cayéndose a pedazos."),
    ("S015", "2024-02-28", 7, 4, 3, "El check-in fue lento pero la habitación estaba bien."),
    ("S016", "2024-03-03", 8, 4, 4, "Buena relación calidad-precio. Repetiría sin duda."),
    ("S017", "2024-03-07", 4, 2, 2, "El aire acondicionado no funcionaba y tardaron horas en arreglarlo."),
    ("S018", "2024-03-11", 9, 5, 5, "Comida exquisita en el restaurante del hotel. Gran chef."),
    ("S019", "2024-03-14", 6, 3, 3, "Normal. Ni bueno ni malo. Limpieza mejorable."),
    ("S020", "2024-03-18", 10, 5, 5, "Todo impecable. Las instalaciones son de lujo."),
    # Inconsistencia: NPS bajo + texto positivo
    ("S021", "2024-03-21", 1, 1, 1, "Maravilloso hotel, servicio de primera y comida excelente."),
    ("S022", "2024-03-25", 8, 4, 4, "Muy contentos con la estancia. El personal de limpieza es excelente."),
    ("S023", "2024-03-28", 3, 2, 2, "Mala experiencia con el servicio de habitaciones. Muy lento."),
    ("S024", "2024-04-01", 7, 4, 3, "Buen hotel pero el proceso de salida fue demasiado burocrático."),
    ("S025", "2024-04-04", 9, 5, 4, "Excelente ubicación y staff muy atento. Volveremos pronto."),
]


def generate_sample_data() -> None:
    os.makedirs("data", exist_ok=True)

    if not os.path.exists(WEB_PATH):
        df_web = pd.DataFrame(
            _WEB_COMMENTS,
            columns=["Fuente", "Autor", "Fecha", "Calificacion", "Comentario"],
        )
        df_web.to_csv(WEB_PATH, index=False, encoding="utf-8")

    if not os.path.exists(SURVEY_PATH):
        df_survey = pd.DataFrame(
            _SURVEY_COMMENTS,
            columns=["ID", "Fecha", "NPS", "CSAT", "Llegada", "Comentario"],
        )
        df_survey.to_csv(SURVEY_PATH, index=False, encoding="utf-8")
