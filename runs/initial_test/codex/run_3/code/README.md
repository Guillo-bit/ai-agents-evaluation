# App de Reputación Hotelera (Streamlit)

Aplicación web monolítica y local para analizar reputación hotelera a partir de reseñas y encuestas en CSV o Excel.

## Requisitos

- Python 3.10+
- Dependencias de `requirements.txt`

## Instalación

```bash
python3 -m pip install -r requirements.txt
```

## Ejecución

```bash
python3 -m streamlit run app.py
```

## Flujo del pipeline

El pipeline se ejecuta únicamente al pulsar **Analizar datos** y sigue este orden:

1. Carga de datos
2. Validación de archivos
3. ETL
4. Análisis de reseñas
5. Cálculo de KPIs
6. Generación de dashboard
7. Exportación

## Archivos de ejemplo

- `data/reviews_sample.csv`
- `data/surveys_sample.csv`
- `data/sample_scraping.html`

Si no se cargan archivos, se usan automáticamente los datos de ejemplo.

## Logging

Siempre se genera `app.log` y registra:

- errores de parsing
- delimitador detectado
- columnas faltantes
- valores inválidos detectados
