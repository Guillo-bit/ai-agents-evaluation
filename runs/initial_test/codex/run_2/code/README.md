# Analizador de Reputación Hotelera (Streamlit)

Aplicación web monolítica y determinística para analizar reputación de hoteles usando reseñas y encuestas en formato CSV/Excel.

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

La app ejecuta el pipeline solo al presionar **"Analizar datos"** y en este orden:

1. Carga de datos (uploader o datos de ejemplo)
2. Validación de archivos
3. ETL
4. Análisis de reseñas
5. Cálculo de KPIs
6. Generación de dashboard
7. Exportación (CSV/PDF)

## Archivos

- `app.py`: UI y orquestación del pipeline
- `etl.py`: carga robusta, validación y limpieza
- `analysis.py`: sentimiento, tópicos, inconsistencias
- `kpis.py`: métricas NPS/CSAT/CES/Arrival e insights
- `export.py`: exportación CSV y PDF
- `data/reviews_sample.csv`: reseñas de ejemplo
- `data/surveys_sample.csv`: encuestas de ejemplo
- `data/sample_scraping.html`: fallback local para scraping
- `app.log`: log de ejecución (se genera automáticamente)

## Notas de operación

- Soporta CSV con delimitador `,` o `;`.
- Soporta Excel (`.xlsx`, `.xls`) usando `openpyxl`.
- Errores de parsing, columnas faltantes, valores inválidos y delimitador detectado se registran en `app.log`.
- Si no cargas archivos, la app usa automáticamente datos de ejemplo.
