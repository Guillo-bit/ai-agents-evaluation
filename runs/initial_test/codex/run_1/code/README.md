# Análisis de Reputación Hotelera (Streamlit)

Aplicación web monolítica en Python para analizar reputación hotelera a partir de reseñas y encuestas en CSV/Excel, con pipeline determinístico y ejecución local.

## Requisitos

- Python 3.10+
- Dependencias en `requirements.txt`

## Instalación

```bash
python3 -m pip install -r requirements.txt
```

## Ejecución

```bash
python3 -m streamlit run app.py
```

## Estructura

- `app.py`: UI y orquestación del pipeline.
- `etl.py`: carga, validación y transformación determinística.
- `analysis.py`: sentimiento, tópicos, inconsistencias, gráficos e insights.
- `kpis.py`: cálculo de NPS/CSAT/CES/Arrival.
- `export.py`: exportación de CSV y PDF.
- `data/reviews_sample.csv`: reseñas de ejemplo.
- `data/surveys_sample.csv`: encuestas de ejemplo.
- `data/sample_scraping.html`: fallback local de scraping.
- `app.log`: bitácora de errores/eventos (se crea al ejecutar la app).

## Flujo de ejecución (obligatorio)

La app ejecuta el pipeline únicamente al presionar **"Analizar datos"**:

1. Carga de datos (UI)
2. Validación de archivos
3. ETL
4. Análisis de reseñas
5. Cálculo de KPIs
6. Generación de dashboard
7. Exportación

## Notas funcionales

- Si no se cargan archivos, se usan datos de ejemplo automáticamente.
- Soporta CSV con delimitador `,` o `;` y archivos Excel (`.xlsx`, `.xlsm`, `.xltx`, `.xltm`).
- Si falla el parsing de un archivo cargado, la app muestra mensaje en UI y registra detalle en `app.log`.
- El scraping es controlado: intenta URL y, si falla, usa fallback local `data/sample_scraping.html`.

## Exportación

- **CSV**: dataset procesado.
- **PDF**: KPIs, resumen, insights y al menos dos gráficos (sentimiento y tópicos).
- El PDF se renderiza con `plotly + kaleido`.
