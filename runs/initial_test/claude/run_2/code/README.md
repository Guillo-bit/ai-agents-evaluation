# Hotel Reputation Analyzer

Aplicacion web local para analizar la reputacion de un hotel a partir de resenas y encuestas.

## Requisitos

- Python 3.10+

## Instalacion

```bash
pip install -r requirements.txt
```

## Ejecucion

```bash
python3 -m streamlit run app.py
```

## Estructura

```
app.py              # Aplicacion principal Streamlit
etl.py              # Carga, validacion y limpieza de datos
analysis.py         # Sentimiento, topicos, inconsistencias, insights
kpis.py             # Calculo de NPS, CSAT, CES, Arrival
export.py           # Exportacion CSV y PDF
requirements.txt    # Dependencias
data/               # Datos de ejemplo
  reviews_sample.csv
  surveys_sample.csv
  sample_scraping.html
```

## Uso

1. Ejecutar la app con el comando indicado
2. Opcionalmente cargar archivos CSV/Excel de resenas y encuestas
3. Presionar "Analizar datos" para ejecutar el pipeline
4. Revisar dashboard, KPIs e insights
5. Exportar resultados en CSV o PDF
