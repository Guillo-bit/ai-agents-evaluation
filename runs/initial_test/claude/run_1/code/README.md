# Hotel Reputation Analyzer

Aplicacion web para analizar la reputacion de un hotel a partir de resenas y encuestas.

## Instalacion

```bash
pip install -r requirements.txt
```

## Ejecucion

```bash
python3 -m streamlit run app.py
```

## Uso

1. Opcionalmente, carga archivos CSV/Excel de resenas y/o encuestas en la barra lateral.
2. Presiona **Analizar datos** para ejecutar el pipeline completo.
3. Revisa el dashboard con KPIs, graficos de sentimiento y topicos, inconsistencias e insights.
4. Exporta los resultados como CSV o PDF.

## Estructura

| Archivo | Descripcion |
|---------|-------------|
| `app.py` | Aplicacion principal Streamlit |
| `etl.py` | Carga, validacion y limpieza de datos |
| `analysis.py` | Sentimiento, topicos e inconsistencias |
| `kpis.py` | Calculo de NPS, CSAT, CES, Arrival |
| `export.py` | Exportacion CSV y PDF |
| `data/` | Datos de ejemplo |

## Datos de ejemplo

Si no se cargan archivos, la app usa automaticamente los datos en `data/`.
