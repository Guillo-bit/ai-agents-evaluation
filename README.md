# ai-agents-evaluation

# Evaluación Comparativa de Agentes de IA Generativa para la Construcción Automatizada de Software

## Caso de Estudio: Monitoreo de la Calidad Hotelera

Este repositorio contiene el framework experimental desarrollado para el Proyecto Integrador de Ingeniería en Ciencias de la Computación (USFQ). El sistema evalúa la eficiencia, resiliencia y calidad del código generado por LLMs utilizando dos estrategias de instigación: Secciones y Subagentes.

## Requisitos Previos y Dependencias

Para la ejecución del pipeline, es indispensable contar con las siguientes herramientas instaladas:

* **Codex CLI:** [Instalación y Documentación](https://github.com/microsoft/codex-cli)
* **Claude CLI:** [Instalación vía npm](https://www.npmjs.com/package/@anthropic-ai/claude-code)
* **Opik (comet.com):** [Guía de inicio rápido](https://www.comet.com/docs/opik/)
* **Docker Desktop:** Necesario para correr el contenedor local de Opik (si se opta por la versión self-hosted). [Descargar Docker](https://www.docker.com/products/docker-desktop/)

## Instrucciones de Configuración

1.  **Entorno Virtual:** Se debe activar un entorno virtual de Python antes de instalar las dependencias:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```
2.  **Variables de Entorno:** Exportar la API Key de Opik (o la plataforma de observabilidad configurada en el lanzador):
    ```bash
    export OPIK_API_KEY="tu_clave_aqui"
    ```

## Guía de Carpetas y Archivos

* **lanzador.py:** Script principal que orquesta las 40 ejecuciones experimentales.
* **/spec:** Contiene las especificaciones técnicas (Unified SPEC 2.0) que sirven de prompt base para los agentes.
* **/data:** Datasets de prueba (`dummy_reviews.csv`, `dummy_survey.csv`) utilizados para validar la lógica de los programas generados.
* **/utils:** Scripts de auditoría automatizada que calculan el Confidence Score (CS), analizan logs y verifican la calidad del código con Pylint y Bandit.
* **/runs:** Directorio donde se almacenan las aplicaciones generadas en cada iteración del experimento.
* **/results:** Archivos CSV consolidados con todas las métricas de tokens, costos y rendimiento.
* **/reports:** Contiene el análisis estadístico detallado (Jupyter Notebook) y las gráficas comparativas.

## Notas Técnicas e Incidentes Conocidos (Known Issues)

1.  **Acceso de Claude:** El comando almacenado en `lanzador.py` para invocar a Claude depende estrechamente de la versión específica de la CLI instalada. Antes de ejecutar, se debe garantizar que el agente tenga permisos de escritura indiscriminados sobre la carpeta del proyecto para evitar bloqueos de seguridad.
2.  **Componentes Preliminares:** Todo el contenido dentro de `results/preliminar/`, `data/preliminar/` y el script `run_with_opik.py` fue diseñado exclusivamente para testar la escalabilidad inicial del pipeline. Estos componentes no forman parte de la evaluación final y podrían no ser compatibles con la estructura actual del `lanzador.py`.

## Resumen Ejecutivo de la Investigación

En este proyecto se implementó un flujo de trabajo que automatiza la creación de software analítico. Se comparó el desempeño de Claude contra Codex, determinando que la segmentación por **Secciones** reduce drásticamente el consumo de tokens y mejora la estabilidad de la aplicación final frente a la arquitectura de **Subagentes**, la cual tiende a la redundancia y a un incremento elevado en los costos operativos.

## Metodología Experimental y Métricas

La evaluación se basa en el **Confidence Score (CS)**, una métrica compuesta diseñada para este estudio que pondera cuatro dimensiones clave del software generado:

1. **Funcionalidad (F - 40%):** Tasa de éxito en pruebas de compilación, importación y ejecución de lógica básica.
2. **Calidad de Código (Q - 25%):** Evaluación estática mediante *Pylint* (estilo y mantenibilidad) y penalizaciones por vulnerabilidades detectadas por *Bandit*.
3. **Resiliencia (R - 20%):** Capacidad del agente para realizar "self-repair" tras errores de ejecución y recuperaciones exitosas documentadas en logs.
4. **Eficiencia (E - 15%):** Ratio entre la calidad obtenida y el consumo de recursos (tokens/duración), normalizado logarítmicamente.

### Procedimiento de Ejecución
El pipeline sigue un flujo determinista:
- **Fase de Preparación:** Limpieza de entorno y carga de SPEC 2.0.
- **Fase de Generación:** Ejecución de 10 iteraciones por cada combinación (Agente x Estrategia).
- **Fase de Auditoría:** Ejecución secuencial de los scripts en `/utils` para procesar los resultados de las 40 apps.
- **Fase de Consolidación:** Generación del `master_consolidado.csv` para el análisis estadístico final.

## Análisis de Hallazgos y Resultados

Tras procesar las 40 ejecuciones experimentales y consolidar las métricas de observabilidad, se obtuvieron los siguientes resultados clave:

### Comparativa de Desempeño (Confidence Score)
El análisis estadístico demuestra una estabilidad superior en la estrategia de **Secciones**, especialmente al utilizar modelos de alta capacidad:

| Agente | Estrategia | CS (Media) | CS (Mín/Máx) | Costo Promedio (USD) |
| :--- | :--- | :--- | :--- | :--- |
| **Claude Opus 4.6** | **Secciones** | **67.75** | 64.88 - 68.90 | **$14.62** |
| Claude Opus 4.6 | Subagentes | 65.66 | 58.26 - 69.35 | $31.84 |
| Codex | Secciones | 68.12 | 63.47 - 77.70 | $44.48 |
| Codex | Subagentes | 62.61 | 55.40 - 68.20 | $62.15 |

### Conclusiones Técnicas Principales
1. **Eficiencia de Costos:** La arquitectura de **Subagentes** incrementó el consumo de tokens en un **117.8%** en comparación con Secciones, sin que esto se tradujera en una mejora significativa de la calidad o funcionalidad.
2. **Resiliencia Operativa:** Claude demostró una desviación estándar mucho menor (1.17) en la estrategia de Secciones, lo que garantiza resultados predecibles para entornos de producción de software.
3. **Puntos de Falla en Subagentes:** Se identificó que la orquestación múltiple genera una "fragmentación de contexto", donde el agente pierde la trazabilidad de las variables globales definidas en archivos previos, aumentando los errores de importación.

## Visualizaciones Destacadas
El repositorio incluye en la carpeta `/reports/images` gráficas fundamentales para la defensa:
* **01_boxplot_cs_comparativo.png:** Visualización de la variabilidad del Confidence Score.
* **03_dispersion_costo_calidad.png:** Relación entre el gasto de tokens y la calidad del código entregado.
* **04_heatmap_correlacion.png:** Análisis de cómo la eficiencia y la resiliencia impactan el éxito final del software.

## Consideraciones de Reproducibilidad
- **Determinismo:** Se implementaron semillas aleatorias (`random.seed(42)`) en el SPEC para reducir la varianza, aunque la naturaleza estocástica de los LLMs puede introducir ligeros cambios en la redacción del código.
- **Vigencia:** Los cálculos de costo reflejan los precios de API vigentes a mayo de 2026.

---
**Autor:** Alexis Guillermo Tapia Buenaño  
**Director:** Daniel Riofrío, PhD.  
**Institución:** Universidad San Francisco de Quito (USFQ)


