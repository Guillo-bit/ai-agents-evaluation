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

---
**Autor:** Alexis Guillermo Tapia Buenaño  
**Director:** Daniel Riofrío, PhD.  
**Institución:** Universidad San Francisco de Quito (USFQ)