"""Aplicación Streamlit para análisis integrado de feedback hotelero."""

from __future__ import annotations

import random
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core.analytics import (
    build_automatic_insights,
    build_gap_analysis,
    compute_kpis_by_source,
    prepare_dataset,
    sentiment_distribution,
    temporal_volume,
    topic_distribution,
)
from core.database import (
    fetch_analysis_dataset,
    get_pending_feedback,
    hard_reset,
    init_db,
    insert_unified_feedback,
    log_event,
)
from core.nlp_processor import PROMPT_VERSION as NLP_PROMPT_VERSION
from core.nlp_processor import analyze_pending_feedback
from core.reporting import build_pdf_report
from core.sample_data import (
    SURVEY_SAMPLE_PATH,
    WEB_SAMPLE_PATH,
    ensure_sample_files,
    load_sample_dataframes,
)

random.seed(42)
np.random.seed(42)

PROMPT_VERSION_FIJO = "v1.0"


def registrar_evento_ui(evento: str, inicio: float | None, status: str) -> None:
    """Registra eventos UX en SQL/console sin interrumpir el flujo de UI."""
    latency_ms = None if inicio is None else (perf_counter() - inicio) * 1000
    try:
        log_event(
            event=evento,
            latency_ms=latency_ms,
            status=status,
            prompt_version="v1.0",
        )
    except Exception:
        pass


def inicializar_aplicacion() -> dict[str, bool]:
    """Inicializa base de datos y archivos de ejemplo."""
    init_db()
    return ensure_sample_files()


def leer_archivo_subido(uploaded_file: Any) -> pd.DataFrame:
    """Lee un archivo CSV o Excel subido en Streamlit."""
    if uploaded_file is None:
        return pd.DataFrame()

    suffix = Path(uploaded_file.name).suffix.lower()
    payload = uploaded_file.getvalue()

    if not payload:
        raise ValueError("El archivo está vacío.")

    if suffix == ".csv":
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(BytesIO(payload), encoding=encoding)
            except UnicodeDecodeError:
                continue
            except Exception as exc:
                raise ValueError(f"No se pudo leer el CSV: {exc}") from exc
        raise ValueError("No se pudo decodificar el CSV. Pruebe con UTF-8 o Latin-1.")

    if suffix in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(BytesIO(payload))
        except Exception as exc:
            raise ValueError(f"No se pudo leer el archivo Excel: {exc}") from exc

    raise ValueError("Formato no soportado. Use CSV, XLSX o XLS.")


def renderizar_mapeo_columnas(
    df: pd.DataFrame,
    definiciones: list[tuple[str, str, bool]],
    clave_base: str,
) -> dict[str, str | None]:
    """Renderiza mapeo manual de columnas y retorna el diccionario elegido."""
    opciones = ["-- Seleccione --"] + list(df.columns)
    resultado: dict[str, str | None] = {}

    for destino, etiqueta, requerido in definiciones:
        seleccion = st.selectbox(
            f"{etiqueta}{' *' if requerido else ''}",
            options=opciones,
            key=f"{clave_base}_{destino}",
        )
        resultado[destino] = None if seleccion == "-- Seleccione --" else seleccion

    return resultado


def normalizar_dataset_web(df: pd.DataFrame, mapeo: dict[str, str | None]) -> pd.DataFrame:
    """Normaliza dataset WEB al esquema unificado."""
    faltantes = [col for col in ("text", "rating", "date", "source_name") if not mapeo.get(col)]
    if faltantes:
        raise ValueError(
            "Faltan campos obligatorios en el mapeo WEB: " + ", ".join(sorted(faltantes))
        )

    text_col = str(mapeo["text"])
    rating_col = str(mapeo["rating"])
    date_col = str(mapeo["date"])
    source_col = str(mapeo["source_name"])

    base = pd.DataFrame(
        {
            "text": df[text_col].astype("string").fillna("").str.strip(),
            "rating": pd.to_numeric(df[rating_col], errors="coerce"),
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "source_name": df[source_col].astype("string").fillna("").str.strip(),
        }
    )

    base = base[base["text"].ne("") & base["source_name"].ne("") & base["date"].notna()].copy()
    base["date"] = base["date"].dt.strftime("%Y-%m-%d")
    base = base.sort_values(["date", "source_name", "text"], ascending=[True, True, True], kind="mergesort")
    return base.reset_index(drop=True)


def normalizar_dataset_encuesta(df: pd.DataFrame, mapeo: dict[str, str | None]) -> pd.DataFrame:
    """Normaliza dataset SURVEY al esquema unificado."""
    faltantes = [col for col in ("text", "date") if not mapeo.get(col)]
    if faltantes:
        raise ValueError(
            "Faltan campos obligatorios en el mapeo de encuestas: " + ", ".join(sorted(faltantes))
        )

    text_col = str(mapeo["text"])
    date_col = str(mapeo["date"])
    source_col = mapeo.get("source_name")
    rating_col = mapeo.get("rating")
    nps_col = mapeo.get("nps")
    csat_col = mapeo.get("csat")
    llegada_col = mapeo.get("llegada")

    if source_col:
        source_series = df[str(source_col)].astype("string").fillna("").str.strip()
        source_series = source_series.where(source_series.ne(""), "Encuesta interna")
    else:
        source_series = pd.Series(["Encuesta interna"] * len(df.index), index=df.index, dtype="string")

    nps_series = pd.to_numeric(df[str(nps_col)], errors="coerce") if nps_col else pd.Series(np.nan, index=df.index)
    csat_series = (
        pd.to_numeric(df[str(csat_col)], errors="coerce")
        if csat_col
        else pd.Series(np.nan, index=df.index)
    )

    if rating_col:
        rating_series = pd.to_numeric(df[str(rating_col)], errors="coerce")
    elif csat_col:
        rating_series = csat_series.copy()
    elif nps_col:
        rating_series = (nps_series / 2.0).clip(lower=1, upper=5)
    else:
        rating_series = pd.Series(np.nan, index=df.index)

    base = pd.DataFrame(
        {
            "text": df[text_col].astype("string").fillna("").str.strip(),
            "rating": rating_series,
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "source_name": source_series,
        }
    )

    incluir_metricas = bool(nps_col and csat_col and llegada_col)
    if incluir_metricas:
        base["nps"] = nps_series
        base["csat"] = csat_series
        base["llegada"] = pd.to_numeric(df[str(llegada_col)], errors="coerce")

    base = base[base["text"].ne("") & base["source_name"].ne("") & base["date"].notna()].copy()
    base["date"] = base["date"].dt.strftime("%Y-%m-%d")
    base = base.sort_values(["date", "source_name", "text"], ascending=[True, True, True], kind="mergesort")
    return base.reset_index(drop=True)


def renderizar_tabla_estado(df: pd.DataFrame) -> None:
    """Renderiza una tabla resumida de estado del pipeline."""
    if df is None or df.empty:
        resumen = pd.DataFrame(
            [
                {"Métrica": "Total registros", "Valor": 0},
                {"Métrica": "Pendientes NLP", "Valor": 0},
                {"Métrica": "Procesados NLP", "Valor": 0},
                {"Métrica": "Fuente WEB", "Valor": 0},
                {"Métrica": "Fuente SURVEY", "Valor": 0},
                {"Métrica": "Inconsistencias", "Valor": 0},
            ]
        )
        st.dataframe(resumen, use_container_width=True, hide_index=True)
        return

    total = int(len(df.index))
    pendientes = int(df["analysis_id"].isna().sum()) if "analysis_id" in df.columns else 0
    procesados = max(total - pendientes, 0)
    web = int(df["source_type"].astype(str).str.upper().eq("WEB").sum()) if "source_type" in df.columns else 0
    survey = (
        int(df["source_type"].astype(str).str.upper().eq("SURVEY").sum())
        if "source_type" in df.columns
        else 0
    )
    inconsistencias = (
        int(pd.to_numeric(df["inconsistency_flag"], errors="coerce").fillna(0).clip(lower=0).sum())
        if "inconsistency_flag" in df.columns
        else 0
    )

    resumen = pd.DataFrame(
        [
            {"Métrica": "Total registros", "Valor": total},
            {"Métrica": "Pendientes NLP", "Valor": pendientes},
            {"Métrica": "Procesados NLP", "Valor": procesados},
            {"Métrica": "Fuente WEB", "Valor": web},
            {"Métrica": "Fuente SURVEY", "Valor": survey},
            {"Métrica": "Inconsistencias", "Valor": inconsistencias},
        ]
    )
    st.dataframe(resumen, use_container_width=True, hide_index=True)


def construir_contexto_analitico() -> dict[str, Any]:
    """Construye todas las estructuras del dashboard."""
    raw_df = fetch_analysis_dataset()
    prepared_df = prepare_dataset(raw_df)

    kpi_df = compute_kpis_by_source(prepared_df)
    sentiment_df = sentiment_distribution(prepared_df)
    topic_df = topic_distribution(prepared_df)
    temporal_df = temporal_volume(prepared_df)
    gap = build_gap_analysis(prepared_df)
    insights = build_automatic_insights(kpi_df, gap)

    return {
        "raw_df": raw_df,
        "prepared_df": prepared_df,
        "kpi_df": kpi_df,
        "sentiment_df": sentiment_df,
        "topic_df": topic_df,
        "temporal_df": temporal_df,
        "gap": gap,
        "insights": insights,
    }


def _contexto_vacio() -> dict[str, Any]:
    """Retorna estructura analítica vacía para fallback de UI."""
    return {
        "raw_df": pd.DataFrame(),
        "prepared_df": pd.DataFrame(),
        "kpi_df": pd.DataFrame(),
        "sentiment_df": pd.DataFrame(),
        "topic_df": pd.DataFrame(),
        "temporal_df": pd.DataFrame(),
        "gap": {"web": {}, "survey": {}, "differences": {}, "summary": "Sin datos disponibles."},
        "insights": ["No hay datos suficientes para generar insights."],
    }


def _formatear_tabla_kpi(kpi_df: pd.DataFrame) -> pd.DataFrame:
    """Prepara tabla KPI para visualización amigable."""
    if kpi_df is None or kpi_df.empty:
        return pd.DataFrame(
            columns=[
                "Fuente",
                "Satisfacción llegada (%)",
                "NPS",
                "CSAT >= 4 (%)",
                "CES promedio",
                "Inconsistencia (%)",
            ]
        )

    tabla = kpi_df.copy()
    tabla["source_type"] = tabla["source_type"].astype(str).str.upper()
    tabla = tabla.rename(
        columns={
            "source_type": "Fuente",
            "sat_llegada_pct": "Satisfacción llegada (%)",
            "nps": "NPS",
            "csat_pct": "CSAT >= 4 (%)",
            "ces_promedio": "CES promedio",
            "inconsistencia_pct": "Inconsistencia (%)",
        }
    )

    for col in [
        "Satisfacción llegada (%)",
        "NPS",
        "CSAT >= 4 (%)",
        "CES promedio",
        "Inconsistencia (%)",
    ]:
        tabla[col] = pd.to_numeric(tabla[col], errors="coerce").fillna(0.0).round(2)

    return tabla.reset_index(drop=True)


def _nombre_archivo_reporte(hotel_name: str) -> str:
    """Genera nombre de archivo seguro para el reporte."""
    hotel = (hotel_name or "").strip() or "hotel_sin_nombre"
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", hotel).strip("_").lower()
    if not slug:
        slug = "hotel_sin_nombre"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"reporte_{slug}_{stamp}.pdf"


def ejecutar_app() -> None:
    """Renderiza la aplicación Streamlit principal."""
    st.set_page_config(
        page_title="Analítica Integrada Hotelera",
        layout="wide",
    )
    st.title("Analítica Integrada de Reputación y Operación Hotelera")
    st.caption("Pipeline unificado de ingesta, NLP, inspección y exportación en PDF.")

    try:
        flags = inicializar_aplicacion()
    except Exception as exc:
        st.error(f"No fue posible inicializar la aplicación: {exc}")
        st.stop()

    if NLP_PROMPT_VERSION != PROMPT_VERSION_FIJO:
        st.warning(
            "La versión de prompt del módulo NLP no coincide con la versión fija requerida "
            f"({PROMPT_VERSION_FIJO}). Valor detectado: {NLP_PROMPT_VERSION}."
        )

    with st.sidebar:
        st.header("Configuración")
        hotel_name = st.text_input("Nombre del Hotel", value="Hotel Demo")
        api_key = st.text_input("API Key de OpenAI", value="", type="password")

        st.markdown("---")
        st.subheader("Hard Reset")
        st.caption("Borra la base SQLite y reinicia el esquema completo.")
        confirm_reset = st.checkbox("Confirmo que quiero ejecutar Hard Reset")
        if st.button("Hard Reset", type="secondary", use_container_width=True):
            if not confirm_reset:
                st.warning("Debes marcar la confirmación antes de ejecutar Hard Reset.")
            else:
                reset_started_at = perf_counter()
                try:
                    hard_reset()
                    registrar_evento_ui("ui_hard_reset", reset_started_at, "SUCCESS")
                    st.session_state.pop("pdf_bytes", None)
                    st.success("Hard Reset ejecutado correctamente.")
                    st.rerun()
                except Exception as exc:
                    registrar_evento_ui("ui_hard_reset", reset_started_at, "FAILED")
                    st.error(f"No se pudo ejecutar Hard Reset: {exc}")

        st.markdown("---")
        st.caption(f"Prompt NLP fijo: {PROMPT_VERSION_FIJO}")
        st.caption(
            "Muestras en disco: "
            f"{WEB_SAMPLE_PATH} | {SURVEY_SAMPLE_PATH}"
        )

    tabs = st.tabs(
        [
            "Gestión de datos",
            "Procesamiento NLP",
            "Dashboard de inspección",
            "Exportación",
        ]
    )

    with tabs[0]:
        st.subheader("Gestión de datos")
        st.info(
            "Carga fuentes WEB y SURVEY con mapeo manual de columnas. "
            "La inserción es idempotente por hash (texto + fecha)."
        )

        creados = []
        if flags.get("web_created"):
            creados.append("WEB")
        if flags.get("survey_created"):
            creados.append("SURVEY")
        if creados:
            st.success("Archivos de muestra creados en este arranque: " + ", ".join(creados))
        else:
            st.caption("Archivos de muestra ya existentes: no se sobrescribieron.")

        try:
            estado_df = fetch_analysis_dataset()
        except Exception as exc:
            estado_df = pd.DataFrame()
            st.error(f"No se pudo consultar el estado actual: {exc}")
        st.markdown("**Estado actual del pipeline**")
        renderizar_tabla_estado(estado_df)

        st.markdown("---")
        col_muestra_1, col_muestra_2 = st.columns(2)
        with col_muestra_1:
            if st.button("Importar ejemplo WEB", use_container_width=True):
                sample_web_started_at = perf_counter()
                try:
                    web_df, _ = load_sample_dataframes()
                    web_map = {
                        "text": "Comentario",
                        "rating": "Calificación",
                        "date": "Fecha",
                        "source_name": "Fuente",
                    }
                    web_norm = normalizar_dataset_web(web_df, web_map)
                    insertados, ignorados = insert_unified_feedback(web_norm, source_type="WEB")
                    registrar_evento_ui("ui_import_sample_web", sample_web_started_at, "SUCCESS")
                    st.success(
                        f"Ejemplo WEB importado. Insertados: {insertados} | Ignorados: {ignorados}"
                    )
                    st.rerun()
                except Exception as exc:
                    registrar_evento_ui("ui_import_sample_web", sample_web_started_at, "FAILED")
                    st.error(f"No se pudo importar el ejemplo WEB: {exc}")

        with col_muestra_2:
            if st.button("Importar ejemplo SURVEY", use_container_width=True):
                sample_survey_started_at = perf_counter()
                try:
                    _, survey_df = load_sample_dataframes()
                    survey_map = {
                        "text": "Comentario",
                        "rating": "CSAT",
                        "date": "Fecha",
                        "source_name": "ID",
                        "nps": "NPS",
                        "csat": "CSAT",
                        "llegada": "Llegada",
                    }
                    survey_norm = normalizar_dataset_encuesta(survey_df, survey_map)
                    insertados, ignorados = insert_unified_feedback(survey_norm, source_type="SURVEY")
                    registrar_evento_ui("ui_import_sample_survey", sample_survey_started_at, "SUCCESS")
                    st.success(
                        f"Ejemplo SURVEY importado. Insertados: {insertados} | Ignorados: {ignorados}"
                    )
                    st.rerun()
                except Exception as exc:
                    registrar_evento_ui("ui_import_sample_survey", sample_survey_started_at, "FAILED")
                    st.error(f"No se pudo importar el ejemplo SURVEY: {exc}")

        st.markdown("---")
        st.markdown("### Carga manual: reseñas WEB")
        web_file = st.file_uploader(
            "Sube reseñas web (CSV/XLSX/XLS)",
            type=["csv", "xlsx", "xls"],
            key="web_file",
        )
        if web_file is not None:
            try:
                web_raw = leer_archivo_subido(web_file)
                if web_raw.empty:
                    st.warning("El archivo WEB no contiene filas.")
                else:
                    st.dataframe(web_raw.head(20), use_container_width=True)
                    st.caption(f"Filas detectadas: {len(web_raw.index)}")
                    st.markdown("Mapeo manual de columnas WEB")
                    web_mapping = renderizar_mapeo_columnas(
                        web_raw,
                        [
                            ("text", "Columna de comentario", True),
                            ("rating", "Columna de rating/calificación", True),
                            ("date", "Columna de fecha", True),
                            ("source_name", "Columna de fuente/plataforma", True),
                        ],
                        "map_web",
                    )
                    if st.button("Importar WEB a SQLite", key="import_web_btn"):
                        manual_web_started_at = perf_counter()
                        try:
                            web_norm = normalizar_dataset_web(web_raw, web_mapping)
                            insertados, ignorados = insert_unified_feedback(web_norm, source_type="WEB")
                            registrar_evento_ui("ui_import_manual_web", manual_web_started_at, "SUCCESS")
                            st.success(
                                f"Carga WEB completada. Insertados: {insertados} | Ignorados: {ignorados}"
                            )
                            st.rerun()
                        except Exception as exc:
                            registrar_evento_ui("ui_import_manual_web", manual_web_started_at, "FAILED")
                            st.error(f"Error al importar WEB: {exc}")
            except Exception as exc:
                st.error(f"No se pudo procesar el archivo WEB: {exc}")

        st.markdown("---")
        st.markdown("### Carga manual: encuestas internas")
        survey_file = st.file_uploader(
            "Sube encuestas internas (CSV/XLSX/XLS)",
            type=["csv", "xlsx", "xls"],
            key="survey_file",
        )
        if survey_file is not None:
            try:
                survey_raw = leer_archivo_subido(survey_file)
                if survey_raw.empty:
                    st.warning("El archivo SURVEY no contiene filas.")
                else:
                    st.dataframe(survey_raw.head(20), use_container_width=True)
                    st.caption(f"Filas detectadas: {len(survey_raw.index)}")
                    st.markdown("Mapeo manual de columnas SURVEY")
                    survey_mapping = renderizar_mapeo_columnas(
                        survey_raw,
                        [
                            ("text", "Columna de comentario", True),
                            ("date", "Columna de fecha", True),
                            ("rating", "Columna de rating (opcional)", False),
                            ("source_name", "Columna de identificador/fuente (opcional)", False),
                            ("nps", "Columna NPS (opcional)", False),
                            ("csat", "Columna CSAT (opcional)", False),
                            ("llegada", "Columna de llegada (opcional)", False),
                        ],
                        "map_survey",
                    )

                    if st.button("Importar SURVEY a SQLite", key="import_survey_btn"):
                        manual_survey_started_at = perf_counter()
                        try:
                            survey_norm = normalizar_dataset_encuesta(survey_raw, survey_mapping)
                            if not (
                                survey_mapping.get("nps")
                                and survey_mapping.get("csat")
                                and survey_mapping.get("llegada")
                            ):
                                st.warning(
                                    "No se mapearon NPS+CSAT+Llegada completos. "
                                    "Se insertará feedback sin métricas de encuesta."
                                )
                            insertados, ignorados = insert_unified_feedback(
                                survey_norm,
                                source_type="SURVEY",
                            )
                            registrar_evento_ui("ui_import_manual_survey", manual_survey_started_at, "SUCCESS")
                            st.success(
                                "Carga SURVEY completada. "
                                f"Insertados: {insertados} | Ignorados: {ignorados}"
                            )
                            st.rerun()
                        except Exception as exc:
                            registrar_evento_ui("ui_import_manual_survey", manual_survey_started_at, "FAILED")
                            st.error(f"Error al importar SURVEY: {exc}")
            except Exception as exc:
                st.error(f"No se pudo procesar el archivo SURVEY: {exc}")

    with tabs[1]:
        st.subheader("Procesamiento NLP")
        st.caption(
            "Analiza todos los pendientes en orden ascendente por fecha. "
            f"Versión de prompt en uso: {PROMPT_VERSION_FIJO}."
        )

        try:
            pending_df = get_pending_feedback()
            pending_count = int(len(pending_df.index))
        except Exception:
            pending_df = pd.DataFrame()
            pending_count = 0

        st.metric("Pendientes actuales", pending_count)
        if pending_count > 0:
            st.dataframe(pending_df.head(25), use_container_width=True)

        if st.button("Analizar todos los pendientes", type="primary"):
            nlp_started_at = perf_counter()
            if not api_key.strip():
                registrar_evento_ui("ui_process_nlp_from_ui", nlp_started_at, "FAILED")
                st.error("Ingresa la API Key de OpenAI en la barra lateral.")
            else:
                try:
                    with st.spinner("Procesando feedback pendiente con NLP..."):
                        resumen = analyze_pending_feedback(api_key=api_key.strip())

                    registrar_evento_ui("ui_process_nlp_from_ui", nlp_started_at, "SUCCESS")
                    st.success("Procesamiento NLP completado.")
                    st.write(
                        {
                            "total_pendiente": int(resumen.get("total_pending", 0)),
                            "procesados_ok": int(resumen.get("processed_success", 0)),
                            "procesados_fallidos": int(resumen.get("processed_failed", 0)),
                            "fallback_usado": int(resumen.get("used_fallback", 0)),
                        }
                    )
                    st.rerun()
                except Exception as exc:
                    registrar_evento_ui("ui_process_nlp_from_ui", nlp_started_at, "FAILED")
                    st.error(f"Error durante el procesamiento NLP: {exc}")

    with tabs[2]:
        st.subheader("Dashboard de inspección")

        try:
            contexto = construir_contexto_analitico()
        except Exception as exc:
            st.error(f"No se pudo construir el dashboard: {exc}")
            contexto = _contexto_vacio()

        raw_df = contexto["raw_df"]
        kpi_df = contexto["kpi_df"]
        sentiment_df = contexto["sentiment_df"]
        topic_df = contexto["topic_df"]
        temporal_df = contexto["temporal_df"]
        gap = contexto["gap"]
        insights = contexto["insights"]

        tabla_kpi = _formatear_tabla_kpi(kpi_df)

        global_row = (
            kpi_df[kpi_df["source_type"].astype(str).str.upper().eq("GLOBAL")]
            if not kpi_df.empty
            else pd.DataFrame()
        )
        if global_row.empty:
            nps_val = csat_val = sat_val = incons_val = 0.0
        else:
            nps_val = float(global_row["nps"].iloc[0])
            csat_val = float(global_row["csat_pct"].iloc[0])
            sat_val = float(global_row["sat_llegada_pct"].iloc[0])
            incons_val = float(global_row["inconsistencia_pct"].iloc[0])

        col_1, col_2, col_3, col_4 = st.columns(4)
        col_1.metric("NPS global", f"{nps_val:.1f}")
        col_2.metric("CSAT >= 4 global", f"{csat_val:.1f}%")
        col_3.metric("Satisfacción llegada global", f"{sat_val:.1f}%")
        col_4.metric("Inconsistencia global", f"{incons_val:.1f}%")

        st.markdown("**KPIs por fuente**")
        st.dataframe(tabla_kpi, use_container_width=True, hide_index=True)

        st.markdown("**Distribución de sentimiento**")
        if sentiment_df.empty:
            st.info("No hay resultados de sentimiento para mostrar.")
        else:
            fig_sent = px.bar(
                sentiment_df,
                x="sentiment",
                y="count",
                color="source_type",
                barmode="group",
                template="plotly_white",
                category_orders={"sentiment": ["Positivo", "Neutral", "Negativo"]},
                labels={
                    "sentiment": "Sentimiento",
                    "count": "Cantidad",
                    "source_type": "Fuente",
                },
                title="Sentimiento por fuente",
            )
            st.plotly_chart(fig_sent, use_container_width=True)

        st.markdown("**Distribución de tópicos**")
        if topic_df.empty:
            st.info("No hay resultados de tópicos para mostrar.")
        else:
            fig_topic = px.bar(
                topic_df,
                x="topic",
                y="count",
                color="source_type",
                barmode="group",
                template="plotly_white",
                labels={
                    "topic": "Tópico",
                    "count": "Cantidad",
                    "source_type": "Fuente",
                },
                title="Tópicos más frecuentes por fuente",
            )
            fig_topic.update_layout(xaxis_tickangle=-20)
            st.plotly_chart(fig_topic, use_container_width=True)

        st.markdown("**Evolución temporal**")
        if temporal_df.empty:
            st.info("No hay datos temporales para mostrar.")
        else:
            fig_temporal = px.line(
                temporal_df,
                x="date",
                y="count",
                color="source_type",
                markers=True,
                template="plotly_white",
                labels={"date": "Fecha", "count": "Volumen", "source_type": "Fuente"},
                title="Volumen de feedback por fecha",
            )
            st.plotly_chart(fig_temporal, use_container_width=True)

        st.markdown("**Resumen de gap WEB vs SURVEY**")
        st.info(str(gap.get("summary", "Sin resumen de gap disponible.")))
        gap_rows = pd.DataFrame(
            [
                {
                    "Fuente": "WEB",
                    "Total cualitativo": int(gap.get("web", {}).get("total", 0)),
                    "Negativo (%)": float(gap.get("web", {}).get("negative_pct", 0.0)),
                    "Positivo (%)": float(gap.get("web", {}).get("positive_pct", 0.0)),
                    "Tópico top": gap.get("web", {}).get("top_topic") or "N/D",
                },
                {
                    "Fuente": "SURVEY",
                    "Total cualitativo": int(gap.get("survey", {}).get("total", 0)),
                    "Negativo (%)": float(gap.get("survey", {}).get("negative_pct", 0.0)),
                    "Positivo (%)": float(gap.get("survey", {}).get("positive_pct", 0.0)),
                    "Tópico top": gap.get("survey", {}).get("top_topic") or "N/D",
                },
            ]
        )
        st.dataframe(gap_rows, use_container_width=True, hide_index=True)

        st.markdown("**Insights automáticos**")
        if not insights:
            st.caption("No se pudieron generar insights automáticos.")
        else:
            for idx, insight in enumerate(insights, start=1):
                st.write(f"{idx}. {insight}")

        with st.expander("Ver muestra del dataset consolidado", expanded=False):
            st.dataframe(raw_df.head(50), use_container_width=True)

    with tabs[3]:
        st.subheader("Exportación")
        st.caption("Genera un PDF ejecutivo con KPIs, distribución cualitativa y recomendaciones.")

        try:
            contexto_export = construir_contexto_analitico()
        except Exception as exc:
            st.error(f"No se pudo preparar la exportación: {exc}")
            contexto_export = _contexto_vacio()

        if st.button("Generar reporte PDF", type="primary"):
            pdf_started_at = perf_counter()
            try:
                with st.spinner("Construyendo reporte PDF..."):
                    pdf_bytes = build_pdf_report(
                        hotel_name=hotel_name,
                        kpi_table=contexto_export["kpi_df"],
                        sentiment_df=contexto_export["sentiment_df"],
                        topic_df=contexto_export["topic_df"],
                        gap=contexto_export["gap"],
                        insights=contexto_export["insights"],
                    )

                st.session_state["pdf_bytes"] = pdf_bytes
                registrar_evento_ui("ui_generate_pdf", pdf_started_at, "SUCCESS")
                st.success("Reporte PDF generado correctamente.")
            except Exception as exc:
                registrar_evento_ui("ui_generate_pdf", pdf_started_at, "FAILED")
                st.error(f"No se pudo generar el PDF: {exc}")

        pdf_payload = st.session_state.get("pdf_bytes")
        if pdf_payload:
            st.download_button(
                label="Descargar reporte PDF",
                data=pdf_payload,
                file_name=_nombre_archivo_reporte(hotel_name),
                mime="application/pdf",
            )
        else:
            st.caption("Genera un reporte para habilitar la descarga.")


if __name__ == "__main__":
    ejecutar_app()
