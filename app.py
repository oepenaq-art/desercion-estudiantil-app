from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import fbeta_score, precision_score, recall_score

from utils.catalogs import (
    BINARY_LABELS,
    FEATURE_LABELS_ES,
    NOMINAL_CATALOGS,
    PRESETS_ESTUDIANTES,
    formatear_codigo_nominal,
    formatear_feature_shap,
)
from utils.data_loader import (
    COLORES_TARGET,
    MAPA_CLASES_ES,
    VARS_DISCRETAS,
    VARS_CONTINUAS,
    VARS_NOMINALES,
    cargar_dataset,
)
from utils.eda_views import (
    render_eda_paso1,
    render_eda_paso2_binarias_continuas,
    render_eda_paso2_discretas_ecdf,
    render_eda_paso2_nominales_pearson,
    render_eda_paso3_heatmaps,
)
from utils.excel_loader import (
    detectar_etiquetas_estudiantes,
    extraer_valores_fila_excel,
    filtrar_indices_por_nombre,
    generar_excel_plantilla,
    leer_archivo_estudiantes,
)
from utils.gemini_agent import (
    AUTO_MODEL_OPTION,
    MODELOS_GEMINI_DISPONIBLES,
    analizar_prediccion_con_gemini,
    consultar_agente_chat,
    generar_resumen_deterministico,
    listar_modelos_disponibles,
    probar_conexion_gemini,
    resolver_api_key,
    serializar_contexto_prediccion,
)
from utils.model_service import (
    cargar_artefactos_modelo,
    construir_dataframe_entrada,
    evaluar_estudiante,
    obtener_explainer,
)
from utils.welcome_view import render_pantalla_inicio

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS
# ==============================================================================

st.set_page_config(
    page_title="Alerta Temprana de Deserción Estudiantil | ML + Gemini",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 3.4rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: #FFFFFF;
        padding: 1.65rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.10);
    }
    .hero-card h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.45rem 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-card p {
        color: #E2E8F0;
        margin: 0;
        font-size: 0.98rem;
        line-height: 1.5;
    }
    .badge-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #F8FAFC;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-right: 0.45rem;
        margin-bottom: 0.6rem;
    }
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .decision-banner {
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .cf-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        line-height: 1.25 !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.84rem !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PAGINAS = [
    "🏠 Resumen Ejecutivo",
    "🎯 Simulador + Agente IA",
    "📊 EDA Completo del Notebook",
    "🧠 Modelo, Métricas & SHAP",
    "🤖 Asistente IA (Gemini)",
]


# ==============================================================================
# CARGA CACHEADA DE RECURSOS
# ==============================================================================


@st.cache_data(show_spinner="Cargando dataset institucional...")
def get_dataset() -> pd.DataFrame:
    return cargar_dataset(cast_nominales=False)


@st.cache_resource(show_spinner="Cargando modelo ML y artefactos de evaluación...")
def get_artefactos():
    artefacto, evaluacion, benchmarks = cargar_artefactos_modelo()
    explainer = obtener_explainer(artefacto["pipeline"])
    return artefacto, evaluacion, benchmarks, explainer


# ==============================================================================
# GESTIÓN DE ESTADO Y CALLBACKS
# ==============================================================================


def _inicializar_estado(plantilla_base: dict[str, Any]) -> None:
    st.session_state.setdefault("vista_app", "inicio")
    st.session_state.setdefault("modo_simulador", "manual")
    if "nav_pagina" not in st.session_state:
        st.session_state["nav_pagina"] = PAGINAS[0]
    primer_preset = next(iter(PRESETS_ESTUDIANTES))
    if "preset_activo" not in st.session_state:
        st.session_state["preset_activo"] = primer_preset
        default_overrides = PRESETS_ESTUDIANTES[primer_preset]["overrides"]
        for col, base_val in plantilla_base.items():
            st.session_state[f"f_{col}"] = default_overrides.get(col, base_val)
    else:
        for col, base_val in plantilla_base.items():
            if f"f_{col}" not in st.session_state:
                st.session_state[f"f_{col}"] = base_val

    st.session_state.setdefault("gemini_analysis_cache", {})
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("gemini_test_status", None)
    st.session_state.setdefault("excel_resumen_carga", None)


def _aplicar_preset(nombre_preset: str, plantilla_base: dict[str, Any]) -> None:
    preset = PRESETS_ESTUDIANTES[nombre_preset]
    overrides = preset["overrides"]
    for col, base_val in plantilla_base.items():
        st.session_state[f"f_{col}"] = overrides.get(col, base_val)
    st.session_state["preset_activo"] = nombre_preset
    st.session_state["excel_resumen_carga"] = None
    st.session_state.pop("last_eval", None)
    st.session_state.pop("last_context", None)


def _entrar_simulador(modo: str) -> None:
    st.session_state["vista_app"] = "plataforma"
    st.session_state["nav_pagina"] = PAGINAS[1]
    st.session_state["modo_simulador"] = modo


def _entrar_plataforma_completa() -> None:
    st.session_state["vista_app"] = "plataforma"
    st.session_state["nav_pagina"] = PAGINAS[0]


def _volver_inicio() -> None:
    st.session_state["vista_app"] = "inicio"


def _cargar_estudiante_desde_excel(
    fila: pd.Series,
    etiqueta_estudiante: str,
    plantilla_base: dict[str, Any],
    columnas_modelo: list[str],
    opciones_nominales: dict[str, list[int]],
) -> None:
    valores, resumen = extraer_valores_fila_excel(
        fila=fila,
        plantilla_base=plantilla_base,
        columnas_modelo=columnas_modelo,
        opciones_nominales=opciones_nominales,
    )
    for col, val in valores.items():
        st.session_state[f"f_{col}"] = val
    st.session_state["preset_activo"] = f"📥 Excel: {etiqueta_estudiante}"
    st.session_state["excel_resumen_carga"] = {
        "estudiante": etiqueta_estudiante,
        **resumen,
    }
    st.session_state.pop("last_eval", None)
    st.session_state.pop("last_context", None)


def _asegurar_evaluacion_inicial(artefacto: dict[str, Any], explainer: shap.TreeExplainer) -> None:
    """Evalúa desde el estado actual antes del sidebar para evitar desfase de 1 rerun al cambiar preset."""
    if "last_eval" not in st.session_state:
        valores_init = {col: st.session_state[f"f_{col}"] for col in artefacto["columnas_entrada"]}
        _registrar_y_evaluar(
            valores_init,
            artefacto,
            explainer,
            origen_perfil=st.session_state.get("preset_activo", next(iter(PRESETS_ESTUDIANTES))),
        )


def _ir_a_pagina(nombre_pagina: str) -> None:
    st.session_state["nav_pagina"] = nombre_pagina


def _hash_entrada(df_entrada: pd.DataFrame) -> str:
    payload = df_entrada.iloc[0].to_dict()
    serializado = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(serializado.encode("utf-8")).hexdigest()[:16]


def _registrar_y_evaluar(
    valores_usuario: dict[str, Any],
    artefacto: dict[str, Any],
    explainer: shap.TreeExplainer,
    origen_perfil: str,
) -> None:
    df_entrada = construir_dataframe_entrada(
        valores_usuario,
        artefacto["plantilla_base"],
        artefacto["columnas_entrada"],
    )
    resultado = evaluar_estudiante(df_entrada, artefacto, explainer)
    eval_hash = _hash_entrada(df_entrada)
    ctx = serializar_contexto_prediccion(resultado, perfil_nombre=origen_perfil)

    st.session_state["last_eval"] = resultado
    st.session_state["last_context"] = ctx
    st.session_state["last_eval_hash"] = eval_hash


# ==============================================================================
# COMPONENTES DE BARRA LATERAL
# ==============================================================================


def render_sidebar(artefacto: dict[str, Any], evaluacion: dict[str, Any]) -> tuple[str | None, str]:
    with st.sidebar:
        st.markdown("## 🎓 Alerta Temprana IA")
        st.caption("Universidad EIA · Educación Superior")

        if st.session_state.get("vista_app", "inicio") != "inicio":
            st.button(
                "🏛️ Volver a Pantalla de Inicio",
                on_click=_volver_inicio,
                width="stretch",
                key="sidebar_btn_home",
            )

        metricas_test = evaluacion["metricas_test"]
        umbral_pct = artefacto["umbral_alerta_dropout"] * 100
        st.markdown(
            f"""
            <div class="section-card" style="padding:0.85rem 1rem;">
                <div style="font-size:0.78rem; color:#64748B; font-weight:600; text-transform:uppercase;">Modelo en Producción</div>
                <div style="font-size:0.98rem; font-weight:700; color:#0F172A; margin:0.15rem 0;">{artefacto['modelo_nombre']}</div>
                <div style="font-size:0.84rem; color:#334155;">
                    • Umbral operativo F₂: <b>{umbral_pct:.1f}%</b><br>
                    • PR-AUC Test: <b>{metricas_test['pr_auc_test']:.4f}</b><br>
                    • Sensibilidad (Recall): <b>{metricas_test['recall_umbral']*100:.1f}%</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 🤖 Agente de tu cuenta Gemini")
        st.text_input(
            "API Key de Gemini",
            type="password",
            key="sidebar_gemini_key",
            placeholder="AIza...",
            help=(
                "Tu clave vive únicamente en la memoria de esta sesión (o en Secrets al desplegar). "
                "Nunca se almacena en el código ni en Git."
            ),
        )
        api_key, origen_key = resolver_api_key(st.session_state.get("sidebar_gemini_key", ""))
        opciones_modelos = MODELOS_GEMINI_DISPONIBLES
        if api_key:
            key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
            modelos_cache = st.session_state.setdefault("gemini_models_cache", {})
            if key_hash not in modelos_cache:
                modelos_cache[key_hash] = listar_modelos_disponibles(api_key)
            opciones_modelos = modelos_cache[key_hash]

        modelo_gemini = st.selectbox(
            "Modelo Gemini",
            options=opciones_modelos,
            index=0,
            key="sidebar_gemini_model",
        )

        if api_key:
            st.success(f"🟢 Conectado ({origen_key})")
        else:
            st.warning("🟡 Sin API Key — El modelo ML funciona al 100%, y al pegar tu clave activarás el análisis IA.")

        if st.button("🔌 Probar conexión Gemini", disabled=not bool(api_key), width="stretch"):
            with st.spinner("Verificando conexión con Gemini..."):
                ok, msg = probar_conexion_gemini(api_key, modelo_gemini)
            st.session_state["gemini_test_status"] = (ok, msg)

        if st.session_state.get("gemini_test_status"):
            ok, msg = st.session_state["gemini_test_status"]
            if ok:
                st.info(msg)
            else:
                st.error(msg)

        st.caption(
            "¿No tienes clave aún? Consíguela gratis en [Google AI Studio](https://aistudio.google.com/apikey)."
        )

        st.divider()
        st.markdown("### 📡 Contexto Capturado")
        if "last_context" in st.session_state:
            ctx = st.session_state["last_context"]
            p_drop = ctx["probabilidades_porcentaje"]["Dropout"]
            st.caption(
                f"Estudiante activo en memoria:\n**{ctx['origen_perfil']}**\n\n"
                f"• `P(Dropout)`: **{p_drop:.2f}%**\n"
                f"• Decisión: **{ctx['nivel_riesgo']}**"
            )
        else:
            st.caption("Aún no se ha ejecutado una predicción en el simulador.")

        st.divider()
        st.caption(
            "Repo listo para `oepenaq-art` en **Streamlit Community Cloud** "
            "(ver sección de despliegue en `README.md`)."
        )

    return api_key, modelo_gemini


# ==============================================================================
# PÁGINA 1: RESUMEN EJECUTIVO
# ==============================================================================


def render_resumen_ejecutivo(df: pd.DataFrame, artefacto: dict[str, Any], evaluacion: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <span class="badge-pill">Machine Learning + SHAP</span>
            <span class="badge-pill">Agente Gemini Integrado</span>
            <span class="badge-pill">UCI Higher Ed Dataset (n = 4,424)</span>
            <h1>Sistema de Alerta Temprana de Deserción Estudiantil</h1>
            <p>
                Plataforma analítica e interactiva basada en el mejor modelo del estudio
                (<b>HistGradientBoosting Tuned</b>), calibrado bajo criterio operativo <b>F₂</b> para maximizar la
                detección temprana de estudiantes en riesgo al cierre del primer año universitario.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m_test = evaluacion["metricas_test"]
    tasa_dropout = (df["Target"] == "Dropout").mean() * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cohorte Analizada", f"{len(df):,}", "0 nulos · 0 duplicados")
    k2.metric("Tasa Histórica de Deserción", f"{tasa_dropout:.2f}%", f"{(df['Target']=='Dropout').sum():,} estudiantes")
    k3.metric("PR-AUC en Test (n=885)", f"{m_test['pr_auc_test']:.4f}", "2.8× sobre prevalencia base")
    k4.metric(
        f"Recall Operativo (τ={artefacto['umbral_alerta_dropout']*100:.0f}%)",
        f"{m_test['recall_umbral']*100:.2f}%",
        f"Precision {m_test['precision_umbral']*100:.1f}% · F2 {m_test['f2_umbral']:.4f}",
    )

    st.markdown("")
    col_izq, col_der = st.columns([1.15, 1.0])

    with col_izq:
        st.markdown("#### 🎯 Problema y Criterio de Decisión")
        st.markdown(
            """
            El sistema predice tres desenlaces excluyentes al cumplirse la duración regular del programa:
            - **`Dropout` (32.12%)**: Abandono antes de finalizar los estudios.
            - **`Enrolled` (17.95%)**: Continúa matriculado con rezago académico.
            - **`Graduate` (49.93%)**: Completa la carrera en el tiempo previsto.

            **¿Por qué calibrar un umbral `τ = 24%` bajo `F₂-Score`?**
            En bienestar estudiantil, el costo de un **falso negativo** (no detectar a quien desertará) supera ampliamente al de un **falso positivo** (ofrecer tutoría preventiva a un estudiante que igual permanecería). Al maximizar `F₂` sobre validación cruzada fuera de pliegue (`OOF`), el modelo detecta el **90.5% de los desertores reales** (`257/284` en el conjunto de prueba).
            """
        )

    with col_der:
        st.markdown("#### ⚙️ Arquitectura del Pipeline y Agente IA")
        st.markdown(
            """
            1. **36 Variables Originales**: 7 continuas, 11 discretas, 1 ordinal, 8 binarias y 9 nominales.
            2. **`IngenieriaAcademica` (+8 variables)**: Tasas de aprobación semestral (`tasa_aprobacion_1sem/2sem`), deltas de evolución entre semestres y bandera compuesta `alerta_financiera`.
            3. **Preprocesamiento sin fuga (`ColumnTransformer`)**: `StandardScaler` + `OneHotEncoder(min_frequency=0.01)` → **115 características**.
            4. **Explicabilidad (`SHAP`) + Contrafactuales**: Descompone cada caso en *log-odds* y simula escenarios de intervención.
            5. **Agente Gemini**: Captura automáticamente los datos ingresados + predicción + probabilidades para explicar alcance, riesgos y acciones.
            """
        )

    st.divider()
    st.markdown("#### 🧭 Accesos Rápidos")
    b1, b2, b3, b4 = st.columns(4)
    b1.button("🎯 Ir al Simulador + Agente", on_click=_ir_a_pagina, args=(PAGINAS[1],), type="primary", width="stretch")
    b2.button("📊 Explorar Todo el EDA", on_click=_ir_a_pagina, args=(PAGINAS[2],), width="stretch")
    b3.button("🧠 Ver Métricas y SHAP", on_click=_ir_a_pagina, args=(PAGINAS[3],), width="stretch")
    b4.button("🤖 Abrir Chat Gemini", on_click=_ir_a_pagina, args=(PAGINAS[4],), width="stretch")


# ==============================================================================
# PÁGINA 2: SIMULADOR DE PREDICCIÓN + ANÁLISIS AUTOMÁTICO GEMINI
# ==============================================================================


def _render_graficos_prediccion(resultado: dict[str, Any]) -> None:
    probs = resultado["probabilidades"]
    umbral_pct = resultado["umbral_alerta"] * 100
    p_drop_pct = probs["Dropout"] * 100

    col_bar, col_gauge = st.columns([1.2, 1.0])

    with col_bar:
        clases = ["Dropout (Deserción)", "Enrolled (Rezago)", "Graduate (Graduación)"]
        valores = [probs["Dropout"] * 100, probs["Enrolled"] * 100, probs["Graduate"] * 100]
        colores = [COLORES_TARGET["Dropout"], COLORES_TARGET["Enrolled"], COLORES_TARGET["Graduate"]]

        fig_p = go.Figure(
            go.Bar(
                x=valores,
                y=clases,
                orientation="h",
                marker_color=colores,
                text=[f"<b>{v:.2f}%</b>" for v in valores],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: <b>%{x:.2f}%</b><extra></extra>",
            )
        )
        fig_p.add_vline(
            x=umbral_pct,
            line_dash="dash",
            line_color="#0F172A",
            line_width=2,
            annotation_text=f"Umbral F₂ = {umbral_pct:.0f}%",
            annotation_yref="paper",
            annotation_y=1.06,
            annotation_xanchor="center",
        )
        fig_p.update_layout(
            title=dict(text="Distribución de Probabilidades (%)", font=dict(size=14), y=0.96),
            xaxis=dict(title="Probabilidad (%)", range=[0, 138], showgrid=True, gridcolor="#F1F5F9"),
            yaxis=dict(autorange="reversed", automargin=True),
            height=315,
            margin=dict(l=15, r=45, t=72, b=38),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_p, width="stretch")

    with col_gauge:
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=p_drop_pct,
                number={"suffix": "%", "valueformat": ".2f", "font": {"size": 34}},
                delta={
                    "reference": umbral_pct,
                    "suffix": " pp vs τ",
                    "valueformat": ".1f",
                    "increasing": {"color": "#dc2626"},
                    "decreasing": {"color": "#16a34a"},
                },
                title={"text": "Índice de Riesgo de Deserción P(Dropout)", "font": {"size": 14}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#1E293B", "thickness": 0.28},
                    "steps": [
                        {"range": [0, umbral_pct], "color": "#DCFCE7"},
                        {"range": [umbral_pct, 45], "color": "#FEF3C7"},
                        {"range": [45, 70], "color": "#FFEDD5"},
                        {"range": [70, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {
                        "line": {"color": "#DC2626", "width": 3},
                        "thickness": 0.85,
                        "value": umbral_pct,
                    },
                },
            )
        )
        fig_g.update_layout(
            height=300,
            margin=dict(l=25, r=25, t=55, b=15),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_g, width="stretch")


def _render_shap_y_contrafactuales(resultado: dict[str, Any], origen_perfil: str = "Estudiante evaluado") -> None:
    st.markdown("### 🔍 Explicación Individual SHAP (¿Qué variables pesan en este estudiante?)")
    st.caption(
        "Gráfico tipo **Waterfall** (idéntico al del notebook): parte del valor base poblacional `E[f(X)]` en *log-odds* "
        "y muestra cómo cada variable empuja la predicción en **rojo (+ riesgo de deserción)** o **azul (− protección)** hasta `f(x)`."
    )

    c_opt1, c_opt2, c_opt3 = st.columns([1.4, 1.1, 1.0])
    modo_etiquetas = c_opt1.radio(
        "Etiquetas de variables:",
        options=["Español legible", "Nombres técnicos del notebook"],
        horizontal=True,
        key="shap_wf_labels",
    )
    modo_valores = c_opt2.radio(
        "Valores mostrados:",
        options=["Valores reales del estudiante", "Z-scores (notebook)"],
        horizontal=True,
        key="shap_wf_values",
    )
    max_display = c_opt3.selectbox(
        "Variables visibles (Top):",
        options=[8, 10, 12, 15],
        index=1,
        key="shap_wf_max_display",
    )

    arr = resultado["shap_raw_arrays"]
    feat_names = (
        arr["feature_names_es"]
        if modo_etiquetas == "Español legible"
        else arr["feature_names_raw"]
    )
    # Acortar etiquetas muy largas para evitar desborde horizontal en matplotlib waterfall
    feat_names_plot = [f[:44] + "…" if len(f) > 45 else f for f in feat_names]
    data_vals = (
        arr["data_real"]
        if modo_valores == "Valores reales del estudiante"
        else arr["data_scaled"]
    )

    explicacion = shap.Explanation(
        values=arr["values"],
        base_values=arr["base_value"],
        data=data_vals,
        feature_names=feat_names_plot,
    )

    plt.close("all")
    fig_wf = plt.figure(figsize=(10.5, 5.8))
    shap.plots.waterfall(explicacion, max_display=int(max_display), show=False)
    fig_wf = plt.gcf()
    titulo_limpio = re.sub(r"[^\w\sáéíóúÁÉÍÓÚñÑüÜ.:/\-()]+", "", str(origen_perfil).replace("📥 Excel: ", "")).strip()
    fig_wf.suptitle(
        f"Explicación Individual SHAP — {titulo_limpio or 'Estudiante evaluado'}",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig_wf.tight_layout()
    st.pyplot(fig_wf, width="stretch")
    plt.close(fig_wf)

    st.divider()
    st.markdown("#### 🛠️ Simulación Contrafactual (*What-If*)")
    st.caption(
        "Calcula en vivo cómo cambia `P(Dropout)` al aplicar intervenciones institucionales sobre este estudiante:"
    )
    p_actual = resultado["probabilidades"]["Dropout"] * 100
    cfs = resultado["contrafactuales"]
    cols_cf = st.columns(2)
    for idx_cf, cf in enumerate(cfs):
        p_nueva = cf["prob_dropout_nueva"] * 100
        delta = cf["delta_pp"]
        badge = "✅ Baja del umbral 24%" if not cf["alerta_despues"] else "⚠️ Sigue en alerta"
        color_delta = "#16a34a" if delta < -0.5 else ("#dc2626" if delta > 0.5 else "#64748B")
        with cols_cf[idx_cf % 2]:
            st.markdown(
                f"""
                <div class="cf-card" style="margin-bottom:0.75rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <b style="color:#0F172A; font-size:0.93rem;">{cf['titulo']}</b>
                        <span style="font-size:0.78rem; font-weight:700; color:{color_delta};">{delta:+.2f} pp</span>
                    </div>
                    <div style="font-size:0.82rem; color:#475569; margin:0.2rem 0 0.35rem 0;">{cf['descripcion']}</div>
                    <div style="font-size:0.84rem;">
                        Riesgo: <b>{p_actual:.1f}%</b> → <b style="color:#0F172A;">{p_nueva:.1f}%</b> · <span>{badge}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_bloque_agente_prediccion(
    api_key: str | None,
    modelo_gemini: str,
    metricas_test: dict[str, Any],
) -> None:
    st.markdown("### 🤖 Comentario Automático del Agente Gemini sobre esta Predicción")
    ctx = st.session_state["last_context"]
    eval_hash = st.session_state["last_eval_hash"]
    cache = st.session_state["gemini_analysis_cache"]

    if api_key:
        col_btn, col_info = st.columns([1, 3])
        regenerar = col_btn.button("🔄 Regenerar análisis Gemini", width="stretch")
        col_info.caption(
            f"El agente capturó automáticamente las 36 entradas, las 8 métricas derivadas, las probabilidades y los drivers SHAP usando `{modelo_gemini}`."
        )

        cache_key = f"{eval_hash}:{modelo_gemini}"
        if regenerar or cache_key not in cache:
            with st.spinner("🤖 Gemini está analizando las variables de entrada, probabilidades y alcance del resultado..."):
                ok, respuesta = analizar_prediccion_con_gemini(
                    api_key=api_key,
                    model_name=modelo_gemini,
                    contexto_prediccion=ctx,
                    metricas_test=metricas_test,
                )
            if ok:
                cache[cache_key] = respuesta
            else:
                st.error(respuesta)
                st.markdown(generar_resumen_deterministico(ctx))
                return

        with st.container(border=True):
            st.markdown(cache[cache_key])

        # Pregunta rápida contextual ligada directamente al chat principal
        with st.form("form_pregunta_rapida", clear_on_submit=True):
            c_q, c_b = st.columns([4, 1])
            pregunta_rapida = c_q.text_input(
                "Preguntar al Agente Gemini sobre este caso:",
                placeholder="Ej. ¿Por qué el modelo le asigna riesgo alto si su nota del 1.er semestre no era tan baja?",
                label_visibility="collapsed",
            )
            enviar_q = c_b.form_submit_button("Consultar", width="stretch")

        if enviar_q and pregunta_rapida.strip():
            with st.spinner("Consultando a Gemini con el contexto de este estudiante..."):
                ok_c, resp_c = consultar_agente_chat(
                    api_key=api_key,
                    model_name=modelo_gemini,
                    historial_mensajes=st.session_state["chat_history"],
                    pregunta_usuario=pregunta_rapida.strip(),
                    metricas_test=metricas_test,
                    ultimo_contexto_prediccion=ctx,
                )
            st.session_state["chat_history"].append({"role": "user", "content": pregunta_rapida.strip()})
            st.session_state["chat_history"].append({"role": "assistant", "content": resp_c})
            if ok_c:
                st.success("**Respuesta del Agente Gemini** (guardada también en la pestaña *Asistente IA*):")
                st.markdown(resp_c)
            else:
                st.error(resp_c)
    else:
        st.info(
            "Para obtener el **análisis narrativo personalizado de tu cuenta Gemini**, ingresa tu `GEMINI_API_KEY` "
            "en la barra lateral izquierda. Mientras tanto, aquí tienes el diagnóstico analítico local automático:"
        )
        with st.container(border=True):
            st.markdown(generar_resumen_deterministico(ctx))


def render_simulador_prediccion(
    df: pd.DataFrame,
    artefacto: dict[str, Any],
    evaluacion: dict[str, Any],
    explainer: shap.TreeExplainer,
    api_key: str | None,
    modelo_gemini: str,
) -> None:
    st.markdown("### 🎯 Simulador Interactivo de Predicción + Captura Automática del Agente IA")
    st.caption(
        "Selecciona un perfil de ejemplo en 1 clic o ajusta los datos del estudiante. "
        "Al predecir, el Agente Gemini captura automáticamente tus datos de entrada y el resultado del modelo."
    )

    plantilla_base = artefacto["plantilla_base"]

    # Opciones válidas ordenadas para variables nominales
    opciones_nominales = {
        col: sorted([int(x) for x in df[col].unique()]) for col in VARS_NOMINALES
    }

    # Selector entre Ingreso Manual y Carga desde Excel con búsqueda por nombre
    modos_etiquetas = {
        "manual": "✍️ Ingreso Manual / Escenarios",
        "excel": "📥 Cargar Excel y Buscar por Nombre",
    }
    modo_actual = st.segmented_control(
        "Modo de ingreso de datos:",
        options=["manual", "excel"],
        format_func=lambda m: modos_etiquetas[m],
        selection_mode="single",
        key="modo_simulador",
        width="stretch",
    )
    if not modo_actual:
        modo_actual = "manual"

    if modo_actual == "excel":
        with st.container(border=True):
            st.markdown("#### 📥 Carga masiva desde Excel / CSV con búsqueda por Nombres y Apellidos")
            c_up, c_dl = st.columns([1.45, 1.0])
            with c_up:
                archivo_subido = st.file_uploader(
                    "Sube tu archivo Excel (.xlsx, .xls) o CSV con los estudiantes",
                    type=["xlsx", "xls", "csv"],
                    key="excel_uploader",
                )
            with c_dl:
                st.markdown("")
                st.download_button(
                    "⬇️ Descargar plantilla Excel (.xlsx)",
                    data=generar_excel_plantilla(plantilla_base, artefacto["columnas_entrada"]),
                    file_name="plantilla_estudiantes_EIA.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                    help="Incluye 6 estudiantes de ejemplo con columnas Documento, Nombres, Apellidos y las 36 variables del modelo.",
                )

            if archivo_subido is not None:
                firma_archivo = f"{archivo_subido.name}:{archivo_subido.size}"
                if st.session_state.get("excel_firma_actual") != firma_archivo:
                    try:
                        df_leido = leer_archivo_estudiantes(archivo_subido, archivo_subido.name)
                        cols_nom, etiquetas_est = detectar_etiquetas_estudiantes(df_leido)
                        st.session_state["excel_df"] = df_leido
                        st.session_state["excel_cols_nom"] = cols_nom
                        st.session_state["excel_etiquetas"] = etiquetas_est
                        st.session_state["excel_firma_actual"] = firma_archivo
                        st.session_state["excel_nombre_archivo"] = archivo_subido.name
                    except Exception as exc:
                        st.error(f"No se pudo leer el archivo `{archivo_subido.name}`: {exc}")
                        st.session_state["excel_df"] = None

            df_excel = st.session_state.get("excel_df")
            if df_excel is not None:
                etiquetas_est = st.session_state["excel_etiquetas"]
                cols_nom = st.session_state.get("excel_cols_nom", [])
                nombre_arch = st.session_state.get("excel_nombre_archivo", "")
                st.success(
                    f"Archivo **{nombre_arch}**: **{len(df_excel)} estudiantes** cargados"
                    + (f" (búsqueda por: `{', '.join(cols_nom)}`)." if cols_nom else ".")
                )

                c_busq, c_sel = st.columns([1.0, 1.35])
                with c_busq:
                    consulta_nombre = st.text_input(
                        "🔎 Buscar por nombres o apellidos",
                        placeholder="Ej. María Gómez",
                        key="excel_search_query",
                    )
                indices_filtrados = filtrar_indices_por_nombre(etiquetas_est, consulta_nombre)

                if indices_filtrados:
                    with c_sel:
                        idx_sel = st.selectbox(
                            f"Coincidencias ({len(indices_filtrados)})",
                            options=indices_filtrados,
                            format_func=lambda idx: etiquetas_est[idx],
                            key="excel_selected_idx",
                        )

                    with st.expander("👁️ Ver fila original del Excel seleccionada", expanded=False):
                        st.dataframe(df_excel.iloc[[idx_sel]], width="stretch", hide_index=True)

                    st.button(
                        "📥 Cargar datos del estudiante en el formulario y Evaluar Riesgo",
                        type="primary",
                        on_click=_cargar_estudiante_desde_excel,
                        args=(
                            df_excel.iloc[idx_sel],
                            etiquetas_est[idx_sel],
                            plantilla_base,
                            artefacto["columnas_entrada"],
                            opciones_nominales,
                        ),
                        width="stretch",
                        key="btn_cargar_fila_excel",
                    )
                else:
                    st.warning("No hay estudiantes que coincidan con ese nombre o apellido. Prueba con otra palabra.")

        resumen_xls = st.session_state.get("excel_resumen_carga")
        if resumen_xls:
            st.info(
                f"📌 **Estudiante cargado desde Excel:** **{resumen_xls['estudiante']}** — "
                f"**{resumen_xls['variables_cargadas']}/{resumen_xls['total_variables']}** variables leídas del archivo"
                + (
                    f" ({len(resumen_xls['variables_completadas'])} completadas con mediana/moda poblacional). "
                    if resumen_xls["variables_completadas"]
                    else ". "
                )
                + "Puedes ajustar cualquier valor manualmente abajo si lo necesitas."
            )
            if resumen_xls["advertencias"]:
                st.caption("Avisos de formato: " + " · ".join(resumen_xls["advertencias"][:4]))
    else:
        # Escenarios rápidos (Presets) mediante on_click callbacks seguros (fila de 3 + fila de 2 para evitar truncamiento)
        st.markdown("**Escenarios rápidos de prueba:**")
        nombres_presets = list(PRESETS_ESTUDIANTES.keys())
        fila1 = st.columns(3)
        for i in range(3):
            fila1[i].button(
                nombres_presets[i],
                key=f"btn_preset_{i}",
                on_click=_aplicar_preset,
                args=(nombres_presets[i], plantilla_base),
                width="stretch",
            )
        fila2 = st.columns(2)
        for j, i in enumerate(range(3, len(nombres_presets))):
            fila2[j].button(
                nombres_presets[i],
                key=f"btn_preset_{i}",
                on_click=_aplicar_preset,
                args=(nombres_presets[i], plantilla_base),
                width="stretch",
            )
        activo = st.session_state.get("preset_activo", "")
        if activo in PRESETS_ESTUDIANTES:
            st.caption(f"Perfil precargado: **{activo}** — {PRESETS_ESTUDIANTES[activo]['descripcion']}")

    with st.form("form_prediccion_estudiante"):
        st.markdown("#### 1. Rendimiento Académico del Primer Año (Variables de mayor impacto)")
        col_s1, col_s2 = st.columns(2)

        with col_s1:
            st.markdown("**📘 1.er Semestre**")
            s1_enr = st.number_input("1.er sem: materias inscritas", min_value=0, max_value=30, step=1, key="f_Curricular units 1st sem (enrolled)")
            s1_app = st.number_input("1.er sem: materias aprobadas", min_value=0, max_value=30, step=1, key="f_Curricular units 1st sem (approved)")
            s1_eval = st.number_input("1.er sem: evaluaciones presentadas", min_value=0, max_value=50, step=1, key="f_Curricular units 1st sem (evaluations)")
            s1_grade = st.number_input("1.er sem: nota promedio (0–20)", min_value=0.0, max_value=20.0, step=0.1, format="%.2f", key="f_Curricular units 1st sem (grade)")

        with col_s2:
            st.markdown("**📗 2.º Semestre**")
            s2_enr = st.number_input("2.º sem: materias inscritas", min_value=0, max_value=30, step=1, key="f_Curricular units 2nd sem (enrolled)")
            s2_app = st.number_input("2.º sem: materias aprobadas", min_value=0, max_value=30, step=1, key="f_Curricular units 2nd sem (approved)")
            s2_eval = st.number_input("2.º sem: evaluaciones presentadas", min_value=0, max_value=50, step=1, key="f_Curricular units 2nd sem (evaluations)")
            s2_grade = st.number_input("2.º sem: nota promedio (0–20)", min_value=0.0, max_value=20.0, step=0.1, format="%.2f", key="f_Curricular units 2nd sem (grade)")

        st.markdown("#### 2. Situación Financiera, Demográfica y Carrera")
        c_f1, c_f2, c_f3 = st.columns(3)

        with c_f1:
            tuition_ok = st.selectbox(
                "Pagos de matrícula al día",
                options=[1, 0],
                format_func=lambda v: BINARY_LABELS["Tuition fees up to date"][v],
                key="f_Tuition fees up to date",
            )
            debtor = st.selectbox(
                "Deudor financiero",
                options=[0, 1],
                format_func=lambda v: BINARY_LABELS["Debtor"][v],
                key="f_Debtor",
            )
            scholarship = st.selectbox(
                "Becado",
                options=[0, 1],
                format_func=lambda v: BINARY_LABELS["Scholarship holder"][v],
                key="f_Scholarship holder",
            )
            attendance = st.selectbox(
                "Jornada de asistencia",
                options=[1, 0],
                format_func=lambda v: BINARY_LABELS["Daytime/evening attendance"][v],
                key="f_Daytime/evening attendance",
            )

        with c_f2:
            age = st.number_input("Edad al matricularse", min_value=17, max_value=75, step=1, key="f_Age at enrollment")
            gender = st.selectbox(
                "Género",
                options=[0, 1],
                format_func=lambda v: BINARY_LABELS["Gender"][v],
                key="f_Gender",
            )
            displaced = st.selectbox(
                "Desplazado de su ciudad de origen",
                options=[0, 1],
                format_func=lambda v: BINARY_LABELS["Displaced"][v],
                key="f_Displaced",
            )
            marital = st.selectbox(
                "Estado civil",
                options=opciones_nominales["Marital status"],
                format_func=lambda v: formatear_codigo_nominal("Marital status", v),
                key="f_Marital status",
            )

        with c_f3:
            course = st.selectbox(
                "Carrera / Programa académico",
                options=opciones_nominales["Course"],
                format_func=lambda v: formatear_codigo_nominal("Course", v),
                key="f_Course",
            )
            app_mode = st.selectbox(
                "Modalidad de admisión",
                options=opciones_nominales["Application mode"],
                format_func=lambda v: formatear_codigo_nominal("Application mode", v),
                key="f_Application mode",
            )
            adm_grade = st.number_input(
                "Nota de admisión (95–190)",
                min_value=90.0,
                max_value=200.0,
                step=0.5,
                format="%.1f",
                key="f_Admission grade",
            )

        with st.expander("⚙️ 3. Variables Complementarias (Pre-cargadas con mediana/moda poblacional)", expanded=False):
            a1, a2, a3 = st.columns(3)
            with a1:
                s1_cred = st.number_input("1.er sem: materias acreditadas", min_value=0, max_value=25, step=1, key="f_Curricular units 1st sem (credited)")
                s1_weval = st.number_input("1.er sem: materias sin evaluación", min_value=0, max_value=20, step=1, key="f_Curricular units 1st sem (without evaluations)")
                s2_cred = st.number_input("2.º sem: materias acreditadas", min_value=0, max_value=25, step=1, key="f_Curricular units 2nd sem (credited)")
                s2_weval = st.number_input("2.º sem: materias sin evaluación", min_value=0, max_value=20, step=1, key="f_Curricular units 2nd sem (without evaluations)")
                app_order = st.number_input("Orden de preferencia al postular (0–9)", min_value=0, max_value=9, step=1, key="f_Application order")
            with a2:
                prev_qual = st.selectbox(
                    "Nivel educativo previo",
                    options=opciones_nominales["Previous qualification"],
                    format_func=lambda v: formatear_codigo_nominal("Previous qualification", v),
                    key="f_Previous qualification",
                )
                prev_grade = st.number_input("Nota calificación previa (95–190)", min_value=90.0, max_value=200.0, step=0.5, format="%.1f", key="f_Previous qualification (grade)")
                nat = st.selectbox(
                    "Nacionalidad",
                    options=opciones_nominales["Nacionality"],
                    format_func=lambda v: formatear_codigo_nominal("Nacionality", v),
                    key="f_Nacionality",
                )
                special_needs = st.selectbox(
                    "Necesidades educativas especiales",
                    options=[0, 1],
                    format_func=lambda v: BINARY_LABELS["Educational special needs"][v],
                    key="f_Educational special needs",
                )
                international = st.selectbox(
                    "Estudiante internacional",
                    options=[0, 1],
                    format_func=lambda v: BINARY_LABELS["International"][v],
                    key="f_International",
                )
            with a3:
                m_qual = st.selectbox(
                    "Escolaridad de la madre",
                    options=opciones_nominales["Mother's qualification"],
                    format_func=lambda v: formatear_codigo_nominal("Mother's qualification", v),
                    key="f_Mother's qualification",
                )
                f_qual = st.selectbox(
                    "Escolaridad del padre",
                    options=opciones_nominales["Father's qualification"],
                    format_func=lambda v: formatear_codigo_nominal("Father's qualification", v),
                    key="f_Father's qualification",
                )
                m_occ = st.selectbox(
                    "Ocupación de la madre",
                    options=opciones_nominales["Mother's occupation"],
                    format_func=lambda v: formatear_codigo_nominal("Mother's occupation", v),
                    key="f_Mother's occupation",
                )
                f_occ = st.selectbox(
                    "Ocupación del padre",
                    options=opciones_nominales["Father's occupation"],
                    format_func=lambda v: formatear_codigo_nominal("Father's occupation", v),
                    key="f_Father's occupation",
                )
                unemp = st.number_input("Tasa de desempleo (%)", min_value=0.0, max_value=30.0, step=0.1, format="%.1f", key="f_Unemployment rate")
                infl = st.number_input("Tasa de inflación (%)", min_value=-5.0, max_value=15.0, step=0.1, format="%.1f", key="f_Inflation rate")
                gdp = st.number_input("Crecimiento del PIB (GDP)", min_value=-10.0, max_value=10.0, step=0.05, format="%.2f", key="f_GDP")

        submitted = st.form_submit_button(
            "🚀 Predecir Desenlace y Analizar con Agente Gemini",
            type="primary",
            width="stretch",
        )

    if submitted:
        valores_form = {
            "Marital status": marital,
            "Application mode": app_mode,
            "Application order": app_order,
            "Course": course,
            "Daytime/evening attendance": attendance,
            "Previous qualification": prev_qual,
            "Previous qualification (grade)": prev_grade,
            "Nacionality": nat,
            "Mother's qualification": m_qual,
            "Father's qualification": f_qual,
            "Mother's occupation": m_occ,
            "Father's occupation": f_occ,
            "Admission grade": adm_grade,
            "Displaced": displaced,
            "Educational special needs": special_needs,
            "Debtor": debtor,
            "Tuition fees up to date": tuition_ok,
            "Gender": gender,
            "Scholarship holder": scholarship,
            "Age at enrollment": age,
            "International": international,
            "Curricular units 1st sem (credited)": s1_cred,
            "Curricular units 1st sem (enrolled)": s1_enr,
            "Curricular units 1st sem (evaluations)": s1_eval,
            "Curricular units 1st sem (approved)": s1_app,
            "Curricular units 1st sem (grade)": s1_grade,
            "Curricular units 1st sem (without evaluations)": s1_weval,
            "Curricular units 2nd sem (credited)": s2_cred,
            "Curricular units 2nd sem (enrolled)": s2_enr,
            "Curricular units 2nd sem (evaluations)": s2_eval,
            "Curricular units 2nd sem (approved)": s2_app,
            "Curricular units 2nd sem (grade)": s2_grade,
            "Curricular units 2nd sem (without evaluations)": s2_weval,
            "Unemployment rate": unemp,
            "Inflation rate": infl,
            "GDP": gdp,
        }
        _registrar_y_evaluar(
            valores_form,
            artefacto,
            explainer,
            origen_perfil=st.session_state.get("preset_activo", "Formulario personalizado"),
        )
    elif "last_eval" not in st.session_state:
        _asegurar_evaluacion_inicial(artefacto, explainer)

    if "last_eval" in st.session_state:
        res = st.session_state["last_eval"]
        r_info = res["riesgo"]
        probs = res["probabilidades"]

        st.divider()
        st.markdown(
            f"""
            <div class="decision-banner" style="background:{r_info['bg_color']}; border:1px solid {r_info['border_color']}; border-left:6px solid {r_info['badge_color']};">
                <div style="font-size:0.82rem; font-weight:700; text-transform:uppercase; color:{r_info['badge_color']};">{r_info['nivel']}</div>
                <div style="font-size:1.32rem; font-weight:800; color:#0F172A; margin:0.2rem 0;">{r_info['decision']}</div>
                <div style="font-size:0.93rem; color:#334155;">
                    <b>P(Dropout):</b> {probs['Dropout']*100:.2f}% ·
                    <b>P(Enrolled):</b> {probs['Enrolled']*100:.2f}% ·
                    <b>P(Graduate):</b> {probs['Graduate']*100:.2f}% ·
                    <b>Clase argmax:</b> {MAPA_CLASES_ES[res['clase_argmax']]} ·
                    <b>Margen frente a τ ({res['umbral_alerta']*100:.0f}%):</b> {res['margen_umbral_pp']:+.2f} pp
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Métricas calculadas por IngenieriaAcademica
        vd = res["vars_derivadas"]
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Tasa aprob. 1.er sem", f"{vd['tasa_aprobacion_1sem']*100:.1f}%")
        d2.metric("Tasa aprob. 2.º sem", f"{vd['tasa_aprobacion_2sem']*100:.1f}%", f"{vd['delta_tasa_aprobacion']*100:+.1f} pp")
        d3.metric("Delta nota semestral", f"{vd['delta_nota_semestral']:+.2f} pts")
        d4.metric("Total aprobadas año", f"{int(vd['total_aprobadas_anio'])}")
        d5.metric("Alerta financiera", "Sí (1)" if vd["alerta_financiera"] == 1 else "No (0)")

        _render_graficos_prediccion(res)
        st.divider()
        _render_shap_y_contrafactuales(
            res,
            origen_perfil=st.session_state.get("last_context", {}).get("origen_perfil", "Estudiante evaluado"),
        )
        st.divider()
        _render_bloque_agente_prediccion(api_key, modelo_gemini, evaluacion["metricas_test"])


# ==============================================================================
# PÁGINA 3: EDA COMPLETO DEL NOTEBOOK
# ==============================================================================


def render_eda_completo(df: pd.DataFrame) -> None:
    st.markdown("## 📊 Análisis Exploratorio Completo (EDA) del Notebook")
    st.caption(
        "Incluye la totalidad de tablas, visualizaciones y conclusiones diagnósticas de los Pasos 1, 2 y 3 del cuaderno."
    )
    t1, t2, t3, t4, t5 = st.tabs(
        [
            "1️⃣ Auditoría",
            "2️⃣ Binarias",
            "3️⃣ Discretas",
            "4️⃣ Nominales",
            "5️⃣ Heatmaps",
        ]
    )
    with t1:
        render_eda_paso1(df)
    with t2:
        render_eda_paso2_binarias_continuas(df)
    with t3:
        render_eda_paso2_discretas_ecdf(df)
    with t4:
        render_eda_paso2_nominales_pearson(df)
    with t5:
        render_eda_paso3_heatmaps(df)


# ==============================================================================
# PÁGINA 4: MODELO, MÉTRICAS & SHAP GLOBAL
# ==============================================================================


def render_modelo_y_metricas(artefacto: dict[str, Any], evaluacion: dict[str, Any], benchmarks: dict[str, Any]) -> None:
    st.markdown("## 🧠 Evaluación del Modelo Ganador, Calibración F₂ e Interpretabilidad Global")

    m_test = evaluacion["metricas_test"]
    m_cv = evaluacion["metricas_cv"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Algoritmo", "HistGB", "Tuned (F₂)")
    c2.metric("PR-AUC Test", f"{m_test['pr_auc_test']:.4f}", f"CV {m_cv['pr_auc_cv']:.4f}")
    c3.metric("F₂ (τ=0.24)", f"{m_test['f2_umbral']:.4f}", f"Rec {m_test['recall_umbral']*100:.1f}%")
    c4.metric("Accuracy", f"{m_test['accuracy_argmax']*100:.2f}%", f"ROC {m_test['roc_auc_ovr']:.3f}")

    st.markdown("### 1. Comparativa de Modelos (Pasos 4 y 5 del Notebook)")
    st.markdown("**Paso 4 — Validación Cruzada 5-Fold (6 algoritmos base)**")
    df_p4 = pd.DataFrame(benchmarks["paso4_cv_baseline"]).rename(
        columns={
            "F2_Dropout": "F2 Drop",
            "PR_AUC_Dropout": "PR-AUC",
            "Recall_Dropout": "Recall",
            "Precision_Dropout": "Precision",
            "F1_Macro (3 clases)": "F1 Macro",
            "ROC_AUC_OVR": "ROC-AUC",
        }
    )
    st.dataframe(df_p4, width="stretch", hide_index=True)

    st.markdown("**Paso 5 — Búsqueda de Hiperparámetros optimizando `F2_Dropout`**")
    df_p5 = pd.DataFrame(benchmarks["paso5_tuning"]).rename(
        columns={
            "PR_AUC_CV": "PR-AUC CV",
            "F2_CV (umbral ópt.)": "F2 CV",
            "Umbral_CV": "Umbral",
            "PR_AUC_Test": "PR-AUC Test",
            "F2_Test (umbral ópt.)": "F2 Test",
            "Recall_Test": "Recall",
            "Precision_Test": "Precision",
        }
    )
    st.dataframe(df_p5, width="stretch", hide_index=True)
    with st.expander("🔧 Hiperparámetros exactos de HistGradientBoosting (Tuned)", expanded=False):
        st.json(artefacto["hiperparametros"])

    st.divider()
    st.markdown("### 2. Reporte Multiclase en Test Set (`n = 885`)")
    st.markdown("**Métricas multiclase (`argmax`)**")
    rep_df = pd.DataFrame(evaluacion["reporte_multiclase"]).T.round(4)
    st.dataframe(rep_df, width="stretch")
    st.markdown("**Métricas por clase incluyendo `F₂-Score`**")
    st.dataframe(evaluacion["tabla_f2_clases"], width="stretch", hide_index=True)

    st.divider()
    st.markdown("### 3. Simulador Interactivo de Umbral Operativo (τ) y Matrices de Confusión")
    umbral_sel = st.slider(
        "Ajusta el umbral operativo de alerta temprana P(Dropout) ≥ τ:",
        min_value=0.15,
        max_value=0.60,
        value=float(artefacto["umbral_alerta_dropout"]),
        step=0.01,
        format="%.2f",
    )

    y_test_drop = evaluacion["y_test_drop"]
    prob_drop_test = evaluacion["prob_dropout_test"]
    pred_din = (prob_drop_test >= umbral_sel).astype(int)
    rec_din = recall_score(y_test_drop, pred_din)
    prec_din = precision_score(y_test_drop, pred_din, zero_division=0)
    f2_din = fbeta_score(y_test_drop, pred_din, beta=2, zero_division=0)
    pct_al = pred_din.mean() * 100

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Recall", f"{rec_din*100:.2f}%", f"{int((pred_din & y_test_drop).sum())}/{int(y_test_drop.sum())}")
    s2.metric("Precision", f"{prec_din*100:.2f}%")
    s3.metric("F₂-Score", f"{f2_din:.4f}")
    s4.metric("Alertas", f"{pct_al:.1f}%", f"{int(pred_din.sum())}/{len(y_test_drop)}")

    # Doble Matriz de Confusión (Multiclase vs Operativa Dinámica)
    from sklearn.metrics import confusion_matrix

    cm_multi = evaluacion["cm_multi"]
    cm_multi_pct = evaluacion["cm_multi_pct"]
    cm_bin = confusion_matrix(y_test_drop, pred_din)
    cm_bin_pct = confusion_matrix(y_test_drop, pred_din, normalize="true") * 100

    col_cm1, col_cm2 = st.columns(2)
    with col_cm1:
        txt_m = [[f"{cm_multi[i, j]}<br>({cm_multi_pct[i, j]:.1f}%)" for j in range(3)] for i in range(3)]
        fig_cm1 = go.Figure(
            go.Heatmap(
                z=cm_multi_pct,
                x=["Graduate", "Enrolled", "Dropout"],
                y=["Graduate", "Enrolled", "Dropout"],
                text=txt_m,
                texttemplate="%{text}",
                colorscale="Blues",
                zmin=0,
                zmax=100,
                showscale=False,
            )
        )
        fig_cm1.update_layout(
            title=dict(text="Matriz Multiclase (argmax)", font=dict(size=14)),
            xaxis_title="Predicción",
            yaxis_title="Desenlace real",
            yaxis_autorange="reversed",
            height=380,
            margin=dict(l=20, r=20, t=55, b=40),
        )
        st.plotly_chart(fig_cm1, width="stretch")

    with col_cm2:
        txt_b = [[f"{cm_bin[i, j]}<br>({cm_bin_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
        fig_cm2 = go.Figure(
            go.Heatmap(
                z=cm_bin_pct,
                x=[f"Sin Alerta (<{umbral_sel:.2f})", f"Alerta (≥{umbral_sel:.2f})"],
                y=["No Dropout", "Dropout Real"],
                text=txt_b,
                texttemplate="%{text}",
                colorscale="Reds",
                zmin=0,
                zmax=100,
                showscale=False,
            )
        )
        fig_cm2.update_layout(
            title=dict(text=f"Matriz Operativa (τ = {umbral_sel:.2f})", font=dict(size=14)),
            xaxis_title="Decisión",
            yaxis_title="Desenlace real",
            yaxis_autorange="reversed",
            height=380,
            margin=dict(l=20, r=20, t=55, b=40),
        )
        st.plotly_chart(fig_cm2, width="stretch")

    # Curva Precision-Recall + Tabla de umbrales
    col_pr, col_tab = st.columns([1.2, 1.0])
    with col_pr:
        pr = evaluacion["pr_curve"]
        fig_pr = go.Figure()
        fig_pr.add_trace(
            go.Scatter(
                x=pr["recall"],
                y=pr["precision"],
                mode="lines",
                name=f"PR-AUC = {m_test['pr_auc_test']:.4f}",
                line=dict(color="#d9534f", width=3),
            )
        )
        fig_pr.add_trace(
            go.Scatter(
                x=[rec_din],
                y=[prec_din],
                mode="markers",
                name=f"Umbral τ = {umbral_sel:.2f}",
                marker=dict(color="#0F172A", size=12, symbol="diamond"),
            )
        )
        fig_pr.add_hline(
            y=m_test["prevalencia_dropout_test"],
            line_dash="dash",
            line_color="#64748B",
            annotation_text=f"Azar ({m_test['prevalencia_dropout_test']:.3f})",
            annotation_position="top left",
        )
        fig_pr.update_layout(
            title=dict(text="Curva Precisión–Recall (Test Set)", font=dict(size=14), y=0.97),
            xaxis_title="Recall (Sensibilidad)",
            yaxis_title="Precision",
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
            margin=dict(l=35, r=20, t=90, b=45),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_pr, width="stretch")

    with col_tab:
        st.markdown("**Sensibilidad de umbrales sobre Test Set**")
        umbrales_ref = [0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.24, 0.20]
        rows_u = []
        for u in umbrales_ref:
            p_u = (prob_drop_test >= u).astype(int)
            rows_u.append(
                {
                    "Umbral": f"{u:.2f}" + (" ★" if abs(u - artefacto["umbral_alerta_dropout"]) < 1e-6 else ""),
                    "Recall": round(float(recall_score(y_test_drop, p_u)), 4),
                    "Precision": round(float(precision_score(y_test_drop, p_u, zero_division=0)), 4),
                    "F2-Score": round(float(fbeta_score(y_test_drop, p_u, beta=2, zero_division=0)), 4),
                    "Alertas (%)": round(float(p_u.mean() * 100), 1),
                }
            )
        st.dataframe(pd.DataFrame(rows_u), width="stretch", hide_index=True)

    st.divider()
    st.markdown("### 4. Importancia por Permutación (F₂) y Explicabilidad Global SHAP")

    top15 = evaluacion["importancia_permutacion"].head(15).sort_values("Importancia_Media", ascending=True)
    colores_p = ["#d9534f" if es else "#2b7bba" for es in top15["Es_Creada"]]
    etiquetas_full = [formatear_feature_shap(v) for v in top15["Variable"]]
    etiquetas_p = [e[:40] + "…" if len(e) > 41 else e for e in etiquetas_full]

    fig_perm = go.Figure(
        go.Bar(
            x=top15["Importancia_Media"],
            y=etiquetas_p,
            error_x=dict(type="data", array=top15["Desv_Std"], visible=True),
            orientation="h",
            marker_color=colores_p,
            customdata=etiquetas_full,
            hovertemplate="<b>%{customdata}</b><br>Caída en F₂: <b>%{x:.4f}</b><extra></extra>",
        )
    )
    fig_perm.update_layout(
        title=dict(text="Top 15 Variables por Permutación sobre F₂ (Rojo = Ingeniería)", font=dict(size=14)),
        xaxis_title="Caída media en F₂_Dropout (± 1 DE)",
        height=510,
        margin=dict(l=30, r=30, t=60, b=50),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    fig_perm.update_yaxes(automargin=True)
    st.plotly_chart(fig_perm, width="stretch")

    st.markdown("#### Impacto Global SHAP (Beeswarm — 250 estudiantes de Test, Clase Dropout)")
    sg = evaluacion["shap_global"]
    fig_sg, ax_sg = plt.subplots(figsize=(10.5, 6.2))
    plt.sca(ax_sg)
    shap.summary_plot(
        sg["shap_dropout"],
        sg["X_shap_df"],
        max_display=15,
        show=False,
        plot_size=None,
    )
    ax_sg.set_title(
        "Impacto Global SHAP en Deserción (log-odds)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    st.pyplot(fig_sg, width="stretch")
    plt.close(fig_sg)


# ==============================================================================
# PÁGINA 5: ASISTENTE IA CONVERSACIONAL (GEMINI)
# ==============================================================================


def _preguntar_en_chat(pregunta: str, api_key: str | None, modelo_gemini: str, metricas_test: dict[str, Any]) -> None:
    st.session_state["chat_history"].append({"role": "user", "content": pregunta})
    if not api_key:
        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": (
                    "⚠️ Aún no has ingresado tu **API Key de Gemini** en la barra lateral izquierda. "
                    "Agrégala allí para activar las respuestas en vivo de tu cuenta Gemini."
                ),
            }
        )
        return

    with st.spinner("🤖 Pensando respuesta con Gemini..."):
        ok, respuesta = consultar_agente_chat(
            api_key=api_key,
            model_name=modelo_gemini,
            historial_mensajes=st.session_state["chat_history"][:-1],
            pregunta_usuario=pregunta,
            metricas_test=metricas_test,
            ultimo_contexto_prediccion=st.session_state.get("last_context"),
        )
    st.session_state["chat_history"].append(
        {"role": "assistant", "content": respuesta if ok else f"❌ {respuesta}"}
    )


def render_asistente_ia(
    api_key: str | None,
    modelo_gemini: str,
    evaluacion: dict[str, Any],
) -> None:
    st.markdown("## 🤖 Asistente IA Conversacional (Gemini)")
    st.caption(
        "Resuelve dudas sobre el funcionamiento de la app, los hallazgos del EDA, el modelo ML, "
        "el umbral operativo F₂ o la última predicción capturada en el simulador. "
        "📚 Incluye como contexto la *Guía de Estudio e Informe* completa."
    )

    col_ctx, col_clr = st.columns([4, 1])
    if "last_context" in st.session_state:
        ctx = st.session_state["last_context"]
        p_d = ctx["probabilidades_porcentaje"]["Dropout"]
        col_ctx.info(
            f"📌 **Contexto capturado automáticamente:** *{ctx['origen_perfil']}* — "
            f"`P(Dropout) = {p_d:.2f}%` ({ctx['nivel_riesgo']}). Puedes preguntar directamente sobre este estudiante."
        )
    else:
        col_ctx.info("💡 Aún no hay un estudiante simulado; puedes consultar sobre el EDA, la app o el modelo ML.")

    if col_clr.button("🗑️ Limpiar", width="stretch"):
        st.session_state["chat_history"] = []
        st.rerun()

    st.markdown("**Preguntas sugeridas:**")
    sugerencias = [
        ("¿Por qué umbral 24% (F₂) y no 50%?", "¿Por qué se usa umbral 24% bajo F2 en vez de 50%?"),
        ("¿Qué variables explican la deserción?", "¿Qué variables influyen más en la deserción según el EDA y SHAP?"),
        ("¿Cuál es el alcance real del modelo?", "¿Qué limitaciones o alcance tiene el modelo ML al emitir una alerta?"),
        ("Analiza la última predicción hecha", "Analiza a fondo la última predicción del simulador, sus probabilidades y riesgos."),
    ]
    pregunta_chip = None
    for row_idx in range(2):
        fila_cols = st.columns(2)
        for col_idx in range(2):
            idx = row_idx * 2 + col_idx
            etiqueta_chip, prompt_chip = sugerencias[idx]
            deshabilitado = idx == 3 and "last_context" not in st.session_state
            if fila_cols[col_idx].button(etiqueta_chip, key=f"chip_{idx}", disabled=deshabilitado, width="stretch"):
                pregunta_chip = prompt_chip

    if pregunta_chip:
        _preguntar_en_chat(pregunta_chip, api_key, modelo_gemini, evaluacion["metricas_test"])
        st.rerun()

    # Historial de mensajes
    if not st.session_state["chat_history"]:
        with st.chat_message("assistant"):
            st.markdown(
                "¡Hola! Soy el asistente conectado a tu cuenta de **Gemini**. "
                "Conozco en detalle el dataset UCI de 4,424 estudiantes, todo el EDA del notebook, "
                "el pipeline **HistGradientBoosting (Tuned)** y las métricas SHAP. "
                "¿En qué te puedo ayudar hoy?"
            )
    else:
        for msg in st.session_state["chat_history"]:
            with st.chat_message("user" if msg["role"] == "user" else "assistant"):
                st.markdown(msg["content"])

    # st.chat_input en nivel raíz (fuera de tabs/columns/expanders)
    prompt_usuario = st.chat_input(
        "Escribe tu duda sobre la app, el dataset, el modelo o la última predicción..."
    )
    if prompt_usuario:
        _preguntar_en_chat(prompt_usuario, api_key, modelo_gemini, evaluacion["metricas_test"])
        st.rerun()


# ==============================================================================
# PUNTO DE ENTRADA PRINCIPAL
# ==============================================================================


def main() -> None:
    df = get_dataset()
    artefacto, evaluacion, benchmarks, explainer = get_artefactos()
    _inicializar_estado(artefacto["plantilla_base"])
    _asegurar_evaluacion_inicial(artefacto, explainer)

    if st.session_state.get("vista_app", "inicio") == "inicio":
        render_pantalla_inicio(
            on_ir_manual=lambda: _entrar_simulador("manual"),
            on_ir_excel=lambda: _entrar_simulador("excel"),
            on_ir_plataforma=_entrar_plataforma_completa,
        )
        return

    api_key, modelo_gemini = render_sidebar(artefacto, evaluacion)

    pagina_activa = st.segmented_control(
        "Navegación principal",
        options=PAGINAS,
        selection_mode="single",
        key="nav_pagina",
        label_visibility="collapsed",
        width="stretch",
    )
    if not pagina_activa:
        pagina_activa = PAGINAS[0]

    st.markdown("")

    if pagina_activa == PAGINAS[0]:
        render_resumen_ejecutivo(df, artefacto, evaluacion)
    elif pagina_activa == PAGINAS[1]:
        render_simulador_prediccion(df, artefacto, evaluacion, explainer, api_key, modelo_gemini)
    elif pagina_activa == PAGINAS[2]:
        render_eda_completo(df)
    elif pagina_activa == PAGINAS[3]:
        render_modelo_y_metricas(artefacto, evaluacion, benchmarks)
    elif pagina_activa == PAGINAS[4]:
        render_asistente_ia(api_key, modelo_gemini, evaluacion)


if __name__ == "__main__":
    main()
