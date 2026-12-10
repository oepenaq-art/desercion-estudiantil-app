from __future__ import annotations

import base64
from pathlib import Path
from typing import Callable

import streamlit as st

from utils.data_loader import PROJECT_ROOT

WATERCOLOR_PATH = PROJECT_ROOT / "assets" / "eia_acuarela.jpg"


@st.cache_data(show_spinner=False)
def _cargar_imagen_acuarela_b64(ruta_str: str) -> str | None:
    ruta = Path(ruta_str)
    if not ruta.exists():
        return None
    return base64.b64encode(ruta.read_bytes()).decode("ascii")


def _construir_css_portada_fullscreen(img_b64: str | None) -> str:
    fondo_css = (
        f"background-image: url('data:image/jpeg;base64,{img_b64}');"
        if img_b64
        else "background: linear-gradient(135deg, #0F172A 0%, #155E75 55%, #D97706 100%);"
    )

    return f"""
    <style>
        /* Ocultar barra lateral y limpiar encabezado solo en la portada */
        section[data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"] {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        .stApp,
        [data-testid="stAppViewContainer"] {{
            background: transparent !important;
            position: relative;
            overflow-x: hidden;
        }}
        /* Fondo acuarela a pantalla completa con deriva ambiental muy suave */
        [data-testid="stAppViewContainer"]::before {{
            content: "";
            position: fixed;
            inset: -2.2vh -2.2vw;
            z-index: 0;
            {fondo_css}
            background-size: cover;
            background-position: center 24%;
            background-repeat: no-repeat;
            animation: gentleCampusDrift 28s ease-in-out infinite alternate;
            will-change: transform;
            pointer-events: none;
        }}
        /* Velado sutil inferior: deja la fachada superior luminosa y da contraste a las tarjetas */
        [data-testid="stAppViewContainer"]::after {{
            content: "";
            position: fixed;
            inset: 0;
            z-index: 0;
            background: linear-gradient(
                180deg,
                rgba(15, 23, 42, 0.03) 0%,
                rgba(15, 23, 42, 0.08) 38%,
                rgba(15, 23, 42, 0.56) 100%
            );
            pointer-events: none;
        }}
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        .block-container {{
            position: relative;
            z-index: 2;
            background: transparent !important;
        }}
        .block-container {{
            padding-top: 2.2rem !important;
            padding-bottom: 1.5rem !important;
            max-width: 1180px !important;
        }}
        @keyframes gentleCampusDrift {{
            0%   {{ transform: scale(1.00) translate3d(0px, 0px, 0); }}
            100% {{ transform: scale(1.04) translate3d(-0.6vw, -0.4vh, 0); }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            [data-testid="stAppViewContainer"]::before {{
                animation: none !important;
            }}
        }}
        .welcome-spacer {{
            height: 29vh;
            min-height: 185px;
            max-height: 270px;
        }}
        .welcome-header-pill {{
            background: rgba(15, 23, 42, 0.76);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.24);
            border-radius: 14px;
            padding: 0.95rem 1.45rem;
            color: #FFFFFF;
            margin-bottom: 1.05rem;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.22);
        }}
        .welcome-header-pill .eyebrow {{
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #93C5FD;
            margin-bottom: 0.2rem;
        }}
        .welcome-header-pill h1 {{
            color: #FFFFFF !important;
            font-size: 1.55rem !important;
            font-weight: 750;
            margin: 0 0 0.22rem 0 !important;
            line-height: 1.2;
        }}
        .welcome-header-pill p {{
            color: #E2E8F0;
            font-size: 0.90rem;
            margin: 0;
        }}
        /* Tarjetas tipo glassmorphism sobre la acuarela (key explícito de Streamlit) */
        .st-key-welcome_card_pred,
        .st-key-welcome_card_full {{
            background: rgba(255, 255, 255, 0.94) !important;
            backdrop-filter: blur(12px) !important;
            -webkit-backdrop-filter: blur(12px) !important;
            border: 1px solid rgba(255, 255, 255, 0.92) !important;
            border-radius: 16px !important;
            box-shadow: 0 14px 36px rgba(15, 23, 42, 0.25) !important;
        }}
        .st-key-welcome_card_pred .stMarkdown h4,
        .st-key-welcome_card_pred .stMarkdown p,
        .st-key-welcome_card_pred .stMarkdown li,
        .st-key-welcome_card_full .stMarkdown h4,
        .st-key-welcome_card_full .stMarkdown p,
        .st-key-welcome_card_full .stMarkdown li {{
            color: #0F172A !important;
        }}
        .st-key-welcome_card_pred button[kind="primary"],
        .st-key-welcome_card_full button[kind="primary"],
        .st-key-welcome_card_pred button[data-testid="stBaseButton-primary"],
        .st-key-welcome_card_full button[data-testid="stBaseButton-primary"] {{
            background-color: #2563EB !important;
            border-color: #2563EB !important;
            color: #FFFFFF !important;
        }}
        .st-key-welcome_card_pred button[data-testid="stBaseButton-primary"] div[data-testid="stMarkdownContainer"] p,
        .st-key-welcome_card_full button[data-testid="stBaseButton-primary"] div[data-testid="stMarkdownContainer"] p,
        .st-key-welcome_card_pred button[kind="primary"] p,
        .st-key-welcome_card_full button[kind="primary"] p {{
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }}
        .st-key-welcome_card_pred button[kind="secondary"],
        .st-key-welcome_card_pred button[data-testid="stBaseButton-secondary"] {{
            background-color: #F8FAFC !important;
            border: 1px solid #CBD5E1 !important;
            color: #0F172A !important;
        }}
        .st-key-welcome_card_pred button[data-testid="stBaseButton-secondary"] div[data-testid="stMarkdownContainer"] p,
        .st-key-welcome_card_pred button[kind="secondary"] p {{
            color: #0F172A !important;
            font-weight: 600 !important;
        }}
    </style>
    """


def render_pantalla_inicio(
    on_ir_manual: Callable[[], None],
    on_ir_excel: Callable[[], None],
    on_ir_plataforma: Callable[[], None],
) -> None:
    """Renderiza la portada full-screen en acuarela de la Universidad EIA con 2 rutas de entrada."""
    img_b64 = _cargar_imagen_acuarela_b64(str(WATERCOLOR_PATH))
    st.markdown(_construir_css_portada_fullscreen(img_b64), unsafe_allow_html=True)

    # Espacio superior para dejar despejada la fachada y el mural de la Universidad EIA
    st.markdown('<div class="welcome-spacer"></div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="welcome-header-pill">
            <div class="eyebrow">Universidad EIA · Analítica Educativa e Inteligencia Artificial</div>
            <h1>Sistema de Alerta Temprana de Deserción Estudiantil</h1>
            <p>Predicción explicable con <b>HistGradientBoosting (Tuned)</b>, análisis <b>SHAP</b> y acompañamiento del <b>Agente Gemini</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_pred, col_full = st.columns(2, gap="large")

    with col_pred:
        with st.container(border=True, key="welcome_card_pred"):
            st.markdown("#### 🎯 Predictor de Riesgo Estudiantil")
            st.markdown(
                "Evalúa directamente el riesgo de un estudiante con explicabilidad **SHAP**, "
                "contrafactuales y comentarios de **Gemini**:\n"
                "- **Ingreso Manual:** formulario guiado o perfiles de ejemplo.\n"
                "- **Carga desde Excel:** sube tu archivo y **busca por nombres y apellidos**."
            )
            b_man, b_xls = st.columns(2)
            b_man.button(
                "✍️ Predecir Manual",
                type="primary",
                on_click=on_ir_manual,
                width="stretch",
                key="welcome_btn_manual",
            )
            b_xls.button(
                "📥 Cargar Excel",
                on_click=on_ir_excel,
                width="stretch",
                key="welcome_btn_excel",
            )

    with col_full:
        with st.container(border=True, key="welcome_card_full"):
            st.markdown("#### 🏛️ Plataforma Analítica Completa")
            st.markdown(
                "Accede a toda la interfaz de análisis, modelado e investigación:\n"
                "- **Resumen Ejecutivo** y **EDA Completo del Notebook**.\n"
                "- **Modelo, Métricas & SHAP Global** + simulador de umbral $F_2$.\n"
                "- **Asistente IA (Gemini)** con la *Guía de Estudio e Informe*."
            )
            st.button(
                "🚀 Abrir Plataforma Completa",
                type="primary",
                on_click=on_ir_plataforma,
                width="stretch",
                key="welcome_btn_full",
            )
