from __future__ import annotations

import base64
from pathlib import Path
from typing import Callable

import streamlit as st
import streamlit.components.v1 as components

from utils.data_loader import PROJECT_ROOT

WATERCOLOR_PATH = PROJECT_ROOT / "assets" / "eia_acuarela.jpg"


@st.cache_data(show_spinner=False)
def _cargar_imagen_acuarela_b64(ruta_str: str) -> str | None:
    ruta = Path(ruta_str)
    if not ruta.exists():
        return None
    return base64.b64encode(ruta.read_bytes()).decode("ascii")


def _svg_estudiante(color_chaqueta: str, color_pantalon: str, color_mochila: str, flip: bool = False) -> str:
    transform = ' transform="scale(-1, 1) translate(-34, 0)"' if flip else ""
    return f"""
    <svg viewBox="0 0 34 74" width="34" height="74" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <ellipse cx="17" cy="70" rx="11" ry="3.2" fill="rgba(15, 23, 42, 0.22)" />
      <g{transform} opacity="0.90">
        <!-- Cabeza -->
        <circle cx="17" cy="11" r="5.3" fill="#D9A78B" />
        <path d="M11.6 10.5 C12 5.2, 22 5.2, 22.4 10.5 C21 8.5, 13 8.5, 11.6 10.5 Z" fill="#2A2421" />
        <!-- Mochila acuarela -->
        <rect x="7" y="18.5" width="6.5" height="15" rx="3" fill="{color_mochila}" opacity="0.88" />
        <!-- Torso / chaqueta -->
        <path d="M11 18 C11 16, 23 16, 23 18 L24.5 39 L9.5 39 Z" fill="{color_chaqueta}" />
        <!-- Brazos suaves -->
        <path d="M11 19 L7.5 33" stroke="{color_chaqueta}" stroke-width="3.2" stroke-linecap="round" opacity="0.88" />
        <path d="M23 19 L26.5 32" stroke="{color_chaqueta}" stroke-width="3.2" stroke-linecap="round" opacity="0.88" />
        <!-- Piernas en paso suave -->
        <path d="M14 38 L11.5 67" stroke="{color_pantalon}" stroke-width="4.2" stroke-linecap="round" />
        <path d="M20 38 L23 67" stroke="{color_pantalon}" stroke-width="4.2" stroke-linecap="round" />
      </g>
    </svg>
    """.strip()


def _construir_html_banner_acuarela(img_b64: str | None) -> str:
    fondo_css = (
        f"background-image: url('data:image/jpeg;base64,{img_b64}');"
        if img_b64
        else "background: linear-gradient(135deg, #0F172A 0%, #155E75 55%, #D97706 100%);"
    )

    s_in_1 = _svg_estudiante("#0F5C73", "#1E293B", "#B45309", flip=False)
    s_in_2 = _svg_estudiante("#9A4E3A", "#334155", "#0F5C73", flip=True)
    s_in_3 = _svg_estudiante("#3B4F8A", "#1E293B", "#475569", flip=False)
    s_out_1 = _svg_estudiante("#1E6B7B", "#334155", "#7C2D12", flip=True)
    s_out_2 = _svg_estudiante("#475569", "#0F172A", "#0F5C73", flip=False)
    s_out_3 = _svg_estudiante("#B45309", "#1E293B", "#334155", flip=True)

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    background: transparent;
    overflow: hidden;
  }}
  .campus-frame {{
    position: relative;
    width: 100%;
    height: 345px;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid rgba(15, 23, 42, 0.12);
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.12);
    background: #F4EFE6;
  }}
  .watercolor-bg {{
    position: absolute;
    inset: -2%;
    width: 104%;
    height: 104%;
    {fondo_css}
    background-size: cover;
    background-position: center 46%;
    animation: gentleBreath 28s ease-in-out infinite alternate;
    will-change: transform;
  }}
  .watercolor-wash {{
    position: absolute;
    inset: 0;
    background:
      linear-gradient(90deg, rgba(250, 247, 240, 0.10) 0%, rgba(250, 247, 240, 0.02) 50%, rgba(250, 247, 240, 0.12) 100%),
      linear-gradient(180deg, rgba(15, 23, 42, 0.08) 0%, rgba(15, 23, 42, 0.00) 48%, rgba(15, 23, 42, 0.56) 100%);
    pointer-events: none;
  }}
  /* Capa de estudiantes animados entrando y saliendo suavemente */
  .plaza-stage {{
    position: absolute;
    inset: 0;
    pointer-events: none;
  }}
  .student {{
    position: absolute;
    bottom: 22px;
    transform-origin: center bottom;
    filter: blur(0.15px) saturate(0.92);
    will-change: transform, opacity;
  }}
  .student svg {{
    display: block;
    animation: stepBob 1.9s ease-in-out infinite;
  }}

  /* 3 estudiantes entrando desde la plazoleta hacia el acceso acristalado central */
  .in-1 {{ left: 0; animation: walkInLeft 21s linear infinite; animation-delay: -3s; }}
  .in-2 {{ left: 0; animation: walkInRight 24s linear infinite; animation-delay: -11s; }}
  .in-3 {{ left: 0; animation: walkInCenter 26s linear infinite; animation-delay: -18s; }}

  /* 3 estudiantes saliendo desde el edificio hacia la plazoleta */
  .out-1 {{ left: 0; animation: walkOutLeft 22s linear infinite; animation-delay: -6s; }}
  .out-2 {{ left: 0; animation: walkOutRight 25s linear infinite; animation-delay: -15s; }}
  .out-3 {{ left: 0; animation: walkOutCenter 28s linear infinite; animation-delay: -1s; }}

  @keyframes gentleBreath {{
    0%   {{ transform: scale(1.00) translate3d(0px, 0px, 0); }}
    100% {{ transform: scale(1.032) translate3d(-6px, -3px, 0); }}
  }}
  @keyframes stepBob {{
    0%, 100% {{ transform: translateY(0px); }}
    50%      {{ transform: translateY(-2.2px); }}
  }}

  /* Entrando hacia puerta central (x ~ 47-51vw, y perspectiva hacia arriba) */
  @keyframes walkInLeft {{
    0%   {{ transform: translate3d(14vw, 8px, 0) scale(0.98); opacity: 0; }}
    12%  {{ opacity: 0.86; }}
    78%  {{ opacity: 0.82; }}
    100% {{ transform: translate3d(45vw, -36px, 0) scale(0.62); opacity: 0; }}
  }}
  @keyframes walkInRight {{
    0%   {{ transform: translate3d(82vw, 10px, 0) scale(1.00); opacity: 0; }}
    12%  {{ opacity: 0.86; }}
    78%  {{ opacity: 0.82; }}
    100% {{ transform: translate3d(52vw, -36px, 0) scale(0.62); opacity: 0; }}
  }}
  @keyframes walkInCenter {{
    0%   {{ transform: translate3d(33vw, 14px, 0) scale(1.02); opacity: 0; }}
    14%  {{ opacity: 0.84; }}
    80%  {{ opacity: 0.80; }}
    100% {{ transform: translate3d(48vw, -35px, 0) scale(0.63); opacity: 0; }}
  }}

  /* Saliendo del acceso central hacia la plazoleta */
  @keyframes walkOutLeft {{
    0%   {{ transform: translate3d(47vw, -35px, 0) scale(0.62); opacity: 0; }}
    15%  {{ opacity: 0.82; }}
    84%  {{ opacity: 0.86; }}
    100% {{ transform: translate3d(23vw, 14px, 0) scale(1.00); opacity: 0; }}
  }}
  @keyframes walkOutRight {{
    0%   {{ transform: translate3d(51vw, -35px, 0) scale(0.62); opacity: 0; }}
    15%  {{ opacity: 0.82; }}
    84%  {{ opacity: 0.86; }}
    100% {{ transform: translate3d(75vw, 12px, 0) scale(0.98); opacity: 0; }}
  }}
  @keyframes walkOutCenter {{
    0%   {{ transform: translate3d(49vw, -35px, 0) scale(0.62); opacity: 0; }}
    15%  {{ opacity: 0.82; }}
    84%  {{ opacity: 0.86; }}
    100% {{ transform: translate3d(58vw, 16px, 0) scale(1.02); opacity: 0; }}
  }}

  .caption-bar {{
    position: absolute;
    left: 18px;
    right: 18px;
    bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 14px;
    pointer-events: none;
  }}
  .title-pill {{
    background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-radius: 12px;
    padding: 10px 16px;
    color: #FFFFFF;
    max-width: 540px;
  }}
  .title-pill .eyebrow {{
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #93C5FD;
    margin-bottom: 2px;
  }}
  .title-pill h1 {{
    font-size: 19px;
    font-weight: 750;
    line-height: 1.2;
    margin-bottom: 3px;
  }}
  .title-pill p {{
    font-size: 12.2px;
    color: #E2E8F0;
    line-height: 1.35;
  }}
  .art-tag {{
    background: rgba(255, 255, 255, 0.88);
    color: #0F172A;
    font-size: 11.5px;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid rgba(15, 23, 42, 0.10);
    white-space: nowrap;
  }}

  @media (prefers-reduced-motion: reduce) {{
    .watercolor-bg, .student, .student svg {{
      animation: none !important;
    }}
    .in-1 {{ transform: translate3d(34vw, -8px, 0) scale(0.84); opacity: 0.85; }}
    .out-2 {{ transform: translate3d(60vw, -4px, 0) scale(0.88); opacity: 0.85; }}
    .in-2, .in-3, .out-1, .out-3 {{ display: none; }}
  }}
</style>
</head>
<body>
  <div class="campus-frame">
    <div class="watercolor-bg"></div>
    <div class="watercolor-wash"></div>

    <div class="plaza-stage">
      <div class="student in-1">{s_in_1}</div>
      <div class="student in-2">{s_in_2}</div>
      <div class="student in-3">{s_in_3}</div>
      <div class="student out-1">{s_out_1}</div>
      <div class="student out-2">{s_out_2}</div>
      <div class="student out-3">{s_out_3}</div>
    </div>

    <div class="caption-bar">
      <div class="title-pill">
        <div class="eyebrow">Universidad EIA · Analítica Educativa e IA</div>
        <h1>Sistema de Alerta Temprana de Deserción Estudiantil</h1>
        <p>Predicción explicable con <b>HistGradientBoosting (Tuned)</b>, interpretación <b>SHAP</b> y acompañamiento del <b>Agente Gemini</b>.</p>
      </div>
      <div class="art-tag">🎨 Acuarela Campus EIA</div>
    </div>
  </div>
</body>
</html>"""


def render_pantalla_inicio(
    on_ir_manual: Callable[[], None],
    on_ir_excel: Callable[[], None],
    on_ir_plataforma: Callable[[], None],
) -> None:
    """Renderiza la portada institucional animada en acuarela con acceso a los dos flujos."""
    img_b64 = _cargar_imagen_acuarela_b64(str(WATERCOLOR_PATH))
    html_banner = _construir_html_banner_acuarela(img_b64)
    components.html(html_banner, height=358, scrolling=False)

    st.markdown("#### Elige cómo deseas comenzar")

    col_pred, col_full = st.columns(2, gap="large")

    with col_pred:
        with st.container(border=True):
            st.markdown("#### 🎯 Predictor de Riesgo Estudiantil")
            st.markdown(
                "Evalúa directamente el riesgo de deserción, rezago o graduación de un estudiante "
                "con explicabilidad **SHAP**, simulación contrafactual y análisis automático de **Gemini**:\n"
                "- **Ingreso Manual:** ajusta las variables en un formulario guiado o parte de perfiles ejemplo.\n"
                "- **Carga desde Excel:** sube tu hoja institucional (`.xlsx` / `.csv`), **busca por nombres y apellidos** "
                "y carga automáticamente la fila del estudiante."
            )
            st.markdown("")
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
        with st.container(border=True):
            st.markdown("#### 🏛️ Plataforma Analítica Completa")
            st.markdown(
                "Explora la suite completa de ciencia de datos construida a partir del estudio:\n"
                "- **Resumen Ejecutivo** con KPIs y arquitectura del pipeline.\n"
                "- **EDA Completo del Notebook** (auditoría, distribuciones, ECDF y heatmaps).\n"
                "- **Modelo, Métricas & SHAP Global** con simulador de umbral $F_2$.\n"
                "- **Asistente IA (Gemini)** con la *Guía de Estudio e Informe* integrada."
            )
            st.markdown("")
            st.button(
                "🚀 Abrir Plataforma Completa",
                type="primary",
                on_click=on_ir_plataforma,
                width="stretch",
                key="welcome_btn_full",
            )
