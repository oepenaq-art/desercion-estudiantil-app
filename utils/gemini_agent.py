from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from utils.catalogs import (
    BINARY_LABELS,
    FEATURE_LABELS_ES,
    NOMINAL_CATALOGS,
    formatear_codigo_nominal,
)
from utils.data_loader import MAPA_CLASES_ES, PROJECT_ROOT

GUIA_ESTUDIO_PATH = PROJECT_ROOT / "data" / "guia_estudio_informe.md"


@lru_cache(maxsize=1)
def cargar_guia_estudio() -> str:
    """Carga la Guía de Estudio e Informe explicativa del proyecto como contexto adicional."""
    try:
        if GUIA_ESTUDIO_PATH.exists():
            return GUIA_ESTUDIO_PATH.read_text(encoding="utf-8").strip()
    except Exception:
        pass
    return ""

AUTO_MODEL_OPTION = "Auto (mejor modelo disponible)"

MODELOS_GEMINI_DISPONIBLES = [
    AUTO_MODEL_OPTION,
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-3-flash-preview",
]


def resolver_api_key(manual_key: str = "") -> tuple[str | None, str]:
    """
    Resuelve la API Key de Gemini respetando prioridades seguras:
    1) Entrada manual en sesión (barra lateral),
    2) st.secrets['GEMINI_API_KEY'],
    3) Variables de entorno / archivo .env local.
    """
    if manual_key and manual_key.strip():
        return manual_key.strip(), "Ingresada en sesión (barra lateral)"

    # Intentar st.secrets sin fallar si no existe secrets.toml
    try:
        import streamlit as st

        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            return str(st.secrets["GEMINI_API_KEY"]).strip(), "Streamlit Secrets"
        if "GOOGLE_API_KEY" in st.secrets and str(st.secrets["GOOGLE_API_KEY"]).strip():
            return str(st.secrets["GOOGLE_API_KEY"]).strip(), "Streamlit Secrets"
    except Exception:
        pass

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip(), "Variable de entorno"

    return None, "No configurada"


def _traducir_error_gemini(exc: Exception) -> str:
    msg = str(exc)
    lower = msg.lower()
    if "api_key_invalid" in lower or "api key not valid" in lower or "401" in lower or "403" in lower:
        return (
            "La API Key de Gemini fue rechazada o no tiene permisos. "
            "Verifica tu clave en Google AI Studio (https://aistudio.google.com/apikey). "
            f"Detalle: {msg[:220]}"
        )
    if "429" in lower or "quota" in lower or "resource_exhausted" in lower:
        return (
            "Se alcanzó temporalmente el límite de cuota o solicitudes por minuto de tu cuenta Gemini. "
            "Espera unos segundos o selecciona otro modelo en la barra lateral. "
            f"Detalle: {msg[:220]}"
        )
    if "not found" in lower or "404" in lower:
        return (
            "Ninguno de los modelos Gemini probados está disponible para tu clave o región. "
            "Usa el botón 'Probar conexión Gemini' en la barra lateral. "
            f"Detalle: {msg[:220]}"
        )
    return f"No se pudo completar la consulta con Gemini ({type(exc).__name__}: {msg[:240]})."


def _prioridad_modelo(nombre: str) -> tuple[int, int, str]:
    low = nombre.lower()
    # Priorizar modelos flash recientes y evitar variantes experimentales si hay estables
    es_flash = 0 if "flash" in low and "lite" not in low else (1 if "flash" in low else 2)
    gen = 0
    for tag, score in [("gemini-4", 0), ("gemini-3.8", 1), ("gemini-3.5", 2), ("gemini-3", 3), ("gemini-2.5", 4), ("gemini-2.0", 5)]:
        if tag in low:
            gen = score
            break
    else:
        gen = 6
    penalizacion = 1 if ("exp" in low or "preview" in low or "latest" in low) else 0
    return (es_flash, gen, str(penalizacion) + low)


def listar_modelos_disponibles(api_key: str) -> list[str]:
    """
    Consulta en vivo los modelos Gemini habilitados para la API Key del usuario
    que soportan generateContent y los ordena del más recomendado al más general.
    """
    try:
        client = genai.Client(api_key=api_key)
        encontrados: list[str] = []
        excluidos = ("embedding", "tts", "image", "audio", "robotics", "computer-use", "veo", "imagen", "aqa")
        for m in client.models.list():
            nombre_raw = getattr(m, "name", "") or ""
            nombre = nombre_raw.replace("models/", "").strip()
            low = nombre.lower()
            if "gemini" not in low or any(ex in low for ex in excluidos):
                continue
            acciones = getattr(m, "supported_actions", None) or []
            if acciones and "generateContent" not in acciones:
                continue
            if nombre not in encontrados:
                encontrados.append(nombre)

        if not encontrados:
            return MODELOS_GEMINI_DISPONIBLES
        encontrados.sort(key=_prioridad_modelo)
        return [AUTO_MODEL_OPTION] + encontrados
    except Exception:
        return MODELOS_GEMINI_DISPONIBLES


def _generar_con_fallback(
    api_key: str,
    model_name: str,
    contents: Any,
    config: types.GenerateContentConfig,
) -> tuple[str, str]:
    """
    Ejecuta generate_content usando el modelo elegido (o Auto) y realiza respaldo
    automático contra los modelos habilitados en la cuenta si ocurre 404/NOT_FOUND.
    """
    client = genai.Client(api_key=api_key)
    disponibles = [m for m in listar_modelos_disponibles(api_key) if m != AUTO_MODEL_OPTION]

    if not model_name or model_name == AUTO_MODEL_OPTION:
        candidatos = disponibles
    else:
        candidatos = [model_name] + [m for m in disponibles if m != model_name]

    ultimo_error: Exception | None = None
    for idx, modelo in enumerate(candidatos[:6]):
        try:
            resp = client.models.generate_content(
                model=modelo,
                contents=contents,
                config=config,
            )
            return (resp.text or "").strip(), modelo
        except Exception as exc:
            ultimo_error = exc
            low = str(exc).lower()
            es_404 = "404" in low or "not found" in low or "is not supported" in low
            if es_404 and idx < len(candidatos[:6]) - 1:
                continue
            raise

    if ultimo_error is not None:
        raise ultimo_error
    raise RuntimeError("No se encontraron modelos Gemini disponibles.")


def probar_conexion_gemini(api_key: str, model_name: str = AUTO_MODEL_OPTION) -> tuple[bool, str]:
    """Prueba conectividad real con la cuenta Gemini del usuario."""
    try:
        texto, modelo_usado = _generar_con_fallback(
            api_key=api_key,
            model_name=model_name,
            contents="Responde únicamente con: OK",
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=16),
        )
        return True, f"Conexión verificada con `{modelo_usado}` (respuesta: {texto or 'OK'})."
    except Exception as exc:
        return False, _traducir_error_gemini(exc)


def construir_contexto_sistema(metricas_test: dict[str, Any]) -> str:
    """
    Construye el system prompt con el conocimiento completo y verificado de la app,
    el dataset UCI, el EDA del notebook, el modelo ganador y su umbral F2.
    """
    pr_auc = metricas_test.get("pr_auc_test", 0.9068)
    rec = metricas_test.get("recall_umbral", 0.9049)
    prec = metricas_test.get("precision_umbral", 0.6523)
    f2 = metricas_test.get("f2_umbral", 0.8399)
    acc = metricas_test.get("accuracy_argmax", 0.7751)
    roc = metricas_test.get("roc_auc_ovr", 0.896)

    return f"""Eres el Asistente Académico e Institucional de Inteligencia Artificial integrado en la aplicación "Sistema de Alerta Temprana de Deserción Estudiantil en Educación Superior".
Responde siempre en español claro, profesional, cercano, riguroso con los números y orientado a decisiones educativas prácticas.

CONOCIMIENTO VERIFICADO DEL PROYECTO:
1. Estructura de la Aplicación (5 pestañas):
   - Resumen Ejecutivo: visión general, KPIs, flujo completo de datos y hallazgos principales.
   - Simulador de Predicción + Agente IA: formulario de 36 variables (con presets de 1 clic, variables prioritarias y bloque avanzado), probabilidades de las 3 clases, alerta operativa F2, explicabilidad individual SHAP (log-odds), simulación contrafactual What-If y análisis automático tuyo (Agente Gemini).
   - EDA Completo del Notebook: reproduce íntegramente los Pasos 1, 2 y 3 del notebook (auditoría, tablas por tipo de variable, barras apiladas de binarias, boxplots de continuas, histogramas discretos normalizados, ECDF de edad, tasa condicional por materias aprobadas en 2.º semestre, Top 10 nominales, correlación de Pearson, Heatmap Spearman con variables de ingeniería y Heatmap bivariado académico-financiero).
   - Modelo, Métricas & SHAP Global: comparativa de los 6 algoritmos base en CV 5-Fold y los 3 modelos afinados, matriz de confusión 3x3 vs operativa F2, simulador de umbral, curva Precisión-Recall, importancia por permutación y SHAP Global Beeswarm.
   - Asistente IA (Gemini): chat interactivo capaz de responder dudas generales o profundizar sobre el último estudiante evaluado en el simulador.

2. Dataset UCI (#697 - Educación Superior):
   - 4,424 estudiantes, 36 variables predictoras originales (7 continuas, 11 discretas, 1 ordinal, 8 binarias, 9 categóricas nominales), 0 valores nulos y 0 filas duplicadas. Delimitador ';'.
   - Distribución real de Target (3 clases): Graduate = 2,209 (49.93%), Dropout = 1,421 (32.12%), Enrolled = 794 (17.95%).
   - Hallazgos clave del EDA:
     * Matrícula atrasada (Tuition fees up to date = 0): 86.6% de deserción (vs 24.7% al día).
     * Deudor activo (Debtor = 1): 62.0% de deserción. Becado (Scholarship holder = 1): apenas 12.2%.
     * Inflación de ceros: 40.1% de desertores en 1.er sem y 51.2% en 2.do sem aprueban 0 materias.
     * Punto de quiebre: aprobar 0 materias en 2.do sem implica 83.6% de deserción (vs 6.6% con 6 aprobadas).
     * Interacción (Heatmap 2): matrícula atrasada + 0 aprobadas = 97.0% deserción (n=265); becado + 6+ aprobadas = 3.0% (n=641).
     * Edad (ECDF): 69.6% de Graduate ingresa con <=20 años vs solo 38.1% en Dropout.
     * Género: masculino (1) 45.1% deserción vs femenino (0) 25.1%.

3. Mejor Modelo de Machine Learning y Pipeline:
   - Partición estratificada 80/20 (3,539 entrenamiento / 885 prueba, random_state=42) antes de transformar (cero data leakage).
   - Ingeniería de Características (8 variables creadas en IngenieriaAcademica): tasa_aprobacion_1sem, tasa_aprobacion_2sem (mayor correlación Spearman del estudio con Dropout: rho = -0.62), delta_tasa_aprobacion, delta_nota_semestral, delta_materias_aprobadas, total_aprobadas_anio, total_sin_evaluar_anio, alerta_financiera (rho = +0.38).
   - Preprocesamiento: StandardScaler (26 numéricas) + passthrough (9 binarias) + OneHotEncoder(min_frequency=0.01) (9 nominales) -> 115 características finales.
   - Modelo ganador tras RandomizedSearchCV optimizando F2_Dropout: HistGradientBoosting (Tuned) con max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=0.5, class_weight={{0: 1.0, 1: 1.5, 2: 3.0}}.
   - Por qué se eligió F2-Score (beta=2) y umbral tau = 0.24 (24.00%): en bienestar estudiantil, omitir a un estudiante que abandonará (falso negativo) es mucho más costoso que activar una tutoría preventiva innecesaria (falso positivo). Con tau=0.24 calibrado en CV OOF, en Test Set (n=885) logra PR-AUC = {pr_auc:.4f}, Recall_Dropout = {rec*100:.2f}%, Precision_Dropout = {prec*100:.2f}%, F2_Dropout = {f2:.4f}, Accuracy (argmax) = {acc*100:.2f}%, ROC-AUC OVR = {roc:.4f}.
   - Top variables por importancia de permutación: tasa_aprobacion_2sem, tasa_aprobacion_1sem, Tuition fees up to date, Curricular units 2nd sem (enrolled), Age at enrollment, alerta_financiera.
   - Explicabilidad SHAP: TreeExplainer calcula contribuciones en escala log-odds (margen previo al softmax) sobre las 115 variables transformadas. Valores SHAP positivos empujan hacia Dropout; negativos protegen.

REGLAS DE RESPUESTA:
- No inventes métricas ni códigos que no estén en el contexto recibido.
- Cuando analices una predicción, distingue con claridad entre alerta operativa preventiva (P(Dropout) >= 24% bajo criterio F2) y clase puntual argmax.
- Explica el alcance probabilístico: por ejemplo, que una Precision de ~65.2% en el umbral 0.24 significa que ~35% de las alertas corresponden a estudiantes en rezago o que finalmente permanecen/gradúan si reciben apoyo, lo cual es deseable en prevención temprana.
""" + (
        f"\n\nDOCUMENTO GUÍA E INFORME EXPLICATIVO DEL ESTUDIO (REFERENCIA DETALLADA):\n{guia}"
        if (guia := cargar_guia_estudio())
        else ""
    )


def serializar_contexto_prediccion(
    resultado_eval: dict[str, Any], perfil_nombre: str = "Formulario personalizado"
) -> dict[str, Any]:
    """Convierte los resultados de evaluación en un resumen limpio y legible para Gemini."""
    fila = resultado_eval["entrada_df"].iloc[0]
    probs = resultado_eval["probabilidades"]
    shap_df = resultado_eval["shap_df"]
    vars_der = resultado_eval["vars_derivadas"]

    datos_legibles: dict[str, Any] = {}
    for col in resultado_eval["entrada_df"].columns:
        etiqueta = FEATURE_LABELS_ES.get(col, col)
        val = fila[col]
        if col in NOMINAL_CATALOGS:
            datos_legibles[etiqueta] = formatear_codigo_nominal(col, val)
        elif col in BINARY_LABELS:
            datos_legibles[etiqueta] = BINARY_LABELS[col].get(int(val), str(val))
        else:
            datos_legibles[etiqueta] = round(float(val), 2) if isinstance(val, (float,)) else int(val)

    top_riesgo = [
        {
            "variable": r["Variable_ES"],
            "shap_log_odds": round(float(r["SHAP_Value"]), 4),
        }
        for _, r in shap_df[shap_df["SHAP_Value"] > 0].head(5).iterrows()
    ]
    top_protectores = [
        {
            "variable": r["Variable_ES"],
            "shap_log_odds": round(float(r["SHAP_Value"]), 4),
        }
        for _, r in shap_df[shap_df["SHAP_Value"] < 0].head(5).iterrows()
    ]

    return {
        "origen_perfil": perfil_nombre,
        "probabilidades_porcentaje": {
            "Dropout": round(probs["Dropout"] * 100, 2),
            "Enrolled": round(probs["Enrolled"] * 100, 2),
            "Graduate": round(probs["Graduate"] * 100, 2),
        },
        "clase_argmax": resultado_eval["clase_argmax"],
        "clase_argmax_es": MAPA_CLASES_ES.get(
            resultado_eval["clase_argmax"], resultado_eval["clase_argmax"]
        ),
        "umbral_alerta_pct": round(resultado_eval["umbral_alerta"] * 100, 2),
        "margen_frente_umbral_pp": round(resultado_eval["margen_umbral_pp"], 2),
        "nivel_riesgo": resultado_eval["riesgo"]["nivel"],
        "decision_operativa": resultado_eval["riesgo"]["decision"],
        "variables_ingenieria": {
            FEATURE_LABELS_ES.get(k, k): round(float(v), 4) for k, v in vars_der.items()
        },
        "top_shap_incrementan_desercion": top_riesgo,
        "top_shap_reducen_desercion": top_protectores,
        "simulaciones_contrafactuales": [
            {
                "escenario": cf["titulo"],
                "nueva_prob_dropout_pct": round(cf["prob_dropout_nueva"] * 100, 2),
                "cambio_pp": round(cf["delta_pp"], 2),
            }
            for cf in resultado_eval["contrafactuales"]
        ],
        "datos_entrada_estudiante": datos_legibles,
    }


def _formatear_bloque_prediccion_texto(ctx: dict[str, Any]) -> str:
    probs = ctx["probabilidades_porcentaje"]
    lineas = [
        f"PERFIL ANALIZADO: {ctx['origen_perfil']}",
        (
            f"PROBABILIDADES -> Dropout (Deserción): {probs['Dropout']:.2f}% | "
            f"Enrolled (Rezago): {probs['Enrolled']:.2f}% | "
            f"Graduate (Graduación): {probs['Graduate']:.2f}%"
        ),
        f"CLASE ARGMAX (mayor probabilidad puntual): {ctx['clase_argmax_es']}",
        (
            f"DECISIÓN OPERATIVA (umbral F2 = {ctx['umbral_alerta_pct']:.2f}%): "
            f"{ctx['decision_operativa']} | Nivel: {ctx['nivel_riesgo']} "
            f"(margen: {ctx['margen_frente_umbral_pp']:+.2f} puntos porcentuales)"
        ),
        "\nVARIABLES DERIVADAS (Ingeniería de Características):",
    ]
    for k, v in ctx["variables_ingenieria"].items():
        lineas.append(f"- {k}: {v}")

    lineas.append("\nTOP FACTORES SHAP QUE EMPUJAN HACIA DESERCIÓN (log-odds +):")
    for item in ctx["top_shap_incrementan_desercion"] or [{"variable": "Ninguno significativo", "shap_log_odds": 0}]:
        lineas.append(f"- {item['variable']}: {item['shap_log_odds']:+.4f}")

    lineas.append("\nTOP FACTORES SHAP QUE PROTEGEN CONTRA DESERCIÓN (log-odds -):")
    for item in ctx["top_shap_reducen_desercion"] or [{"variable": "Ninguno significativo", "shap_log_odds": 0}]:
        lineas.append(f"- {item['variable']}: {item['shap_log_odds']:+.4f}")

    lineas.append("\nIMPACTO CONTRAFACTUAL REAL CALCULADO CON EL MODELO:")
    for cf in ctx["simulaciones_contrafactuales"]:
        lineas.append(
            f"- {cf['escenario']}: P(Dropout) = {cf['nueva_prob_dropout_pct']:.2f}% ({cf['cambio_pp']:+.2f} pp)"
        )

    lineas.append("\nDATOS CLAVE INGRESADOS EN EL FORMULARIO:")
    for k, v in ctx["datos_entrada_estudiante"].items():
        lineas.append(f"- {k}: {v}")

    return "\n".join(lineas)


def analizar_prediccion_con_gemini(
    api_key: str,
    model_name: str,
    contexto_prediccion: dict[str, Any],
    metricas_test: dict[str, Any],
) -> tuple[bool, str]:
    """
    Genera comentarios automáticos estructurados explicando la predicción,
    su probabilidad, alcance, factores clave y recomendaciones preventivas.
    """
    prompt = f"""Acaba de evaluarse un estudiante en el simulador de la aplicación. Captura exactamente estos datos de entrada y la salida del modelo para redactar un comentario analítico útil para un asesor académico o director de bienestar universitario:

{_formatear_bloque_prediccion_texto(contexto_prediccion)}

Estructura tu análisis de manera clara, concisa y accionable usando exactamente estas 4 secciones:
1. **Interpretación de la Probabilidad y Decisión Operativa**: Explica la distribución entre Dropout ({contexto_prediccion['probabilidades_porcentaje']['Dropout']:.2f}%), Enrolled ({contexto_prediccion['probabilidades_porcentaje']['Enrolled']:.2f}%) y Graduate ({contexto_prediccion['probabilidades_porcentaje']['Graduate']:.2f}%), la comparación frente al umbral calibrado del {contexto_prediccion['umbral_alerta_pct']:.0f}% y la diferencia entre alerta preventiva y clase argmax.
2. **Alcance y Confiabilidad del Resultado**: Precisa qué significa este nivel de probabilidad en términos del desempeño real del modelo (Recall 90.5% / Precision 65.2% con class_weight=3.0 sobre Dropout), advirtiendo si es un caso de certeza extrema o un caso fronterizo/ambiguo con probabilidad relevante en Enrolled.
3. **Diagnóstico de Factores Clave (Inputs + SHAP + EDA)**: Conecta las variables reales ingresadas del estudiante con sus mayores desplazamientos SHAP en log-odds y con los patrones estadísticos del EDA (ej. mora, beca, materias aprobadas en 2.º semestre, trayectoria semestral o edad).
4. **Acciones Preventivas Priorizadas**: Recomienda 2 o 3 acciones concretas apoyándote en los resultados contrafactuales calculados arriba (citando la reducción estimada en puntos porcentuales cuando aplique)."""

    try:
        texto, _ = _generar_con_fallback(
            api_key=api_key,
            model_name=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=construir_contexto_sistema(metricas_test),
                temperature=0.35,
                max_output_tokens=1600,
            ),
        )
        if not texto:
            return False, "Gemini devolvió una respuesta vacía. Intenta regenerar el análisis."
        return True, texto
    except Exception as exc:
        return False, _traducir_error_gemini(exc)


def generar_resumen_deterministico(contexto_prediccion: dict[str, Any]) -> str:
    """
    Resumen analítico local automático cuando el usuario aún no ha ingresado su API Key
    de Gemini, asegurando utilidad inmediata sin bloquear la app.
    """
    probs = contexto_prediccion["probabilidades_porcentaje"]
    p_drop = probs["Dropout"]
    umbral = contexto_prediccion["umbral_alerta_pct"]
    margen = contexto_prediccion["margen_frente_umbral_pp"]
    top_r = contexto_prediccion["top_shap_incrementan_desercion"]
    top_p = contexto_prediccion["top_shap_reducen_desercion"]
    cfs = contexto_prediccion["simulaciones_contrafactuales"]

    fac_r = ", ".join([f"**{x['variable']}** ({x['shap_log_odds']:+.2f})" for x in top_r[:3]]) or "Sin impulsores relevantes"
    fac_p = ", ".join([f"**{x['variable']}** ({x['shap_log_odds']:+.2f})" for x in top_p[:3]]) or "Sin protectores relevantes"
    mejor_cf = min(cfs, key=lambda c: c["nueva_prob_dropout_pct"]) if cfs else None

    texto = (
        f"**Lectura de probabilidades:** El modelo estima **{p_drop:.2f}%** de probabilidad de deserción "
        f"(`Dropout`), **{probs['Enrolled']:.2f}%** de permanencia en rezago (`Enrolled`) y "
        f"**{probs['Graduate']:.2f}%** de graduación (`Graduate`). La clase puntual más probable es "
        f"**{contexto_prediccion['clase_argmax_es']}**, situándose **{margen:+.2f} pp** respecto al umbral "
        f"operativo $F_2$ del **{umbral:.0f}%**.\n\n"
        f"**Factores SHAP determinantes:** Empujan el riesgo al alza: {fac_r}. "
        f"Actúan como factores protectores: {fac_p}.\n\n"
    )
    if mejor_cf:
        texto += (
            f"**Escenario de mayor impacto:** *{mejor_cf['escenario']}* reduciría `P(Dropout)` a "
            f"**{mejor_cf['nueva_prob_dropout_pct']:.2f}%** ({mejor_cf['cambio_pp']:+.2f} pp)."
        )
    return texto


def consultar_agente_chat(
    api_key: str,
    model_name: str,
    historial_mensajes: list[dict[str, str]],
    pregunta_usuario: str,
    metricas_test: dict[str, Any],
    ultimo_contexto_prediccion: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """
    Ejecuta una consulta conversacional multi-turno en Gemini inyectando el contexto
    de la última predicción del formulario (si existe).
    """
    system_inst = construir_contexto_sistema(metricas_test)
    if ultimo_contexto_prediccion is not None:
        system_inst += (
            "\n\nCONTEXTO ACTIVO DEL ÚLTIMO ESTUDIANTE EVALUADO EN EL SIMULADOR:\n"
            + _formatear_bloque_prediccion_texto(ultimo_contexto_prediccion)
        )

    contents: list[types.Content] = []
    # Conservar hasta los últimos 10 turnos para mantener contexto ágil
    for msg in historial_mensajes[-10:]:
        rol = "user" if msg["role"] == "user" else "model"
        contents.append(
            types.Content(role=rol, parts=[types.Part.from_text(text=msg["content"])])
        )
    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=pregunta_usuario)])
    )

    try:
        texto, _ = _generar_con_fallback(
            api_key=api_key,
            model_name=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_inst,
                temperature=0.4,
                max_output_tokens=1500,
            ),
        )
        if not texto:
            return False, "Gemini no generó texto para esta consulta."
        return True, texto
    except Exception as exc:
        return False, _traducir_error_gemini(exc)
