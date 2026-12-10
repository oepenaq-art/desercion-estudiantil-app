from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

from train_model import (
    BENCHMARKS_JSON_PATH,
    EVAL_ARTIFACT_PATH,
    NOTEBOOK_BENCHMARKS,
    PIPELINE_ARTIFACT_PATH,
    entrenar_y_guardar_todo,
)
from utils.catalogs import formatear_feature_shap
from utils.data_loader import (
    MAPA_INVERSO,
    NUEVAS_BINARIAS,
    NUEVAS_CONTINUAS,
    NUEVAS_DISCRETAS,
    VARS_BINARIAS,
    VARS_CONTINUAS,
    VARS_DISCRETAS,
    VARS_NOMINALES,
    VARS_ORDINALES,
)


def cargar_artefactos_modelo() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Carga los artefactos del modelo desde disco. Si no existen o fueron generados
    con otra versión incompatible de scikit-learn, reentrena automáticamente.
    """
    necesita_reentrenar = not (
        PIPELINE_ARTIFACT_PATH.exists() and EVAL_ARTIFACT_PATH.exists()
    )

    artefacto = None
    evaluacion = None

    if not necesita_reentrenar:
        try:
            artefacto = joblib.load(PIPELINE_ARTIFACT_PATH)
            evaluacion = joblib.load(EVAL_ARTIFACT_PATH)
            if artefacto.get("sklearn_version") != sklearn.__version__:
                necesita_reentrenar = True
        except Exception:
            necesita_reentrenar = True

    if necesita_reentrenar or artefacto is None or evaluacion is None:
        artefacto, evaluacion = entrenar_y_guardar_todo(verbose=False)

    if BENCHMARKS_JSON_PATH.exists():
        benchmarks = json.loads(BENCHMARKS_JSON_PATH.read_text(encoding="utf-8"))
    else:
        benchmarks = NOTEBOOK_BENCHMARKS

    return artefacto, evaluacion, benchmarks


def obtener_explainer(pipeline) -> shap.TreeExplainer:
    """Inicializa TreeExplainer sobre el clasificador HistGradientBoosting."""
    return shap.TreeExplainer(pipeline.named_steps["modelo"])


def construir_dataframe_entrada(
    valores_dict: dict[str, Any],
    plantilla_base: dict[str, Any],
    columnas_entrada: list[str],
) -> pd.DataFrame:
    """
    Construye un DataFrame de 1 fila con el orden exacto de las 36 columnas
    y coerción estricta de tipos (evita errores de categorías vs enteros).
    """
    fila: dict[str, Any] = {}
    for col in columnas_entrada:
        val = valores_dict.get(col, plantilla_base[col])
        if col in VARS_CONTINUAS:
            fila[col] = float(val)
        elif (
            col in VARS_DISCRETAS
            or col in VARS_ORDINALES
            or col in VARS_BINARIAS
            or col in VARS_NOMINALES
        ):
            fila[col] = int(round(float(val)))
        else:
            fila[col] = val
    return pd.DataFrame([fila], columns=columnas_entrada)


def clasificar_nivel_riesgo(prob_dropout: float, umbral: float) -> dict[str, str | bool]:
    """Determina la decisión operativa y etiqueta visual según P(Dropout) y umbral F2."""
    es_alerta = prob_dropout >= umbral
    if prob_dropout >= 0.70:
        return {
            "es_alerta": True,
            "nivel": "Riesgo Crítico",
            "badge_color": "#dc2626",
            "bg_color": "#fef2f2",
            "border_color": "#fecaca",
            "decision": "🚨 ACTIVAR ALERTA PRIORITARIA DE INTERVENCIÓN",
        }
    if prob_dropout >= 0.45:
        return {
            "es_alerta": True,
            "nivel": "Riesgo Alto",
            "badge_color": "#ea580c",
            "bg_color": "#fff7ed",
            "border_color": "#fed7aa",
            "decision": "🚨 ACTIVAR ALERTA DE INTERVENCIÓN",
        }
    if es_alerta:
        return {
            "es_alerta": True,
            "nivel": "Riesgo Preventivo / Fronterizo",
            "badge_color": "#d97706",
            "bg_color": "#fffbeb",
            "border_color": "#fde68a",
            "decision": "⚠️ ACTIVAR ALERTA TEMPRANA PREVENTIVA (Sobre umbral F2)",
        }
    return {
        "es_alerta": False,
        "nivel": "Riesgo Bajo",
        "badge_color": "#16a34a",
        "bg_color": "#f0fdf4",
        "border_color": "#bbf7d0",
        "decision": "✅ RIESGO BAJO (SEGUIMIENTO REGULAR)",
    }


def _extraer_shap_clase_dropout(
    shap_values: Any, expected_value: Any
) -> tuple[np.ndarray, float]:
    """Compatibilidad entre formatos de salida list vs ndarray 3D en SHAP multiclase."""
    if isinstance(shap_values, list):
        vec = np.asarray(shap_values[2])[0]
    elif np.ndim(shap_values) == 3:
        vec = np.asarray(shap_values[0, :, 2])
    else:
        vec = np.asarray(shap_values)[0]

    if isinstance(expected_value, (list, tuple, np.ndarray)):
        base = float(np.asarray(expected_value).ravel()[2])
    else:
        base = float(expected_value)
    return vec, base


def calcular_shap_individual(
    df_entrada: pd.DataFrame, artefacto: dict[str, Any], explainer: shap.TreeExplainer
) -> tuple[float, pd.DataFrame, dict[str, Any]]:
    """Calcula las contribuciones SHAP individuales para la clase Dropout (clase 2)."""
    pipeline = artefacto["pipeline"]
    nombres_features = artefacto["nombres_features"]
    df_ing = pipeline.named_steps["ingenieria"].transform(df_entrada)
    X_proc = pipeline[:-1].transform(df_entrada)
    x_scaled = np.asarray(X_proc)[0]

    # Extraer valores reales del estudiante antes de StandardScaler para lectura intuitiva
    nombres_prefijo = pipeline.named_steps["preprocesamiento"].get_feature_names_out()
    fila_ing = df_ing.iloc[0]
    valores_reales = []
    for idx, nom_pref in enumerate(nombres_prefijo):
        pref, col_limpia = nom_pref.split("__", 1)
        if pref in {"num", "bin"} and col_limpia in fila_ing.index:
            valores_reales.append(float(fila_ing[col_limpia]))
        else:
            valores_reales.append(float(x_scaled[idx]))
    x_real = np.asarray(valores_reales, dtype=float)

    shap_raw = explainer.shap_values(X_proc)
    shap_vec, base_val = _extraer_shap_clase_dropout(shap_raw, explainer.expected_value)
    nombres_es = [formatear_feature_shap(v) for v in nombres_features]

    df_shap = pd.DataFrame(
        {
            "Variable_Raw": nombres_features,
            "Variable_ES": nombres_es,
            "Valor_Real": x_real,
            "Valor_Transformado": x_scaled,
            "SHAP_Value": shap_vec,
        }
    )
    df_shap["Abs_SHAP"] = df_shap["SHAP_Value"].abs()
    df_shap["Efecto"] = np.where(
        df_shap["SHAP_Value"] >= 0,
        "Aumenta riesgo de deserción",
        "Reduce riesgo (protege)",
    )
    df_shap = df_shap.sort_values("Abs_SHAP", ascending=False).reset_index(drop=True)

    shap_raw_arrays = {
        "values": np.asarray(shap_vec, dtype=float),
        "base_value": float(base_val),
        "data_scaled": x_scaled,
        "data_real": x_real,
        "feature_names_raw": list(nombres_features),
        "feature_names_es": nombres_es,
    }
    return base_val, df_shap, shap_raw_arrays


def simular_contrafactuales(
    df_entrada: pd.DataFrame,
    pipeline,
    umbral: float,
    prob_dropout_base: float,
) -> list[dict[str, Any]]:
    """
    Evalúa escenarios What-If de intervención institucional modificando copias del perfil
    y calculando la nueva probabilidad real con el pipeline ganador.
    """
    escenarios: list[tuple[str, str, dict[str, Any]]] = []
    fila = df_entrada.iloc[0]

    tiene_mora_o_deuda = int(fila["Tuition fees up to date"]) == 0 or int(fila["Debtor"]) == 1
    if tiene_mora_o_deuda:
        escenarios.append(
            (
                "Regularización financiera",
                "Poner matrícula al día y saldar deuda pendiente.",
                {"Tuition fees up to date": 1, "Debtor": 0},
            )
        )

    if int(fila["Scholarship holder"]) == 0:
        escenarios.append(
            (
                "Asignación de beca",
                "Otorgar beca o apoyo económico institucional.",
                {"Scholarship holder": 1},
            )
        )

    enr_2 = int(fila["Curricular units 2nd sem (enrolled)"])
    app_2 = int(fila["Curricular units 2nd sem (approved)"])
    grade_2 = float(fila["Curricular units 2nd sem (grade)"])
    techo_enr = max(enr_2, 6)
    if app_2 < techo_enr:
        nuevo_app_2 = min(techo_enr, app_2 + 2)
        nuevo_enr_2 = max(enr_2, nuevo_app_2)
        nueva_nota_2 = max(grade_2, 11.5) if grade_2 < 10.0 else grade_2
        escenarios.append(
            (
                "Tutoría académica (+2 aprobadas 2.º sem)",
                f"Subir materias aprobadas en 2.º semestre de {app_2} a {nuevo_app_2} (nota {nueva_nota_2:.1f}).",
                {
                    "Curricular units 2nd sem (enrolled)": nuevo_enr_2,
                    "Curricular units 2nd sem (approved)": nuevo_app_2,
                    "Curricular units 2nd sem (grade)": nueva_nota_2,
                },
            )
        )

    # Escenario integral combinado si hay margen de mejora financiera o académica
    cambios_integrales: dict[str, Any] = {
        "Tuition fees up to date": 1,
        "Debtor": 0,
        "Scholarship holder": 1,
    }
    if app_2 < techo_enr:
        nuevo_app_2 = min(techo_enr, app_2 + 2)
        cambios_integrales.update(
            {
                "Curricular units 2nd sem (enrolled)": max(enr_2, nuevo_app_2),
                "Curricular units 2nd sem (approved)": nuevo_app_2,
                "Curricular units 2nd sem (grade)": max(grade_2, 12.0)
                if grade_2 < 12.0
                else grade_2,
            }
        )
    escenarios.append(
        (
            "Intervención integral (Financiera + Beca + Académica)",
            "Regularizar pagos, otorgar beca y reforzar aprobación en 2.º semestre.",
            cambios_integrales,
        )
    )

    resultados: list[dict[str, Any]] = []
    for titulo, desc, cambios in escenarios:
        df_cf = df_entrada.copy()
        for col, val in cambios.items():
            df_cf[col] = val
        probs_cf = pipeline.predict_proba(df_cf)[0]
        p_drop_cf = float(probs_cf[2])
        resultados.append(
            {
                "titulo": titulo,
                "descripcion": desc,
                "prob_dropout_nueva": p_drop_cf,
                "delta_pp": (p_drop_cf - prob_dropout_base) * 100.0,
                "alerta_despues": p_drop_cf >= umbral,
            }
        )

    return resultados


def evaluar_estudiante(
    df_entrada: pd.DataFrame,
    artefacto: dict[str, Any],
    explainer: shap.TreeExplainer,
) -> dict[str, Any]:
    """
    Ejecuta la inferencia completa sobre 1 estudiante: probabilidades de las 3 clases,
    decisión operativa F2, variables derivadas de ingeniería, SHAP local y contrafactuales.
    """
    pipeline = artefacto["pipeline"]
    umbral = float(artefacto["umbral_alerta_dropout"])

    probs = pipeline.predict_proba(df_entrada)[0]
    clase_idx = int(np.argmax(probs))
    clase_argmax = MAPA_INVERSO[clase_idx]

    prob_dict = {
        "Graduate": float(probs[0]),
        "Enrolled": float(probs[1]),
        "Dropout": float(probs[2]),
    }

    riesgo_info = clasificar_nivel_riesgo(prob_dict["Dropout"], umbral)

    # Extraer las 8 variables derivadas generadas por IngenieriaAcademica
    df_ing = pipeline.named_steps["ingenieria"].transform(df_entrada)
    cols_ing = NUEVAS_CONTINUAS + NUEVAS_DISCRETAS + NUEVAS_BINARIAS
    vars_derivadas = {c: float(df_ing.iloc[0][c]) for c in cols_ing}

    base_shap, shap_df, shap_raw_arrays = calcular_shap_individual(df_entrada, artefacto, explainer)
    contrafactuales = simular_contrafactuales(
        df_entrada, pipeline, umbral, prob_dict["Dropout"]
    )

    return {
        "probabilidades": prob_dict,
        "clase_argmax": clase_argmax,
        "umbral_alerta": umbral,
        "margen_umbral_pp": (prob_dict["Dropout"] - umbral) * 100.0,
        "riesgo": riesgo_info,
        "vars_derivadas": vars_derivadas,
        "shap_base_log_odds": base_shap,
        "shap_df": shap_df,
        "shap_raw_arrays": shap_raw_arrays,
        "contrafactuales": contrafactuales,
        "entrada_df": df_entrada.copy(),
    }
