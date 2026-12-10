from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from transformadores import IngenieriaAcademica
from utils.data_loader import (
    COLS_BINARIAS_PASS,
    COLS_NOMINALES_OHE,
    COLS_NUMERICAS_ESCALAR,
    MAPA_INVERSO,
    PROJECT_ROOT,
    VARS_CREADAS,
    cargar_dataset,
    obtener_plantilla_base,
    obtener_split_notebook,
)

MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_ARTIFACT_PATH = MODELS_DIR / "pipeline_desercion_estudiantes.joblib"
EVAL_ARTIFACT_PATH = MODELS_DIR / "evaluation_artifacts.joblib"
BENCHMARKS_JSON_PATH = MODELS_DIR / "notebook_benchmarks.json"

# Hiperparámetros ganadores del Paso 5 (Celda 28 del notebook)
WINNING_PARAMS: dict[str, Any] = {
    "max_iter": 250,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 0.5,
    "class_weight": {0: 1.0, 1: 1.5, 2: 3.0},
    "random_state": 42,
}

# Tablas exactas registradas en las Celdas 24 y 28 del notebook para trazabilidad
NOTEBOOK_BENCHMARKS = {
    "paso4_cv_baseline": [
        {
            "Modelo": "Extra Trees",
            "F2_Dropout": 0.7789,
            "PR_AUC_Dropout": 0.8779,
            "Recall_Dropout": 0.7678,
            "Precision_Dropout": 0.8267,
            "F1_Macro (3 clases)": 0.7005,
            "ROC_AUC_OVR": 0.8917,
            "Accuracy": 0.7790,
        },
        {
            "Modelo": "XGBoost",
            "F2_Dropout": 0.7781,
            "PR_AUC_Dropout": 0.8838,
            "Recall_Dropout": 0.7696,
            "Precision_Dropout": 0.8140,
            "F1_Macro (3 clases)": 0.7052,
            "ROC_AUC_OVR": 0.8946,
            "Accuracy": 0.7779,
        },
        {
            "Modelo": "Random Forest",
            "F2_Dropout": 0.7748,
            "PR_AUC_Dropout": 0.8726,
            "Recall_Dropout": 0.7652,
            "Precision_Dropout": 0.8161,
            "F1_Macro (3 clases)": 0.6973,
            "ROC_AUC_OVR": 0.8904,
            "Accuracy": 0.7756,
        },
        {
            "Modelo": "HistGradientBoosting",
            "F2_Dropout": 0.7579,
            "PR_AUC_Dropout": 0.8752,
            "Recall_Dropout": 0.7449,
            "Precision_Dropout": 0.8144,
            "F1_Macro (3 clases)": 0.7043,
            "ROC_AUC_OVR": 0.8859,
            "Accuracy": 0.7649,
        },
        {
            "Modelo": "LightGBM",
            "F2_Dropout": 0.7568,
            "PR_AUC_Dropout": 0.8769,
            "Recall_Dropout": 0.7441,
            "Precision_Dropout": 0.8127,
            "F1_Macro (3 clases)": 0.7048,
            "ROC_AUC_OVR": 0.8883,
            "Accuracy": 0.7660,
        },
        {
            "Modelo": "Regresión Logística (L2)",
            "F2_Dropout": 0.7348,
            "PR_AUC_Dropout": 0.8743,
            "Recall_Dropout": 0.7159,
            "Precision_Dropout": 0.8214,
            "F1_Macro (3 clases)": 0.7061,
            "ROC_AUC_OVR": 0.8836,
            "Accuracy": 0.7465,
        },
    ],
    "paso5_tuning": [
        {
            "Modelo": "HistGradientBoosting (Tuned)",
            "PR_AUC_CV": 0.8790,
            "F2_CV (umbral ópt.)": 0.8177,
            "Umbral_CV": 0.24,
            "PR_AUC_Test": 0.9068,
            "F2_Test (umbral ópt.)": 0.8399,
            "Recall_Test": 0.9049,
            "Precision_Test": 0.6523,
        },
        {
            "Modelo": "Extra Trees (Tuned)",
            "PR_AUC_CV": 0.8763,
            "F2_CV (umbral ópt.)": 0.8355,
            "Umbral_CV": 0.32,
            "PR_AUC_Test": 0.8952,
            "F2_Test (umbral ópt.)": 0.8475,
            "Recall_Test": 0.9120,
            "Precision_Test": 0.6607,
        },
        {
            "Modelo": "Random Forest (Tuned)",
            "PR_AUC_CV": 0.8711,
            "F2_CV (umbral ópt.)": 0.8272,
            "Umbral_CV": 0.31,
            "PR_AUC_Test": 0.8967,
            "F2_Test (umbral ópt.)": 0.8475,
            "Recall_Test": 0.9120,
            "Precision_Test": 0.6607,
        },
    ],
}


def f2_clase_dropout(y_true, y_pred) -> float:
    y_true_bin = (np.asarray(y_true) == 2).astype(int)
    y_pred_bin = (np.asarray(y_pred) == 2).astype(int)
    return float(fbeta_score(y_true_bin, y_pred_bin, beta=2, zero_division=0))


def construir_preprocesador() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), COLS_NUMERICAS_ESCALAR),
            ("bin", "passthrough", COLS_BINARIAS_PASS),
            (
                "nom",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=0.01,
                    sparse_output=False,
                ),
                COLS_NOMINALES_OHE,
            ),
        ],
        remainder="drop",
    )


def construir_pipeline_ganador() -> Pipeline:
    return Pipeline(
        steps=[
            ("ingenieria", IngenieriaAcademica()),
            ("preprocesamiento", construir_preprocesador()),
            ("modelo", HistGradientBoostingClassifier(**WINNING_PARAMS)),
        ]
    )


def entrenar_y_guardar_todo(verbose: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Entrena el pipeline ganador HistGradientBoosting (Tuned) replicando exactamente
    el notebook, calibra el umbral óptimo F2 sobre CV 5-fold OOF y guarda artefactos
    de producción y evaluación.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = cargar_dataset(cast_nominales=False)
    X_train, X_test, y_train, y_test = obtener_split_notebook(df)
    plantilla_base = obtener_plantilla_base(X_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe_ganador = construir_pipeline_ganador()

    # Calibración de umbral F2 únicamente sobre predicciones fuera de pliegue (OOF)
    oof_probs = cross_val_predict(
        pipe_ganador, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )
    y_train_dropout = (y_train == 2).astype(int)
    rango_umbrales = np.arange(0.15, 0.65, 0.01)
    f2_curva_cv = [
        fbeta_score(y_train_dropout, (oof_probs[:, 2] >= u).astype(int), beta=2)
        for u in rango_umbrales
    ]
    umbral_cv = round(float(rango_umbrales[int(np.argmax(f2_curva_cv))]), 2)
    pr_auc_cv = float(average_precision_score(y_train_dropout, oof_probs[:, 2]))
    f2_max_cv = float(max(f2_curva_cv))

    # Ajuste final en todo X_train
    pipe_ganador.fit(X_train, y_train)
    nombres_features_raw = list(
        pipe_ganador.named_steps["preprocesamiento"].get_feature_names_out()
    )
    nombres_features_limpios = [n.split("__", 1)[1] for n in nombres_features_raw]

    # Evaluación en X_test (885 estudiantes)
    y_pred_test = pipe_ganador.predict(X_test)
    y_prob_test = pipe_ganador.predict_proba(X_test)
    y_test_drop = (y_test == 2).astype(int)
    prob_dropout_test = y_prob_test[:, 2]
    y_pred_alerta = (prob_dropout_test >= umbral_cv).astype(int)

    reporte_multi = classification_report(
        y_test,
        y_pred_test,
        target_names=["Graduate (0)", "Enrolled (1)", "Dropout (2)"],
        output_dict=True,
    )
    prec_c, rec_c, f2_c, sup_c = precision_recall_fscore_support(
        y_test, y_pred_test, beta=2
    )
    tabla_f2_clases = pd.DataFrame(
        {
            "Clase": ["Graduate (0)", "Enrolled (1)", "Dropout (2)"],
            "Precision": np.round(prec_c, 4),
            "Recall": np.round(rec_c, 4),
            "F2-Score (beta=2)": np.round(f2_c, 4),
            "Support": sup_c.astype(int),
        }
    )

    pr_auc_test = float(average_precision_score(y_test_drop, prob_dropout_test))
    roc_auc_ovr = float(roc_auc_score(y_test, y_prob_test, multi_class="ovr"))
    acc_test = float(accuracy_score(y_test, y_pred_test))
    f1_macro_test = float(f1_score(y_test, y_pred_test, average="macro"))

    recall_alerta = float(recall_score(y_test_drop, y_pred_alerta))
    precision_alerta = float(precision_score(y_test_drop, y_pred_alerta))
    f2_alerta = float(fbeta_score(y_test_drop, y_pred_alerta, beta=2))
    pct_alertas = float(y_pred_alerta.mean() * 100)

    cm_multi = confusion_matrix(y_test, y_pred_test)
    cm_multi_pct = confusion_matrix(y_test, y_pred_test, normalize="true") * 100
    cm_bin = confusion_matrix(y_test_drop, y_pred_alerta)
    cm_bin_pct = confusion_matrix(y_test_drop, y_pred_alerta, normalize="true") * 100

    prec_curve, rec_curve, _ = precision_recall_curve(y_test_drop, prob_dropout_test)

    # Barrido completo de umbrales en Test Set (para simulador interactivo en la app)
    barrido_umbrales = []
    for u in np.round(np.arange(0.15, 0.61, 0.01), 2):
        pred_u = (prob_dropout_test >= u).astype(int)
        barrido_umbrales.append(
            {
                "umbral": float(u),
                "recall": float(recall_score(y_test_drop, pred_u)),
                "precision": float(precision_score(y_test_drop, pred_u, zero_division=0)),
                "f2": float(fbeta_score(y_test_drop, pred_u, beta=2, zero_division=0)),
                "alertas_pct": float(pred_u.mean() * 100),
                "cm": confusion_matrix(y_test_drop, pred_u),
            }
        )

    # Importancia por permutación sobre F2_Dropout en X_test
    X_test_proc = pipe_ganador[:-1].transform(X_test)
    scorer_f2 = make_scorer(f2_clase_dropout)
    perm_res = permutation_importance(
        pipe_ganador.named_steps["modelo"],
        X_test_proc,
        y_test,
        scoring=scorer_f2,
        n_repeats=15,
        random_state=42,
        n_jobs=1,
    )
    df_importancia = (
        pd.DataFrame(
            {
                "Variable": nombres_features_limpios,
                "Importancia_Media": perm_res.importances_mean,
                "Desv_Std": perm_res.importances_std,
                "Es_Creada": [v in VARS_CREADAS for v in nombres_features_limpios],
            }
        )
        .sort_values("Importancia_Media", ascending=False)
        .reset_index(drop=True)
    )

    # SHAP global sobre muestra representativa de X_test (250 estudiantes)
    X_test_muestra = X_test.iloc[:250].copy()
    X_test_muestra_proc = pipe_ganador[:-1].transform(X_test_muestra)
    X_shap_df = pd.DataFrame(X_test_muestra_proc, columns=nombres_features_limpios)
    explainer = shap.TreeExplainer(pipe_ganador.named_steps["modelo"])
    shap_values = explainer.shap_values(X_shap_df)
    if isinstance(shap_values, list):
        shap_dropout = np.asarray(shap_values[2])
        valor_base_dropout = float(explainer.expected_value[2])
    else:
        shap_dropout = np.asarray(shap_values[:, :, 2])
        valor_base_dropout = float(explainer.expected_value[2])

    artefacto_produccion: dict[str, Any] = {
        "pipeline": pipe_ganador,
        "modelo_nombre": "HistGradientBoosting (Tuned)",
        "umbral_alerta_dropout": umbral_cv,
        "mapa_clases": MAPA_INVERSO,
        "columnas_entrada": list(X_train.columns),
        "plantilla_base": plantilla_base,
        "nombres_features": nombres_features_limpios,
        "hiperparametros": WINNING_PARAMS,
        "sklearn_version": sklearn.__version__,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features_transformadas": int(len(nombres_features_limpios)),
    }

    artefactos_evaluacion: dict[str, Any] = {
        "metricas_cv": {
            "pr_auc_cv": pr_auc_cv,
            "f2_cv_optimo": f2_max_cv,
            "umbral_cv": umbral_cv,
        },
        "metricas_test": {
            "pr_auc_test": pr_auc_test,
            "roc_auc_ovr": roc_auc_ovr,
            "accuracy_argmax": acc_test,
            "f1_macro_argmax": f1_macro_test,
            "recall_umbral": recall_alerta,
            "precision_umbral": precision_alerta,
            "f2_umbral": f2_alerta,
            "pct_alertas_umbral": pct_alertas,
            "prevalencia_dropout_test": float(y_test_drop.mean()),
            "n_test": int(len(y_test)),
            "n_dropout_test": int(y_test_drop.sum()),
        },
        "reporte_multiclase": reporte_multi,
        "tabla_f2_clases": tabla_f2_clases,
        "cm_multi": cm_multi,
        "cm_multi_pct": cm_multi_pct,
        "cm_bin": cm_bin,
        "cm_bin_pct": cm_bin_pct,
        "pr_curve": {
            "precision": prec_curve,
            "recall": rec_curve,
        },
        "y_test_drop": y_test_drop.to_numpy(),
        "prob_dropout_test": prob_dropout_test,
        "barrido_umbrales": barrido_umbrales,
        "importancia_permutacion": df_importancia,
        "shap_global": {
            "shap_dropout": shap_dropout,
            "valor_base_dropout": valor_base_dropout,
            "X_shap_df": X_shap_df,
        },
    }

    joblib.dump(artefacto_produccion, PIPELINE_ARTIFACT_PATH)
    joblib.dump(artefactos_evaluacion, EVAL_ARTIFACT_PATH)
    BENCHMARKS_JSON_PATH.write_text(
        json.dumps(NOTEBOOK_BENCHMARKS, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if verbose:
        print(f"X_train transformado: ({len(X_train)}, {len(nombres_features_limpios)})")
        print(f"X_test transformado:  ({len(X_test)}, {len(nombres_features_limpios)})")
        print(f"Umbral calibrado CV (F2): {umbral_cv:.2f} | F2_CV = {f2_max_cv:.4f} | PR_AUC_CV = {pr_auc_cv:.4f}")
        print(
            f"Test Set -> PR_AUC_Test = {pr_auc_test:.4f} | Recall(@{umbral_cv:.2f}) = {recall_alerta:.4f} | "
            f"Precision = {precision_alerta:.4f} | F2 = {f2_alerta:.4f}"
        )

        # Validación con el estudiante simulado de la Celda 35
        est_sim = pd.DataFrame([plantilla_base])[list(X_train.columns)]
        est_sim["Age at enrollment"] = 24
        est_sim["Daytime/evening attendance"] = 0
        est_sim["Tuition fees up to date"] = 0
        est_sim["Debtor"] = 1
        est_sim["Scholarship holder"] = 0
        est_sim["Curricular units 1st sem (enrolled)"] = 6
        est_sim["Curricular units 1st sem (approved)"] = 3
        est_sim["Curricular units 1st sem (grade)"] = 11.2
        est_sim["Curricular units 2nd sem (enrolled)"] = 6
        est_sim["Curricular units 2nd sem (approved)"] = 1
        est_sim["Curricular units 2nd sem (grade)"] = 9.5

        probs = pipe_ganador.predict_proba(est_sim)[0]
        print(
            f"Simulación Celda 35 -> Graduate={probs[0]*100:.2f}%, Enrolled={probs[1]*100:.2f}%, "
            f"Dropout={probs[2]*100:.2f}%"
        )

    return artefacto_produccion, artefactos_evaluacion


if __name__ == "__main__":
    entrenar_y_guardar_todo(verbose=True)
