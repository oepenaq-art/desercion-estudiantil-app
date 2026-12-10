from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.catalogs import NOMINAL_CATALOGS, PRESETS_ESTUDIANTES
from utils.data_loader import VARS_DISCRETAS, VARS_NOMINALES, VARS_ORDINALES, cargar_dataset
from utils.eda_views import (
    calcular_correlaciones_pearson_eda,
    calcular_datos_riesgo_2sem,
    calcular_heatmaps_paso3,
    calcular_tablas_paso1,
)
from utils.excel_loader import (
    detectar_etiquetas_estudiantes,
    extraer_valores_fila_excel,
    filtrar_indices_por_nombre,
    generar_excel_plantilla,
    leer_archivo_estudiantes,
)
from utils.welcome_view import WATERCOLOR_PATH, _construir_css_portada_fullscreen
from utils.gemini_agent import (
    construir_contexto_sistema,
    generar_resumen_deterministico,
    resolver_api_key,
    serializar_contexto_prediccion,
)
from utils.model_service import (
    cargar_artefactos_modelo,
    construir_dataframe_entrada,
    evaluar_estudiante,
    obtener_explainer,
)


def main() -> None:
    print("1. Verificando carga del dataset y limpieza de columnas...")
    df = cargar_dataset(cast_nominales=False)
    assert df.shape == (4424, 37), f"Forma inesperada: {df.shape}"
    assert int(df.isnull().sum().sum()) == 0
    assert int(df.duplicated().sum()) == 0
    assert "Daytime/evening attendance" in df.columns
    assert "Daytime/evening attendance\t" not in df.columns

    # Verificar rangos numéricos frente a widgets del formulario
    assert df["Age at enrollment"].max() <= 75, f"Age max={df['Age at enrollment'].max()}"
    for col in VARS_DISCRETAS + VARS_ORDINALES:
        if col != "Age at enrollment":
            assert df[col].min() >= 0

    print("2. Verificando cobertura 100% de catálogos nominales...")
    for col, mapa in NOMINAL_CATALOGS.items():
        codigos_csv = {int(x) for x in df[col].unique()}
        faltantes = codigos_csv - set(mapa.keys())
        assert not faltantes, f"Faltan códigos en {col}: {faltantes}"

    print("3. Verificando cálculos y hallazgos clave del EDA del notebook...")
    tablas = calcular_tablas_paso1(df)
    assert len(tablas["continuas"]) == 7
    assert len(tablas["discretas"]) == 12
    assert len(tablas["binarias"]) == 8
    assert len(tablas["nominales"]) == 9

    tasa_mora = (df.loc[df["Tuition fees up to date"] == 0, "Target"] == "Dropout").mean()
    assert abs(tasa_mora - 0.8655) < 0.01, f"Tasa mora inesperada: {tasa_mora}"

    riesgo_2sem = calcular_datos_riesgo_2sem(df)
    assert abs(riesgo_2sem.loc[0, "pct_dropout"] - 83.6) < 0.2

    pearson = calcular_correlaciones_pearson_eda(df)
    assert len(pearson) == 19

    corr_sp, tabla_tasa, tabla_n = calcular_heatmaps_paso3(df)
    assert corr_sp.shape == (16, 16)
    assert abs(corr_sp.loc["Dropout (1=Sí)", "Tasa aprob. 2do sem"] - (-0.62)) < 0.02
    assert abs(tabla_tasa.loc["1. Matrícula atrasada", "0 materias"] - 97.0) < 0.2
    assert int(tabla_n.loc["4. Becado (al día)", "6+ materias"]) == 641

    print("4. Verificando artefactos ML, métricas Test, presets, SHAP y contrafactuales...")
    artefacto, evaluacion, benchmarks = cargar_artefactos_modelo()
    assert artefacto["n_features_transformadas"] == 115
    assert abs(artefacto["umbral_alerta_dropout"] - 0.24) < 1e-6
    assert abs(evaluacion["metricas_test"]["pr_auc_test"] - 0.9068) < 0.01
    assert len(benchmarks["paso4_cv_baseline"]) == 6
    assert len(benchmarks["paso5_tuning"]) == 3

    explainer = obtener_explainer(artefacto["pipeline"])
    for nombre_preset, info in PRESETS_ESTUDIANTES.items():
        df_in = construir_dataframe_entrada(
            info["overrides"],
            artefacto["plantilla_base"],
            artefacto["columnas_entrada"],
        )
        res = evaluar_estudiante(df_in, artefacto, explainer)
        suma_p = sum(res["probabilidades"].values())
        assert abs(suma_p - 1.0) < 1e-6, f"Suma probs != 1 en {nombre_preset}: {suma_p}"
        assert len(res["shap_df"]) == 115
        assert not res["shap_df"]["SHAP_Value"].isna().any()
        assert len(res["contrafactuales"]) >= 1

        if "Crítico" in nombre_preset:
            assert res["probabilidades"]["Dropout"] > 0.99
            assert res["riesgo"]["es_alerta"] is True

        ctx = serializar_contexto_prediccion(res, perfil_nombre=nombre_preset)
        resumen = generar_resumen_deterministico(ctx)
        assert "Dropout" in resumen

    print("5. Verificando render SHAP global (matplotlib summary_plot)...")
    sg = evaluacion["shap_global"]
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    plt.sca(ax)
    shap.summary_plot(sg["shap_dropout"], sg["X_shap_df"], max_display=15, show=False, plot_size=None)
    assert len(fig.axes) >= 2
    plt.close(fig)

    print("6. Verificando módulo Gemini Agent (sin exponer clave)...")
    sys_ctx = construir_contexto_sistema(evaluacion["metricas_test"])
    assert "HistGradientBoosting" in sys_ctx
    assert "Guía de Estudio e Informe" in sys_ctx
    assert "DOCUMENTO GUÍA E INFORME EXPLICATIVO" in sys_ctx
    key, source = resolver_api_key("")
    # En este entorno no debe existir clave configurada por defecto
    assert key is None or isinstance(key, str)

    print("7. Verificando acuarela EIA, pantalla de inicio full-screen y flujo Excel con búsqueda por nombre...")
    assert WATERCOLOR_PATH.exists(), f"Falta imagen acuarela en {WATERCOLOR_PATH}"
    assert WATERCOLOR_PATH.stat().st_size < 500_000
    with Image.open(WATERCOLOR_PATH) as im:
        assert im.width >= 1000 and im.height >= 500
    css_portada = _construir_css_portada_fullscreen("ZmFrZQ==")
    assert "gentleCampusDrift" in css_portada
    assert "data:image/jpeg;base64,ZmFrZQ==" in css_portada

    xls_bytes = generar_excel_plantilla(artefacto["plantilla_base"], artefacto["columnas_entrada"])
    df_xls = leer_archivo_estudiantes(xls_bytes, "plantilla_estudiantes_EIA.xlsx")
    assert len(df_xls) == 6
    cols_nom, etiquetas = detectar_etiquetas_estudiantes(df_xls)
    assert cols_nom == ["Nombres", "Apellidos"]
    idx_maria = filtrar_indices_por_nombre(etiquetas, "maria gomez")
    assert len(idx_maria) == 1 and "María Fernanda" in etiquetas[idx_maria[0]]

    opciones_nom = {col: sorted([int(x) for x in df[col].unique()]) for col in VARS_NOMINALES}
    vals_xls, res_xls = extraer_valores_fila_excel(
        df_xls.iloc[idx_maria[0]],
        artefacto["plantilla_base"],
        artefacto["columnas_entrada"],
        opciones_nom,
    )
    assert res_xls["variables_cargadas"] == 36
    df_xls_in = construir_dataframe_entrada(vals_xls, artefacto["plantilla_base"], artefacto["columnas_entrada"])
    eval_xls = evaluar_estudiante(df_xls_in, artefacto, explainer)
    assert eval_xls["probabilidades"]["Dropout"] > 0.90
    ctx_xls = serializar_contexto_prediccion(eval_xls, perfil_nombre=f"📥 Excel: {etiquetas[idx_maria[0]]}")
    assert "María Fernanda" in ctx_xls["origen_perfil"]

    # Verificar render oficial de shap.plots.waterfall estilo notebook
    arr = eval_xls["shap_raw_arrays"]
    exp_wf = shap.Explanation(
        values=arr["values"],
        base_values=arr["base_value"],
        data=arr["data_real"],
        feature_names=arr["feature_names_es"],
    )
    plt.close("all")
    fig_wf = plt.figure(figsize=(10.5, 5.8))
    shap.plots.waterfall(exp_wf, max_display=10, show=False)
    fig_wf = plt.gcf()
    assert len(fig_wf.axes) >= 1
    plt.close(fig_wf)

    print("✅ TODAS LAS PRUEBAS DE VERIFICACIÓN PASARON CORRECTAMENTE.")


if __name__ == "__main__":
    main()
