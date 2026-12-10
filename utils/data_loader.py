from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "data_Curso_IA_Estudiantes.csv"

# Variables numéricas continuas (7)
VARS_CONTINUAS = [
    "Previous qualification (grade)",
    "Admission grade",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

# Variables numéricas discretas (11)
VARS_DISCRETAS = [
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (without evaluations)",
]

# Variables ordinales (1)
VARS_ORDINALES = [
    "Application order",
]

# Variables binarias (8)
VARS_BINARIAS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

# Variables categóricas nominales (9)
VARS_NOMINALES = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

TODAS_VARS = (
    VARS_CONTINUAS + VARS_DISCRETAS + VARS_ORDINALES + VARS_BINARIAS + VARS_NOMINALES
)

VARS_NUMERICAS_ORIGINALES = VARS_CONTINUAS + VARS_DISCRETAS + VARS_ORDINALES

# Variables creadas por Ingeniería de Características (8)
NUEVAS_CONTINUAS = [
    "tasa_aprobacion_1sem",
    "tasa_aprobacion_2sem",
    "delta_tasa_aprobacion",
    "delta_nota_semestral",
]

NUEVAS_DISCRETAS = [
    "delta_materias_aprobadas",
    "total_aprobadas_anio",
    "total_sin_evaluar_anio",
]

NUEVAS_BINARIAS = [
    "alerta_financiera",
]

VARS_CREADAS = set(NUEVAS_CONTINUAS + NUEVAS_DISCRETAS + NUEVAS_BINARIAS)

# Listas finales de columnas para el ColumnTransformer
COLS_NUMERICAS_ESCALAR = (
    VARS_CONTINUAS + VARS_DISCRETAS + VARS_ORDINALES + NUEVAS_CONTINUAS + NUEVAS_DISCRETAS
)
COLS_BINARIAS_PASS = VARS_BINARIAS + NUEVAS_BINARIAS
COLS_NOMINALES_OHE = VARS_NOMINALES

# Codificación de la variable objetivo
MAPA_TARGET = {"Graduate": 0, "Enrolled": 1, "Dropout": 2}
MAPA_INVERSO = {0: "Graduate", 1: "Enrolled", 2: "Dropout"}
MAPA_CLASES_ES = {
    "Graduate": "Graduación (Graduate)",
    "Enrolled": "Rezago / Matriculado (Enrolled)",
    "Dropout": "Deserción (Dropout)",
}

ORDEN_TARGET = ["Dropout", "Enrolled", "Graduate"]
COLORES_TARGET = {
    "Dropout": "#d9534f",
    "Enrolled": "#f0ad4e",
    "Graduate": "#5cb85c",
}


def cargar_dataset(
    ruta_csv: str | Path | None = None,
    cast_nominales: bool = True,
) -> pd.DataFrame:
    """
    Carga el dataset separado por ';' con codificación utf-8-sig,
    limpia espacios/tabuladores en nombres de columnas (ej. Daytime/evening attendance\\t)
    y verifica integridad de las 36 variables predictoras.
    """
    path = Path(ruta_csv) if ruta_csv is not None else DEFAULT_CSV_PATH
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo del dataset en: {path}")

    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [col.strip() for col in df.columns]
    df["Target"] = df["Target"].astype(str).str.strip()

    assert len(TODAS_VARS) == 36 and len(set(TODAS_VARS)) == 36
    faltantes = [c for c in TODAS_VARS + ["Target"] if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas esperadas en el dataset: {faltantes}")

    for col in VARS_NOMINALES:
        df[col] = df[col].astype(int)
        if cast_nominales:
            df[col] = df[col].astype("category")

    return df


def obtener_split_notebook(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Replica exactamente la partición estratificada 80/20 del notebook (random_state=42).
    """
    X = df.drop(columns=["Target"])
    y = df["Target"].map(MAPA_TARGET).astype(int)
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def obtener_plantilla_base(X_train: pd.DataFrame) -> dict[str, Any]:
    """
    Construye un diccionario con valores modales (nominales/binarias) y medianos (numéricas)
    de X_train, idéntico a la plantilla base poblacional de la Celda 35 del notebook.
    """
    plantilla: dict[str, Any] = {}
    for col in X_train.columns:
        if col in VARS_NOMINALES or col in VARS_BINARIAS or str(X_train[col].dtype) == "category":
            plantilla[col] = int(X_train[col].mode()[0])
        elif col in VARS_DISCRETAS or col in VARS_ORDINALES:
            plantilla[col] = int(round(float(X_train[col].median())))
        else:
            plantilla[col] = float(X_train[col].median())
    return plantilla
