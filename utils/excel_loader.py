from __future__ import annotations

from io import BytesIO
import numbers
import re
from typing import Any
import unicodedata

import pandas as pd

from utils.catalogs import FEATURE_LABELS_ES, PRESETS_ESTUDIANTES
from utils.data_loader import VARS_BINARIAS, VARS_CONTINUAS, VARS_DISCRETAS, VARS_NOMINALES, VARS_ORDINALES

# Límites exactos compatibles con los widgets de app.py para evitar errores de rango
WIDGET_BOUNDS: dict[str, tuple[float, float]] = {
    "Age at enrollment": (17, 75),
    "Admission grade": (90.0, 200.0),
    "Previous qualification (grade)": (90.0, 200.0),
    "Curricular units 1st sem (grade)": (0.0, 20.0),
    "Curricular units 2nd sem (grade)": (0.0, 20.0),
    "Curricular units 1st sem (credited)": (0, 25),
    "Curricular units 1st sem (enrolled)": (0, 30),
    "Curricular units 1st sem (evaluations)": (0, 50),
    "Curricular units 1st sem (approved)": (0, 30),
    "Curricular units 1st sem (without evaluations)": (0, 20),
    "Curricular units 2nd sem (credited)": (0, 25),
    "Curricular units 2nd sem (enrolled)": (0, 30),
    "Curricular units 2nd sem (evaluations)": (0, 50),
    "Curricular units 2nd sem (approved)": (0, 30),
    "Curricular units 2nd sem (without evaluations)": (0, 20),
    "Application order": (0, 9),
    "Unemployment rate": (0.0, 30.0),
    "Inflation rate": (-5.0, 15.0),
    "GDP": (-10.0, 10.0),
}


def normalizar_texto(texto: Any) -> str:
    """Normaliza cadenas eliminando tildes, mayúsculas y espacios redundantes."""
    s = unicodedata.normalize("NFKD", "" if texto is None else str(texto))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip().lower()


def leer_archivo_estudiantes(archivo_o_bytes: Any, nombre_archivo: str) -> pd.DataFrame:
    """Lee un archivo Excel (.xlsx/.xls) o CSV separado por ';' o ',' y limpia encabezados."""
    ext = nombre_archivo.lower().rsplit(".", 1)[-1] if "." in nombre_archivo else ""
    if isinstance(archivo_o_bytes, (bytes, bytearray)):
        fuente = BytesIO(archivo_o_bytes)
    else:
        fuente = archivo_o_bytes

    if ext in {"xlsx", "xls"}:
        df = pd.read_excel(fuente, engine="openpyxl")
    elif ext == "csv":
        raw = fuente.getvalue() if hasattr(fuente, "getvalue") else fuente.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8-sig")
        for enc in ("utf-8-sig", "latin-1"):
            try:
                texto = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("No se pudo decodificar el archivo CSV en UTF-8 o Latin-1.")
        primera_linea = texto.splitlines()[0] if texto.splitlines() else ""
        sep = ";" if primera_linea.count(";") >= primera_linea.count(",") else ","
        df = pd.read_csv(BytesIO(raw), sep=sep, encoding=enc)
    else:
        raise ValueError(f"Formato no soportado: .{ext}. Sube un archivo .xlsx, .xls o .csv.")

    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise ValueError("El archivo cargado no contiene filas con datos de estudiantes.")
    return df


def detectar_etiquetas_estudiantes(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Detecta columnas de nombres y apellidos (o identificador equivalente) y construye
    etiquetas únicas legibles por fila para buscar y seleccionar estudiantes.
    """
    norm_cols = {normalizar_texto(c): c for c in df.columns}

    # 1. Buscar columna única de nombre completo
    candidatos_full = [
        "nombre completo",
        "nombres y apellidos",
        "nombre y apellido",
        "estudiante",
        "alumno",
        "full name",
        "student name",
        "nombre_completo",
    ]
    cols_nombre: list[str] = []
    for cand in candidatos_full:
        if cand in norm_cols:
            cols_nombre = [norm_cols[cand]]
            break

    # 2. Si no hay columna única, buscar par nombres + apellidos
    if not cols_nombre:
        col_nom = next(
            (norm_cols[k] for k in ("nombres", "nombre", "primer nombre", "first name", "first_name") if k in norm_cols),
            None,
        )
        col_ape = next(
            (norm_cols[k] for k in ("apellidos", "apellido", "last name", "last_name") if k in norm_cols),
            None,
        )
        if col_nom and col_ape:
            cols_nombre = [col_nom, col_ape]
        elif col_nom:
            cols_nombre = [col_nom]
        elif col_ape:
            cols_nombre = [col_ape]

    # 3. Buscar posible columna de documento/ID para desambiguar homónimos
    col_id = next(
        (norm_cols[k] for k in ("documento", "id", "codigo", "código", "carne", "identificacion", "cedula") if k in norm_cols),
        None,
    )

    # 4. Fallback si no encontró columnas por nombre explícito: primera columna de texto fuera de las 36 del modelo
    cols_modelo_norm = {
        normalizar_texto(k)
        for k in (VARS_CONTINUAS + VARS_DISCRETAS + VARS_ORDINALES + VARS_BINARIAS + VARS_NOMINALES)
    }
    if not cols_nombre:
        for col in df.columns:
            if normalizar_texto(col) not in cols_modelo_norm and df[col].dtype == object:
                cols_nombre = [col]
                break

    etiquetas: list[str] = []
    vistos: dict[str, int] = {}
    for idx, fila in df.iterrows():
        partes = [
            str(fila[c]).strip()
            for c in cols_nombre
            if pd.notna(fila[c]) and str(fila[c]).strip() not in {"", "nan", "None"}
        ]
        nombre_base = " ".join(partes) if partes else f"Estudiante #{idx + 1}"
        if col_id and col_id not in cols_nombre and pd.notna(fila[col_id]):
            id_txt = str(fila[col_id]).strip()
            if id_txt.endswith(".0"):
                id_txt = id_txt[:-2]
            if id_txt and id_txt not in {"nan", "None"}:
                nombre_base = f"{nombre_base} · ID {id_txt}"

        count = vistos.get(nombre_base, 0) + 1
        vistos[nombre_base] = count
        etiqueta = nombre_base if count == 1 else f"{nombre_base} (Fila {idx + 2})"
        etiquetas.append(etiqueta)

    return cols_nombre, etiquetas


def filtrar_indices_por_nombre(etiquetas: list[str], consulta: str) -> list[int]:
    """Filtra índices cuya etiqueta contiene todas las palabras buscadas (sin tildes ni mayúsculas)."""
    tokens = [t for t in normalizar_texto(consulta).split(" ") if t]
    if not tokens:
        return list(range(len(etiquetas)))
    resultados: list[int] = []
    for idx, etiq in enumerate(etiquetas):
        etiq_norm = normalizar_texto(etiq)
        if all(tok in etiq_norm for tok in tokens):
            resultados.append(idx)
    return resultados


def _parsear_binaria(val: Any) -> int | None:
    if pd.isna(val):
        return None
    if isinstance(val, (bool, numbers.Real)):
        return 1 if float(val) >= 0.5 else 0
    s = normalizar_texto(val)
    if s in {"1", "si", "yes", "true", "verdadero", "diurna", "masculino", "al dia"}:
        return 1
    if s in {"0", "no", "false", "falso", "nocturna", "femenino", "atrasada"}:
        return 0
    match = re.match(r"^\s*([01])\b", s)
    return int(match.group(1)) if match else None


def _parsear_codigo_entero(val: Any) -> int | None:
    if pd.isna(val):
        return None
    if isinstance(val, (bool, numbers.Real)):
        return int(round(float(val)))
    s = str(val).strip()
    match = re.match(r"^\s*(-?\d+)", s)
    if match:
        return int(match.group(1))
    return None


def extraer_valores_fila_excel(
    fila: pd.Series,
    plantilla_base: dict[str, Any],
    columnas_modelo: list[str],
    opciones_nominales: dict[str, list[int]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Extrae las 36 variables esperadas desde una fila de Excel/CSV aceptando nombres originales,
    variantes sin tildes/mayúsculas o etiquetas en español, validando tipos/rangos y completando faltantes.
    """
    mapa_fila_norm = {normalizar_texto(k): k for k in fila.index}
    valores: dict[str, Any] = {}
    cargadas = 0
    completadas: list[str] = []
    advertencias: list[str] = []

    for col in columnas_modelo:
        col_origen = None
        if col in fila.index:
            col_origen = col
        elif normalizar_texto(col) in mapa_fila_norm:
            col_origen = mapa_fila_norm[normalizar_texto(col)]
        else:
            es_label = FEATURE_LABELS_ES.get(col)
            if es_label and normalizar_texto(es_label) in mapa_fila_norm:
                col_origen = mapa_fila_norm[normalizar_texto(es_label)]

        raw_val = fila[col_origen] if col_origen is not None else None
        val_limpio: Any = None

        if raw_val is not None and not pd.isna(raw_val) and str(raw_val).strip() != "":
            if col in VARS_BINARIAS:
                val_limpio = _parsear_binaria(raw_val)
            elif col in VARS_NOMINALES:
                cod = _parsear_codigo_entero(raw_val)
                validos = opciones_nominales.get(col, [])
                if cod is not None and (not validos or cod in validos):
                    val_limpio = cod
                elif cod is not None:
                    advertencias.append(f"`{col}`: código {cod} no reconocido, se usó valor base.")
            elif col in VARS_DISCRETAS or col in VARS_ORDINALES:
                num = _parsear_codigo_entero(raw_val)
                if num is not None:
                    lo, hi = WIDGET_BOUNDS.get(col, (0, 999))
                    val_limpio = int(max(lo, min(hi, num)))
            elif col in VARS_CONTINUAS:
                try:
                    num_f = float(str(raw_val).replace(",", ".").strip())
                    lo, hi = WIDGET_BOUNDS.get(col, (-100.0, 1000.0))
                    val_limpio = float(max(lo, min(hi, num_f)))
                except ValueError:
                    advertencias.append(f"`{col}`: valor '{raw_val}' no numérico, se usó mediana.")

        if val_limpio is None:
            valores[col] = plantilla_base[col]
            completadas.append(col)
        else:
            valores[col] = val_limpio
            cargadas += 1

    resumen = {
        "variables_cargadas": cargadas,
        "total_variables": len(columnas_modelo),
        "variables_completadas": completadas,
        "advertencias": advertencias,
    }
    return valores, resumen


def generar_excel_plantilla(
    plantilla_base: dict[str, Any],
    columnas_modelo: list[str],
) -> bytes:
    """
    Genera una plantilla Excel (.xlsx) lista para descargar con 6 estudiantes de ejemplo
    (Documento, Nombres, Apellidos + las 36 variables predictoras del modelo).
    """
    ejemplos = [
        ("1017245890", "María Fernanda", "Gómez López", "🚨 Caso Crítico", {"Course": 9500, "Gender": 0}),
        ("1020456123", "Carlos Andrés", "Mejía Restrepo", "✅ Graduación Esperada", {"Course": 9119, "Gender": 1}),
        ("1036678901", "Laura Valentina", "Salazar Toro", "⚠️ Rezago / Fronterizo", {"Course": 9238, "Gender": 0}),
        ("1040789234", "Juan Pablo", "Arango Vélez", "🛡️ Becado en Riesgo", {"Course": 9147, "Gender": 1}),
        ("1001890345", "Sofía", "Cardona Ospina", "📊 Base Poblacional", {"Course": 9773, "Gender": 0}),
        (
            "1037901456",
            "Mateo",
            "Betancur Jiménez",
            "🚨 Caso Crítico",
            {
                "Course": 9991,
                "Gender": 1,
                "Tuition fees up to date": 1,
                "Debtor": 0,
                "Curricular units 2nd sem (approved)": 2,
                "Curricular units 2nd sem (grade)": 10.4,
            },
        ),
    ]

    filas = []
    for doc, nombres, apellidos, preset_key, extras in ejemplos:
        fila: dict[str, Any] = {
            "Documento": doc,
            "Nombres": nombres,
            "Apellidos": apellidos,
        }
        overrides = PRESETS_ESTUDIANTES.get(preset_key, {}).get("overrides", {})
        for col in columnas_modelo:
            fila[col] = extras.get(col, overrides.get(col, plantilla_base[col]))
        filas.append(fila)

    df_plantilla = pd.DataFrame(filas, columns=["Documento", "Nombres", "Apellidos"] + columnas_modelo)
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_plantilla.to_excel(writer, index=False, sheet_name="Estudiantes")
    return buffer.getvalue()
