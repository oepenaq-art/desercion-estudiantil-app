from __future__ import annotations

from typing import Any

# ==============================================================================
# CATÁLOGOS OFICIALES UCI (Dataset #697) TRADUCIDOS AL ESPAÑOL
# ==============================================================================

MARITAL_STATUS_MAP: dict[int, str] = {
    1: "Soltero/a",
    2: "Casado/a",
    3: "Viudo/a",
    4: "Divorciado/a",
    5: "Unión de hecho",
    6: "Separado/a legalmente",
}

APPLICATION_MODE_MAP: dict[int, str] = {
    1: "1.ª fase - contingente general",
    2: "Ordenanza n.º 612/93",
    5: "1.ª fase - contingente especial (Islas Azores)",
    7: "Titulares de otros cursos superiores",
    10: "Ordenanza n.º 854-B/99",
    15: "Estudiante internacional (grado)",
    16: "1.ª fase - contingente especial (Isla de Madeira)",
    17: "2.ª fase - contingente general",
    18: "3.ª fase - contingente general",
    26: "Ordenanza n.º 533-A/99, ítem b2 (Otro plan)",
    27: "Ordenanza n.º 533-A/99, ítem b3 (Otra institución)",
    39: "Mayores de 23 años",
    42: "Traslado de institución",
    43: "Cambio de carrera",
    44: "Titulares de diploma de especialización tecnológica",
    51: "Cambio de institución / carrera",
    53: "Titulares de diploma técnico superior profesional",
    57: "Cambio de institución / carrera (Internacional)",
}

COURSE_MAP: dict[int, str] = {
    33: "Tecnologías de Producción de Biocombustibles",
    171: "Animación y Diseño Multimedia",
    8014: "Trabajo Social (jornada nocturna)",
    9003: "Agronomía",
    9070: "Diseño de Comunicación",
    9085: "Enfermería Veterinaria",
    9119: "Ingeniería Informática",
    9130: "Equinicultura",
    9147: "Administración y Gestión",
    9238: "Trabajo Social",
    9254: "Turismo",
    9500: "Enfermería",
    9556: "Higiene Oral",
    9670: "Gestión de Publicidad y Marketing",
    9773: "Periodismo y Comunicación",
    9853: "Educación Básica",
    9991: "Administración y Gestión (jornada nocturna)",
}

NATIONALITY_MAP: dict[int, str] = {
    1: "Portuguesa",
    2: "Alemana",
    6: "Española",
    11: "Italiana",
    13: "Neerlandesa",
    14: "Británica",
    17: "Lituana",
    21: "Angoleña",
    22: "Caboverdiana",
    24: "Guineana",
    25: "Mozambiqueña",
    26: "Santotomense",
    32: "Turca",
    41: "Brasileña",
    62: "Rumana",
    100: "Moldava",
    101: "Mexicana",
    103: "Ucraniana",
    105: "Rusa",
    108: "Cubana",
    109: "Colombiana",
}

PREVIOUS_QUALIFICATION_MAP: dict[int, str] = {
    1: "Educación Secundaria - 12.º año o equiv.",
    2: "Educación Superior - Bachillerato",
    3: "Educación Superior - Grado / Licenciatura",
    4: "Educación Superior - Maestría",
    5: "Educación Superior - Doctorado",
    6: "Asistencia a Educación Superior (sin título)",
    9: "12.º año de escolaridad - no completado",
    10: "11.º año de escolaridad - no completado",
    12: "Otro - 11.º año de escolaridad",
    14: "10.º año de escolaridad",
    15: "10.º año de escolaridad - no completado",
    19: "Educación Básica 3.er Ciclo (9.º–11.º año) o equiv.",
    38: "Educación Básica 2.º Ciclo (6.º–8.º año) o equiv.",
    39: "Curso de especialización tecnológica",
    40: "Educación Superior - Grado (1.er ciclo)",
    42: "Curso técnico superior profesional",
    43: "Educación Superior - Maestría (2.º ciclo)",
}

PARENTS_QUALIFICATION_MAP: dict[int, str] = {
    1: "Educación Secundaria - 12.º año o equiv.",
    2: "Educación Superior - Bachillerato",
    3: "Educación Superior - Grado / Licenciatura",
    4: "Educación Superior - Maestría",
    5: "Educación Superior - Doctorado",
    6: "Asistencia a Educación Superior",
    9: "12.º año - no completado",
    10: "11.º año - no completado",
    11: "7.º año (sistema antiguo)",
    12: "Otro - 11.º año de escolaridad",
    13: "2.º año curso complementario de secundaria",
    14: "10.º año de escolaridad",
    15: "10.º año - no completado",
    18: "Curso general de comercio",
    19: "Educación Básica 3.er Ciclo (9.º–11.º año) o equiv.",
    20: "Curso complementario de secundaria",
    22: "Curso técnico-profesional",
    25: "Curso complementario de secundaria - no concluido",
    26: "7.º año de escolaridad",
    27: "2.º ciclo del curso general de secundaria",
    29: "9.º año - no completado",
    30: "8.º año de escolaridad",
    31: "Curso general de administración y comercio",
    33: "Curso supletorio de contabilidad y administración",
    34: "Desconocido",
    35: "No sabe leer ni escribir",
    36: "Sabe leer sin tener 4.º año de escolaridad",
    37: "Educación Básica 1.er Ciclo (4.º/5.º año) o equiv.",
    38: "Educación Básica 2.º Ciclo (6.º–8.º año) o equiv.",
    39: "Curso de especialización tecnológica",
    40: "Educación Superior - Grado (1.er ciclo)",
    41: "Curso de estudios superiores especializados",
    42: "Curso técnico superior profesional",
    43: "Educación Superior - Maestría (2.º ciclo)",
    44: "Educación Superior - Doctorado (3.er ciclo)",
}

OCCUPATION_MAP: dict[int, str] = {
    0: "Estudiante",
    1: "Directivos y representantes del poder legislativo/ejecutivo",
    2: "Especialistas en actividades intelectuales y científicas",
    3: "Técnicos y profesionales de nivel intermedio",
    4: "Personal administrativo",
    5: "Trabajadores de servicios personales, seguridad y vendedores",
    6: "Agricultores y trabajadores calificados agropecuarios/pesqueros",
    7: "Trabajadores calificados de la industria, construcción y artesanos",
    8: "Operadores de instalaciones, máquinas y ensambladores",
    9: "Trabajadores no calificados",
    10: "Profesiones de las Fuerzas Armadas",
    90: "Otra situación",
    99: "En blanco / No especificado",
    101: "Oficiales de las Fuerzas Armadas",
    102: "Sargentos de las Fuerzas Armadas",
    103: "Otro personal de las Fuerzas Armadas",
    112: "Directores de servicios administrativos y comerciales",
    114: "Directores de hotelería, restauración, comercio y servicios",
    121: "Especialistas en ciencias físicas, matemáticas e ingeniería",
    122: "Profesionales de la salud",
    123: "Docentes y profesores",
    124: "Especialistas en finanzas, contabilidad y administración",
    125: "Especialistas en tecnologías de la información (TIC)",
    131: "Técnicos intermedios de ciencias e ingeniería",
    132: "Técnicos y profesionales intermedios de la salud",
    134: "Técnicos intermedios de servicios jurídicos, sociales y culturales",
    135: "Técnicos en tecnologías de la información y comunicaciones",
    141: "Oficinistas, secretarios y operadores de datos",
    143: "Operadores de datos, contabilidad, finanzas y registro",
    144: "Otro personal de apoyo administrativo",
    151: "Trabajadores de servicios personales",
    152: "Vendedores y dependientes de comercio",
    153: "Trabajadores de cuidados personales y similares",
    154: "Personal de servicios de protección y seguridad",
    161: "Agricultores y trabajadores agropecuarios orientados al mercado",
    163: "Agricultores, ganaderos y pescadores de subsistencia",
    171: "Trabajadores calificados de la construcción (excepto electricistas)",
    172: "Trabajadores calificados de metalurgia y metalmecánica",
    173: "Trabajadores calificados de artes gráficas, precisión y artesanía",
    174: "Trabajadores calificados en electricidad y electrónica",
    175: "Trabajadores de industria alimentaria, madera y confección",
    181: "Operadores de instalaciones fijas y maquinaria",
    182: "Trabajadores de ensamblaje",
    183: "Conductores de vehículos y operadores de equipos móviles",
    191: "Trabajadores de limpieza",
    192: "Trabajadores no calificados de agricultura y silvicultura",
    193: "Trabajadores no calificados de construcción, industria y transporte",
    194: "Asistentes de preparación de comidas",
    195: "Vendedores ambulantes y de servicios en la vía pública",
}

NOMINAL_CATALOGS: dict[str, dict[int, str]] = {
    "Marital status": MARITAL_STATUS_MAP,
    "Application mode": APPLICATION_MODE_MAP,
    "Course": COURSE_MAP,
    "Previous qualification": PREVIOUS_QUALIFICATION_MAP,
    "Nacionality": NATIONALITY_MAP,
    "Mother's qualification": PARENTS_QUALIFICATION_MAP,
    "Father's qualification": PARENTS_QUALIFICATION_MAP,
    "Mother's occupation": OCCUPATION_MAP,
    "Father's occupation": OCCUPATION_MAP,
}

BINARY_LABELS: dict[str, dict[int, str]] = {
    "Daytime/evening attendance": {1: "1 — Diurna", 0: "0 — Nocturna"},
    "Displaced": {1: "1 — Sí (Desplazado)", 0: "0 — No"},
    "Educational special needs": {1: "1 — Sí", 0: "0 — No"},
    "Debtor": {1: "1 — Sí (Deudor activo)", 0: "0 — No"},
    "Tuition fees up to date": {1: "1 — Sí (Al día)", 0: "0 — No (Matrícula atrasada)"},
    "Gender": {1: "1 — Masculino", 0: "0 — Femenino"},
    "Scholarship holder": {1: "1 — Sí (Becado)", 0: "0 — No"},
    "International": {1: "1 — Sí (Internacional)", 0: "0 — No"},
}

FEATURE_LABELS_ES: dict[str, str] = {
    "Marital status": "Estado civil",
    "Application mode": "Modalidad de admisión",
    "Application order": "Orden de preferencia al postular (0–9)",
    "Course": "Carrera / Programa académico",
    "Daytime/evening attendance": "Jornada de asistencia (Diurna/Nocturna)",
    "Previous qualification": "Nivel educativo previo",
    "Previous qualification (grade)": "Nota de calificación previa (0–200)",
    "Nacionality": "Nacionalidad",
    "Mother's qualification": "Escolaridad de la madre",
    "Father's qualification": "Escolaridad del padre",
    "Mother's occupation": "Ocupación de la madre",
    "Father's occupation": "Ocupación del padre",
    "Admission grade": "Nota de admisión (0–200)",
    "Displaced": "Estudiante desplazado de su residencia",
    "Educational special needs": "Necesidades educativas especiales",
    "Debtor": "Deudor financiero",
    "Tuition fees up to date": "Pagos de matrícula al día",
    "Gender": "Género (1=Masc, 0=Fem)",
    "Scholarship holder": "Becado",
    "Age at enrollment": "Edad al matricularse",
    "International": "Estudiante internacional",
    "Curricular units 1st sem (credited)": "1.er sem: materias acreditadas",
    "Curricular units 1st sem (enrolled)": "1.er sem: materias inscritas",
    "Curricular units 1st sem (evaluations)": "1.er sem: evaluaciones presentadas",
    "Curricular units 1st sem (approved)": "1.er sem: materias aprobadas",
    "Curricular units 1st sem (grade)": "1.er sem: nota promedio (0–20)",
    "Curricular units 1st sem (without evaluations)": "1.er sem: materias sin evaluación",
    "Curricular units 2nd sem (credited)": "2.do sem: materias acreditadas",
    "Curricular units 2nd sem (enrolled)": "2.do sem: materias inscritas",
    "Curricular units 2nd sem (evaluations)": "2.do sem: evaluaciones presentadas",
    "Curricular units 2nd sem (approved)": "2.do sem: materias aprobadas",
    "Curricular units 2nd sem (grade)": "2.do sem: nota promedio (0–20)",
    "Curricular units 2nd sem (without evaluations)": "2.do sem: materias sin evaluación",
    "Unemployment rate": "Tasa de desempleo (%)",
    "Inflation rate": "Tasa de inflación (%)",
    "GDP": "Crecimiento del PIB (GDP)",
    # Variables creadas (Ingeniería de Características)
    "tasa_aprobacion_1sem": "Tasa de aprobación 1.er semestre (creada)",
    "tasa_aprobacion_2sem": "Tasa de aprobación 2.do semestre (creada)",
    "delta_tasa_aprobacion": "Cambio en tasa de aprobación 2.do vs 1.er sem (creada)",
    "delta_nota_semestral": "Cambio de nota promedio 2.do vs 1.er sem (creada)",
    "delta_materias_aprobadas": "Cambio en materias aprobadas 2.do vs 1.er sem (creada)",
    "total_aprobadas_anio": "Total materias aprobadas en el 1.er año (creada)",
    "total_sin_evaluar_anio": "Total materias sin evaluar en el año (creada)",
    "alerta_financiera": "Alerta financiera compuesta (creada)",
}


def formatear_codigo_nominal(columna: str, codigo: Any) -> str:
    """Devuelve etiqueta 'codigo — nombre' para mostrar en selectores y gráficos."""
    try:
        cod_int = int(codigo)
    except (TypeError, ValueError):
        return str(codigo)
    catalogo = NOMINAL_CATALOGS.get(columna, {})
    desc = catalogo.get(cod_int)
    if desc:
        return f"{cod_int} — {desc}"
    return f"{cod_int} — Código {cod_int}"


def formatear_feature_shap(nombre_feature: str) -> str:
    """
    Traduce nombres internos procesados (ej. 'tasa_aprobacion_2sem' o
    'Course_9500' o 'Application mode_infrequent_sklearn') a español claro.
    """
    limpio = nombre_feature.split("__", 1)[-1]
    if limpio in FEATURE_LABELS_ES:
        return FEATURE_LABELS_ES[limpio]

    # Detectar variables categóricas codificadas con OneHotEncoder
    for col_nom in NOMINAL_CATALOGS:
        prefijo = f"{col_nom}_"
        if limpio.startswith(prefijo):
            sufijo = limpio[len(prefijo) :]
            col_es = FEATURE_LABELS_ES.get(col_nom, col_nom)
            if sufijo == "infrequent_sklearn":
                return f"{col_es}: categorías poco frecuentes (<1%)"
            try:
                cod_int = int(float(sufijo))
                desc = NOMINAL_CATALOGS[col_nom].get(cod_int, f"código {cod_int}")
                return f"{col_es}: {desc} ({cod_int})"
            except ValueError:
                return f"{col_es}: {sufijo}"

    return limpio


# Perfiles predefinidos para pruebas rápidas (en 1 clic en la interfaz)
PRESETS_ESTUDIANTES: dict[str, dict[str, Any]] = {
    "🚨 Caso Crítico": {
        "descripcion": (
            "Perfil exacto simulado en la Celda 35 del notebook: 24 años, jornada nocturna, "
            "matrícula atrasada, deudor activo, sin beca y caída de 3 a 1 materia aprobada en 2.do semestre."
        ),
        "overrides": {
            "Age at enrollment": 24,
            "Daytime/evening attendance": 0,
            "Tuition fees up to date": 0,
            "Debtor": 1,
            "Scholarship holder": 0,
            "Curricular units 1st sem (enrolled)": 6,
            "Curricular units 1st sem (approved)": 3,
            "Curricular units 1st sem (grade)": 11.2,
            "Curricular units 2nd sem (enrolled)": 6,
            "Curricular units 2nd sem (approved)": 1,
            "Curricular units 2nd sem (grade)": 9.5,
        },
    },
    "✅ Graduación Esperada": {
        "descripcion": (
            "Estudiante joven de jornada diurna con beca, pagos al día y 100% de materias aprobadas "
            "con promedio sólido entre 14.5 y 14.8."
        ),
        "overrides": {
            "Age at enrollment": 19,
            "Daytime/evening attendance": 1,
            "Tuition fees up to date": 1,
            "Debtor": 0,
            "Scholarship holder": 1,
            "Gender": 0,
            "Curricular units 1st sem (enrolled)": 6,
            "Curricular units 1st sem (evaluations)": 6,
            "Curricular units 1st sem (approved)": 6,
            "Curricular units 1st sem (grade)": 14.5,
            "Curricular units 2nd sem (enrolled)": 6,
            "Curricular units 2nd sem (evaluations)": 6,
            "Curricular units 2nd sem (approved)": 6,
            "Curricular units 2nd sem (grade)": 14.8,
        },
    },
    "⚠️ Rezago / Fronterizo": {
        "descripcion": (
            "Estudiante al día financieramente pero con aprobación parcial (4/6 en 1.er sem y 3/6 en 2.do sem) "
            "y nota ajustada, cercano a la zona de rezago o alerta preventiva."
        ),
        "overrides": {
            "Age at enrollment": 21,
            "Daytime/evening attendance": 1,
            "Tuition fees up to date": 1,
            "Debtor": 0,
            "Scholarship holder": 0,
            "Curricular units 1st sem (enrolled)": 6,
            "Curricular units 1st sem (evaluations)": 8,
            "Curricular units 1st sem (approved)": 4,
            "Curricular units 1st sem (grade)": 11.8,
            "Curricular units 2nd sem (enrolled)": 6,
            "Curricular units 2nd sem (evaluations)": 8,
            "Curricular units 2nd sem (approved)": 3,
            "Curricular units 2nd sem (grade)": 11.0,
        },
    },
    "🛡️ Becado en Riesgo": {
        "descripcion": (
            "Ilustra el efecto amortiguador de la beca observado en el Heatmap 2 del EDA "
            "pese a tener solo 2 materias aprobadas por semestre."
        ),
        "overrides": {
            "Age at enrollment": 20,
            "Daytime/evening attendance": 1,
            "Tuition fees up to date": 1,
            "Debtor": 0,
            "Scholarship holder": 1,
            "Curricular units 1st sem (enrolled)": 6,
            "Curricular units 1st sem (evaluations)": 7,
            "Curricular units 1st sem (approved)": 2,
            "Curricular units 1st sem (grade)": 10.5,
            "Curricular units 2nd sem (enrolled)": 6,
            "Curricular units 2nd sem (evaluations)": 7,
            "Curricular units 2nd sem (approved)": 2,
            "Curricular units 2nd sem (grade)": 10.2,
        },
    },
    "📊 Base Poblacional": {
        "descripcion": (
            "Restaura las 36 variables exactas a la mediana (numéricas) y moda (categóricas/binarias) "
            "del conjunto de entrenamiento (n = 3,539)."
        ),
        "overrides": {},
    },
}
