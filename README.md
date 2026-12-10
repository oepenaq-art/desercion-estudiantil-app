# 🎓 Sistema de Alerta Temprana de Deserción Estudiantil (ML + SHAP + Agente Gemini)

Aplicación interactiva desarrollada en **Python + Streamlit** a partir del estudio completo sobre el conjunto de datos UCI (*Predict Students' Dropout and Academic Success*, `4,424` estudiantes, `36` variables predictoras, delimitador `;`).

Integra:
- **Modelo Ganador del Notebook**: `HistGradientBoosting (Tuned)` con `IngenieriaAcademica` (`+8` variables derivadas), estandarización (`StandardScaler`) y codificación agrupada (`OneHotEncoder(min_frequency=0.01)`), sumando `115` características procesadas y calibración operativa bajo **$F_2$-Score ($\tau = 0.24$)**.
- **EDA Completo del Notebook**: auditoría inicial, tablas diferenciadas por tipo de variable, gráficos normalizados de binarias y discretas, boxplots, curva ECDF etaria, riesgo condicional en 2.º semestre, Top 10 nominales, correlación de Pearson, Heatmap de Spearman y Heatmap bivariado académico-financiero.
- **Explicabilidad Dual**: valores **SHAP** locales/globales y simulador contrafactual (*What-If*) en vivo.
- **Agente Conversacional y Analítico con tu cuenta Gemini (`google-genai`)**:
  - Resuelve dudas sobre la app, el dataset, el EDA y el modelo ML.
  - **Captura automáticamente** los datos ingresados en el formulario y la predicción obtenida (clases, probabilidades, margen frente a $\tau = 24\%$ y drivers SHAP) para entregar comentarios sobre alcance, interpretación probabilística y acciones preventivas.

---

## ⚙️ Instalación y Ejecución Local

Se recomienda **Python 3.12** y `uv` (o `pip`):

```bash
git clone https://github.com/oepenaq-art/desercion-estudiantil-app.git
cd desercion-estudiantil-app

# Crear entorno virtual e instalar dependencias
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# (Opcional) Regenerar artefactos de entrenamiento en models/
.venv/Scripts/python.exe train_model.py

# Ejecutar aplicación Streamlit
.venv/Scripts/streamlit.exe run app.py
```

### Configuración Segura de la API Key de Gemini

1. Obtén una API Key en [Google AI Studio](https://aistudio.google.com/apikey).
2. Puedes usar cualquiera de estas tres vías (sin exponer la clave en Git):
   - **En la interfaz web**: pégala directamente en el campo *API Key de Gemini* de la barra lateral (solo vive en memoria de sesión).
   - **Localmente con Secrets**: copia `.streamlit/secrets.toml.example` a `.streamlit/secrets.toml` y agrega tu clave.
   - **En la nube (Streamlit Community Cloud)**: pégala en **App Settings → Secrets** como `GEMINI_API_KEY = "tu-clave"`.

---

## 🚀 Despliegue Recomendado vs. GitHub Pages (`oepenaq-art`)

> **Nota técnica importante:** **GitHub Pages solo aloja sitios estáticos** (`HTML/CSS/JS`) y **no ejecuta servidores Python**, por lo que no soporta directamente un backend Streamlit con `scikit-learn` + `shap` + llamadas privadas del lado servidor a la API de Gemini sin exponer credenciales en el navegador.

| Plataforma | Soporte Python / Streamlit + SHAP | Protección `GEMINI_API_KEY` | Costo | Recomendación |
| :--- | :---: | :---: | :---: | :--- |
| **Streamlit Community Cloud** | ✅ Nativo (Python 3.12, `scikit-learn`, `shap`) | ✅ Cifrado en `st.secrets` | Gratis | ⭐ **Recomendado** |
| **Hugging Face Spaces (Streamlit SDK)** | ✅ Nativo (contenedor Python) | ✅ Variables/Secrets privados | Gratis | Buena alternativa |
| **GitHub Pages (`oepenaq-art.github.io`)** | ❌ Solo estático (Pyodide/`stlite` incompatible con `shap` nativo) | ❌ Clave expuesta en el cliente | Gratis | Solo para landing (`docs/`) |

### Pasos exactos para publicar en tu cuenta `oepenaq-art`

1. **Crear el repositorio en GitHub**:
   Ve a `https://github.com/new` en tu cuenta **`oepenaq-art`** y crea un repositorio (por ejemplo `desercion-estudiantil-app`), público o privado, **sin inicializar README** adicional.
2. **Subir el código desde este proyecto**:
   ```bash
   git remote add origin https://github.com/oepenaq-art/desercion-estudiantil-app.git
   git push -u origin main
   ```
3. **Desplegar en Streamlit Community Cloud** (2 minutos):
   - Inicia sesión con GitHub en **[share.streamlit.io](https://share.streamlit.io)**.
   - Haz clic en **Create app → Deploy a public/private app from GitHub**.
   - Selecciona:
     - Repository: `oepenaq-art/desercion-estudiantil-app`
     - Branch: `main`
     - Main file path: `app.py`
   - En **Advanced settings**, confirma Python `3.12`.
   - Haz clic en **Deploy!** y luego en **⚙️ Settings → Secrets** agrega:
     ```toml
     GEMINI_API_KEY = "tu-clave-de-google-ai-studio"
     ```
4. **(Opcional) Activar también la Landing Page en GitHub Pages**:
   - Este repositorio incluye `docs/index.html`. En GitHub ve a **Settings → Pages → Source: Deploy from a branch (`main` / `/docs`)** y actualiza el enlace de `docs/index.html` con la URL pública que te asigne Streamlit Community Cloud.

---

## 📁 Estructura del Proyecto

```text
desercion-estudiantil-app/
├── app.py                              # Interfaz principal Streamlit (5 secciones + sidebar Gemini)
├── train_model.py                      # Entrenamiento reproducible, CV F2, permutación y SHAP global
├── transformadores.py                  # Clase portable IngenieriaAcademica (8 variables derivadas)
├── requirements.txt                    # Dependencias compatibles con Streamlit Community Cloud
├── data/
│   └── data_Curso_IA_Estudiantes.csv   # Dataset original separado por ';' (4,424 registros)
├── models/
│   ├── pipeline_desercion_estudiantes.joblib
│   ├── evaluation_artifacts.joblib
│   └── notebook_benchmarks.json
├── utils/
│   ├── catalogs.py                     # Catálogos UCI traducidos al español + 5 presets de prueba
│   ├── data_loader.py                  # Limpieza, tipificación formal y split estratificado 80/20
│   ├── eda_views.py                    # Todo el EDA del notebook con gráficos interactivos Plotly
│   ├── gemini_agent.py                 # Integración oficial google-genai (análisis + chat contextual)
│   └── model_service.py                # Inferencia, SHAP individual y simulaciones contrafactuales
├── docs/
│   └── index.html                      # Landing estática opcional para GitHub Pages
└── tests/
    └── verify_app_logic.py             # Suite de validación end-to-end
```
