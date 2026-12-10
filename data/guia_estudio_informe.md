# **Guía de Estudio e Informe: Predicción de Deserción Estudiantil en Educación Superior**

Explicación paso a paso del notebook en Python (Google Colab) para construir un sistema explicable de alerta temprana universitaria.

# **Introducción: ¿Qué problema estamos resolviendo y cómo leer esta guía?**

Abandonar la universidad rara vez ocurre por sorpresa o de un día para otro. Es casi siempre el desenlace de una cadena silenciosa de tropiezos: un semestre difícil, materias que no se logran sacar adelante, dificultades económicas acumuladas o la desconexión paulatina con la carrera.

El objetivo central de este proyecto consiste en utilizar los datos que la institución ya conoce de cada estudiante al terminar su primer año universitario para anticipar oportunamente si está en riesgo crítico de desertar. Si logramos encender una alarma pedagógica y financiera certera al cierre del segundo semestre, el equipo de bienestar universitario puede intervenir con tutorías, subsidios o acompañamiento psicológico antes de que sea demasiado tarde.

Para entender el modelado sin tropiezos, conviene aclarar dos dudas conceptuales recurrentes:

* **La ventana temporal de observación:** las 36 variables predictoras se miden exclusivamente durante el ingreso y a lo largo del primer año (primer y segundo semestre). En contraste, la variable objetivo (*Target*) se observa al finalizar la duración reglamentaria de la carrera (tres años en este sistema universitario portugués, proveniente del repositorio UCI). No estamos intentando adivinar el futuro inmediato, sino predecir un desenlace a mediano plazo usando señales tempranas.  
* **Por qué conservamos las tres clases originales:** el dataset contiene estudiantes graduados (*Graduate*), desertores (*Dropout*) y matriculados con rezago académico (*Enrolled*). Una tentación común en proyectos iniciales es borrar a los matriculados para forzar un problema binario fácil. Hacerlo sería un grave error metodológico: eliminaríamos casi el 18% de la muestra real y forzaríamos al algoritmo a aprender únicamente de casos polares extremos. Al conservar las tres clases, el modelo capta la zona intermedia de rezago académico y estima las probabilidades completas de cada escenario sin sesgos artificiales.

## **Mapa del Proyecto (Los 6 Pasos)**

| Paso | Qué hacemos en el notebook | Herramienta clave en Python | Resultado principal |
| :---- | :---- | :---- | :---- |
| Paso 1 | Carga, auditoría y tipificación de variables | pandas (`read_csv`, `astype('category')`, `describe`) | 4,424 registros limpios y 36 variables clasificadas en 5 familias reales. |
| Paso 2 | Visualización exploratoria según tipo de variable | matplotlib y seaborn (`histplot`, `ecdfplot`, `boxplot`, `crosstab`) | Detección de factores críticos: mora en matrícula (86.6% deserción) y 0 materias aprobadas (83.6%). |
| Paso 3 | Ingeniería de características, Pipeline y Heatmaps | scikit-learn (`Pipeline`, `ColumnTransformer`, `train_test_split`) | 8 variables educativas nuevas, matriz de 115 columnas sin fuga de datos y validación con heatmaps. |
| Paso 4 | Entrenamiento base, validación cruzada y métricas | `StratifiedKFold`, `cross_val_predict`, 6 clasificadores | Extra Trees lidera la fase inicial (F2 \= 0.7789; PR-AUC \= 0.8779 en CV). |
| Paso 5 | Optimización de hiperparámetros y diagnóstico | `RandomizedSearchCV`, `permutation_importance`, matriz 2x2 | HistGradientBoosting afinado logra PR-AUC \= 0.9068 y detecta el 90.5% de desertores con umbral 0.24. |
| Paso 6 | Explicabilidad (SHAP), guardado y simulación | `shap.TreeExplainer`, `joblib` | Auditoría global y local transparente, exportación a Drive y simulación de un caso en riesgo crítico (99.51%). |

# **Paso 1: Carga de datos, auditoría de calidad y tipificación de variables**

Comenzamos montando la unidad de Google Drive en nuestro entorno de Google Colab para cargar el archivo CSV. Dado que este archivo utiliza punto y coma como separador y codificación internacional, ajustamos la lectura para evitar caracteres extraños en los encabezados y limpiamos posibles espacios en blanco en los nombres de las columnas.

Al auditar la estructura tabular, comprobamos un escenario favorable para el modelado: contamos con 4,424 filas (estudiantes) y 37 columnas (36 predictoras y la etiqueta final), con exactamente 0 valores nulos y 0 filas duplicadas. Esto implica que no requerimos imputar datos faltantes mediante promedios o modas, preservando la fidelidad de las observaciones originales.

## **Distribución de la variable objetivo (Target)**

| Estado del estudiante | Significado académico | Número de estudiantes | Porcentaje en el dataset |
| :---- | :---- | :---- | :---- |
| Graduate | Graduado a tiempo | 2,209 | 49.93% |
| Dropout | Deserción / Retiro definitivo | 1,421 | 32.12% |
| Enrolled | Sigue matriculado con rezago | 794 | 17.95% |

## **La trampa clásica de los códigos numéricos**

Al importar un archivo plano, pandas examina los valores de cada columna y, al notar dígitos, suele catalogarlos por defecto como enteros (`int64`). Aquí yace una trampa frecuente en ciencia de datos: variables como el programa académico (código 9500 para Enfermería o 171 para Diseño) o el estado civil (código 2 para Casado) no representan cantidades medibles ni jerarquías naturales.

Funcionan como el dorsal de un jugador de fútbol o el número de una ruta de transporte público. Si dejamos estos campos como enteros numéricos, los clasificadores matemáticos creerán erróneamente que estudiar la carrera 9500 "equivale a más de cincuenta veces" cursar la carrera 171\. Para evitar distorsiones en las distancias y coeficientes, es imperativo convertir estas columnas explícitamente al tipo `category`.

## **Las 5 familias reales de variables predictoras**

* **Continuas (7):** notas de educación previa, puntaje de examen de admisión, promedio de calificaciones del 1.er y 2.do semestre, tasa de desempleo nacional, tasa de inflación y variación del PIB (*GDP*).  
* **Discretas (11):** edad al momento de matricularse y conteos de unidades curriculares inscritas, evaluadas, aprobadas, acreditadas y no evaluadas en el 1.er y 2.do semestre.  
* **Ordinal (1):** orden de preferencia de la carrera al postular (*Application order*, donde 0 indica primera opción institucional y 9 última prioridad).  
* **Binarias (8):** jornada diurna o nocturna, condición de desplazado territorial, necesidades educativas especiales, condición de deudor, matrícula financiera al día, género, beneficiario de beca y condición de estudiante internacional (todas codificadas 0 y 1).  
* **Nominales (9):** estado civil, vía de admisión, programa académico, titulación universitaria previa, nacionalidad, nivel de formación de la madre, nivel de formación del padre, ocupación laboral de la madre y del padre.

## **Cuatro hallazgos clave de la auditoría inicial**

1. **Datos íntegros sin omisiones:** la ausencia absoluta de valores nulos o duplicados nos permite concentrarnos plenamente en la ingeniería de variables y la arquitectura del modelo.  
2. **Disparidad de escalas numéricas:** las variables operan en rangos sumamente diversos. La nota de admisión oscila entre 95.0 y 190.0 (media 126.98), las notas semestrales se mueven de 0.0 a 18.88 (media 10.64 en 1.er semestre y 10.23 en 2.do semestre), mientras que el PIB nacional varía entre \-4.06 y 3.51. Esta discrepancia exige estandarizar las magnitudes numéricas antes de alimentar modelos sensibles a escalas como la regresión logística.  
3. **Distribuciones con mínima variabilidad:** existen columnas con escasa representación en su categoría minoritaria. *Educational special needs* solo presenta un 1.15% de casos positivos, *International* un 2.49%, y *Nacionality* concentra el 97.51% de los registros en un solo código (estudiantes locales portugueses).  
4. **Alta cardinalidad en variables nominales:** ocupación del padre reúne 46 categorías distintas, cualificación del padre 34 y ocupación de la madre 32\. Si aplicáramos una codificación directa e indiscriminada de variables ficticias (*one-hot encoding*), generaríamos cientos de columnas casi vacías, dispersando la capacidad predictiva de los árboles.

```py
# Carga limpia asegurando separador, codificación y tipificación
import pandas as pd

df = pd.read_csv("data.csv", sep=";", encoding="utf-8-sig")
df.columns = df.columns.str.strip()

# Aseguramos consistencia: 36 predictoras + 1 target
assert len(df.columns) == 37, "El dataset debe contener exactamente 37 columnas."

# Evitamos la trampa numérica convirtiendo etiquetas nominales
columnas_nominales = ["Course", "Marital status", "Nacionality"]
for col in columnas_nominales:
    df[col] = df[col].astype("category")
```

# **Paso 2: Visualización exploratoria según el tipo de variable**

En analítica de datos no existe un gráfico universal para todas las variables. Intentar graficar un conteo de materias con las mismas herramientas que una tasa macroeconómica oculta patrones y genera conclusiones engañosas.

| Tipo de variable | Gráfico seleccionado | Utilidad práctica del gráfico |
| :---- | :---- | :---- |
| Binarias | Barras apiladas al 100% | Compara proporciones de riesgo ignorando desbalances de tamaño entre grupos. |
| Continuas | Diagramas de caja (*Boxplots*) | Visualiza medianas, dispersión intercuartílica y asimetrías de notas. |
| Discretas | Histogramas discretos y curvas ECDF | Revela picos exactos de notas/materias y tramos etarios acumulados. |
| Nominales | Barras horizontales apiladas | Expone la tasa de deserción por carrera o vía de acceso sin saturar la vista. |

## **Variables binarias: barras apiladas al 100%**

En el conjunto existen 3,896 alumnos al día con su pago de matrícula y únicamente 528 en mora. Comparar frecuencias absolutas crearía la ilusión óptica de que ambos grupos son parecidos. Al normalizar cada barra al 100% calculando porcentajes por fila mediante tablas de contingencia (`pd.crosstab`), se revelan las disparidades estructurales:

* **Matrícula atrasada (*Tuition fees up to date \= 0*):** la tasa de deserción asciende al 86.6%, frente a un 24.7% cuando la matrícula está al día. Es la señal individual de riesgo socioeconómico más severa del estudio.  
* **Deuda acumulada (*Debtor \= 1*):** el abandono alcanza el 62.0% en deudores, contrastando con el 28.3% en estudiantes sin deudas pendientes.  
* **Beneficiarios de beca (*Scholarship holder \= 1*):** ejerce un contundente efecto protector. Quienes reciben beca presentan solo un 12.2% de deserción y alcanzan una tasa de graduación del 76.0%, frente al 38.7% de retiro entre los no becados.  
* **Género, procedencia y jornada:** los varones presentan un 45.1% de deserción frente al 25.1% de las mujeres; los estudiantes locales se retiran en un 37.6% frente al 27.6% de quienes vienen desplazados de otra región; y la jornada nocturna registra un 42.9% de deserción comparada con el 30.8% de la jornada diurna.

## **Variables continuas: diagramas de caja y la inflación de ceros**

Al examinar las notas mediante diagramas de caja (*boxplots*), la lectura no se basa en medias ni desviaciones estándar, sino en cuartiles: la caja delimita el recorrido intercuartílico entre el percentil 25 (Q1) y el percentil 75 (Q3), con la línea interna marcando la mediana (Q50).

En el gráfico del promedio del segundo semestre, se aprecia una anomalía que suele desconcertar en clase: la caja roja correspondiente al grupo de deserción luce aplastada contra el valor base 0.0. Esto ocurre debido a la inflación de ceros. El 51.2% de los desertores registra un promedio exacto de 0.0 durante el segundo semestre (y un 40.1% en el primero). Dado que más de la mitad de los integrantes de esa cohorte obtiene una calificación nula, el mínimo, el primer cuartil y la mediana colapsan en 0.0, desapareciendo la mitad inferior de la caja gráfica.

## **Variables discretas: histogramas, curva ECDF y riesgo condicional**

Para variables de conteo cerrado (como registrar 0, 1, 2 o hasta 6 asignaturas aprobadas), el *boxplot* pierde utilidad informativa porque funde la granularidad de los datos. El histograma discreto normalizado por grupo refleja los comportamientos reales: el grupo de desertores exhibe un pico contundente en 0 materias aprobadas (40.1% en 1.er semestre y 51.2% en 2.do semestre); los alumnos matriculados con rezago se congregan en 4–5 materias; y los futuros graduados consolidan su pico en 6 o más materias aprobadas.

Por su parte, la curva acumulada empírica (*ECDF*) resuelve con precisión el análisis de la edad al matricularse. En este gráfico, el eje horizontal muestra la edad y el eje vertical la proporción acumulada que posee esa edad o menos. Mientras que el 69.6% de los graduados y el 59.3% de los rezagados ingresan a la carrera con 20 años o menos, solo el 38.1% de los desertores cumple esa condición; la mediana de edad en el grupo de deserción sube a 23 años y una cuarta parte supera los 30 años.

El cálculo del riesgo condicional en el segundo semestre respalda cuantitativamente este contraste:

* Aprobar 0 materias en 2.do semestre: deserción del 83.6% (n \= 870).  
* Aprobar 3 materias en 2.do semestre: deserción del 44.6% (n \= 285).  
* Aprobar 6 materias en 2.do semestre: deserción del 6.6% (n \= 965).

## **Variables nominales y correlación de Pearson**

Las barras horizontales muestran diferencias marcadas según la carrera: existen programas con tasas de deserción que sobrepasan la mitad del grupo, como las carreras 9130 (55.3%), 9119 (54.1%) y 9991 (50.7%). Asimismo, las vías de admisión para adultos mayores de 23 años (código 39\) registran un 55.4% de deserción en una muestra representativa de 785 alumnos. El estado civil también marca diferencias: los casados y divorciados desertan a tasas del 47.2% y 46.2% respectivamente, frente al 30.2% observado en solteros.

Un principio formativo indispensable en analítica de datos es no sacar conclusiones de categorías con muestras ínfimas: las vías de admisión 26 y 27 arrojan un 100% de deserción en los gráficos, pero esto obedece a que cuentan con un único estudiante registrado (n \= 1). Nunca debe interpretarse un porcentaje sin auditar previamente el tamaño de muestra de su categoría.

Finalmente, el coeficiente de correlación lineal de Pearson (r) con la condición de deserción evidencia que los mayores amortiguadores de riesgo son la nota del 2.do semestre (r \= \-0.572) y las asignaturas aprobadas en 2.do semestre (r \= \-0.570), seguidas por el desempeño del 1.er semestre (r \= \-0.481 y r \= \-0.479). Por su parte, la variable numérica con mayor empuje hacia el retiro es la edad de ingreso (r \= \+0.254).

# **Paso 3: Ingeniería de características, Pipeline sin fuga de datos y validación con Heatmaps**

## **División entrenamiento/prueba y prevención de la fuga de datos**

El concepto de fuga de datos (*data leakage*) puede entenderse con una analogía directa: si calculamos medias, desviaciones estándar o frecuencias categóricas usando la totalidad de los datos antes de separar la muestra de evaluación, es como permitir que un estudiante revise preguntas del examen final mientras repasa sus guías. Al presentar la prueba obtendrá un puntaje alto aparente, pero fracasará cuando enfrente situaciones imprevistas en la vida real.

Para garantizar honestidad metodológica, dividimos la base mediante `train_test_split` antes de cualquier cálculo:

* **Conjunto de entrenamiento:** 3,539 estudiantes (80% de la muestra).  
* **Conjunto de prueba:** 885 estudiantes (20% de la muestra, aislados sin modificación).  
* **Estratificación (`stratify=y`):** asegura idéntica proporción de clases en ambas particiones: Graduate (49.93%), Dropout (32.13%) y Enrolled (17.94%). Las clases se codifican: 0 \= Graduate, 1 \= Enrolled y 2 \= Dropout.

## **Ingeniería de Características: creando 8 variables con sentido educativo**

Aprobar 4 materias tiene implicaciones académicas diametralmente opuestas si el alumno inscribió 4 asignaturas (100% de éxito) frente a haber inscrito 8 (50% de reprobación). Además, la trayectoria entre ciclos revela alertas tempranas: no es equivalente mantener un rendimiento regular que desplomarse en calificaciones de un periodo a otro.

Dentro de una clase modular de Python (`IngenieriaAcademica`), compatible con scikit-learn, construimos 8 variables diseñadas con criterio institucional:

1. `tasa_aprobacion_1sem` y `tasa_aprobacion_2sem`: razón entre materias aprobadas e inscritas por semestre, utilizando `np.where` para prevenir errores de división entre cero.  
2. `delta_tasa_aprobacion`: variación neta de la tasa de aprobación entre el segundo y primer semestre.  
3. `delta_nota_semestral`: fluctuación del promedio de notas entre el segundo y primer semestre.  
4. `delta_materias_aprobadas`: diferencia de materias ganadas entre semestres consecutivos.  
5. `total_aprobadas_anio`: volumen acumulado de asignaturas aprobadas durante todo el primer año.  
6. `total_sin_evaluar_anio`: suma de asignaturas inscritas que quedaron sin evaluación formal en el año.  
7. `alerta_financiera`: bandera binaria que toma valor 1 si el estudiante es deudor o si tiene pagos atrasados de matrícula, y 0 si sus compromisos están saldados.

## **El Pipeline y ColumnTransformer**

Para integrar estas variables sin romper la separación de datos, diseñamos un `ColumnTransformer` que actúa como una línea de producción estructurada:

* **Carril numérico (originales y derivadas):** procesadas mediante `StandardScaler()`, restando la media del grupo de entrenamiento y dividiendo entre su desviación típica para dejarlas con escala centrada.  
* **Carril binario:** canalizadas a través de `passthrough`, ya que al ser 0 y 1 son interpretables de forma directa.  
* **Carril nominal:** procesadas mediante `OneHotEncoder(handle_unknown='ignore', min_frequency=0.01)`. Esto genera variables indicadoras independientes y agrupa bajo una categoría común (*infrequent*) cualquier opción con frecuencia inferior al 1%, resolviendo el problema de las categorías minúsculas (n \= 1).

Tras aplicar este flujo, el espacio original de 36 columnas se transforma en una matriz limpia de 115 columnas predictivas (3,539 x 115 en entrenamiento y 885 x 115 en evaluación) sin ningún registro nulo.

## **Validación visual con dos Heatmaps**

Antes de ejecutar modelos, auditamos la calidad de las representaciones mediante dos mapas de calor (*heatmaps*):

* **Heatmap 1 (Correlación de Spearman):** recurrimos a la correlación no paramétrica de Spearman (rho) en lugar de Pearson debido a que trabaja sobre rangos ordenados, evitando distorsiones por la acumulación masiva de ceros. El gráfico confirmó el éxito de nuestra ingeniería de variables: `tasa_aprobacion_2sem` alcanzó la correlación negativa más robusta de todo el estudio (rho \= \-0.62), superando a cualquier columna original. También advirtió sobre multicolinealidad severa entre materias consecutivas (rho \= 0.89 entre aprobadas de 1.er y 2.do semestre), ratificando la necesidad de incorporar penalizaciones de regularización L2 en modelos de base lineal.  
* **Heatmap 2 (Interacción académico-financiera):** este mapa cruzó el rendimiento en el aula con la situación de matrícula, demostrando empíricamente el efecto sinérgico del riesgo.

| Condición del estudiante en segundo semestre | Tasa de deserción observada | Tamaño de muestra (n) |
| :---- | :---- | :---- |
| Matrícula atrasada con 0 materias aprobadas | 97.0% | 265 estudiantes |
| Matrícula atrasada con 6 o más materias aprobadas | 44.2% | 52 estudiantes |
| Matrícula al día regular con 6 o más materias aprobadas | 8.1% | 1,034 estudiantes |
| Becado al día con 0 materias aprobadas | 48.5% | 66 estudiantes |
| No becado al día con 0 materias aprobadas | 81.5% | 486 estudiantes |
| Becado al día con 6 o más materias aprobadas | 3.0% | 641 estudiantes |

El análisis pone en evidencia dinámicas críticas: incluso si un estudiante tiene calificaciones perfectas (6 aprobadas), estar en mora dispara su riesgo de deserción al 44.2% (cinco veces por encima del 8.1% de quien tiene su matrícula saneada). Paralelamente, una beca estatal o institucional amortigua significativamente el impacto de un semestre desastroso: ante 0 materias aprobadas, la deserción es del 48.5% con beca frente a un 81.5% sin ella.

# **Paso 4: Entrenamiento base, validación cruzada y elección de métricas (F2 y PR-AUC)**

## **Validación Cruzada Estratificada (5-Fold)**

Para no confiar el diagnóstico del modelo a una única partición afortunada, implementamos una validación cruzada estratificada de 5 pliegues (*Stratified 5-Fold Cross Validation*). Dividimos los datos de entrenamiento en 5 subconjuntos balanceados: en cada vuelta, 4 partes se emplean para ajustar los parámetros y la 5.ta actúa como evaluación ciega, rotando el ciclo 5 veces.

Al encapsular el escalado y el *OneHotEncoder* dentro del Pipeline, garantizamos que las transformaciones se calculen exclusivamente sobre los 4 pliegues de entrenamiento de turno, impidiendo cualquier contaminación sobre los pliegues de validación. Asimismo, empleamos `cross_val_predict` para obtener probabilidades no sesgadas fuera de muestra (*out-of-fold*).

## **Por qué elegimos F2-Score y PR-AUC en lugar de Accuracy o F1**

En minería de datos aplicada al contexto universitario, los errores de predicción no implican costos equivalentes:

* **Falso Positivo:** el modelo emite una alerta sobre un alumno que en realidad iba a continuar sus estudios de forma autónoma. El costo institucional se limita al tiempo de una llamada de seguimiento o el envío de un correo de tutoría preventiva.  
* **Falso Negativo:** el sistema pasa por alto a un alumno que atraviesa una crisis severa y termina retirándose de la universidad. El costo aquí es crítico y con frecuencia irreversible, tanto en términos humanos como de sostenibilidad institucional.

La exactitud general (*Accuracy*) resulta engañosa: clasificar a toda la población como "no desertores" alcanzaría cerca del 68% de acierto aparente, pero detectaría exactamente cero casos en riesgo. El puntaje F1 balancea armónicamente la Precisión y el Recall dándoles el mismo peso; sin embargo, en retención estudiantil capturar la mayor cantidad de desertores reales (*Recall*) es mucho más prioritario que evitar falsas alarmas (*Precision*).

Por esta razón adoptamos el **F2-Score**, cuya formulación:

F2 \= (5 \* Precision \* Recall) / (4 \* Precision \+ Recall)

asigna un ponderador beta \= 2, otorgando cuatro veces más peso al Recall que a la Precisión.

Adicionalmente, reportamos el **PR-AUC** (Área bajo la curva Precisión-Recall). Esta métrica mide la capacidad del modelo para priorizar correctamente los casos de mayor riesgo a lo largo de todos los umbrales posibles de decisión. Resulta mucho más rigurosa y representativa que el ROC-AUC en conjuntos de datos donde la clase de mayor interés representa una proporción minoritaria (32.12%).

## **Los 6 modelos comparados**

* **Regresión Logística con penalización L2:** clasificador lineal clásico regulado que sirve como línea base (*baseline*) de comparación.  
* **Random Forest y Extra Trees:** ensambles compuestos por cientos de árboles de decisión independientes que promedian sus predicciones. Extra Trees introduce cortes de partición completamente aleatorios, haciéndolo especialmente eficiente en conjuntos con alta presencia de variables correlacionadas y columnas dispersas.  
* **HistGradientBoosting, LightGBM y XGBoost:** modelos basados en *Boosting*, en los cuales cada árbol sucesivo se construye de forma orientada a reducir y corregir los errores residuales generados por los árboles anteriores.

## **Resultados en Validación Cruzada (5-Fold sobre 3,539 estudiantes)**

| Modelo clasificador | F2\_Dropout | PR\_AUC\_Dropout | Recall | Precision | F1\_Macro | ROC\_AUC | Accuracy |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Extra Trees | 0.7789 | 0.8779 | 0.7678 | 0.8267 | 0.7005 | 0.8917 | 0.7790 |
| XGBoost | 0.7781 | 0.8838 | 0.7696 | 0.8140 | 0.7052 | 0.8946 | 0.7779 |
| Random Forest | 0.7748 | 0.8726 | 0.7652 | 0.8161 | 0.6973 | 0.8904 | 0.7756 |
| HistGradientBoosting | 0.7579 | 0.8752 | 0.7449 | 0.8144 | 0.7043 | 0.8859 | 0.7649 |
| LightGBM | 0.7568 | 0.8769 | 0.7441 | 0.8127 | 0.7048 | 0.8883 | 0.7660 |
| Regresión Logística (L2) | 0.7348 | 0.8743 | 0.7159 | 0.8214 | 0.7061 | 0.8836 | 0.7465 |

## **Calibración del umbral de alerta**

Un clasificador probabilístico no se limita a etiquetar rígidamente una categoría, sino que computa una probabilidad continua P(Dropout). La convención por defecto de scikit-learn clasifica como positivo todo registro con probabilidad superior a 0.50.

Bajo ese corte por defecto, Extra Trees alcanzaba un Recall del 73.94% (F2 \= 0.7653) en el conjunto de prueba, dejando escapar a más de un cuarto de los desertores. Al realizar un barrido fino sobre las probabilidades fuera de pliegue de la validación cruzada para maximizar el F2, localizamos el umbral óptimo de corte en **0.23**.

Al trasladar dicho umbral al conjunto de prueba, la sensibilidad (*Recall*) trepó drásticamente al **90.49%** (con Precision \= 69.65% y F2 \= 0.8538), emitiendo alertas sobre el 41.69% de la población estudiantil evaluada.

# **Paso 5: Optimización de hiperparámetros y diagnóstico del modelo ganador**

## **Búsqueda de hiperparámetros con RandomizedSearchCV**

En machine learning, los parámetros son aquellos pesos internos que el algoritmo aprende automáticamente de los datos (como los coeficientes de una regresión o los puntos de división de las ramas). En contraste, los **hiperparámetros** son las configuraciones arquitectónicas que debemos definir antes de iniciar el entrenamiento: la profundidad permitida para los árboles, la tasa de aprendizaje o el castigo a errores en la clase minoritaria.

Para afinar los modelos, utilizamos `RandomizedSearchCV`, explorando 25 configuraciones aleatorias con validación de 5 pliegues por candidato (125 entrenamientos independientes por familia de modelo). Orientamos la búsqueda con un *scorer* diseñado a medida sobre la métrica F2 para la clase de deserción. Todo el barrido se ejecutó en procesamiento paralelo sobre CPU (`n_jobs=-1`), dado que las implementaciones de scikit-learn para estos algoritmos tabulares de 4,424 filas resultan más veloces y eficientes en núcleos de CPU multiproceso que en entornos GPU. La rutina completa demandó 1,532.8 segundos (\~25.5 minutos de cómputo continuo).

## **Rendimiento tras la optimización de hiperparámetros**

| Algoritmo optimizado | PR\_AUC\_CV | F2\_CV (umbral ópt.) | Umbral\_CV | PR\_AUC\_Test | F2\_Test | Recall\_Test | Precision\_Test |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| HistGradientBoosting (Tuned) | 0.8790 | 0.8177 | 0.24 | 0.9068 | 0.8399 | 0.9049 | 0.6523 |
| Extra Trees (Tuned) | 0.8763 | 0.8355 | 0.32 | 0.8952 | 0.8475 | 0.9120 | 0.6607 |
| Random Forest (Tuned) | 0.8711 | 0.8272 | 0.31 | 0.8967 | 0.8475 | 0.9120 | 0.6607 |

## **Análisis de los resultados**

**HistGradientBoosting (Tuned)** se consolidó como el ganador indiscutible en discriminación de ordenamiento: obtuvo un PR-AUC de 0.8790 en validación cruzada y alcanzó un sobresaliente **0.9068 en el conjunto de prueba independiente**, casi triplicando la línea de base del azar puro (0.321). Esta métrica ratifica que es el modelo más robusto para estratificar y priorizar las listas de riesgo de toda la universidad.

Al examinar el corte operativo, Extra Trees (Tuned) y Random Forest (Tuned) exhibieron un F2 sutilmente superior en el punto de corte evaluado (0.8475 frente a 0.8399), estableciéndose como alternativas consistentes y confiables si la institución decide operar bajo un esquema de umbral estático.

La configuración final ganadora de HistGradientBoosting responde a los siguientes parámetros:

* `max_iter = 250`: genera 250 árboles secuenciales de corrección progresiva.  
* `learning_rate = 0.05`: ritmo de ajuste moderado y estable para esquivar mínimos locales erráticos.  
* `max_leaf_nodes = 15` y `min_samples_leaf = 40`: restringe el número de hojas y exige un soporte mínimo por rama, impidiendo la memorización de casos atípicos o aislados.  
* `l2_regularization = 0.5`: penalización cuadrática para suavizar el peso asignado a las hojas del ensamble.  
* `class_weight = {0: 1.0, 1: 1.5, 2: 3.0}`: penaliza con triple severidad los errores cometidos sobre alumnos desertores (*clase 2*) en comparación con los graduados (*clase 0*).

## **Doble Matriz de Confusión en el conjunto de prueba (885 estudiantes)**

### **1\. Matriz Multiclase (3x3 con regla de probabilidad máxima o argmax)**

| Clase Verdadera \\ Predicción | Predicho Graduate | Predicho Enrolled | Predicho Dropout | Tasa de acierto de clase |
| :---- | :---- | :---- | :---- | :---- |
| **Graduate (442)** | 377 | 35 | 30 | 85.3% |
| **Enrolled (159)** | 52 | 65 | 42 | 40.9% |
| **Dropout (284)** | 22 | 18 | 244 | 85.9% |

La matriz evidencia un desempeño sólido en los extremos (*Graduate* y *Dropout* por encima del 85% de especificidad directa). Como es esperable en el entorno universitario, las discrepancias se concentran en los estudiantes en rezago (*Enrolled*), cuyas trayectorias presentan rasgos híbridos compartidos con las otras dos categorías.

*Nota técnica sobre reportes de clasificación:* en scikit-learn, la función classification\_report imprime por defecto el puntaje balanceado f1-score (que en nuestro caso reporta 0.8053 para la clase de deserción). El `F2-score` reportado como métrica central del proyecto se computa de manera diferenciada mediante `fbeta_score(..., beta=2)` para incorporar el balance ponderado en favor del Recall.

### **2\. Matriz Operativa de Alerta Temprana (2x2 con umbral calibrado \= 0.24)**

| Condición Real \\ Alerta del Sistema | Sin Alerta (P \< 0.24) | Alerta Activada (P \>= 0.24) | Total de estudiantes |
| :---- | :---- | :---- | :---- |
| **No Desertor (Graduate \+ Enrolled)** | 464 (Verdaderos Negativos: 77.2%) | 137 (Falsos Positivos: 22.8%) | 601 |
| **Desertor Real (Dropout)** | 27 (Falsos Negativos: 9.5%) | 257 (Verdaderos Positivos: 90.5%) | 284 |

Desde una perspectiva de gestión, esta matriz valida el impacto del umbral calibrado: de 284 deserciones reales, el sistema detecta a **257 estudiantes (90.5% de éxito en cobertura preventiva)**, dejando escapar únicamente a 27 casos aislados. A cambio, activa intervenciones institucionales sobre 137 estudiantes que habrían permanecido en el sistema, lo cual implica un esfuerzo de atención razonable y provechoso para los equipos de apoyo.

## **Importancia de Características por Permutación (Permutation Importance)**

Dado que la implementación de `HistGradientBoostingClassifier` no calcula importancias tradicionales por impureza de división (`feature_importances_`), recurrimos a la técnica de importancia por permutación sobre el conjunto de prueba independiente.

Este método toma una columna a la vez y desordena sus valores al azar 15 veces (como barajar un mazo de cartas), manteniendo inalteradas las demás 114 variables. Si una columna es indispensable para el modelo, revolver sus valores destruirá su capacidad predictiva y causará una caída abrupta en el F2; si la columna aporta poco, la métrica permanecerá casi inmune.

| Posición | Variable evaluada | Caída media en F2\_Dropout | Origen de la variable |
| :---- | :---- | :---- | :---- |
| 1 | `tasa_aprobacion_2sem` | \-0.0625 | Variable propia (Paso 3\) |
| 2 | `tasa_aprobacion_1sem` | \-0.0216 | Variable propia (Paso 3\) |
| 3 | `Tuition fees up to date` | \-0.0179 | Original |
| 4 | `Curricular units 2nd sem (enrolled)` | \-0.0114 | Original |
| 5 | `Age at enrollment` | \-0.0094 | Original |
| 6 | `Application order` | \-0.0090 | Original |
| 7 | `Unemployment rate` | \-0.0082 | Original |
| 8 | `Gender` | \-0.0075 | Original |
| 9 | `Course_9853` (Enfermería) | \-0.0072 | Original codificada |
| 10 | `alerta_financiera` | \-0.0072 | Variable propia (Paso 3\) |

El resultado confirma la pertinencia de la ingeniería de datos: tres de las diez variables más determinantes del sistema fueron diseñadas y calculadas por nosotros durante el Paso 3\.

# **Paso 6: Explicabilidad (SHAP), guardado del modelo (joblib) y simulación de casos nuevos**

## **Abriendo la "caja negra" del modelo con SHAP**

Decirle a un decano o a un tutor que un estudiante tiene un "95% de riesgo" sin justificar el porqué resulta inútil en la práctica. Para dotar al sistema de transparencia pedagógica, integramos **SHAP** (*SHapley Additive exPlanations*), una metodología basada en la teoría de juegos cooperativos. Si un equipo gana un partido, los valores Shapley distribuyen equitativamente el crédito del marcador final entre cada jugador según su impacto real. En nuestro modelo, SHAP cuantifica el empuje exacto que ejerce cada variable para mover el riesgo individual hacia arriba o hacia abajo.

Al interpretar las gráficas de SHAP en el notebook, es necesario tener en cuenta dos precisiones técnicas:

* **Escala log-odds:** para modelos basados en árboles de gradiente, el eje horizontal de SHAP opera en escala logarítmica de momios (*log-odds*), correspondiente al margen interno que calcula el ensamble antes de pasarlo por la función de probabilidad logística. Un valor positivo empuja hacia la deserción; uno negativo empuja hacia la retención.  
* **Valores estandarizados:** los números grises que aparecen junto a los nombres de las variables cuantitativas corresponden a valores Z (*z-scores*). Indican a cuántas desviaciones estándar por encima o por debajo de la media poblacional se sitúa el estudiante.

### **1\. Lectura del Gráfico Global (Beeswarm)**

El gráfico general de dispersión consolida la jerarquía del modelo: `tasa_aprobacion_2sem`, `Tuition fees up to date` y `tasa_aprobacion_1sem` definen el comportamiento predictivo.

El impacto de los pagos de matrícula es categórico: en la fila de `Tuition fees up to date`, los puntos azules (que codifican el valor 0, es decir, estudiantes con matrícula atrasada) forman una masa completamente desplazada hacia la derecha del diagrama (alcanzando impactos de entre \+1.0 y \+2.1 en escala log-odds). Esto comprueba que la mora financiera actúa como el disparador individual más agresivo del riesgo en el modelo.

### **2\. Lectura del Gráfico Local (Waterfall — Estudiante \#0 de prueba)**

El análisis del estudiante identificado con el índice 0 en el lote de prueba sirve como ejercicio de auditoría crítica. Este alumno realmente se graduó a tiempo: aprobó 6 de 6 materias en el primer semestre y 5 de 6 en el segundo semestre, manteniendo su matrícula al día.

Al examinar la cascada de SHAP, observamos cómo sus altas tasas semestrales (-0.44 y \-0.17 en log-odds), su carrera universitaria (-0.26) y su matrícula sin deuda (-0.13) contrarrestan el riesgo, reduciendo la predicción acumulada desde el punto base institucional (+0.034) hasta f(x) \= \-0.097.

No obstante, factores contextuales como el desempleo general (+0.30), haber pasado de 6 a 5 materias aprobadas (+0.12) y el sobrepeso de clase asignado a la deserción equilibraron las probabilidades relativas (Graduate: 32.96%, Enrolled: 31.05%, Dropout: 35.99%). Con nuestro umbral calibrado en 0.24, el sistema emitiría una alerta preventiva leve sobre este estudiante. Este ejemplo demuestra que ningún modelo estadístico es infalible y confirma el rol de SHAP: permitir que un consejero humano revise los factores explicativos antes de tomar decisiones institucionales definitivas.

## **Guardado del modelo con joblib**

Cuando una sesión de Google Colab finaliza o se desconecta, todos los objetos calculados en la memoria RAM se pierden. Para trasladar este desarrollo a un entorno productivo, exportamos a Google Drive un único paquete serializado llamado `pipeline_desercion_estudiantes.joblib`.

Este archivo almacena:

* El Pipeline integral de preprocesamiento (la ingeniería de variables customizada, el escalador y el codificador *One-Hot*).  
* El modelo afinado `HistGradientBoostingClassifier` con sus 250 árboles calibrados.  
* Los metadatos de producción: el umbral óptimo (0.24) y el diccionario de mapeo entre códigos numéricos y nombres de clase.

Asimismo, guardamos el código de la clase `IngenieriaAcademica` dentro de un módulo independiente `transformadores.py`, asegurando que cualquier servidor o API pueda levantar el modelo y transformar registros nuevos sin requerir el código del notebook ni reentrenar el algoritmo.

## **Simulación de un estudiante nuevo y análisis "qué pasaría si..." (What-If)**

Para ilustrar la interacción en tiempo real, creamos un registro sintético representativo de un alumno en situación de vulnerabilidad: 24 años al matricularse, jornada nocturna, sin beca, con estatus de deudor, matrícula en mora, aprobó 3 de 6 asignaturas en el primer ciclo (promedio 11.2) y cayó a 1 de 6 aprobadas en el segundo semestre (promedio 9.5).

```py
# Carga directa del artefacto y evaluación de un nuevo caso
import joblib
import pandas as pd

paquete = joblib.load("pipeline_desercion_estudiantes.joblib")
pipeline = paquete["pipeline"]
umbral = paquete["umbral"]

# Evaluamos probabilidades del nuevo registro
probabilidades = pipeline.predict_proba(estudiante_nuevo)[0]
p_dropout = probabilidades[2]

print(f"Probabilidades estimadas:")
print(f" - Graduado: {probabilidades[0] * 100:.2f}%")
print(f" - Rezago:    {probabilidades[1] * 100:.2f}%")
print(f" - Deserción: {probabilidades[2] * 100:.2f}%")

if p_dropout >= umbral:
    print(
        f"DECISIÓN: Activar Alerta Temprana (Riesgo {p_dropout * 100:.2f}% >= Umbral {umbral * 100:.2f}%)"
    )
```

**Diagnóstico generado por el sistema:**

* Probabilidad de Graduación: 0.01%  
* Probabilidad de Rezago: 0.48%  
* Probabilidad de Deserción: **99.51%**  
* **Resolución institucional:** *Alerta Crítica Activada (Supera ampliamente el umbral del 24.00%). Requiere intervención inmediata de Bienestar Universitario y refinanciación de cartera.*

Este esquema invita al equipo docente a realizar análisis de escenarios (*what-if*): si modificamos el registro del alumno asumiendo que la universidad le otorga una beca de auxilio y regulariza su matrícula financiera, la probabilidad estimada de deserción desciende significativamente, aportando una herramienta cuantitativa para sustentar asignaciones presupuestales de retención.

# **Conclusiones Generales y Recomendaciones para Futuro Trabajo**

El desarrollo de este sistema de alerta temprana deja tres conclusiones analíticas fundamentales:

1. **La deserción responde a una articulación de factores académicos y financieros:** reprobar asignaturas durante el segundo semestre constituye el mayor factor de empuje hacia el retiro, pero la insolvencia en el pago de la matrícula actúa como el multiplicador más severo. Ni las notas perfectas blindan a un alumno si cae en insolvencia financiera, ni un semestre difícil conduce irremediablemente a la deserción si existen apoyos económicos como las becas.  
2. **Alineación de métricas con el costo institucional y humano:** utilizar *Accuracy* tradicional en retención estudiantil genera modelos complacientes y ciegos ante la crisis de los desertores. Priorizar métricas como el F2-Score y optimizar el PR-AUC permite calibrar el umbral operativo (0.24) para rescatar a más del 90% de los estudiantes vulnerables, transformando la analítica en una herramienta de protección efectiva.  
3. **Imprescindibilidad de la explicabilidad:** desmitificar el modelo mediante SHAP garantiza que los directores de programa entiendan la raíz contextual de cada alarma, evitando sesgos algorítmicos y asegurando que las intervenciones sean coherentes con la causa del riesgo.

## **Próximos pasos recomendados para una implementación productiva**

* **Calibración isotónica de probabilidades (`CalibratedClassifierCV`):** debido a que asignamos un peso deliberado a la clase de deserción (`class_weight = {2: 3.0}`) para priorizar el Recall durante el entrenamiento, las probabilidades brutas de salida pueden perder fidelidad en su interpretación porcentual directa. Implementar una calibración isotónica o sigmoidea posterior como capa final del pipeline permitirá interpretar cada salida como una probabilidad exacta de ocurrencia en cohortes reales.  
* **Validación cruzada temporal por cohortes anuales:** en un despliegue universitario continuo, los datos deben evaluarse dividiendo temporalmente las promociones (por ejemplo, entrenar con cohortes 2018–2021 y validar sobre 2022–2023). Este esquema asegura que el modelo soporte desviaciones contextuales por inflación, cambios curriculares y transformaciones en las modalidades de admisión.

# **Anexo de Estudio: Glosario Esencial y Preguntas de Repaso**

## **Glosario técnico básico**

| Concepto técnico | Definición práctica en una sola frase |
| :---- | :---- |
| **Variable objetivo (*Target*)** | Fenómeno final que el algoritmo busca predecir (en nuestro proyecto: si el estudiante se graduará, desertará o seguirá rezagado). |
| **Variable nominal vs. discreta** | La nominal describe cualidades sin orden matemático (ej. carrera universitaria), mientras la discreta cuenta cantidades enteras (ej. materias aprobadas). |
| **Inflación de ceros** | Fenómeno estadístico donde una proporción desproporcionada de observaciones registra exactamente cero, distorsionando promedios y diagramas de caja. |
| **Curva ECDF** | Gráfico que muestra el porcentaje acumulado de individuos situados por debajo de determinado valor cuantitativo (como la edad de matrícula). |
| **Fuga de datos (*Data Leakage*)** | Error metodológico donde el modelo accede a información del conjunto de evaluación durante el entrenamiento, inflando su éxito aparente. |
| **Ingeniería de características** | Proceso analítico de calcular nuevas variables matemáticas con sentido de dominio para guiar al algoritmo sobre relaciones implícitas. |
| **Pipeline y ColumnTransformer** | Cadena automatizada que ejecuta transformaciones de preprocesamiento y modelado en un flujo estricto e irreprochable. |
| **Validación cruzada (*Cross-Validation*)** | Técnica que particiona los datos en múltiples pliegues de entrenamiento y validación para estimar el rendimiento real sin depender del azar. |
| **Recall vs. Precision** | Recall mide qué porcentaje de desertores reales capturamos; Precisión mide qué porcentaje de nuestras alertas correspondía a deserciones verdaderas. |
| **F2-Score** | Métrica de balance armónico que prioriza cuatro veces más la cobertura de casos reales (*Recall*) por encima de la precisión de las alertas. |
| **PR-AUC** | Área bajo la curva Precisión-Recall; sintetiza la precisión del modelo en todas las graduaciones de corte cuando la clase es minoritaria. |
| **Hiperparámetros** | Perillas y reglas estructurales del clasificador configuradas manualmente por el científico de datos antes del entrenamiento. |
| **Importancia por permutación** | Evaluación de impacto que baraja aleatoriamente los valores de una columna en la prueba para medir cuánto se deteriora la predicción. |
| **Valores SHAP** | Puntuaciones de teoría de juegos que desglosan la aportación positiva o negativa de cada variable sobre la probabilidad individual predicha. |
| **Serialización (*joblib*)** | Proceso de empaquetar en un archivo binario los modelos y tuberías entrenados para reutilizarlos en producción sin reentrenar. |

## **Preguntas cortas de autoevaluación para discusión grupal**

1. *¿Por qué un modelo entrenado únicamente con las clases Graduate y Dropout fallaría al ser implementado sobre una cohorte viva de estudiantes universitarios?*  
2. *Si un estudiante aprueba 5 de 6 materias en su primer año, pero adeuda la matrícula institucional y entra en mora, ¿qué comportamiento predictivo tendería a exhibir el modelo según las interacciones observadas y los valores SHAP?*  
3. *¿Cuál es la razón matemática y pedagógica para preferir el F2-Score por encima de la exactitud global (Accuracy) al evaluar un sistema de alerta temprana de deserción?*  
4. *¿Por qué normalizamos al 100% las barras al analizar variables binarias en lugar de examinar gráficos tradicionales de recuento absoluto?*  
5. *Si un compañero de clase sugiere aplicar StandardScaler directamente sobre todo el dataset antes de dividirlo con train\_test\_split, ¿qué problema metodológico se estaría introduciendo y cómo lo resuelve el Pipeline?*

