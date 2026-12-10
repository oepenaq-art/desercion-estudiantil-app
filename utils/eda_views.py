from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from transformadores import IngenieriaAcademica
from utils.catalogs import BINARY_LABELS, FEATURE_LABELS_ES, NOMINAL_CATALOGS, formatear_codigo_nominal
from utils.data_loader import (
    COLORES_TARGET,
    ORDEN_TARGET,
    VARS_BINARIAS,
    VARS_CONTINUAS,
    VARS_DISCRETAS,
    VARS_NOMINALES,
    VARS_NUMERICAS_ORIGINALES,
    VARS_ORDINALES,
)


def _aplicar_layout_base(fig: go.Figure, title: str = "", height: int = 460) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A"), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B", size=12),
        height=height,
        margin=dict(l=40, r=25, t=65, b=40),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    return fig


def calcular_tablas_paso1(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Calcula exactamente las tablas descriptivas del Paso 1 (Celdas 1 y 3)."""
    resumen_target = pd.concat(
        [
            df["Target"].value_counts().rename("Conteo"),
            (df["Target"].value_counts(normalize=True) * 100).round(2).rename("Porcentaje (%)"),
        ],
        axis=1,
    ).reset_index().rename(columns={"index": "Target"})

    tabla_continuas = (
        df[VARS_CONTINUAS]
        .describe()
        .T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
        .round(2)
    )
    tabla_continuas.insert(0, "Descripción", [FEATURE_LABELS_ES.get(c, c) for c in tabla_continuas.index])

    tabla_discretas = (
        df[VARS_DISCRETAS + VARS_ORDINALES]
        .describe()
        .T[["count", "mean", "std", "min", "50%", "max"]]
        .round(2)
    )
    tabla_discretas.insert(0, "Descripción", [FEATURE_LABELS_ES.get(c, c) for c in tabla_discretas.index])

    tabla_binarias = pd.DataFrame(
        {
            "Descripción": [FEATURE_LABELS_ES.get(c, c) for c in VARS_BINARIAS],
            "Conteo_1": df[VARS_BINARIAS].sum().astype(int),
            "Porcentaje_1 (%)": (df[VARS_BINARIAS].mean() * 100).round(2),
            "Porcentaje_0 (%)": ((1 - df[VARS_BINARIAS].mean()) * 100).round(2),
        }
    )

    filas_nom = []
    for col in VARS_NOMINALES:
        moda_cod = int(df[col].mode()[0])
        freq_moda = float((df[col].astype(int) == moda_cod).mean() * 100)
        filas_nom.append(
            {
                "Variable": col,
                "Descripción": FEATURE_LABELS_ES.get(col, col),
                "Categorías únicas": int(df[col].nunique()),
                "Moda (código)": moda_cod,
                "Etiqueta moda": NOMINAL_CATALOGS.get(col, {}).get(moda_cod, f"Código {moda_cod}"),
                "Frecuencia moda (%)": round(freq_moda, 2),
            }
        )
    tabla_nominales = pd.DataFrame(filas_nom).set_index("Variable")

    return {
        "target": resumen_target,
        "continuas": tabla_continuas,
        "discretas": tabla_discretas,
        "binarias": tabla_binarias,
        "nominales": tabla_nominales,
    }


def calcular_correlaciones_pearson_eda(df: pd.DataFrame) -> pd.Series:
    target_bin = (df["Target"] == "Dropout").astype(int)
    return df[VARS_NUMERICAS_ORIGINALES].corrwith(target_bin).sort_values()


def calcular_datos_riesgo_2sem(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["Curricular units 2nd sem (approved)"] <= 8].copy()
    sub["es_dropout"] = (sub["Target"] == "Dropout").astype(int)
    riesgo = sub.groupby("Curricular units 2nd sem (approved)")["es_dropout"].agg(["mean", "count"])
    riesgo["pct_dropout"] = riesgo["mean"] * 100
    return riesgo


def _clasificar_perfil_financiero(fila: pd.Series) -> str:
    if int(fila["Tuition fees up to date"]) == 0:
        return "1. Matrícula atrasada"
    if int(fila["Debtor"]) == 1:
        return "2. Deudor (matrícula al día)"
    if int(fila["Scholarship holder"]) == 1:
        return "4. Becado (al día)"
    return "3. Regular sin beca (al día)"


def _clasificar_tramo_aprobadas(n: int | float) -> str:
    n_int = int(n)
    if n_int == 0:
        return "0 materias"
    if n_int <= 2:
        return "1–2 materias"
    if n_int <= 4:
        return "3–4 materias"
    if n_int == 5:
        return "5 materias"
    return "6+ materias"


def calcular_heatmaps_paso3(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calcula la matriz de Spearman (16x16) y el mapa de riesgo bivariado (4x5) de Celda 21."""
    df_hm = IngenieriaAcademica().transform(df.copy())
    df_hm["Dropout (1=Sí)"] = (df_hm["Target"] == "Dropout").astype(int)
    df_hm = df_hm.rename(
        columns={
            "tasa_aprobacion_2sem": "Tasa aprob. 2do sem",
            "tasa_aprobacion_1sem": "Tasa aprob. 1er sem",
            "delta_tasa_aprobacion": "Delta tasa aprob.",
            "alerta_financiera": "Alerta financiera",
        }
    )

    vars_heatmap = [
        "Dropout (1=Sí)",
        "Tasa aprob. 2do sem",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Tasa aprob. 1er sem",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Delta tasa aprob.",
        "Tuition fees up to date",
        "Alerta financiera",
        "Debtor",
        "Scholarship holder",
        "Age at enrollment",
        "Gender",
        "Daytime/evening attendance",
        "Admission grade",
    ]
    corr_spearman = df_hm[vars_heatmap].corr(method="spearman")

    df_hm["Perfil_Financiero"] = df_hm.apply(_clasificar_perfil_financiero, axis=1)
    orden_perfiles = [
        "1. Matrícula atrasada",
        "2. Deudor (matrícula al día)",
        "3. Regular sin beca (al día)",
        "4. Becado (al día)",
    ]
    df_hm["Perfil_Financiero"] = pd.Categorical(
        df_hm["Perfil_Financiero"], categories=orden_perfiles, ordered=True
    )

    orden_tramos = ["0 materias", "1–2 materias", "3–4 materias", "5 materias", "6+ materias"]
    df_hm["Tramo_Aprob_2sem"] = pd.Categorical(
        df_hm["Curricular units 2nd sem (approved)"].apply(_clasificar_tramo_aprobadas),
        categories=orden_tramos,
        ordered=True,
    )

    tabla_tasa = (
        df_hm.pivot_table(
            index="Perfil_Financiero",
            columns="Tramo_Aprob_2sem",
            values="Dropout (1=Sí)",
            aggfunc="mean",
            observed=False,
        )
        * 100
    )
    tabla_n = df_hm.pivot_table(
        index="Perfil_Financiero",
        columns="Tramo_Aprob_2sem",
        values="Dropout (1=Sí)",
        aggfunc="count",
        observed=False,
    )
    return corr_spearman, tabla_tasa, tabla_n


# ==============================================================================
# VISTAS STREAMLIT PARA LAS 5 SUBPESTAÑAS DEL EDA DEL NOTEBOOK
# ==============================================================================


def render_eda_paso1(df: pd.DataFrame) -> None:
    st.markdown("### Paso 1: Carga de datos, auditoría de calidad y tipificación de variables")
    st.caption(
        "Replica íntegramente las Celdas 0–4 del notebook sobre el archivo CSV separado por `;` (`utf-8-sig`)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estudiantes (filas)", f"{df.shape[0]:,}")
    c2.metric("Variables predictoras", "36")
    c3.metric("Valores nulos", f"{int(df.isnull().sum().sum())}")
    c4.metric("Filas duplicadas", f"{int(df.duplicated().sum())}")

    tablas = calcular_tablas_paso1(df)

    st.markdown("#### Distribución de la variable objetivo (`Target`)")
    col_t1, col_t2 = st.columns([1.0, 1.4])
    with col_t1:
        st.dataframe(tablas["target"], width="stretch", hide_index=True)
        st.info(
            "**3 clases conservadas (`Graduate`, `Dropout`, `Enrolled`)**: mantener `Enrolled` evita perder "
            "información del rezago académico al cierre del periodo regular."
        )
    with col_t2:
        t_df = tablas["target"]
        fig_t = go.Figure(
            go.Bar(
                x=t_df["Target"],
                y=t_df["Porcentaje (%)"],
                text=[f"{r['Porcentaje (%)']:.2f}% ({r['Conteo']:,})" for _, r in t_df.iterrows()],
                textposition="outside",
                marker_color=[COLORES_TARGET.get(x, "#64748B") for x in t_df["Target"]],
            )
        )
        _aplicar_layout_base(fig_t, "Distribución porcentual de desenlaces (Target)", height=330)
        fig_t.update_yaxes(title_text="Porcentaje (%)", range=[0, 62])
        st.plotly_chart(fig_t, width="stretch")

    st.markdown("#### Tipificación estadística y resúmenes por familia de variables (Celda 3)")
    sub1, sub2, sub3, sub4 = st.tabs(
        [
            f"1. Continuas ({len(VARS_CONTINUAS)})",
            f"2. Discretas + Ordinal ({len(VARS_DISCRETAS) + len(VARS_ORDINALES)})",
            f"3. Binarias ({len(VARS_BINARIAS)})",
            f"4. Nominales ({len(VARS_NOMINALES)})",
        ]
    )
    with sub1:
        st.dataframe(tablas["continuas"], width="stretch")
    with sub2:
        st.dataframe(tablas["discretas"], width="stretch")
    with sub3:
        st.dataframe(tablas["binarias"], width="stretch")
    with sub4:
        st.dataframe(tablas["nominales"], width="stretch")

    with st.expander("🔍 Explorar registros del dataset crudo (`data_Curso_IA_Estudiantes.csv`)", expanded=False):
        filtro_target = st.multiselect(
            "Filtrar por desenlace (`Target`):",
            options=["Graduate", "Dropout", "Enrolled"],
            default=["Graduate", "Dropout", "Enrolled"],
            key="eda_p1_filter",
        )
        df_sub = df[df["Target"].isin(filtro_target)] if filtro_target else df
        st.caption(f"Mostrando primeros 200 registros de {len(df_sub):,} seleccionados.")
        st.dataframe(df_sub.head(200), width="stretch")

    st.success(
        "**Hallazgos iniciales del Paso 1:**\n"
        "- **Calidad estructural:** 4,424 registros únicos, 0 nulos y 0 duplicados.\n"
        "- **Diferencia de escalas:** `Admission grade` (95–190) vs promedios semestrales (0–18.88) y `GDP` (-4.06 a 3.51) → justifica `StandardScaler`.\n"
        "- **Baja varianza:** `Educational special needs` (1.15%), `International` (2.49%) y `Nacionality` (97.5% en código 1).\n"
        "- **Alta cardinalidad nominal:** `Father's occupation` (46 categorías), `Father's qualification` (34) y `Mother's occupation` (32) → justifica `OneHotEncoder(min_frequency=0.01)`."
    )


def render_eda_paso2_binarias_continuas(df: pd.DataFrame) -> None:
    st.markdown("### Paso 2A: Variables Binarias (Barras 100% Apiladas) y Variables Continuas (Boxplots)")
    st.caption("Replica exactamente las Celdas 6 y 8 del notebook.")

    titulos_binarias_cortos = {
        "Daytime/evening attendance": "Jornada",
        "Displaced": "Desplazado",
        "Educational special needs": "Nec. especiales",
        "Debtor": "Deudor",
        "Tuition fees up to date": "Matrícula al día",
        "Gender": "Género",
        "Scholarship holder": "Becado",
        "International": "Internacional",
    }

    # 1. Variables binarias 2x4 stacked bar 100%
    fig_bin = make_subplots(
        rows=2,
        cols=4,
        subplot_titles=[titulos_binarias_cortos.get(c, c) for c in VARS_BINARIAS],
        horizontal_spacing=0.08,
        vertical_spacing=0.22,
    )

    for idx, col in enumerate(VARS_BINARIAS):
        row = idx // 4 + 1
        c_pos = idx % 4 + 1
        ct_pct = pd.crosstab(df[col], df["Target"], normalize="index")[ORDEN_TARGET] * 100
        ct_cnt = pd.crosstab(df[col], df["Target"])[ORDEN_TARGET]
        etiquetas_x = [BINARY_LABELS[col].get(int(v), str(v)) for v in ct_pct.index]

        for target_cls in ORDEN_TARGET:
            fig_bin.add_trace(
                go.Bar(
                    name=target_cls,
                    x=etiquetas_x,
                    y=ct_pct[target_cls].values,
                    marker_color=COLORES_TARGET[target_cls],
                    customdata=ct_cnt[target_cls].values,
                    hovertemplate=(
                        f"<b>{col}</b><br>Valor: %{{x}}<br>"
                        f"{target_cls}: <b>%{{y:.1f}}%</b> (n=%{{customdata}})<extra></extra>"
                    ),
                    showlegend=(idx == 0),
                    legendgroup=target_cls,
                ),
                row=row,
                col=c_pos,
            )

    fig_bin.update_annotations(font_size=11)
    fig_bin.update_layout(
        barmode="stack",
        title=dict(
            text="Distribución de Target según Variables Binarias (% por categoría)",
            font=dict(size=15, color="#0F172A"),
            x=0.01,
            y=0.98,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
        height=680,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=45, r=20, t=115, b=45),
    )
    fig_bin.update_yaxes(range=[0, 100])
    fig_bin.update_yaxes(title_text="% Estudiantes", col=1)
    st.plotly_chart(fig_bin, width="stretch")

    st.divider()

    titulos_continuas_cortos = {
        "Previous qualification (grade)": "Nota previa (0–200)",
        "Admission grade": "Nota admisión (0–200)",
        "Curricular units 1st sem (grade)": "Nota promedio 1.er sem",
        "Curricular units 2nd sem (grade)": "Nota promedio 2.º sem",
        "Unemployment rate": "Tasa desempleo (%)",
        "Inflation rate": "Tasa inflación (%)",
        "GDP": "Crecimiento PIB (GDP)",
    }

    # 2. Variables continuas 2x4 boxplots
    fig_cont = make_subplots(
        rows=2,
        cols=4,
        subplot_titles=[titulos_continuas_cortos.get(c, c) for c in VARS_CONTINUAS] + [""],
        horizontal_spacing=0.07,
        vertical_spacing=0.18,
    )
    for idx, col in enumerate(VARS_CONTINUAS):
        row = idx // 4 + 1
        c_pos = idx % 4 + 1
        for target_cls in ORDEN_TARGET:
            vals = df.loc[df["Target"] == target_cls, col]
            fig_cont.add_trace(
                go.Box(
                    y=vals,
                    name=target_cls,
                    marker_color=COLORES_TARGET[target_cls],
                    legendgroup=target_cls,
                    showlegend=(idx == 0),
                    boxmean=True,
                ),
                row=row,
                col=c_pos,
            )

    fig_cont.update_annotations(font_size=11)
    fig_cont.update_layout(
        title=dict(
            text="Distribución de Variables Continuas por Desenlace (Target)",
            font=dict(size=15, color="#0F172A"),
            x=0.01,
            y=0.98,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
        height=660,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=45, r=20, t=115, b=40),
    )
    st.plotly_chart(fig_cont, width="stretch")

    st.info(
        "**Lectura financiera y demográfica clave (Celda 15):** Quienes presentan **matrícula atrasada** "
        "(`Tuition fees up to date = 0`) abandonan en un **86.6%** (vs. **24.7%** al día). Los **deudores** "
        "desertan en **62.0%**, mientras que los **becados** apenas en **12.2%**. Asimismo, el género masculino (`1`) "
        "registra **45.1%** de deserción frente a **25.1%** en femenino (`0`)."
    )


def render_eda_paso2_discretas_ecdf(df: pd.DataFrame) -> None:
    st.markdown("### Paso 2B: Variables Discretas (Conteo Normalizado), ECDF Etaria y Punto de Quiebre")
    st.caption("Replica exactamente las Celdas 10 y 12 del notebook.")

    discretas_conteo = [
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (approved)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (approved)",
    ]

    fig_disc = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[FEATURE_LABELS_ES.get(c, c) for c in discretas_conteo],
        horizontal_spacing=0.08,
        vertical_spacing=0.20,
    )

    x_rango = list(range(0, 11))
    for idx, col in enumerate(discretas_conteo):
        row = idx // 2 + 1
        c_pos = idx % 2 + 1
        for target_cls in ORDEN_TARGET:
            sub = df.loc[df["Target"] == target_cls, col]
            pcts = [(sub == val).mean() * 100 for val in x_rango]
            fig_disc.add_trace(
                go.Bar(
                    name=target_cls,
                    x=x_rango,
                    y=pcts,
                    marker_color=COLORES_TARGET[target_cls],
                    legendgroup=target_cls,
                    showlegend=(idx == 0),
                    hovertemplate=f"{col}<br>Valor=%{{x}}: <b>%{{y:.1f}}%</b> dentro de {target_cls}<extra></extra>",
                ),
                row=row,
                col=c_pos,
            )

    fig_disc.update_layout(
        barmode="group",
        title=dict(
            text="Distribución Discreta Normalizada (% dentro de cada grupo)",
            font=dict(size=15, color="#0F172A"),
            x=0.01,
            y=0.98,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
        height=640,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=60, r=20, t=115, b=45),
    )
    fig_disc.update_xaxes(tickmode="linear", dtick=1, title_text="Materias (0–10)")
    fig_disc.update_yaxes(title_text="% del grupo")
    st.plotly_chart(fig_disc, width="stretch")

    st.divider()

    col_ecdf, col_umbral = st.columns(2)
    with col_ecdf:
        fig_ecdf = px.ecdf(
            df[df["Age at enrollment"] <= 55],
            x="Age at enrollment",
            color="Target",
            category_orders={"Target": ORDEN_TARGET},
            color_discrete_map=COLORES_TARGET,
        )
        fig_ecdf.add_vline(
            x=20,
            line_dash="dash",
            line_color="#475569",
            annotation_text="≤20 años",
            annotation_position="bottom right",
        )
        _aplicar_layout_base(fig_ecdf, "ECDF — Edad al Matricularse", height=455)
        fig_ecdf.update_layout(
            legend=dict(title_text="", orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
            margin=dict(l=45, r=20, t=95, b=55),
        )
        fig_ecdf.update_xaxes(title_text="Edad al matricularse (años)", range=[17, 55])
        fig_ecdf.update_yaxes(title_text="Proporción acumulada")
        st.plotly_chart(fig_ecdf, width="stretch")

    with col_umbral:
        riesgo_aprob = calcular_datos_riesgo_2sem(df)
        fig_riesgo = go.Figure(
            go.Bar(
                x=riesgo_aprob.index.astype(str),
                y=riesgo_aprob["pct_dropout"],
                marker_color="#d9534f",
                text=[f"{r['pct_dropout']:.1f}%<br>(n={int(r['count'])})" for _, r in riesgo_aprob.iterrows()],
                textposition="outside",
                hovertemplate=(
                    "Aprobadas 2.º sem: %{x}<br>"
                    "Tasa deserción: <b>%{y:.1f}%</b><extra></extra>"
                ),
            )
        )
        _aplicar_layout_base(
            fig_riesgo,
            "Deserción (%) por Aprobadas 2.º Sem",
            height=455,
        )
        fig_riesgo.update_layout(margin=dict(l=45, r=25, t=95, b=65))
        fig_riesgo.update_xaxes(title_text="Materias aprobadas (2.º sem)")
        fig_riesgo.update_yaxes(title_text="Tasa de deserción (%)", range=[0, 110])
        st.plotly_chart(fig_riesgo, width="stretch")

    st.warning(
        "**Inflación de ceros y punto de quiebre:** El **40.1%** de quienes desertan en 1.er semestre y el **51.2%** "
        "en 2.do semestre aprueban **0 materias**. Aprobar **0** materias en 2.do semestre dispara la deserción al "
        "**83.6%**, mientras que aprobar **6** materias la desploma al **6.6%**."
    )


def render_eda_paso2_nominales_pearson(df: pd.DataFrame) -> None:
    st.markdown("### Paso 2C: Variables Nominales (Top 10 Riesgo) y Ranking de Correlación de Pearson")
    st.caption("Replica exactamente la Celda 14 y las conclusiones diagnósticas de la Celda 15.")

    # Renderizar cada nominal con ancho amplio (2 arriba + 1 abajo, o ancho completo) para evitar recorte de etiquetas
    for col in ["Course", "Application mode", "Marital status"]:
        ct_pct = pd.crosstab(df[col], df["Target"], normalize="index")[ORDEN_TARGET] * 100
        ct_cnt = df[col].value_counts()
        ct_pct = ct_pct.sort_values("Dropout", ascending=True).tail(10)

        etiquetas = [formatear_codigo_nominal(col, cod) for cod in ct_pct.index]
        n_muestra = [int(ct_cnt.get(cod, 0)) for cod in ct_pct.index]

        fig_n = go.Figure()
        for target_cls in ORDEN_TARGET:
            fig_n.add_trace(
                go.Bar(
                    name=target_cls,
                    y=etiquetas,
                    x=ct_pct[target_cls].values,
                    orientation="h",
                    marker_color=COLORES_TARGET[target_cls],
                    customdata=list(zip(etiquetas, n_muestra)),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (n=%{customdata[1]})<br>"
                        f"{target_cls}: <b>%{{x:.1f}}%</b><extra></extra>"
                    ),
                )
            )
        fig_n.update_layout(
            barmode="stack",
            title=dict(
                text=f"Top 10 mayor deserción — {FEATURE_LABELS_ES.get(col, col)}",
                font=dict(size=13.5, color="#0F172A"),
                x=0.01,
                y=0.96,
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
            height=max(345, 42 * len(etiquetas) + 125),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
            margin=dict(l=20, r=25, t=110, b=40),
        )
        fig_n.update_xaxes(title_text="% Estudiantes", range=[0, 100])
        fig_n.update_yaxes(automargin=True)
        st.plotly_chart(fig_n, width="stretch")

    st.divider()

    correlaciones = calcular_correlaciones_pearson_eda(df)
    colores_corr = ["#d9534f" if val > 0 else "#2b7bba" for val in correlaciones.values]
    etiquetas_vars = [FEATURE_LABELS_ES.get(v, v) for v in correlaciones.index]

    fig_corr = go.Figure(
        go.Bar(
            x=correlaciones.values,
            y=etiquetas_vars,
            orientation="h",
            marker_color=colores_corr,
            text=[f"{v:+.3f}" for v in correlaciones.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Pearson r = <b>%{x:+.4f}</b><extra></extra>",
        )
    )
    fig_corr.add_vline(x=0, line_color="#0F172A", line_width=1.2)
    _aplicar_layout_base(
        fig_corr,
        "Correlación de Pearson (r) con Deserción (Dropout = 1)",
        height=660,
    )
    fig_corr.update_xaxes(title_text="Coeficiente de correlación (r)", range=[-0.72, 0.42])
    fig_corr.update_yaxes(automargin=True)
    fig_corr.update_layout(margin=dict(l=20, r=55, t=65, b=45))
    st.plotly_chart(fig_corr, width="stretch")

    st.success(
        "**Conclusiones diagnósticas hacia el Paso 3:**\n"
        "- En Pearson destacan como protectores el desempeño del 2.º semestre (`grade` $r = -0.572$, `approved` $r = -0.570$) "
        "seguido del 1.er semestre ($r = -0.481$ y $r = -0.479$), mientras `Age at enrollment` ($r = +0.254$) lidera los factores de riesgo numérico.\n"
        "- Carreras nocturnas/específicas (`9130` Equinicultura **55.3%**, `9119` Ingeniería Informática **54.1%**, `9991` Administración nocturna **50.7%**) "
        "y la vía **Mayores de 23 años (`39`)** (**55.4%**) duplican el abandono frente al promedio.\n"
        "- Categorías con muestras minúsculas ($n=1$, como modalidades `26` y `27`) justifican agrupar códigos raros con `min_frequency=0.01`."
    )


def render_eda_paso3_heatmaps(df: pd.DataFrame) -> None:
    st.markdown("### Paso 3: Validación Visual mediante Heatmaps (Spearman e Interacción Académico–Financiera)")
    st.caption(
        "Replica exactamente la Celda 21 y la interpretación de la Celda 22 tras crear las 8 variables de `IngenieriaAcademica`."
    )

    corr_spearman, tabla_tasa, tabla_n = calcular_heatmaps_paso3(df)

    # Máscara triangular inferior (incluyendo diagonal oculta) igual que Celda 21
    n_dim = len(corr_spearman)
    z_vals = corr_spearman.values.copy().astype(float)
    text_vals = [["" for _ in range(n_dim)] for _ in range(n_dim)]
    for i in range(n_dim):
        for j in range(n_dim):
            if j >= i:
                z_vals[i, j] = np.nan
            else:
                text_vals[i][j] = f"{corr_spearman.iloc[i, j]:.2f}"

    etiquetas_sp_cortas = [
        "Dropout (1=Sí)",
        "Tasa aprob. 2S",
        "2S aprobadas",
        "2S nota prom.",
        "Tasa aprob. 1S",
        "1S aprobadas",
        "1S nota prom.",
        "Delta tasa aprob.",
        "Matrícula al día",
        "Alerta financiera",
        "Deudor",
        "Becado",
        "Edad ingreso",
        "Género",
        "Jornada",
        "Nota admisión",
    ]
    fig_sp = go.Figure(
        go.Heatmap(
            z=z_vals,
            x=etiquetas_sp_cortas,
            y=etiquetas_sp_cortas,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=8),
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            zmid=0,
            hoverongaps=False,
            colorbar=dict(title="Spearman (ρ)"),
            hovertemplate="%{y} vs %{x}<br>ρ = <b>%{z:.3f}</b><extra></extra>",
        )
    )
    _aplicar_layout_base(
        fig_sp,
        "Heatmap 1: Correlación Monotónica (Spearman ρ)",
        height=780,
    )
    fig_sp.update_layout(margin=dict(l=15, r=15, t=65, b=95))
    fig_sp.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig_sp.update_xaxes(tickangle=-35, showgrid=False, automargin=True)
    st.plotly_chart(fig_sp, width="stretch")

    st.divider()

    # Heatmap 2: Interacción Académico - Financiera
    z_risk = tabla_tasa.values.astype(float)
    text_risk = []
    for i in range(tabla_tasa.shape[0]):
        fila_txt = []
        for j in range(tabla_tasa.shape[1]):
            tasa = tabla_tasa.iloc[i, j]
            cnt = int(tabla_n.iloc[i, j])
            fila_txt.append(f"{tasa:.1f}%<br>(n={cnt})" if pd.notnull(tasa) else "N/A")
        text_risk.append(fila_txt)

    fig_int = go.Figure(
        go.Heatmap(
            z=z_risk,
            x=list(tabla_tasa.columns),
            y=list(tabla_tasa.index),
            text=text_risk,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorscale="YlOrRd",
            zmin=0,
            zmax=100,
            xgap=3,
            ygap=3,
            colorbar=dict(title="Deserción (%)"),
            hovertemplate="<b>%{y}</b><br>2.º sem: %{x}<br>Deserción: <b>%{z:.1f}%</b><extra></extra>",
        )
    )
    _aplicar_layout_base(
        fig_int,
        "Heatmap 2: Interacción Académico–Financiera — Tasa Real de Deserción (%)",
        height=430,
    )
    fig_int.update_yaxes(autorange="reversed", title_text="Situación financiera", showgrid=False)
    fig_int.update_xaxes(title_text="Materias aprobadas en el 2.º semestre", showgrid=False)
    st.plotly_chart(fig_int, width="stretch")

    st.info(
        "**Validación de la Ingeniería de Características y efecto multiplicador (Celda 22):**\n"
        "1. `Tasa aprob. 2do sem` obtiene la correlación monotónica más fuerte de todo el estudio (**ρ = -0.62**), superando a las variables crudas; "
        "`Alerta financiera` alcanza **ρ = +0.38**.\n"
        "2. La alta colinealidad entre 1.er y 2.do semestre (**ρ = 0.89** en materias aprobadas) motiva regularización y modelos basados en árboles.\n"
        "3. Un estudiante con **matrícula atrasada** y **0 materias aprobadas** alcanza **97.0%** de deserción ($n=265$); incluso aprobando **6+** mantiene **44.2%** ($n=52$). "
        "En contraste, un **becado** que aprueba **6+** cae a apenas **3.0%** ($n=641$)."
    )
