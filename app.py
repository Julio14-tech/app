"""
Campo Verde Predict | Sistema Inteligente de Monitoreo y Decisión Agrícola
Aplicación Interactiva - Proyecto Final Integrador (CBTIS No. 72)
Módulo IV. Submódulo 2: Aplica aprendizaje automático a un conjunto de datos
"""

import os
import subprocess
import sys
import streamlit as st

# --- Arranque automático si se ejecuta directamente con el botón ▶ de VS Code ---
if __name__ == "__main__" and not st.runtime.exists():
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)],
        check=False,
    )
    sys.exit(0)

import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn

from src.entrenar_modelos import FEATURES, ejecutar_pipeline

# Configuración de página
st.set_page_config(
    page_title="Campo Verde Predict | ML Agrícola",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos personalizados
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(90deg, #1b4332 0%, #2d6a4f 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        opacity: 0.92;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "datos_agricolas_sinteticos.csv")
CLS_PATH = os.path.join(BASE_DIR, "models", "modelo_clasificador.joblib")
REG_PATH = os.path.join(BASE_DIR, "models", "modelo_regresor.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metricas_evaluacion.json")
VERSION_PATH = os.path.join(BASE_DIR, "models", "sklearn_version.txt")


@st.cache_data
def cargar_datos():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def cargar_modelos_y_metricas():
    version_actual = sklearn.__version__
    version_guardada = ""
    if os.path.exists(VERSION_PATH):
        with open(VERSION_PATH, "r", encoding="utf-8") as f:
            version_guardada = f.read().strip()

    necesita_entrenar = (
        not (os.path.exists(CLS_PATH) and os.path.exists(REG_PATH) and os.path.exists(METRICS_PATH))
        or version_guardada != version_actual
    )

    if not necesita_entrenar:
        try:
            clf = joblib.load(CLS_PATH)
            reg = joblib.load(REG_PATH)
            muestra_test = pd.DataFrame(
                [[28.0, 70.0, 35.0, 6.5, 0.0]],
                columns=FEATURES,
            )
            _ = clf.predict(muestra_test)
            _ = reg.predict(muestra_test)
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metricas = json.load(f)
            return clf, reg, metricas
        except Exception:
            necesita_entrenar = True

    if necesita_entrenar:
        ejecutar_pipeline()
        with open(VERSION_PATH, "w", encoding="utf-8") as f:
            f.write(version_actual)

    clf = joblib.load(CLS_PATH)
    reg = joblib.load(REG_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metricas = json.load(f)
    return clf, reg, metricas


df = cargar_datos()
clf, reg, metricas = cargar_modelos_y_metricas()

# Encabezado principal
st.markdown(
    """
    <div class="main-header">
        <h1>🌱 Campo Verde Predict | Decisiones Ambientales Inteligentes</h1>
        <p>CBTIS No. 72 • Ciencia de Datos e Información (Módulo IV, Submódulo 2) • Aprendizaje Automático Aplicado</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Barra lateral de navegación
with st.sidebar:
    st.image("https://img.icons8.com/color/96/sprout.png", width=64)
    st.title("Navegación")
    seccion = st.radio(
        "Selecciona un módulo:",
        [
            "1. Simulador y Predicción ML",
            "2. Exploración y Limpieza de Datos",
            "3. Evaluación y Métricas del Modelo",
            "4. Acerca del Proyecto y Limitaciones",
        ],
    )
    st.divider()
    st.info(
        "**Nota sobre los datos:** Este proyecto utiliza un conjunto de **600 registros sintéticos** "
        "generados bajo criterios agronómicos simulados con fines educativos."
    )

# ==============================================================================
# SECCIÓN 1: SIMULADOR INTERACTIVO DE PREDICCIÓN
# ==============================================================================
if seccion == "1. Simulador y Predicción ML":
    st.subheader("Simulador Ambiental en Tiempo Real")
    st.write(
        "Ajusta los parámetros de los sensores agrícolas para predecir el **estado del cultivo** "
        "(Clasificación) y la **lámina de riego recomendada** (Regresión)."
    )

    col_inputs, col_results = st.columns([1.05, 1.35], gap="large")

    with col_inputs:
        st.markdown("#### Parámetros de Entrada (Sensores)")
        temp = st.slider("🌡️ Temperatura Ambiente (°C)", min_value=14.0, max_value=42.0, value=28.4, step=0.1)
        hum_aire = st.slider("☁️ Humedad Relativa del Aire (%)", min_value=20.0, max_value=100.0, value=72.0, step=0.5)
        hum_suelo = st.slider("💧 Humedad del Suelo (%)", min_value=10.0, max_value=75.0, value=36.0, step=0.5)
        ph = st.slider("🧪 pH del Suelo", min_value=4.8, max_value=8.2, value=6.5, step=0.05)
        lluvia = st.slider("🌧️ Precipitación Reciente (mm)", min_value=0.0, max_value=35.0, value=0.0, step=0.5)

        entrada_usuario = pd.DataFrame(
            [
                {
                    "temperatura_c": temp,
                    "humedad_aire_pct": hum_aire,
                    "humedad_suelo_pct": hum_suelo,
                    "ph_suelo": ph,
                    "precipitacion_mm": lluvia,
                }
            ]
        )

    with col_results:
        st.markdown("#### Resultados del Modelo Random Forest")
        pred_clase = clf.predict(entrada_usuario)[0]
        proba_clases = clf.predict_proba(entrada_usuario)[0]
        clases_modelo = clf.classes_
        confianza = float(np.max(proba_clases) * 100)
        pred_riego = max(0.0, float(reg.predict(entrada_usuario)[0]))

        c1, c2 = st.columns(2)
        with c1:
            if pred_clase == "Saludable / Óptimo":
                st.success(f"**Estado del Cultivo:**\n\n### {pred_clase}\nConfianza: **{confianza:.1f}%**")
            elif pred_clase == "Requiere Riego":
                st.warning(f"**Estado del Cultivo:**\n\n### {pred_clase}\nConfianza: **{confianza:.1f}%**")
            else:
                st.error(f"**Estado del Cultivo:**\n\n### {pred_clase}\nConfianza: **{confianza:.1f}%**")

        with c2:
            st.info(
                f"**Recomendación de Riego:**\n\n### {pred_riego:.1f} mm\n"
                f"{'Aplicar riego programado' if pred_riego > 2.0 else 'No requiere riego inmediato'}"
            )

        st.markdown("##### Distribución de Probabilidad por Categoría")
        df_probs = pd.DataFrame({"Estado": clases_modelo, "Probabilidad (%)": proba_clases * 100})
        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        sns.barplot(
            data=df_probs,
            x="Probabilidad (%)",
            y="Estado",
            hue="Estado",
            palette="Greens_d",
            legend=False,
            ax=ax,
        )
        ax.set_xlim(0, 105)
        for i, v in enumerate(df_probs["Probabilidad (%)"]):
            ax.text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=9)
        ax.set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("##### Proyección de Humedad del Suelo (Próximos 7 días sin lluvia adicional)")
        dias = ["Hoy", "Día +1", "Día +2", "Día +3", "Día +4", "Día +5", "Día +6"]
        evaporacion_diaria = max(0.8, (temp - 15) * 0.14)
        proyeccion = [hum_suelo]
        actual = hum_suelo + (pred_riego * 0.45)
        for d in range(1, 7):
            actual = max(10.0, actual - evaporacion_diaria)
            proyeccion.append(round(actual, 1))

        fig2, ax2 = plt.subplots(figsize=(6.5, 2.4))
        ax2.plot(dias, proyeccion, marker="o", color="#2d6a4f", linewidth=2.2)
        ax2.axhline(28, color="#d9534f", linestyle="--", linewidth=1.2, label="Umbral crítico (28%)")
        ax2.fill_between(dias, proyeccion, 10, color="#95d5b2", alpha=0.25)
        ax2.set_ylim(8, 75)
        ax2.set_ylabel("Humedad (%)")
        ax2.legend(loc="upper right", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig2)

# ==============================================================================
# SECCIÓN 2: EXPLORACIÓN Y PREPARACIÓN DE DATOS (EDA)
# ==============================================================================
elif seccion == "2. Exploración y Limpieza de Datos":
    st.subheader("Preparación, Limpieza y Análisis Exploratorio (EDA)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total de Registros", metricas["total_registros"])
    m2.metric("Variables Predictoras", len(FEATURES))
    m3.metric("Nulos Imputados (Temp)", metricas["valores_faltantes_detectados"]["temperatura_c"])
    m4.metric("Nulos Imputados (pH)", metricas["valores_faltantes_detectados"]["ph_suelo"])

    st.markdown(
        """
        **Proceso de limpieza aplicado:**
        1. Inspección de valores faltantes (`NaN`) en sensores de temperatura y pH del suelo.
        2. Eliminación de registros duplicados para evitar fuga de datos entre entrenamiento y prueba.
        3. Imputación estadística mediante **mediana** dentro del `Pipeline` de `scikit-learn` (evitando *data leakage*).
        """
    )

    tab1, tab2, tab3 = st.tabs(["Vista del Dataset", "Distribuciones y Correlación", "Relación Humedad vs Riego"])

    with tab1:
        filtro_estado = st.multiselect(
            "Filtrar por estado del cultivo:",
            options=df["estado_cultivo"].unique().tolist(),
            default=df["estado_cultivo"].unique().tolist(),
        )
        df_filtrado = df[df["estado_cultivo"].isin(filtro_estado)]
        st.dataframe(df_filtrado.head(50), use_container_width=True)
        st.caption(f"Mostrando primeros 50 de {len(df_filtrado)} registros filtrados.")

    with tab2:
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Conteo por Estado del Cultivo**")
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            sns.countplot(
                data=df,
                y="estado_cultivo",
                order=df["estado_cultivo"].value_counts().index,
                hue="estado_cultivo",
                palette="viridis",
                legend=False,
                ax=ax,
            )
            ax.set_xlabel("Cantidad de registros")
            ax.set_ylabel("")
            plt.tight_layout()
            st.pyplot(fig)

        with c_right:
            st.markdown("**Matriz de Correlación Numérica**")
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            corr = df[FEATURES + ["riego_sugerido_mm"]].corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", cbar=False, ax=ax)
            plt.tight_layout()
            st.pyplot(fig)

    with tab3:
        st.markdown("**Dispersión: Humedad del Suelo vs. Riego Sugerido (mm)**")
        fig, ax = plt.subplots(figsize=(8, 3.8))
        sns.scatterplot(
            data=df,
            x="humedad_suelo_pct",
            y="riego_sugerido_mm",
            hue="estado_cultivo",
            alpha=0.75,
            ax=ax,
        )
        ax.set_xlabel("Humedad del Suelo (%)")
        ax.set_ylabel("Riego Sugerido (mm)")
        plt.tight_layout()
        st.pyplot(fig)

# ==============================================================================
# SECCIÓN 3: EVALUACIÓN Y MÉTRICAS DEL MODELO
# ==============================================================================
elif seccion == "3. Evaluación y Métricas del Modelo":
    st.subheader("Evaluación Metodológica en Conjunto de Prueba (20%)")
    st.write(
        f"Los modelos fueron entrenados con **{metricas['registros_entrenamiento']} registros** (80%) "
        f"y evaluados con **{metricas['registros_prueba']} registros** (20%) nunca vistos durante el entrenamiento."
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Exactitud (Accuracy) Clasificador", f"{metricas['exactitud_clasificador']*100:.2f}%")
    k2.metric("Error Absoluto Medio (MAE) Riego", f"{metricas['mae_regresor_mm']:.2f} mm")
    k3.metric("Coeficiente R² Regresor", f"{metricas['r2_regresor']:.4f}")

    c_mat, c_imp = st.columns(2)
    with c_mat:
        st.markdown("#### Matriz de Confusión (Clasificación)")
        cm = np.array(metricas["matriz_confusion"])
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Greens",
            xticklabels=metricas["clases"],
            yticklabels=metricas["clases"],
            ax=ax,
        )
        plt.xticks(rotation=25, ha="right", fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        ax.set_xlabel("Predicción del Modelo")
        ax.set_ylabel("Valor Real")
        plt.tight_layout()
        st.pyplot(fig)

    with c_imp:
        st.markdown("#### Importancia de Variables (Feature Importance)")
        imp_df = pd.DataFrame(
            {
                "Variable": list(metricas["importancia_variables"].keys()),
                "Importancia": list(metricas["importancia_variables"].values()),
            }
        ).sort_values("Importancia", ascending=False)

        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        sns.barplot(data=imp_df, x="Importancia", y="Variable", hue="Variable", palette="crest", legend=False, ax=ax)
        for i, v in enumerate(imp_df["Importancia"]):
            ax.text(v + 0.005, i, f"{v*100:.1f}%", va="center", fontsize=9)
        ax.set_xlim(0, max(imp_df["Importancia"]) * 1.2)
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("#### Reporte Detallado por Clase")
    rep_df = pd.DataFrame(metricas["reporte_clasificacion"]).transpose()
    st.dataframe(rep_df.round(3), use_container_width=True)

# ==============================================================================
# SECCIÓN 4: ACERCA DEL PROYECTO Y LIMITACIONES
# ==============================================================================
else:
    st.subheader("Definición del Problema, Metodología y Limitaciones")
    st.markdown(
        """
        ### 1. Problema y Objetivo
        * **Necesidad atendida:** En la agricultura regional, las decisiones de riego suelen tomarse de forma empírica,
          provocando desperdicio de agua o estrés hídrico en los cultivos.
        * **Beneficiarios:** Productores agrícolas locales, técnicos agropecuarios y estudiantes de Ciencia de Datos.
        * **Objetivo:** Demostrar cómo el aprendizaje automático supervisado permite clasificar el estado fitosanitario
          ambiental y estimar la lámina de riego óptima a partir de lecturas básicas de sensores.

        ### 2. Justificación del Algoritmo (`Random Forest`)
        * Se eligió **Bosque Aleatorio (Random Forest)** tanto para clasificación como para regresión porque captura
          relaciones no lineales entre temperatura, humedad y pH sin requerir escalado estricto, es robusto ante ruido
          y permite interpretar la importancia de cada variable ambiental.

        ### 3. Limitaciones Identificadas
        * **Origen sintético de los datos:** El dataset fue generado mediante simulación matemática para fines académicos;
          antes de desplegarse en una parcela real debe reentrenarse con lecturas históricas de sensores IoT reales.
        * **Variables no incluidas:** No considera el tipo específico de cultivo (maíz, hortalizas, cítricos), etapa
          fenológica ni textura del suelo (arcilloso vs. arenoso), factores clave en agronomía real.
        """
    )
