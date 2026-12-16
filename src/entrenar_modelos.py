"""
Script de Preparación de Datos, Entrenamiento y Evaluación de Modelos
Proyecto Final Integrador - Módulo IV, Submódulo 2 (CBTIS No. 72)
Propuesta: Campo Verde Predict | Decisiones Ambientales Inteligentes
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "datos_agricolas_sinteticos.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURES = [
    "temperatura_c",
    "humedad_aire_pct",
    "humedad_suelo_pct",
    "ph_suelo",
    "precipitacion_mm",
]
TARGET_CLS = "estado_cultivo"
TARGET_REG = "riego_sugerido_mm"


def ejecutar_pipeline():
    df = pd.read_csv(DATA_PATH)
    nulos_por_columna = df[FEATURES].isnull().sum().to_dict()
    df_limpio = df.drop_duplicates().copy()

    X = df_limpio[FEATURES]
    y_cls = df_limpio[TARGET_CLS]
    y_reg = df_limpio[TARGET_REG]

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg, test_size=0.20, random_state=42, stratify=y_cls
    )

    pipeline_clasificador = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="median")),
            (
                "modelo",
                RandomForestClassifier(
                    n_estimators=150, max_depth=8, random_state=42
                ),
            ),
        ]
    )

    pipeline_regresor = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="median")),
            (
                "modelo",
                RandomForestRegressor(
                    n_estimators=150, max_depth=8, random_state=42
                ),
            ),
        ]
    )

    pipeline_clasificador.fit(X_train, y_cls_train)
    pipeline_regresor.fit(X_train, y_reg_train)

    y_cls_pred = pipeline_clasificador.predict(X_test)
    y_reg_pred = pipeline_regresor.predict(X_test)

    exactitud = float(accuracy_score(y_cls_test, y_cls_pred))
    reporte_cls = classification_report(y_cls_test, y_cls_pred, output_dict=True)
    clases = sorted(y_cls.unique().tolist())
    matriz_conf = confusion_matrix(y_cls_test, y_cls_pred, labels=clases).tolist()

    mae_riego = float(mean_absolute_error(y_reg_test, y_reg_pred))
    r2_riego = float(r2_score(y_reg_test, y_reg_pred))

    importancias = dict(
        zip(
            FEATURES,
            np.round(
                pipeline_clasificador.named_steps["modelo"].feature_importances_, 4
            ).tolist(),
        )
    )

    joblib.dump(pipeline_clasificador, os.path.join(MODELS_DIR, "modelo_clasificador.joblib"))
    joblib.dump(pipeline_regresor, os.path.join(MODELS_DIR, "modelo_regresor.joblib"))

    resumen_metricas = {
        "total_registros": int(len(df_limpio)),
        "registros_entrenamiento": int(len(X_train)),
        "registros_prueba": int(len(X_test)),
        "valores_faltantes_detectados": nulos_por_columna,
        "exactitud_clasificador": round(exactitud, 4),
        "mae_regresor_mm": round(mae_riego, 4),
        "r2_regresor": round(r2_riego, 4),
        "clases": clases,
        "matriz_confusion": matriz_conf,
        "reporte_clasificacion": reporte_cls,
        "importancia_variables": importancias,
    }

    with open(os.path.join(MODELS_DIR, "metricas_evaluacion.json"), "w", encoding="utf-8") as f:
        json.dump(resumen_metricas, f, indent=4, ensure_ascii=False)

    print("=== ENTRENAMIENTO COMPLETADO ===")
    print(f"Exactitud (Accuracy) Clasificador: {exactitud * 100:.2f}%")
    print(f"Error Absoluto Medio (MAE) Riego: {mae_riego:.2f} mm | R²: {r2_riego:.4f}")
    return resumen_metricas


if __name__ == "__main__":
    ejecutar_pipeline()
