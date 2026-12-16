# 🌱 Campo Verde Predict | Decisiones Ambientales Inteligentes

**Institución:** CBTIS No. 72 — Carrera Técnica en Ciencia de Datos e Información  
**Módulo IV, Submódulo 2:** Aplica aprendizaje automático a un conjunto de datos (Quinto Semestre)  
**Docente:** Oscar Pérez Olan  
**Fecha de entrega:** Martes 15 de diciembre de 2026  

---

## 1. Integrantes y Contribución del Equipo

| Integrante | Rol Principal | Contribuciones Específicas |
| :--- | :--- | :--- |
| **Guillermo Gadiel Uc Poot** (Integrante 1) | Ciencia de Datos y Modelado ML | Diseño del conjunto de datos sintético, limpieza e imputación de valores faltantes, entrenamiento y validación de modelos `RandomForest` en `scikit-learn` y redacción técnica. |
| **Julio Yael Huchin Sáens** (Integrante 2) | Desarrollo de Interfaz y Pruebas | Implementación de la aplicación interactiva en `Streamlit`, diseño de visualizaciones dinámicas con `Seaborn`/`Matplotlib`, pruebas de usuario y bitácora de IA. |

---

## 2. Problema y Objetivo

* **Problema:** El riego agrícola empírico sin análisis de variables ambientales genera sobreconsumo de agua o pérdidas por estrés hídrico y térmico.
* **Objetivo:** Desarrollar una aplicación interactiva capaz de diagnosticar el estado ambiental del cultivo y recomendar la cantidad exacta de riego (en milímetros) utilizando modelos de aprendizaje automático supervisado.

---

## 3. Descripción de los Datos

* **Origen y naturaleza:** Conjunto de datos **sintético** (`data/datos_agricolas_sinteticos.csv`) compuesto por **600 registros** simulados bajo reglas agronómicas con un 4% de ruido estadístico y valores faltantes intencionales (~2%) para demostrar el proceso de limpieza.
* **Variables:**
  * `temperatura_c`: Temperatura ambiente en grados Celsius (°C).
  * `humedad_aire_pct`: Humedad relativa del aire (%).
  * `humedad_suelo_pct`: Humedad volumétrica del suelo (%).
  * `ph_suelo`: Nivel de acidez o alcalinidad del suelo (escala 4.8 a 8.2).
  * `precipitacion_mm`: Lluvia acumulada reciente en milímetros (mm).
  * `estado_cultivo` *(Variable objetivo de clasificación)*: `Saludable / Óptimo`, `Alerta Ambiental (pH/Temp)`, `Requiere Riego`, `Estrés Hídrico y Térmico`.
  * `riego_sugerido_mm` *(Variable objetivo de regresión)*: Lámina de agua recomendada en mm.

---

## 4. Metodología y Resultados Comprobables

1. **Preparación:** Detección de valores nulos en `temperatura_c` (12 nulos) y `ph_suelo` (15 nulos), imputados mediante la **mediana** dentro de un `Pipeline` para evitar fuga de datos (*data leakage*).
2. **División de datos:** 80% entrenamiento (480 registros) y 20% prueba estratificada (120 registros) con `random_state=42`.
3. **Modelos implementados:**
   * `RandomForestClassifier` (`n_estimators=150`, `max_depth=8`): alcanzó una **exactitud (Accuracy) de 92.50%** en el conjunto de prueba.
   * `RandomForestRegressor` (`n_estimators=150`, `max_depth=8`): alcanzó un **Error Absoluto Medio (MAE) de 0.39 mm** y un coeficiente **$R^2 = 0.9826$**.
4. **Variables más influyentes:** `ph_suelo` (30.5%), `temperatura_c` (28.3%) y `humedad_suelo_pct` (23.7%).

---

## 5. Instrucciones de Ejecución Local

1. Abrir una terminal dentro de la carpeta `proyecto_campo_verde`.
2. Instalar las dependencias necesarias:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Opcional)* Ejecutar el script de entrenamiento para regenerar modelos y métricas:
   ```bash
   python src/entrenar_modelos.py
   ```
4. Iniciar la aplicación interactiva:
   ```bash
   streamlit run app.py
   ```
5. Se abrirá automáticamente en el navegador en `http://localhost:8501`.

---

## 6. Conclusiones y Limitaciones

* **Conclusión:** La integración de un modelo de clasificación junto con uno de regresión permite ofrecer tanto un diagnóstico claro del cultivo como una acción cuantitativa de riego en tiempo real.
* **Limitaciones:** Al emplear datos sintéticos, los patrones responden a reglas simuladas. Para uso productivo en campo se requiere calibración con sensores físicos y diferenciación por especie vegetal.
