# 📝 Bitácora de Uso de Inteligencia Artificial Generativa

**Proyecto:** Campo Verde Predict  
**Asignatura:** Módulo IV, Submódulo 2 — Aplica aprendizaje automático a un conjunto de datos  

---

## 1. Herramientas Utilizadas

* **Gemini (Google AI):** Apoyo en la planeación de arquitectura, generación de datos sintéticos controlados, estructuración del pipeline en `scikit-learn` y diseño de la interfaz en `Streamlit`.
* **Entorno local (Python 3 / VS Code / PyCharm):** Ejecución, verificación de métricas reales, pruebas de interfaz y depuración.

---

## 2. Registro de Instrucciones (Prompts), Resultados y Verificaciones

| Fecha | Herramienta | Ejemplo de Prompt / Instrucción | Resultado Aprovechado | Verificación y Correcciones Realizadas por el Equipo |
| :--- | :--- | :--- | :--- | :--- |
| 14/12/2026 | Gemini | *"Genera un conjunto de datos sintético agrícola con 600 registros que incluya temperatura, humedad del aire, humedad del suelo, pH y lluvia, con valores faltantes para practicar limpieza."* | Script de generación en `NumPy` y `Pandas` con 4 clases de estado del cultivo y lámina de riego. | Verificamos los rangos agronómicos (ej. pH entre 5.0 y 8.0) y ajustamos el porcentaje de ruido al 4% para evitar sobreajuste artificial (100% de exactitud irreal). |
| 14/12/2026 | Gemini | *"Crea un pipeline en scikit-learn con SimpleImputer y RandomForest que guarde los modelos y exporte métricas reales en JSON."* | Código modular en `src/entrenar_modelos.py` usando `train_test_split` estratificado (80/20). | Ejecutamos el script localmente y comprobamos que la matriz de confusión sumara exactamente los 120 registros de prueba (Accuracy: 92.50%, MAE: 0.39 mm). |
| 14/12/2026 | Gemini | *"Diseña una interfaz interactiva en Streamlit con sliders para simular sensores, gráficas en Seaborn y una pestaña de evaluación."* | Estructura multipestaña en `app.py` con simulador en tiempo real y proyección a 7 días. | Probamos combinaciones extremas en los sliders (ej. humedad 12% y temperatura 39 °C) para confirmar que la alerta cambiara dinámicamente a *Estrés Hídrico y Térmico*. |

---

## 3. Declaración de Ética y Privacidad

* No se introdujeron datos personales, escolares confidenciales ni información sensible de terceros en las herramientas de IA.
* Todos los resultados y métricas reportados en la aplicación provienen directamente de la ejecución real del código Python sobre el conjunto de datos del proyecto.
