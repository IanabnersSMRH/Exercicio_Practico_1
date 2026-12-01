# Detección de Fraude con Random Forest y AWS (EC2 + S3)

Práctica de Machine Learning ejecutada en una instancia Ubuntu de **AWS EC2** para simular transacciones bancarias (90% normales y 10% fraudes), aplicar escalado `StandardScaler`, optimizar un `RandomForestClassifier` mediante validación cruzada de 5 pliegues (`GridSearchCV` con métrica `roc_auc`), evaluar el modelo y serializar el modelo y el escalador (`.pkl`) para subirlos a **Amazon S3**.

---

## Descripción del proyecto

Este repositorio contiene la implementación de un pipeline de clasificación para la detección de transacciones fraudulentas desarrollado y ejecutado en un entorno virtual de Python sobre **Ubuntu en AWS EC2**.

El flujo abarca:
* Generación de un dataset sintético desbalanceado de 1,000 transacciones con 8 características (10% de clase `Fraude (1)`) y división estratificada (80% entrenamiento / 20% prueba)
* Estandarización de variables con `StandardScaler` ajustado en entrenamiento para evitar fuga de datos
* Optimización automática de hiperparámetros (`n_estimators`, `max_depth`, `criterion`) con `RandomForestClassifier(class_weight='balanced')` usando 5-Fold Cross Validation y `roc_auc`
* Evaluación final con matriz de confusión, reporte de clasificación y ROC-AUC score
* Serialización con `joblib` de `modelo_fraude_opt.pkl` y `scaler_fraude.pkl`, y carga de ambos artefactos hacia un bucket de **Amazon S3** mediante boto3

---

### Estructura del repositorio

* `practica_fraude_ec2.py`: Script principal del pipeline de entrenamiento, evaluación, serialización y subida a S3.
* `.gitignore`: Exclusión de entornos virtuales (`venv/`), archivos sensibles o credenciales y artefactos locales si aplica.
* `README.md`: Documentación de la práctica, resultados obtenidos, comentarios sobre métricas y conclusiones.

---

## Resultados obtenidos

* **Mejores hiperparámetros (`GridSearchCV`, 5-Fold):** `criterion='entropy'`, `max_depth=8`, `n_estimators=100`
* **Matriz de confusión:** `[[173, 6], [6, 15]]`
* **Clase `Fraude (1)`:** `precision: 0.71`, `recall: 0.71`, `f1-score: 0.71` (soporte: 21)
* **Clase `Normal (0)`:** `precision: 0.97`, `recall: 0.97`, `f1-score: 0.97` (soporte: 179)
* **Accuracy general:** `0.94`
* **ROC-AUC Score:** `0.8319`

---

### Comentarios personales

* **Recall de la clase `Fraude (1)` (`0.71`):** En el conjunto de prueba de 200 transacciones, el modelo detectó 15 de los 21 fraudes reales y dejó pasar 6 (además de registrar 6 falsos positivos en transacciones normales). Aunque `class_weight='balanced'` ayuda a compensar el desbalance, en un escenario bancario real conviene analizar si se ajusta el umbral de clasificación para reducir aún más los fraudes no detectados[cite: 1, 6].
* **ROC-AUC Score (`0.8319`):** Indica una buena capacidad de discriminación entre operaciones normales y fraudulentas a través de distintos umbrales, con un rendimiento sólido para este dataset simulado y margen para seguir iterando con más datos o ingeniería de características[cite: 1, 6].

---

## Conclusión

El modelo entrenado en Ubuntu EC2 resulta efectivo como prototipo para la detección de fraudes sobre este conjunto simulado, si bien para un entorno productivo real se requerirían datos históricos reales, evaluación de costos de negocio y monitoreo continuo.

Serializar `modelo_fraude_opt.pkl` y `scaler_fraude.pkl` con `joblib` es fundamental porque evita reentrenar y ejecutar `GridSearchCV` en cada predicción, mantiene exactamente la misma transformación de escala aplicada durante el entrenamiento y permite alojar ambos artefactos en **Amazon S3** para consumirlos desde una API o servicio de inferencia de forma desacoplada y reproducible.

---

## Requisitos

* Instancia Ubuntu en **AWS EC2** (por ejemplo, desde AWS Academy Learner Lab) con acceso vía SSH
* **Python 3** y entorno virtual (`venv`) activado
* Librerías de Python listadas en `requirements.txt`: `pandas`, `numpy`, `scikit-learn`, `joblib` y `boto3`
* Credenciales activas de AWS (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` si aplica y región) y un bucket de **Amazon S3** con permisos de escritura

---

## Instalación y ejecución

1. Clonar el repositorio y entrar a la carpeta del proyecto:
   ```bash
   git clone [https://github.com/IanabnersSMRH/Exercicio_Practico_1.git](https://github.com/IanabnersSMRH/Exercicio_Practico_1.git)
   cd Exercicio_Practico_1
   ```

2. Crear y activar el entorno virtual e instalar dependencias:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. Configurar las credenciales de AWS y el nombre de tu bucket en el entorno antes de ejecutar (sin dejar valores reales hardcodeados en el código al subir a Git):
   ```bash
   export AWS_ACCESS_KEY_ID="TU_ACCESS_KEY"
   export AWS_SECRET_ACCESS_KEY="TU_SECRET_KEY"
   export AWS_SESSION_TOKEN="TU_SESSION_TOKEN"
   export AWS_DEFAULT_REGION="us-east-1"
   export S3_BUCKET_NAME="nombre-de-tu-bucket"
   ```

4. Ejecutar el pipeline para entrenar, evaluar, serializar los archivos `.pkl` y subirlos a S3:
   ```bash
   python3 practica_fraude_ec2.py
   ```
