# Detección de Fraude con Random Forest y AWS (EC2 + S3)

Práctica de Machine Learning ejecutada en una instancia Ubuntu de **AWS EC2** para simular transacciones bancarias (90% normales y 10% fraudes), aplicar escalado `StandardScaler`, optimizar un `RandomForestClassifier` mediante validación cruzada de 5 pliegues (`GridSearchCV` con métrica `roc_auc`), evaluar el modelo y serializar el modelo y el escalador (`.pkl`) para subirlos a **Amazon S3**.

## Descripción del proyecto

Este repositorio contiene la implementación de un pipeline de clasificación para la detección de transacciones fraudulentas desarrollado y ejecutado en un entorno virtual de Python sobre **Ubuntu en AWS EC2**.

El flujo abarca:
* Generación de un dataset sintético desbalanceado de 1,000 transacciones con 8 características (10% de clase `Fraude (1)`) y división estratificada (80% entrenamiento / 20% prueba)
* Estandarización de variables con `StandardScaler` ajustado en entrenamiento para evitar fuga de datos
* Optimización automática de hiperparámetros (`n_estimators`, `max_depth`, `criterion`) con `RandomForestClassifier(class_weight='balanced')` usando 5-Fold Cross Validation y `roc_auc`
* Evaluación final con matriz de confusión, reporte de clasificación y ROC-AUC score
* Serialización con `joblib` de `modelo_fraude_opt.pkl` y `scaler_fraude.pkl`, y carga de ambos artefactos hacia un bucket de **Amazon S3** mediante boto3

### Estructura del repositorio

* `practica_fraude_ec2.py`: Script principal del pipeline de entrenamiento, evaluación, serialización y subida a S3.
* `.gitignore`: Exclusión de entornos virtuales (`venv/`), archivos sensibles o credenciales y artefactos locales si aplica.
* `README.md`: Documentación de la práctica, resultados obtenidos, comentarios sobre métricas y conclusiones.
