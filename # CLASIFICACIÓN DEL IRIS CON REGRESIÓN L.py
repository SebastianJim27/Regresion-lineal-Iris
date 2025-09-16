# CLASIFICACIÓN DEL IRIS CON REGRESIÓN LINEAL
# ===========================================

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Cargar dataset Iris
iris = load_iris()
X = iris.data   # ancho y largo de sépalos y pétalos
y = iris.target # especies (0=setosa, 1=versicolor, 2=virginica<)

# Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Crear y entrenar modelo de regresión lineal
model = LinearRegression()
model.fit(X_train, y_train)

# Predecir
y_pred = model.predict(X_test)

# Como la regresión lineal da valores continuos, los convertimos a clases
y_pred_class = np.round(y_pred).astype(int)

# Asegurar que los valores estén dentro de 0-2
y_pred_class = np.clip(y_pred_class, 0, 2)

# Mostrar resultados
print("Precision:", accuracy_score(y_test, y_pred_class))
print("\nReporte de Clasificación:\n", classification_report(y_test, y_pred_class, target_names=iris.target_names))
print("\nMatriz de Confusión:\n", confusion_matrix(y_test, y_pred_class))
