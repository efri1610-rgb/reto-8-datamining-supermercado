# Minería de Datos y Modelado Predictivo en Retail (Reto 8)

Proyecto integral de **Data Mining y Machine Learning** aplicado a un conjunto de 1.000 transacciones reales de una cadena de supermercados. El objetivo es descubrir patrones ocultos de comportamiento de compra mediante aprendizaje no supervisado (**Clustering K-Means**) y desarrollar modelos supervisados (**Árbol de Decisión** y **Regresión Lineal Múltiple**) para clasificar el nivel de ticket y estimar los ingresos por operación.

---

## Objetivos del Proyecto

1. **Preparación y Feature Engineering:** Estandarizar registros temporales heterogéneos, auditar la integridad de los datos (nulos, duplicados y valores atípicos mediante IQR) y generar variables derivadas de negocio (`dia_semana`, `franja_horaria` y `nivel_ticket`).
2. **Segmentación No Supervisada (Clustering):** Agrupar los tickets de compra según importe gastado, volumen de artículos y valoración del cliente, validando el número óptimo de clústeres mediante el Método del Codo y el Coeficiente de Silueta.
3. **Clasificación Supervisada:** Construir un modelo interpretable basado en reglas de decisión capaz de predecir la categoría del ticket (*Bajo*, *Medio* o *Alto*).
4. **Predicción Numérica (Regresión):** Modelar la relación entre el coste unitario, la cantidad adquirida y la facturación final para apoyar la planificación comercial.

---

## Arquitectura del Repositorio

```text
Reto8_DataMining/
├── assets/
│   ├── 01_exploracion_inicial.png
│   ├── 02_limpieza_y_variables.png
│   ├── 03_metricas_clustering.png
│   └── 04_metricas_supervisados.png
├── data/
│   ├── supermarket_sales_raw.csv
│   └── supermarket_sales_procesado.csv
├── entregables/
│   ├── 03_analisis_exploratorio_EDA.png
│   ├── 04_modelo_clustering_kmeans.png
│   ├── 05_evaluacion_modelos_supervisados.png
│   ├── 06_reglas_arbol_decision.png
│   ├── Codigo_Analisis_Reto8_EvaPlana.ipynb
│   ├── Documentacion_Evaluacion_Reto8_EvaPlana.pdf
│   ├── Informe_Analisis_Reto8_EvaPlana.pdf
│   └── Visualizaciones_Reto8_EvaPlana.pdf
└── README.md
```

---

## Stack Tecnológico

* **Lenguaje:** Python 3.15
* **Manipulación y Análisis de Datos:** Pandas, NumPy
* **Machine Learning y Evaluación:** Scikit-Learn (`StandardScaler`, `KMeans`, `DecisionTreeClassifier`, `LinearRegression`)
* **Visualización de Datos:** Matplotlib, Seaborn
* **Entorno de Desarrollo:** Visual Studio Code (Jupyter Notebook)

---

## Metodología y Resultados Técnicos

### 1. Preprocesamiento y Análisis Exploratorio (EDA)
* **Calidad del dato:** Dataset original de 1.000 registros y 17 variables sin valores nulos ni duplicados.
* **Variables derivadas:** Discretización del gasto en tres niveles de ticket: *Bajo* (< 200 $, 410 registros), *Medio* (200–500 $, 363 registros) y *Alto* (> 500 $, 227 registros).
* **Correlaciones:** La facturación (`revenue`, media de 322,97 $) muestra una fuerte dependencia respecto a la cantidad de artículos (`r = 0,71`) y al coste unitario (`r = 0,63`), mientras que la valoración del cliente (`rating`, media de 6,97/10) es independiente del importe gastado (`r = -0,04`).

### 2. Segmentación de Clientes (K-Means, k = 3)
Tras normalizar las variables mediante `StandardScaler`, se seleccionó **k = 3** (*Silhouette Score* = **0,3196**), identificando tres perfiles comerciales diferenciados:

| Clúster | Perfil Comercial | Nº Tickets | Gasto Medio ($) | Artículos Medios | Valoración Media |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Clúster 0** | Gran Volumen / Alto Valor | 382 | 556,93 $ | 8,40 | 6,69 / 10 |
| **Clúster 1** | Esporádicos Insatisfechos | 306 | 157,41 $ | 3,23 | 5,64 / 10 |
| **Clúster 2** | Frecuentes Muy Satisfechos | 312 | 198,89 $ | 4,22 | 8,63 / 10 |

### 3. Modelos Predictivos Supervisados (Validación 80/20)

| Modelo | Objetivo | Métricas de Evaluación (Test) |
| :--- | :--- | :--- |
| **Árbol de Decisión** (`max_depth=4`) | Clasificación de `nivel_ticket` | **Accuracy: 87,50 %** \| **F1-Score Ponderado: 0,88** (0 errores extremos entre clases Baja y Alta) |
| **Regresión Lineal Múltiple** | Estimación continua de `revenue` | **R²: 0,9043** (90,43 % varianza explicada) \| **MAE: 58,54 $** \| **RMSE: 78,92 $** |

---

## Visualizaciones Principales

### Análisis Exploratorio de Ventas (EDA)
![Análisis Exploratorio](entregables/03_analisis_exploratorio_EDA.png)

### Segmentación de Tickets (K-Means)
![Clustering K-Means](entregables/04_modelo_clustering_kmeans.png)

### Reglas de Clasificación y Evaluación de Modelos Supervisados
![Árbol de Decisión](entregables/06_reglas_arbol_decision.png)
![Evaluación Modelos Supervisados](entregables/05_evaluacion_modelos_supervisados.png)

---

## Conclusiones y Recomendaciones de Negocio

* **Recuperación de experiencia (Clúster 1 - 30,6 % de tickets):** Implementar encuestas rápidas en compras inferiores a 4 artículos para detectar fricciones operativas responsables de su baja valoración (5,64/10).
* **Estrategia de Cross-Selling (Clúster 2 - 31,2 % de tickets):** Aprovechar su alta satisfacción (8,63/10) mediante promociones por volumen en línea de caja para elevar su cesta media de 4,22 a más de 5,5 artículos (umbral crítico identificado por el Árbol de Decisión para alcanzar tickets altos).
* **Fidelización VIP (Clúster 0 - 38,2 % de tickets):** Proteger el segmento de mayor facturación (556,93 $ de media) mediante beneficios exclusivos de recurrencia.

---

## Autora

**Eva Plana Obispo**  
Especialista en Logística y Retail | Análisis de Datos, BI & Machine Learning  
* **LinkedIn:** [https://linkedin.com](https://linkedin.com/in/eva-plana-obispo)
* **GitHub:** [github.com/efri1610-rgb](https://github.com/efri1610-rgb)
