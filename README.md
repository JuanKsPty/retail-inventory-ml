# 🤖 Retail Inventory ML - Predicción de Demanda con Machine Learning# Proyecto: Optimización de Inventario y Predicción de Demanda en Cadenas de Cafeterías



Sistema de **Machine Learning** para predicción de demanda y optimización de inventario en retail usando **LightGBM**.> **Equipo 5 — Ciencia de Datos, Business Intelligence, Análisis de Negocios**  

> **Problema**: Exceso o escasez de inventario de productos perecederos.  

---> **Decisión de negocio objetivo**: Ajuste de pedidos semanales y optimización de costos mediante modelos de predicción y una política de reabastecimiento.



## 📋 Descripción---



Proyecto enfocado en **Machine Learning** que predice la demanda de productos en retail y genera políticas óptimas de inventario. Utiliza **LightGBM** como modelo principal para predicciones precisas.## Dataset (EN — Source Description)



### Características principales:This synthetic dataset is designed for practising inventory management and demand forecasting within a retail context. It provides realistic daily data across multiple stores and products, encompassing key attributes such as sales figures, inventory levels, pricing, and external influencing factors like weather conditions, promotional activities, and public holidays. The dataset is particularly well-suited for machine learning tasks, including demand forecasting, dynamic pricing, and inventory optimisation. It allows data scientists to explore various time series forecasting techniques and analyse the impact of external variables on retail sales performance.

- ✅ **Predicción de demanda** con LightGBM

- ✅ **Feature engineering** automatizado (lags, rolling means, features temporales)**Columns**  

- ✅ **Optimización de inventario** (safety stock, reorder points)**Date**: Daily records spanning from 1st January 2022 to 1st January 2024.  

- ✅ **Simulación** de políticas de inventario**Store ID**: Unique identifiers for individual retail stores, with 5 distinct values.  

- ✅ **Generación de agregados** para BI/Dashboard**Product ID**: Unique identifiers for specific products, comprising 20 distinct values.  

**Category**: Classifies products into categories such as Furniture, Toys, and other miscellaneous groups, with 5 unique categories.  

---**Region**: Indicates the geographical area of the store, featuring 4 unique regions including East and South.  

**Inventory Level**: Represents the stock available at the start of each day, with values typically ranging from 50 to 500 units.  

## 🚀 Instalación**Units Sold**: The number of units sold during the day, generally ranging from 0 to 499 units.  

**Units Ordered**: The quantity of units ordered, with values typically between 20 and 200.  

### 1. Clonar repositorio**Demand Forecast**: Predicted demand based on past trends, with values ranging from approximately -9.99 to 519.  

```bash**Price**: The price of the product, ranging from 10 to 100.  

git clone <tu-repo>**Discount**: The discount applied, with values between 0 and 20.  

cd retail-inventory-ml**Weather Condition**: Daily weather conditions that can affect sales, including 4 unique conditions such as Sunny and Rainy.  

```**Holiday/Promotion**: Binary indicators (0 or 1) signifying the presence of a holiday or a promotion.  

**Competitor Pricing**: Pricing data from competitors, typically ranging from approximately 5.03 to 105.  

### 2. Crear entorno virtual**Seasonality**: A seasonal indicator, with 4 unique values like Spring and Summer.

```bash

python3 -m venv venv**Distribution**  

source venv/bin/activate  # En Windows: venv\Scripts\activateThe dataset is formatted as a CSV file named retail_store_inventory.csv and has a file size of 6.19 MB. It contains over 73,000 rows of daily data. All 15 columns are valid, with no reported missing or mismatched values.

```

**Usage**  

### 3. Instalar dependenciasThis dataset is ideal for:  

```bash- **Time Series Demand Forecasting**: Building models to predict daily product demand across various stores using historical sales and inventory data.  

pip install -r requirements.txt- **Inventory Optimisation**: Analysing sales trends to minimise stockouts and reduce overstock situations.  

```- **Dynamic Pricing**: Developing pricing strategies influenced by demand, competitor pricing, and discount levels to maximise revenue.  

- **Exploratory Data Analysis (EDA)**: Conducting initial analysis of sales trends, visualising data, and identifying patterns.  

---- **Pricing Analysis**: Investigating the impact of discounts and competitor pricing on sales performance.



## 🏃 Uso**Coverage**  

The dataset provides daily records from 1st January 2022 to 1st January 2024. Its geographical scope includes multiple regions, such as East and South, corresponding to various store locations. Product coverage spans categories like Electronics, Clothing, Groceries, Furniture, and Toys.

### Ejecutar pipeline completo

```bash**License**  

python main.pyCC0: Public Domain

```

**Who Can Use It**  

Este comando ejecuta:This dataset is primarily intended for data scientists and analysts who are involved in:  

1. **Procesamiento de datos** → Limpieza y estandarización- Developing and assessing machine learning models for forecasting.  

2. **Feature Engineering** → Creación de 31+ features- Optimising retail operations and improving supply chain performance.  

3. **Modelado ML** → Entrenamiento de LightGBM- Investigating how external factors, such as weather and holidays, influence sales.

4. **Política de inventario** → Cálculo de safety stock y reorder points

5. **Simulación** → Evaluación de políticas con KPIs**Dataset Name Suggestions**  

6. **Agregados BI** → 9 CSVs para análisisRetail Inventory Forecasting • Store Sales Demand Data • Daily Retail Demand • Inventory Optimisation Dataset • Retail Supply Chain Analytics



### Ejecutar módulos individuales---



```bash## Roadmap del Proyecto (ES)

# Solo procesamiento de datos

python -m src.data_processing### 1) Objetivo general

Reducir el **exceso** y la **escasez** de inventario en productos perecederos mediante:

# Solo feature engineering- **Predicción diaria de demanda** por tienda–producto.

python -m src.feature_engineering- **Política de reabastecimiento** (safety stock + reorder point) alimentada por el pronóstico.

- **Monitoreo BI** (dashboard) de KPIs de inventario y ventas.

# Solo modelado

python -m src.modeling### 2) Alcance

- Periodo: 2022-01-01 → 2024-01-01; **5 tiendas**; **20 productos** (5 categorías); **4 regiones**.

# Solo política de inventario- Variables internas: `Units Sold`, `Inventory Level`, `Units Ordered`, `Price`, `Discount`.

python -m src.inventory_policy- Variables externas: `Competitor Pricing`, `Weather Condition`, `Holiday/Promotion`, `Seasonality`, `Region`, `Category`.

- Entregables: Notebook reproducible, CSVs procesados, dashboard y reporte (APA).

# Solo simulación

python -m src.simulation### 3) Metodología (paso a paso)

1. **Ingesta y limpieza**  

# Solo agregados BI   - Parsear `Date`, revisar nulos/outliers, estandarizar nombres.

python -m src.bi_aggregates2. **EDA**  

```   - Ventas por tienda/producto/categoría; estacionalidad semanal y mensual; impacto de clima/feriados/promos/competencia.

3. **Agregación diaria** por `(Store ID, Product ID, Date)` y **feature engineering**:  

---   - Lags `lag_1`, `lag_7`, `lag_14`; `roll_mean_7`.  

   - Calendario: `day_of_week`, `month`; exógenas: `Price`, `Discount`, `Competitor Pricing`, `Holiday/Promotion`, `Weather`, `Seasonality`, `Region`, `Category`.

## 📁 Estructura del Proyecto4. **Modelado**  

   - Baseline (media móvil / naive).  

```   - **Modelo ML**: **LightGBM** (o XGBoost). Split temporal (train pasado / test futuro).

retail-inventory-ml/5. **Evaluación**  

│   - Métricas: **MAE**, **RMSE** (y **MAPE** con cuidado si hay ceros). Comparar ML vs baseline.

├── data/6. **Política de inventario**  

│   ├── retail_store_inventory.csv          # Datos originales   - `safety_stock = z * σ_d * sqrt(lead_time)` (z≈1.65 → 95%).  

│   └── transformed/                         # Datos procesados   - `reorder_point = μ_d * lead_time + safety_stock`.  

│       ├── retail_cleaned.csv               # Datos limpios   - Tabla por tienda–producto con `avg_daily`, `std_daily`, `safety_stock`, `reorder_point`.

│       ├── retail_for_modeling.csv          # Dataset con features7. **Simulación (antes vs. después)**  

│       ├── retail_predictions.csv           # Predicciones del modelo   - Simular día a día con lead time (p. ej., 3 días) y lote de pedido.  

│       ├── retail_stats_reorder_points.csv  # Política de inventario   - Medir `stockouts`, cobertura y estimar **desperdicio** (si se asume vida útil, p. ej., 7 días).

│       ├── simulation_results.csv           # Resultados de simulación8. **Dashboard BI**  

│       └── bi_aggregates/                   # 9 CSVs para BI   - KPIs: stockouts, rotación, días de inventario, % merma estimada, top SKU por variabilidad.  

│   - Visuales: real vs. predicho por SKU, heatmaps por día de la semana, comparación por tiendas.

├── src/9. **Decisión de negocio**  

│   ├── data_processing.py          # Limpieza y estandarización   - Ajustar pedidos semanales con base en el `reorder_point` y el pronóstico; reglas diferenciadas para SKUs de alta variabilidad.

│   ├── feature_engineering.py      # Creación de features

│   ├── modeling.py                 # Modelos ML (LightGBM)### 4) Modelos y técnicas

│   ├── inventory_policy.py         # Cálculo de políticas- **Baseline**: Media móvil 7 días / naive.  

│   ├── simulation.py               # Simulación de inventario- **ML**: **LightGBM** con lags + exógenas (recomendado).  

│   ├── bi_aggregates.py            # Agregados para BI- **Opcional**: SARIMA/Prophet por SKU con suficiente historial.

│   └── utils.py                    # Funciones auxiliares

│### 5) Métricas y KPIs

├── results/- Predicción: **MAE**, **RMSE**, **MAPE** (con manejo de ceros).  

│   ├── lightgbm_model.txt          # Modelo entrenado- Inventario: **stockouts** (# días), **service level** (% demanda satisfecha), **turnover**, **días de inventario**.  

│   └── metrics/                     # Métricas del modelo- Negocio (costo): `cost_over * sobrestock + cost_under * faltantes` (comparativo antes/después).

│

├── config.py                        # Configuración centralizada### 6) Entregables

├── main.py                          # Pipeline principal- `notebook.ipynb` con el pipeline completo.  

├── requirements.txt                 # Dependencias- `retail_for_modeling.csv` (features), `retail_stats_reorder_points.csv` (tabla con política), agregados para BI.  

└── README.md                        # Este archivo- **Dashboard** (Power BI o similar).  

```- **Reporte PDF (APA)**: resumen, metodología, resultados, decisión y bibliografía.



---### 7) Cronograma sugerido (3 días)

- **Día 1**: Ingesta + EDA.  

## 🤖 Modelo de Machine Learning- **Día 2**: Features + baseline + LightGBM.  

- **Día 3**: Simulación + KPIs + dashboard + reporte.

### Arquitectura: **LightGBM Regressor**

---

**Features utilizadas** (31 features):

- 📅 **Temporales**: day_of_week, month, quarter, week_of_year## Prompt breve para el Notebook (ES)

- 📦 **Inventario**: Inventory Level, Demand Forecast, Units Ordered> “Con el dataset `retail_store_inventory.csv`, preparar datos diarios por tienda–producto, crear lags (1,7,14) y `roll_mean_7`, añadir exógenas (precio, descuentos, clima, feriados, temporada, precio de competidor), entrenar LightGBM con split temporal, evaluar contra baseline (MAE/RMSE/MAPE), calcular `safety_stock` y `reorder_point` por tienda–producto, y simular una política de reabastecimiento (lead time=3 días) para reportar reducción estimada de stockouts y sobrestock. Exportar CSVs para Power BI y redactar resultados y decisión de negocio en el informe final.”

- 💰 **Precio**: Price, Discount, Competitor Pricing, price_vs_competitor
- 📈 **Lags**: Units Sold lag 1, 7, 14 días
- 🔄 **Rolling means**: Media móvil de 7 días
- 🏪 **Categóricas**: Category, Region (one-hot encoded)

**Hiperparámetros**:
```python
{
    'objective': 'regression',
    'metric': 'mae',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': 0,
    'random_state': 42
}
```

**Métricas de evaluación**:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score
- MAPE (Mean Absolute Percentage Error)

**Performance esperado**:
- MAE: ~68-70 unidades
- Mejora sobre baseline: ~26%

---

## 📊 Archivos Generados

### CSVs para análisis:

1. **retail_cleaned.csv** - Datos limpios (73,100 registros)
2. **retail_for_modeling.csv** - Dataset con features (71,700 registros, 41 columnas)
3. **retail_predictions.csv** - Predicciones del modelo
4. **retail_stats_reorder_points.csv** - Política de inventario por SKU
5. **simulation_results.csv** - Resultados día a día de simulación

### Agregados para BI (carpeta `bi_aggregates/`):

1. **daily_sales.csv** - Ventas diarias agregadas
2. **sales_by_store.csv** - Ventas por tienda
3. **sales_by_product.csv** - Ventas por producto
4. **sales_by_category.csv** - Ventas por categoría
5. **time_series.csv** - Serie temporal completa
6. **heatmap_store_category.csv** - Matriz tienda × categoría
7. **top_products.csv** - Top 20 productos
8. **top_stores.csv** - Top tiendas
9. **inventory_summary.csv** - Resumen de inventario

---

## ⚙️ Configuración

Editar `config.py` para ajustar parámetros:

```python
# Parámetros de inventario
SERVICE_LEVEL = 0.95        # Nivel de servicio deseado (95%)
LEAD_TIME = 3               # Días de lead time
SHELF_LIFE = 7              # Días de vida útil

# Costos
COST_OVERSTOCK = 5          # Costo de sobrestock
COST_UNDERSTOCK = 15        # Costo de faltante

# Features lag
LAG_FEATURES = [1, 7, 14]   # Lags de 1, 7 y 14 días

# Modelo LightGBM
LGBM_PARAMS = {
    'learning_rate': 0.05,
    'num_leaves': 31,
    # ... más parámetros
}
```

---

## 📈 Resultados Esperados

Al ejecutar el pipeline completo, obtendrás:

### 1. Modelo ML entrenado
- Archivo: `results/lightgbm_model.txt`
- MAE: ~68-70 unidades
- Mejora sobre baseline: ~26%

### 2. Predicciones
- Archivo: `data/transformed/retail_predictions.csv`
- ~14,340 predicciones en conjunto de test

### 3. Política de inventario
- Archivo: `data/transformed/retail_stats_reorder_points.csv`
- 100 SKUs con:
  - Safety stock calculado
  - Reorder point óptimo
  - Demanda promedio y desviación

### 4. KPIs de simulación
- Service Level: ~95%
- Stockout Rate: ~5%
- Waste Rate: Variable según parámetros
- Costo total: Calculado con costos configurados

---

## 🔧 Requisitos

### Python 3.8+

### Librerías principales:
- `pandas==2.3.3` - Manipulación de datos
- `numpy==2.2.6` - Operaciones numéricas
- `scikit-learn==1.7.2` - Métricas y preprocessing
- `lightgbm==4.6.0` - Modelo ML principal
- `scipy==1.15.2` - Cálculos estadísticos

Ver `requirements.txt` para lista completa.

---

## 📝 Notas Técnicas

### Feature Engineering

El módulo crea automáticamente:
- **3 lags** de ventas (1, 7, 14 días)
- **Rolling mean** de 7 días
- **Features temporales**: día, semana, mes, trimestre
- **Features de precio**: ratio vs competencia, precio efectivo
- **One-hot encoding**: categorías, regiones

### Split temporal

El modelo usa **split temporal**:
- Train: Primeros 80% de datos (ordenados por fecha)
- Test: Últimos 20% de datos

Esto evita data leakage y simula predicción real.

### Validación

Para validar el pipeline completo:
```bash
python main.py
```

Revisa:
1. Métricas del modelo en consola
2. Archivo `results/lightgbm_model.txt`
3. Predicciones en `data/transformed/retail_predictions.csv`

---

## 🎯 Próximos Pasos

- [ ] Experimentar con otros modelos (XGBoost, CatBoost)
- [ ] Implementar validación cruzada temporal
- [ ] Optimización de hiperparámetros (GridSearch, Optuna)
- [ ] API REST para predicciones en tiempo real
- [ ] Dashboard interactivo con Streamlit/Dash
- [ ] Detección de anomalías en demanda
- [ ] Forecasting multi-step (predicción de múltiples días)

---

**Desarrollado con ❤️ usando Python y LightGBM**
