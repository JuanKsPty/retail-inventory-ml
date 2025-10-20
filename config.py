"""
Configuración del proyecto de optimización de inventario
"""
import os

# Rutas del proyecto
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DATA_RAW = os.path.join(DATA_DIR, 'retail_store_inventory.csv')
DATA_TRANSFORMED = os.path.join(DATA_DIR, 'transformed')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Crear directorios si no existen
os.makedirs(DATA_TRANSFORMED, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Archivos de salida
CLEANED_DATA = os.path.join(DATA_TRANSFORMED, 'retail_cleaned.csv')
FEATURES_DATA = os.path.join(DATA_TRANSFORMED, 'retail_for_modeling.csv')
REORDER_POINTS = os.path.join(DATA_TRANSFORMED, 'retail_stats_reorder_points.csv')
PREDICTIONS = os.path.join(DATA_TRANSFORMED, 'retail_predictions.csv')
SIMULATION_RESULTS = os.path.join(DATA_TRANSFORMED, 'simulation_results.csv')
BI_AGGREGATE = os.path.join(DATA_TRANSFORMED, 'bi_aggregates.csv')

# Parámetros del modelo
RANDOM_STATE = 42
TEST_SIZE = 0.2  # 20% para test (últimos datos temporales)

# Feature Engineering
LAG_FEATURES = [1, 7, 14]  # Lags a crear
ROLLING_WINDOW = 7  # Ventana para rolling mean

# Política de Inventario
SERVICE_LEVEL = 0.95  # 95% service level
Z_SCORE = 1.65  # Para 95% service level
LEAD_TIME = 3  # días
PRODUCT_SHELF_LIFE = 7  # días (vida útil de productos perecederos)

# Costos para simulación (valores hipotéticos)
COST_OVERSTOCK = 5  # Costo por unidad de sobrestock/desperdicio
COST_UNDERSTOCK = 15  # Costo por unidad de faltante (venta perdida)

# Parámetros de LightGBM
LGBM_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'random_state': RANDOM_STATE,
    'n_estimators': 500
}

# Columnas del dataset
TARGET_COL = 'Units Sold'
DATE_COL = 'Date'
STORE_COL = 'Store ID'
PRODUCT_COL = 'Product ID'

# Columnas categóricas
CATEGORICAL_COLS = ['Category', 'Region', 'Weather Condition', 'Seasonality']

# Columnas numéricas
NUMERIC_COLS = ['Inventory Level', 'Price', 'Discount', 
                'Competitor Pricing', 'Holiday/Promotion']

print("✅ Configuración cargada exitosamente")
print(f"📁 Datos raw: {DATA_RAW}")
print(f"📁 Datos transformados: {DATA_TRANSFORMED}")
print(f"📁 Resultados: {RESULTS_DIR}")
