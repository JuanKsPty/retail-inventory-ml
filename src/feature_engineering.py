"""
Módulo para creación de features (feature engineering)
"""
import pandas as pd
import numpy as np
from src.utils import timer, save_with_message, print_section_header, print_dataframe_info
import config


@timer
def create_lag_features(df: pd.DataFrame, 
                       group_cols: list, 
                       target_col: str, 
                       lags: list) -> pd.DataFrame:
    """
    Crea features de lag (valores históricos)
    
    Args:
        df: DataFrame
        group_cols: Columnas para agrupar (tienda, producto)
        target_col: Columna objetivo
        lags: Lista de lags a crear
        
    Returns:
        DataFrame con features de lag
    """
    print(f"\n🔄 Creando lag features: {lags}")
    
    df_lag = df.copy()
    
    for lag in lags:
        col_name = f'{target_col}_lag_{lag}'
        df_lag[col_name] = df_lag.groupby(group_cols)[target_col].shift(lag)
        print(f"   ✓ {col_name}")
    
    return df_lag


@timer
def create_rolling_features(df: pd.DataFrame, 
                           group_cols: list, 
                           target_col: str, 
                           window: int) -> pd.DataFrame:
    """
    Crea features de rolling mean (media móvil)
    
    Args:
        df: DataFrame
        group_cols: Columnas para agrupar
        target_col: Columna objetivo
        window: Tamaño de la ventana
        
    Returns:
        DataFrame con rolling features
    """
    print(f"\n📊 Creando rolling mean (ventana={window})...")
    
    df_roll = df.copy()
    col_name = f'{target_col}_roll_mean_{window}'
    
    df_roll[col_name] = df_roll.groupby(group_cols)[target_col].transform(
        lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
    )
    
    print(f"   ✓ {col_name}")
    
    return df_roll


@timer
def create_calendar_features(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """
    Crea features de calendario
    
    Args:
        df: DataFrame
        date_col: Columna de fecha
        
    Returns:
        DataFrame con features de calendario
    """
    print(f"\n📅 Creando features de calendario...")
    
    df_cal = df.copy()
    
    df_cal['day_of_week'] = df_cal[date_col].dt.dayofweek
    df_cal['day_of_month'] = df_cal[date_col].dt.day
    df_cal['month'] = df_cal[date_col].dt.month
    df_cal['quarter'] = df_cal[date_col].dt.quarter
    df_cal['week_of_year'] = df_cal[date_col].dt.isocalendar().week
    df_cal['is_weekend'] = df_cal['day_of_week'].isin([5, 6]).astype(int)
    
    print("   ✓ day_of_week, day_of_month, month, quarter, week_of_year, is_weekend")
    
    return df_cal


@timer
def encode_categorical_features(df: pd.DataFrame, 
                                categorical_cols: list) -> pd.DataFrame:
    """
    Codifica features categóricas (one-hot encoding)
    
    Args:
        df: DataFrame
        categorical_cols: Lista de columnas categóricas
        
    Returns:
        DataFrame con features codificadas
    """
    print(f"\n🏷️  Codificando features categóricas: {categorical_cols}")
    
    df_encoded = df.copy()
    
    for col in categorical_cols:
        if col in df_encoded.columns:
            # One-hot encoding con dtype int (no bool)
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True, dtype=int)
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            print(f"   ✓ {col} -> {len(dummies.columns)} columnas")
    
    return df_encoded


@timer
def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea features de interacción
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame con features de interacción
    """
    print(f"\n🔗 Creando features de interacción...")
    
    df_inter = df.copy()
    
    # Precio efectivo (después de descuento)
    df_inter['effective_price'] = df_inter['Price'] * (1 - df_inter['Discount'] / 100)
    
    # Diferencia con competencia
    df_inter['price_vs_competitor'] = df_inter['Price'] - df_inter['Competitor Pricing']
    
    # Ratio de descuento
    df_inter['discount_ratio'] = df_inter['Discount'] / df_inter['Price']
    
    print("   ✓ effective_price, price_vs_competitor, discount_ratio")
    
    return df_inter


def create_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline completo de feature engineering
    
    Args:
        df: DataFrame limpio
        
    Returns:
        DataFrame con todas las features
    """
    print_section_header("FEATURE ENGINEERING")
    
    # Asegurar que está ordenado
    df = df.sort_values([config.DATE_COL, config.STORE_COL, config.PRODUCT_COL]).reset_index(drop=True)
    
    # 1. Lag features
    df = create_lag_features(
        df, 
        [config.STORE_COL, config.PRODUCT_COL], 
        config.TARGET_COL, 
        config.LAG_FEATURES
    )
    
    # 2. Rolling features
    df = create_rolling_features(
        df, 
        [config.STORE_COL, config.PRODUCT_COL], 
        config.TARGET_COL, 
        config.ROLLING_WINDOW
    )
    
    # 3. Calendar features
    df = create_calendar_features(df, config.DATE_COL)
    
    # 4. Interaction features
    df = create_interaction_features(df)
    
    # 5. Encode categorical (después, porque puede generar muchas columnas)
    df = encode_categorical_features(df, config.CATEGORICAL_COLS)
    
    # Eliminar filas con NaN en lags (primeros días sin historial)
    print(f"\n🧹 Eliminando filas con NaN en lags...")
    rows_before = len(df)
    df = df.dropna(subset=[f'{config.TARGET_COL}_lag_{lag}' for lag in config.LAG_FEATURES])
    rows_after = len(df)
    print(f"   Filas eliminadas: {rows_before - rows_after}")
    
    print_dataframe_info(df, "Dataset con Features")
    
    return df


if __name__ == "__main__":
    # Cargar datos limpios
    print("📂 Cargando datos limpios...")
    df = pd.read_csv(config.CLEANED_DATA)
    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL])
    
    # Crear features
    df_features = create_all_features(df)
    
    # Guardar
    save_with_message(df_features, config.FEATURES_DATA, 
                     "Dataset con features guardado")
    
    print("\n✅ Feature engineering completado exitosamente!")
