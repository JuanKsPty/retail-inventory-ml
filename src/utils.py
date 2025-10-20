"""
Funciones auxiliares para el proyecto
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple
import time
from functools import wraps


def timer(func):
    """Decorador para medir tiempo de ejecución"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"⏱️  {func.__name__} ejecutado en {end - start:.2f} segundos")
        return result
    return wrapper


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calcula métricas de evaluación para predicciones
    
    Args:
        y_true: Valores reales
        y_pred: Valores predichos
        
    Returns:
        Diccionario con MAE, RMSE y MAPE
    """
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    # MAPE con manejo de ceros
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape
    }


def print_metrics(metrics: Dict[str, float], model_name: str = "Modelo"):
    """
    Imprime métricas de forma formateada
    
    Args:
        metrics: Diccionario con métricas
        model_name: Nombre del modelo
    """
    print(f"\n📊 Métricas de {model_name}:")
    print(f"   MAE:  {metrics['MAE']:.2f}")
    print(f"   RMSE: {metrics['RMSE']:.2f}")
    if not np.isnan(metrics['MAPE']):
        print(f"   MAPE: {metrics['MAPE']:.2f}%")
    else:
        print(f"   MAPE: N/A (división por cero)")


def save_with_message(df: pd.DataFrame, filepath: str, message: str = None):
    """
    Guarda un DataFrame con mensaje informativo
    
    Args:
        df: DataFrame a guardar
        filepath: Ruta del archivo
        message: Mensaje opcional a mostrar
    """
    df.to_csv(filepath, index=False)
    if message:
        print(f"💾 {message}")
    print(f"   Guardado en: {filepath}")
    print(f"   Shape: {df.shape}")


def create_temporal_split(df: pd.DataFrame, 
                         date_col: str, 
                         test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Crea un split temporal para series de tiempo
    
    Args:
        df: DataFrame con los datos
        date_col: Nombre de la columna de fecha
        test_size: Proporción del conjunto de test (0-1)
        
    Returns:
        Tupla con (train_df, test_df)
    """
    df = df.sort_values(date_col)
    split_idx = int(len(df) * (1 - test_size))
    
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    
    print(f"\n📅 Split temporal:")
    print(f"   Train: {train[date_col].min()} a {train[date_col].max()} ({len(train)} filas)")
    print(f"   Test:  {test[date_col].min()} a {test[date_col].max()} ({len(test)} filas)")
    
    return train, test


def get_store_product_stats(df: pd.DataFrame, 
                            store_col: str, 
                            product_col: str, 
                            value_col: str) -> pd.DataFrame:
    """
    Calcula estadísticas por tienda-producto
    
    Args:
        df: DataFrame con los datos
        store_col: Columna de tienda
        product_col: Columna de producto
        value_col: Columna con valores a agregar
        
    Returns:
        DataFrame con estadísticas agregadas
    """
    stats = df.groupby([store_col, product_col])[value_col].agg([
        ('mean', 'mean'),
        ('std', 'std'),
        ('min', 'min'),
        ('max', 'max'),
        ('median', 'median'),
        ('count', 'count')
    ]).reset_index()
    
    return stats


def print_section_header(title: str):
    """Imprime un encabezado de sección formateado"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def print_dataframe_info(df: pd.DataFrame, name: str = "DataFrame"):
    """
    Imprime información resumida de un DataFrame
    
    Args:
        df: DataFrame a inspeccionar
        name: Nombre descriptivo del DataFrame
    """
    print(f"\n📋 Información de {name}:")
    print(f"   Shape: {df.shape}")
    print(f"   Columnas: {list(df.columns)}")
    print(f"   Memoria: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    nulls = df.isnull().sum()
    if nulls.sum() > 0:
        print(f"   ⚠️  Valores nulos encontrados:")
        print(nulls[nulls > 0])
    else:
        print(f"   ✅ Sin valores nulos")
