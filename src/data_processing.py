"""
Módulo para ingesta y limpieza de datos
"""
import pandas as pd
import numpy as np
from src.utils import timer, save_with_message, print_section_header, print_dataframe_info
import config


@timer
def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Carga los datos raw desde CSV
    
    Args:
        filepath: Ruta al archivo CSV
        
    Returns:
        DataFrame con los datos cargados
    """
    print_section_header("CARGANDO DATOS RAW")
    
    df = pd.read_csv(filepath)
    print(f"✅ Datos cargados desde: {filepath}")
    print(f"   Shape: {df.shape}")
    
    return df


@timer
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpia y prepara los datos
    
    Args:
        df: DataFrame raw
        
    Returns:
        DataFrame limpio
    """
    print_section_header("LIMPIEZA DE DATOS")
    
    # Copiar para no modificar el original
    df_clean = df.copy()
    
    # Parsear fecha
    print("📅 Parseando columna de fecha...")
    df_clean[config.DATE_COL] = pd.to_datetime(df_clean[config.DATE_COL])
    
    # Revisar valores nulos
    print("\n🔍 Revisando valores nulos...")
    null_counts = df_clean.isnull().sum()
    if null_counts.sum() > 0:
        print("⚠️  Valores nulos encontrados:")
        print(null_counts[null_counts > 0])
        
        # Eliminar filas con nulos críticos
        critical_cols = [config.DATE_COL, config.STORE_COL, 
                        config.PRODUCT_COL, config.TARGET_COL]
        df_clean = df_clean.dropna(subset=critical_cols)
        print(f"   Filas eliminadas: {len(df) - len(df_clean)}")
    else:
        print("✅ No hay valores nulos")
    
    # Revisar valores negativos en Units Sold
    print("\n🔍 Revisando valores negativos en Units Sold...")
    negative_sales = (df_clean[config.TARGET_COL] < 0).sum()
    if negative_sales > 0:
        print(f"⚠️  Encontradas {negative_sales} ventas negativas")
        df_clean.loc[df_clean[config.TARGET_COL] < 0, config.TARGET_COL] = 0
        print("   Valores negativos reemplazados por 0")
    else:
        print("✅ No hay valores negativos")
    
    # Revisar outliers extremos en Units Sold (más de 5 desviaciones estándar)
    print("\n🔍 Revisando outliers extremos...")
    mean_sales = df_clean[config.TARGET_COL].mean()
    std_sales = df_clean[config.TARGET_COL].std()
    outliers = df_clean[config.TARGET_COL] > (mean_sales + 5 * std_sales)
    
    if outliers.sum() > 0:
        print(f"⚠️  Encontrados {outliers.sum()} outliers extremos (>5σ)")
        # Opcional: capear outliers en lugar de eliminarlos
        threshold = mean_sales + 5 * std_sales
        df_clean.loc[outliers, config.TARGET_COL] = threshold
        print(f"   Outliers capeados en {threshold:.2f}")
    else:
        print("✅ No hay outliers extremos")
    
    # Estandarizar nombres de columnas (sin espacios)
    print("\n🔧 Estandarizando nombres de columnas...")
    df_clean.columns = df_clean.columns.str.strip()
    
    # Ordenar por fecha, tienda y producto
    df_clean = df_clean.sort_values([config.DATE_COL, config.STORE_COL, 
                                     config.PRODUCT_COL]).reset_index(drop=True)
    
    # Información del dataset limpio
    print_dataframe_info(df_clean, "Dataset Limpio")
    
    # Estadísticas básicas
    print(f"\n📊 Estadísticas básicas de {config.TARGET_COL}:")
    print(df_clean[config.TARGET_COL].describe())
    
    print(f"\n📅 Rango de fechas: {df_clean[config.DATE_COL].min()} a {df_clean[config.DATE_COL].max()}")
    print(f"🏪 Tiendas únicas: {df_clean[config.STORE_COL].nunique()}")
    print(f"📦 Productos únicos: {df_clean[config.PRODUCT_COL].nunique()}")
    print(f"🏷️  Categorías únicas: {df_clean['Category'].nunique()}")
    print(f"🌍 Regiones únicas: {df_clean['Region'].nunique()}")
    
    return df_clean


def process_data(save: bool = True) -> pd.DataFrame:
    """
    Pipeline completo de procesamiento de datos
    
    Args:
        save: Si True, guarda el dataset limpio
        
    Returns:
        DataFrame procesado
    """
    # Cargar datos
    df = load_raw_data(config.DATA_RAW)
    
    # Limpiar datos
    df_clean = clean_data(df)
    
    # Guardar datos limpios
    if save:
        save_with_message(df_clean, config.CLEANED_DATA, 
                         "Datos limpios guardados")
    
    return df_clean


if __name__ == "__main__":
    # Ejecutar procesamiento
    df = process_data(save=True)
    print("\n✅ Procesamiento de datos completado exitosamente!")
