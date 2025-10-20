"""
Módulo para calcular política de inventario (safety stock y reorder point)
"""
import pandas as pd
import numpy as np
from scipy import stats
from src.utils import timer, save_with_message, print_section_header
import config


@timer
def calculate_daily_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula estadísticas diarias por tienda-producto
    
    Args:
        df: DataFrame con datos históricos
        
    Returns:
        DataFrame con estadísticas por tienda-producto
    """
    print_section_header("CALCULANDO ESTADÍSTICAS DIARIAS")
    
    print(f"📊 Agregando por {config.STORE_COL} y {config.PRODUCT_COL}...")
    
    stats_df = df.groupby([config.STORE_COL, config.PRODUCT_COL])[config.TARGET_COL].agg([
        ('avg_daily_demand', 'mean'),
        ('std_daily_demand', 'std'),
        ('min_daily_demand', 'min'),
        ('max_daily_demand', 'max'),
        ('median_daily_demand', 'median'),
        ('total_days', 'count')
    ]).reset_index()
    
    # Rellenar std=0 con un pequeño valor (para evitar safety_stock=0)
    stats_df['std_daily_demand'].fillna(stats_df['avg_daily_demand'] * 0.1, inplace=True)
    stats_df.loc[stats_df['std_daily_demand'] == 0, 'std_daily_demand'] = \
        stats_df.loc[stats_df['std_daily_demand'] == 0, 'avg_daily_demand'] * 0.1
    
    print(f"✅ Estadísticas calculadas para {len(stats_df)} combinaciones tienda-producto")
    
    return stats_df


@timer
def calculate_safety_stock(stats_df: pd.DataFrame, 
                          z_score: float = None, 
                          lead_time: int = None) -> pd.DataFrame:
    """
    Calcula safety stock
    
    Formula: safety_stock = z * σ * sqrt(lead_time)
    
    Args:
        stats_df: DataFrame con estadísticas
        z_score: Z-score para service level (default: config.Z_SCORE)
        lead_time: Lead time en días (default: config.LEAD_TIME)
        
    Returns:
        DataFrame con safety stock calculado
    """
    if z_score is None:
        z_score = config.Z_SCORE
    if lead_time is None:
        lead_time = config.LEAD_TIME
    
    print(f"\n🛡️  Calculando safety stock:")
    print(f"   Service Level: {config.SERVICE_LEVEL * 100}% (z={z_score})")
    print(f"   Lead Time: {lead_time} días")
    
    result_df = stats_df.copy()
    
    # Safety stock = z * σ * sqrt(lead_time)
    result_df['safety_stock'] = (
        z_score * 
        result_df['std_daily_demand'] * 
        np.sqrt(lead_time)
    ).round(0).astype(int)
    
    # Asegurar mínimo de 1
    result_df['safety_stock'] = result_df['safety_stock'].clip(lower=1)
    
    print(f"✅ Safety stock calculado")
    print(f"   Promedio: {result_df['safety_stock'].mean():.2f} unidades")
    print(f"   Mediana: {result_df['safety_stock'].median():.2f} unidades")
    print(f"   Rango: {result_df['safety_stock'].min()} - {result_df['safety_stock'].max()}")
    
    return result_df


@timer
def calculate_reorder_point(stats_df: pd.DataFrame, 
                           lead_time: int = None) -> pd.DataFrame:
    """
    Calcula reorder point
    
    Formula: reorder_point = μ * lead_time + safety_stock
    
    Args:
        stats_df: DataFrame con estadísticas y safety stock
        lead_time: Lead time en días (default: config.LEAD_TIME)
        
    Returns:
        DataFrame con reorder point calculado
    """
    if lead_time is None:
        lead_time = config.LEAD_TIME
    
    print(f"\n📍 Calculando reorder point (lead_time={lead_time} días)...")
    
    result_df = stats_df.copy()
    
    # Reorder point = μ * lead_time + safety_stock
    result_df['reorder_point'] = (
        result_df['avg_daily_demand'] * lead_time + 
        result_df['safety_stock']
    ).round(0).astype(int)
    
    # Asegurar mínimo de safety_stock
    result_df['reorder_point'] = result_df[['reorder_point', 'safety_stock']].max(axis=1)
    
    print(f"✅ Reorder point calculado")
    print(f"   Promedio: {result_df['reorder_point'].mean():.2f} unidades")
    print(f"   Mediana: {result_df['reorder_point'].median():.2f} unidades")
    print(f"   Rango: {result_df['reorder_point'].min()} - {result_df['reorder_point'].max()}")
    
    return result_df


@timer
def add_business_context(policy_df: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """
    Añade contexto de negocio (categoría, región, etc.)
    
    Args:
        policy_df: DataFrame con política de inventario
        df: DataFrame original con información adicional
        
    Returns:
        DataFrame enriquecido
    """
    print(f"\n📎 Añadiendo contexto de negocio...")
    
    # Obtener categoría y región (primera ocurrencia de cada tienda-producto)
    context = df.groupby([config.STORE_COL, config.PRODUCT_COL]).first()[
        ['Category', 'Region']
    ].reset_index()
    
    result_df = policy_df.merge(
        context,
        on=[config.STORE_COL, config.PRODUCT_COL],
        how='left'
    )
    
    print(f"✅ Contexto añadido")
    
    return result_df


@timer
def calculate_variability_metrics(policy_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula métricas de variabilidad
    
    Args:
        policy_df: DataFrame con política
        
    Returns:
        DataFrame con métricas de variabilidad
    """
    print(f"\n📈 Calculando métricas de variabilidad...")
    
    result_df = policy_df.copy()
    
    # Coeficiente de variación (CV)
    result_df['coefficient_of_variation'] = (
        result_df['std_daily_demand'] / result_df['avg_daily_demand']
    ).round(2)
    
    # Clasificar variabilidad
    def classify_variability(cv):
        if cv < 0.3:
            return 'Baja'
        elif cv < 0.6:
            return 'Media'
        else:
            return 'Alta'
    
    result_df['variability_class'] = result_df['coefficient_of_variation'].apply(classify_variability)
    
    print(f"✅ Métricas de variabilidad calculadas")
    print(f"\n📊 Distribución de variabilidad:")
    print(result_df['variability_class'].value_counts())
    
    return result_df


def generate_inventory_policy(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """
    Pipeline completo para generar política de inventario
    
    Args:
        df: DataFrame con datos históricos
        save: Si True, guarda el resultado
        
    Returns:
        DataFrame con política de inventario completa
    """
    print_section_header("GENERANDO POLÍTICA DE INVENTARIO")
    
    # 1. Calcular estadísticas diarias
    stats_df = calculate_daily_stats(df)
    
    # 2. Calcular safety stock
    policy_df = calculate_safety_stock(stats_df)
    
    # 3. Calcular reorder point
    policy_df = calculate_reorder_point(policy_df)
    
    # 4. Añadir contexto de negocio
    policy_df = add_business_context(policy_df, df)
    
    # 5. Calcular métricas de variabilidad
    policy_df = calculate_variability_metrics(policy_df)
    
    # Reordenar columnas
    column_order = [
        config.STORE_COL, config.PRODUCT_COL, 'Category', 'Region',
        'avg_daily_demand', 'std_daily_demand', 'coefficient_of_variation',
        'variability_class', 'safety_stock', 'reorder_point',
        'min_daily_demand', 'max_daily_demand', 'median_daily_demand', 'total_days'
    ]
    policy_df = policy_df[column_order]
    
    # Análisis por categoría
    print_section_header("ANÁLISIS DE POLÍTICA POR CATEGORÍA")
    category_analysis = policy_df.groupby('Category').agg({
        'avg_daily_demand': 'mean',
        'safety_stock': 'mean',
        'reorder_point': 'mean',
        'coefficient_of_variation': 'mean'
    }).round(2)
    print(category_analysis)
    
    # Top 10 SKUs por variabilidad
    print_section_header("TOP 10 SKUs POR VARIABILIDAD")
    top_variable = policy_df.nlargest(10, 'coefficient_of_variation')[
        [config.STORE_COL, config.PRODUCT_COL, 'Category', 
         'avg_daily_demand', 'coefficient_of_variation', 'safety_stock', 'reorder_point']
    ]
    print(top_variable.to_string(index=False))
    
    # Guardar
    if save:
        save_with_message(policy_df, config.REORDER_POINTS, 
                         "Política de inventario guardada")
    
    return policy_df


if __name__ == "__main__":
    # Cargar datos limpios
    print("📂 Cargando datos limpios...")
    df = pd.read_csv(config.CLEANED_DATA)
    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL])
    
    # Generar política
    policy_df = generate_inventory_policy(df, save=True)
    
    print("\n✅ Política de inventario generada exitosamente!")
