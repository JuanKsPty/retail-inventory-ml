"""
Módulo para crear agregados para dashboard de BI
"""
import pandas as pd
import numpy as np
from src.utils import timer, save_with_message, print_section_header
import config


@timer
def create_daily_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea agregados diarios para dashboard
    
    Args:
        df: DataFrame con datos
        
    Returns:
        DataFrame con agregados diarios
    """
    print("📊 Creando agregados diarios...")
    
    daily_agg = df.groupby(config.DATE_COL).agg({
        config.TARGET_COL: ['sum', 'mean', 'std', 'min', 'max'],
        'Inventory Level': ['mean', 'sum'],
        'Price': 'mean',
        'Discount': 'mean'
    }).reset_index()
    
    daily_agg.columns = ['Date', 'total_sales', 'avg_sales', 'std_sales', 
                        'min_sales', 'max_sales', 'avg_inventory', 
                        'total_inventory', 'avg_price', 'avg_discount']
    
    # Añadir features temporales
    daily_agg['day_of_week'] = daily_agg['Date'].dt.day_name()
    daily_agg['month'] = daily_agg['Date'].dt.month_name()
    daily_agg['year'] = daily_agg['Date'].dt.year
    
    return daily_agg


@timer
def create_store_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea agregados por tienda para dashboard
    
    Args:
        df: DataFrame con datos
        
    Returns:
        DataFrame con agregados por tienda
    """
    print("🏪 Creando agregados por tienda...")
    
    store_agg = df.groupby(config.STORE_COL).agg({
        config.TARGET_COL: ['sum', 'mean', 'std'],
        'Inventory Level': 'mean',
        'Price': 'mean',
        'Discount': 'mean',
        'Region': 'first'
    }).reset_index()
    
    store_agg.columns = ['Store_ID', 'total_sales', 'avg_daily_sales', 
                        'std_sales', 'avg_inventory', 'avg_price', 
                        'avg_discount', 'Region']
    
    return store_agg


@timer
def create_product_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea agregados por producto para dashboard
    
    Args:
        df: DataFrame con datos
        
    Returns:
        DataFrame con agregados por producto
    """
    print("📦 Creando agregados por producto...")
    
    product_agg = df.groupby(config.PRODUCT_COL).agg({
        config.TARGET_COL: ['sum', 'mean', 'std'],
        'Inventory Level': 'mean',
        'Price': 'mean',
        'Discount': 'mean',
        'Category': 'first'
    }).reset_index()
    
    product_agg.columns = ['Product_ID', 'total_sales', 'avg_daily_sales', 
                          'std_sales', 'avg_inventory', 'avg_price', 
                          'avg_discount', 'Category']
    
    # Coeficiente de variación
    product_agg['cv'] = (product_agg['std_sales'] / 
                        product_agg['avg_daily_sales']).round(2)
    
    return product_agg


@timer
def create_category_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea agregados por categoría para dashboard
    
    Args:
        df: DataFrame con datos
        
    Returns:
        DataFrame con agregados por categoría
    """
    print("🏷️  Creando agregados por categoría...")
    
    category_agg = df.groupby('Category').agg({
        config.TARGET_COL: ['sum', 'mean', 'std'],
        'Inventory Level': 'mean',
        'Price': 'mean',
        'Discount': 'mean',
        config.PRODUCT_COL: 'nunique'
    }).reset_index()
    
    category_agg.columns = ['Category', 'total_sales', 'avg_daily_sales', 
                           'std_sales', 'avg_inventory', 'avg_price', 
                           'avg_discount', 'num_products']
    
    return category_agg


@timer
def create_time_series_by_store_product(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea serie temporal por tienda-producto (para gráficos)
    
    Args:
        df: DataFrame con datos
        
    Returns:
        DataFrame con serie temporal
    """
    print("📈 Creando series temporales por tienda-producto...")
    
    ts_df = df.groupby([config.DATE_COL, config.STORE_COL, 
                       config.PRODUCT_COL]).agg({
        config.TARGET_COL: 'sum',
        'Inventory Level': 'mean',
        'Price': 'mean',
        'Category': 'first',
        'Region': 'first'
    }).reset_index()
    
    ts_df.columns = ['Date', 'Store_ID', 'Product_ID', 'Sales', 
                    'Inventory', 'Price', 'Category', 'Region']
    
    return ts_df


@timer
def create_heatmap_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea datos para heatmap (día de semana vs tienda/categoría)
    
    Args:
        df: DataFrame con datos
        
    Returns:
        DataFrame para heatmap
    """
    print("🔥 Creando datos para heatmap...")
    
    df_temp = df.copy()
    df_temp['day_of_week'] = df_temp[config.DATE_COL].dt.day_name()
    
    # Heatmap: día de semana vs categoría
    heatmap_cat = df_temp.groupby(['day_of_week', 'Category'])[config.TARGET_COL].mean().reset_index()
    heatmap_cat.columns = ['Day_of_Week', 'Category', 'Avg_Sales']
    
    # Ordenar días de la semana
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 
                'Friday', 'Saturday', 'Sunday']
    heatmap_cat['Day_of_Week'] = pd.Categorical(
        heatmap_cat['Day_of_Week'], 
        categories=day_order, 
        ordered=True
    )
    heatmap_cat = heatmap_cat.sort_values('Day_of_Week')
    
    return heatmap_cat


@timer
def create_top_skus_by_metric(df: pd.DataFrame, 
                              policy_df: pd.DataFrame) -> dict:
    """
    Crea listas de top SKUs por diferentes métricas
    
    Args:
        df: DataFrame con datos
        policy_df: DataFrame con política
        
    Returns:
        Diccionario con diferentes rankings
    """
    print("🏆 Creando rankings de top SKUs...")
    
    # Agregar ventas por SKU
    sku_sales = df.groupby([config.STORE_COL, config.PRODUCT_COL]).agg({
        config.TARGET_COL: 'sum',
        'Category': 'first',
        'Region': 'first'
    }).reset_index()
    sku_sales.columns = ['Store_ID', 'Product_ID', 'Total_Sales', 
                        'Category', 'Region']
    
    # Top por ventas
    top_sales = sku_sales.nlargest(20, 'Total_Sales')
    
    # Top por variabilidad (de policy_df)
    top_variability = policy_df.nlargest(20, 'coefficient_of_variation')[
        [config.STORE_COL, config.PRODUCT_COL, 'Category', 'Region',
         'avg_daily_demand', 'coefficient_of_variation', 
         'safety_stock', 'reorder_point']
    ]
    
    # Top por safety stock
    top_safety = policy_df.nlargest(20, 'safety_stock')[
        [config.STORE_COL, config.PRODUCT_COL, 'Category', 'Region',
         'avg_daily_demand', 'safety_stock', 'reorder_point']
    ]
    
    return {
        'top_by_sales': top_sales,
        'top_by_variability': top_variability,
        'top_by_safety_stock': top_safety
    }


def create_all_bi_aggregates(save: bool = True) -> dict:
    """
    Crea todos los agregados para BI
    
    Args:
        save: Si True, guarda los agregados
        
    Returns:
        Diccionario con todos los agregados
    """
    print_section_header("CREANDO AGREGADOS PARA BI")
    
    # Cargar datos
    print("📂 Cargando datos...")
    df = pd.read_csv(config.CLEANED_DATA)
    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL])
    
    policy_df = pd.read_csv(config.REORDER_POINTS)
    
    # Crear agregados
    daily_agg = create_daily_aggregates(df)
    store_agg = create_store_aggregates(df)
    product_agg = create_product_aggregates(df)
    category_agg = create_category_aggregates(df)
    ts_df = create_time_series_by_store_product(df)
    heatmap_data = create_heatmap_data(df)
    top_skus = create_top_skus_by_metric(df, policy_df)
    
    aggregates = {
        'daily': daily_agg,
        'store': store_agg,
        'product': product_agg,
        'category': category_agg,
        'time_series': ts_df,
        'heatmap': heatmap_data,
        'top_sales': top_skus['top_by_sales'],
        'top_variability': top_skus['top_by_variability'],
        'top_safety': top_skus['top_by_safety_stock']
    }
    
    if save:
        print_section_header("GUARDANDO AGREGADOS")
        
        # Crear carpeta específica para BI
        bi_dir = f"{config.DATA_TRANSFORMED}/bi_aggregates"
        import os
        os.makedirs(bi_dir, exist_ok=True)
        
        for name, df_agg in aggregates.items():
            filepath = f"{bi_dir}/{name}_agg.csv"
            save_with_message(df_agg, filepath, f"Agregado '{name}' guardado")
    
    return aggregates


if __name__ == "__main__":
    # Crear todos los agregados
    aggregates = create_all_bi_aggregates(save=True)
    
    print("\n✅ Todos los agregados para BI creados exitosamente!")
    print(f"\n📊 Archivos disponibles:")
    print(f"   - daily_agg.csv: {len(aggregates['daily'])} filas")
    print(f"   - store_agg.csv: {len(aggregates['store'])} filas")
    print(f"   - product_agg.csv: {len(aggregates['product'])} filas")
    print(f"   - category_agg.csv: {len(aggregates['category'])} filas")
    print(f"   - time_series_agg.csv: {len(aggregates['time_series'])} filas")
    print(f"   - heatmap_agg.csv: {len(aggregates['heatmap'])} filas")
    print(f"   - top_sales_agg.csv: {len(aggregates['top_sales'])} filas")
    print(f"   - top_variability_agg.csv: {len(aggregates['top_variability'])} filas")
    print(f"   - top_safety_agg.csv: {len(aggregates['top_safety'])} filas")
