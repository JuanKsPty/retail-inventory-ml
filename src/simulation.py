"""
Módulo para simular política de inventario y calcular KPIs
"""
import pandas as pd
import numpy as np
from tqdm import tqdm
from src.utils import timer, save_with_message, print_section_header
import config


@timer
def simulate_inventory_policy(df: pd.DataFrame, 
                              policy_df: pd.DataFrame,
                              predictions_df: pd.DataFrame = None,
                              lead_time: int = None,
                              shelf_life: int = None) -> pd.DataFrame:
    """
    Simula política de inventario día a día
    
    Args:
        df: DataFrame con demanda histórica
        policy_df: DataFrame con política (safety_stock, reorder_point)
        predictions_df: DataFrame con predicciones (opcional, usa LightGBM si disponible)
        lead_time: Lead time en días
        shelf_life: Vida útil del producto en días
        
    Returns:
        DataFrame con resultados de la simulación
    """
    print_section_header("SIMULACIÓN DE POLÍTICA DE INVENTARIO")
    
    if lead_time is None:
        lead_time = config.LEAD_TIME
    if shelf_life is None:
        shelf_life = config.PRODUCT_SHELF_LIFE
    
    print(f"⚙️  Parámetros de simulación:")
    print(f"   Lead Time: {lead_time} días")
    print(f"   Vida Útil: {shelf_life} días")
    print(f"   Costo Sobrestock: ${config.COST_OVERSTOCK} por unidad")
    print(f"   Costo Faltante: ${config.COST_UNDERSTOCK} por unidad")
    
    # Preparar datos
    df_sim = df.sort_values([config.STORE_COL, config.PRODUCT_COL, config.DATE_COL]).copy()
    
    # Merge con política
    df_sim = df_sim.merge(
        policy_df[[config.STORE_COL, config.PRODUCT_COL, 'safety_stock', 'reorder_point']],
        on=[config.STORE_COL, config.PRODUCT_COL],
        how='left'
    )
    
    # Merge con predicciones si están disponibles
    if predictions_df is not None:
        print("🔮 Usando predicciones de LightGBM para pedidos")
        df_sim = df_sim.merge(
            predictions_df[[config.DATE_COL, config.STORE_COL, config.PRODUCT_COL, 'lgbm_pred']],
            on=[config.DATE_COL, config.STORE_COL, config.PRODUCT_COL],
            how='left'
        )
        df_sim['predicted_demand'] = df_sim['lgbm_pred'].fillna(df_sim[config.TARGET_COL])
    else:
        print("📊 Usando demanda histórica para pedidos")
        df_sim['predicted_demand'] = df_sim[config.TARGET_COL]
    
    # Inicializar columnas de simulación
    df_sim['current_inventory'] = 0
    df_sim['order_placed'] = 0
    df_sim['order_quantity'] = 0
    df_sim['units_arriving'] = 0
    df_sim['actual_sales'] = 0
    df_sim['stockout'] = 0
    df_sim['waste'] = 0
    df_sim['inventory_age'] = 0
    
    results = []
    
    # Simular por cada tienda-producto
    store_products = df_sim.groupby([config.STORE_COL, config.PRODUCT_COL])
    
    print(f"\n🔄 Simulando {len(store_products)} combinaciones tienda-producto...")
    
    for (store, product), group in tqdm(store_products, desc="Simulando"):
        group = group.sort_values(config.DATE_COL).reset_index(drop=True)
        
        # Estado inicial - empezar con demanda promedio × lead_time
        avg_demand = group[config.TARGET_COL].mean()
        inventory = avg_demand * lead_time  # Inventario inicial razonable
        reorder = group.iloc[0]['reorder_point']
        safety = group.iloc[0]['safety_stock']
        
        # Queue de pedidos pendientes (día_llegada, cantidad)
        pending_orders = []
        
        # Inventario con edad: lista de tuplas (cantidad, edad_en_días)
        inventory_batches = [(inventory, 0)]  # Inventario inicial edad 0
        
        for idx, row in group.iterrows():
            day_results = {
                'Date': row[config.DATE_COL],
                'Store ID': store,
                'Product ID': product,
                'starting_inventory': inventory,
            }
            
            # 1. Recibir pedidos que llegan hoy
            units_arriving = 0
            remaining_orders = []
            for arrival_day, quantity in pending_orders:
                if arrival_day <= row[config.DATE_COL]:
                    units_arriving += quantity
                    inventory += quantity
                    inventory_batches.append((quantity, 0))  # Nuevo batch edad 0
                else:
                    remaining_orders.append((arrival_day, quantity))
            pending_orders = remaining_orders
            
            day_results['units_arriving'] = units_arriving
            
            # 2. Vender (satisfacer demanda) - FIFO
            demand = row[config.TARGET_COL]
            units_to_sell = min(demand, inventory)
            actual_sales = units_to_sell
            stockout = max(0, demand - inventory)
            
            # Vender de los lotes más viejos primero (FIFO)
            remaining_to_sell = units_to_sell
            new_batches = []
            for qty, age in inventory_batches:
                if remaining_to_sell <= 0:
                    new_batches.append((qty, age))
                elif remaining_to_sell >= qty:
                    remaining_to_sell -= qty
                    # Este lote se vendió completamente
                else:
                    # Vender parte de este lote
                    new_batches.append((qty - remaining_to_sell, age))
                    remaining_to_sell = 0
            
            inventory_batches = new_batches
            inventory -= actual_sales
            
            day_results['demand'] = demand
            day_results['actual_sales'] = actual_sales
            day_results['stockout'] = stockout
            
            # 3. Envejecer inventario y eliminar caducado
            aged_batches = []
            waste = 0
            for qty, age in inventory_batches:
                new_age = age + 1
                if new_age > shelf_life:
                    # Este lote caducó
                    waste += qty
                    inventory -= qty
                else:
                    aged_batches.append((qty, new_age))
            
            inventory_batches = aged_batches
            
            day_results['waste'] = waste
            day_results['ending_inventory'] = inventory
            
            # Calcular edad promedio del inventario
            if inventory_batches:
                total_qty = sum(qty for qty, age in inventory_batches)
                weighted_age = sum(qty * age for qty, age in inventory_batches) / total_qty if total_qty > 0 else 0
                day_results['avg_inventory_age'] = weighted_age
            else:
                day_results['avg_inventory_age'] = 0
            
            # 4. Decisión de pedido (al final del día)
            order_placed = 0
            order_quantity = 0
            
            if inventory <= reorder:
                # Pedir para cubrir demanda esperada durante lead time + reponer hasta safety stock
                expected_demand_during_lead = row['predicted_demand'] * lead_time
                target_inventory = safety  # Queremos llegar a safety stock
                order_quantity = max(0, expected_demand_during_lead + target_inventory - inventory)
                
                # Limitar el pedido para evitar sobrestock excesivo
                max_order = safety * 2  # No pedir más del doble del safety stock
                order_quantity = min(order_quantity, max_order)
                
                if order_quantity > 0:
                    order_placed = 1
                    arrival_date = row[config.DATE_COL] + pd.Timedelta(days=lead_time)
                    pending_orders.append((arrival_date, order_quantity))
            
            day_results['order_placed'] = order_placed
            day_results['order_quantity'] = order_quantity
            day_results['reorder_point'] = reorder
            day_results['safety_stock'] = safety
            
            results.append(day_results)
    
    # Crear DataFrame de resultados
    sim_df = pd.DataFrame(results)
    
    print(f"\n✅ Simulación completada: {len(sim_df)} días simulados")
    
    return sim_df


@timer
def calculate_kpis(sim_df: pd.DataFrame) -> dict:
    """
    Calcula KPIs de inventario
    
    Args:
        sim_df: DataFrame con resultados de simulación
        
    Returns:
        Diccionario con KPIs
    """
    print_section_header("CALCULANDO KPIs")
    
    # KPIs globales
    total_demand = sim_df['demand'].sum()
    total_sales = sim_df['actual_sales'].sum()
    total_stockouts = sim_df['stockout'].sum()
    total_waste = sim_df['waste'].sum()
    
    # Service level (% demanda satisfecha)
    service_level = (total_sales / total_demand * 100) if total_demand > 0 else 0
    
    # Días con stockout
    days_with_stockout = (sim_df['stockout'] > 0).sum()
    total_days = len(sim_df)
    stockout_rate = (days_with_stockout / total_days * 100) if total_days > 0 else 0
    
    # Inventario promedio
    avg_inventory = sim_df['ending_inventory'].mean()
    
    # Turnover (ventas / inventario promedio)
    turnover = (total_sales / avg_inventory) if avg_inventory > 0 else 0
    
    # Días de inventario
    avg_daily_sales = sim_df['actual_sales'].mean()
    days_of_inventory = (avg_inventory / avg_daily_sales) if avg_daily_sales > 0 else 0
    
    # Costos
    cost_stockouts = total_stockouts * config.COST_UNDERSTOCK
    cost_waste = total_waste * config.COST_OVERSTOCK
    total_cost = cost_stockouts + cost_waste
    
    # % de merma
    waste_rate = (total_waste / total_sales * 100) if total_sales > 0 else 0
    
    kpis = {
        'Total Demand': total_demand,
        'Total Sales': total_sales,
        'Total Stockouts': total_stockouts,
        'Total Waste': total_waste,
        'Service Level (%)': service_level,
        'Stockout Rate (%)': stockout_rate,
        'Days with Stockout': days_with_stockout,
        'Avg Inventory': avg_inventory,
        'Inventory Turnover': turnover,
        'Days of Inventory': days_of_inventory,
        'Cost Stockouts ($)': cost_stockouts,
        'Cost Waste ($)': cost_waste,
        'Total Cost ($)': total_cost,
        'Waste Rate (%)': waste_rate
    }
    
    print("\n📊 KPIs GLOBALES:")
    for key, value in kpis.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.2f}")
        else:
            print(f"   {key}: {value}")
    
    return kpis


@timer
def calculate_kpis_by_category(sim_df: pd.DataFrame, policy_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula KPIs por categoría
    
    Args:
        sim_df: DataFrame con simulación
        policy_df: DataFrame con política (para obtener categoría)
        
    Returns:
        DataFrame con KPIs por categoría
    """
    print_section_header("KPIs POR CATEGORÍA")
    
    # Merge con categoría
    sim_with_cat = sim_df.merge(
        policy_df[[config.STORE_COL, config.PRODUCT_COL, 'Category']],
        on=[config.STORE_COL, config.PRODUCT_COL],
        how='left'
    )
    
    # Calcular KPIs por categoría
    kpis_cat = sim_with_cat.groupby('Category').agg({
        'demand': 'sum',
        'actual_sales': 'sum',
        'stockout': 'sum',
        'waste': 'sum',
        'ending_inventory': 'mean'
    }).reset_index()
    
    kpis_cat.columns = ['Category', 'Total_Demand', 'Total_Sales', 
                        'Total_Stockouts', 'Total_Waste', 'Avg_Inventory']
    
    # Service level por categoría
    kpis_cat['Service_Level_%'] = (kpis_cat['Total_Sales'] / kpis_cat['Total_Demand'] * 100).round(2)
    
    # Waste rate por categoría
    kpis_cat['Waste_Rate_%'] = (kpis_cat['Total_Waste'] / kpis_cat['Total_Sales'] * 100).round(2)
    
    # Costos por categoría
    kpis_cat['Cost_Stockouts'] = kpis_cat['Total_Stockouts'] * config.COST_UNDERSTOCK
    kpis_cat['Cost_Waste'] = kpis_cat['Total_Waste'] * config.COST_OVERSTOCK
    kpis_cat['Total_Cost'] = kpis_cat['Cost_Stockouts'] + kpis_cat['Cost_Waste']
    
    print(kpis_cat.to_string(index=False))
    
    return kpis_cat


def run_simulation(df: pd.DataFrame, 
                  policy_df: pd.DataFrame,
                  predictions_df: pd.DataFrame = None,
                  save: bool = True) -> dict:
    """
    Pipeline completo de simulación
    
    Args:
        df: DataFrame con datos históricos
        policy_df: DataFrame con política
        predictions_df: DataFrame con predicciones (opcional)
        save: Si True, guarda los resultados
        
    Returns:
        Diccionario con resultados de simulación
    """
    # Simular política
    sim_df = simulate_inventory_policy(df, policy_df, predictions_df)
    
    # Calcular KPIs globales
    kpis = calculate_kpis(sim_df)
    
    # KPIs por categoría
    kpis_by_cat = calculate_kpis_by_category(sim_df, policy_df)
    
    # Guardar resultados
    if save:
        save_with_message(sim_df, config.SIMULATION_RESULTS, 
                         "Resultados de simulación guardados")
        
        # Guardar KPIs
        kpis_df = pd.DataFrame([kpis])
        kpis_df.to_csv(f"{config.RESULTS_DIR}/kpis_summary.csv", index=False)
        print(f"💾 KPIs guardados en: {config.RESULTS_DIR}/kpis_summary.csv")
        
        kpis_by_cat.to_csv(f"{config.RESULTS_DIR}/kpis_by_category.csv", index=False)
        print(f"💾 KPIs por categoría guardados en: {config.RESULTS_DIR}/kpis_by_category.csv")
    
    return {
        'simulation': sim_df,
        'kpis': kpis,
        'kpis_by_category': kpis_by_cat
    }


if __name__ == "__main__":
    # Cargar datos
    print("📂 Cargando datos...")
    df = pd.read_csv(config.CLEANED_DATA)
    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL])
    
    policy_df = pd.read_csv(config.REORDER_POINTS)
    
    try:
        predictions_df = pd.read_csv(config.PREDICTIONS)
        predictions_df[config.DATE_COL] = pd.to_datetime(predictions_df[config.DATE_COL])
    except FileNotFoundError:
        print("⚠️  Predicciones no encontradas, usando demanda histórica")
        predictions_df = None
    
    # Ejecutar simulación
    results = run_simulation(df, policy_df, predictions_df, save=True)
    
    print("\n✅ Simulación completada exitosamente!")
