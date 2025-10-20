"""
Script principal para ejecutar el pipeline completo del proyecto ML
Enfocado en Machine Learning, predicción de demanda y optimización de inventario
"""
import sys
import pandas as pd
from src import data_processing, feature_engineering, modeling, inventory_policy, simulation, bi_aggregates
from src.utils import print_section_header
import config


def main():
    """
    Ejecuta el pipeline completo de ML
    """
    print_section_header("PROYECTO: MACHINE LEARNING - PREDICCIÓN DE DEMANDA Y OPTIMIZACIÓN DE INVENTARIO")
    print("🤖 Iniciando pipeline de ML...\n")
    
    try:
        # ===== 1. PROCESAMIENTO DE DATOS =====
        print_section_header("PASO 1/6: PROCESAMIENTO DE DATOS")
        df_clean = data_processing.process_data(save=True)
        print("✅ Paso 1 completado\n")
        
        # ===== 2. FEATURE ENGINEERING =====
        print_section_header("PASO 2/6: FEATURE ENGINEERING")
        df_features = feature_engineering.create_all_features(df_clean)
        feature_engineering.save_with_message(
            df_features, 
            config.FEATURES_DATA, 
            "Dataset con features guardado"
        )
        print("✅ Paso 2 completado\n")
        
        # ===== 3. MODELADO =====
        print_section_header("PASO 3/6: MODELADO ML")
        modeling_results = modeling.run_modeling(df_features, save_model=True)
        print("✅ Paso 3 completado\n")
        
        # ===== 4. POLÍTICA DE INVENTARIO =====
        print_section_header("PASO 4/6: POLÍTICA DE INVENTARIO")
        policy_df = inventory_policy.generate_inventory_policy(df_clean, save=True)
        print("✅ Paso 4 completado\n")
        
        # ===== 5. SIMULACIÓN =====
        print_section_header("PASO 5/6: SIMULACIÓN")
        predictions_df = modeling_results['predictions_df']
        simulation_results = simulation.run_simulation(
            df_clean, 
            policy_df, 
            predictions_df, 
            save=True
        )
        print("✅ Paso 5 completado\n")
        
        # ===== 6. AGREGADOS PARA BI =====
        print_section_header("PASO 6/6: AGREGADOS PARA BI")
        bi_agg = bi_aggregates.create_all_bi_aggregates(save=True)
        print("✅ Paso 6 completado\n")
        
        # ===== RESUMEN FINAL =====
        print_section_header("RESUMEN FINAL DEL PROYECTO ML")
        print("\n🤖 RESULTADOS DEL PIPELINE:")
        print(f"\n1️⃣  Datos procesados:")
        print(f"   - Filas totales: {len(df_clean):,}")
        print(f"   - Tiendas: {df_clean[config.STORE_COL].nunique()}")
        print(f"   - Productos: {df_clean[config.PRODUCT_COL].nunique()}")
        print(f"   - Categorías: {df_clean['Category'].nunique()}")
        print(f"   - Periodo: {df_clean[config.DATE_COL].min()} a {df_clean[config.DATE_COL].max()}")
        
        print(f"\n2️⃣  Modelos ML entrenados:")
        print(f"   - Baseline MAE: {modeling_results['baseline']['metrics']['MAE']:.2f}")
        print(f"   - LightGBM MAE: {modeling_results['lgbm']['metrics_test']['MAE']:.2f}")
        mae_improvement = ((modeling_results['baseline']['metrics']['MAE'] - 
                          modeling_results['lgbm']['metrics_test']['MAE']) / 
                          modeling_results['baseline']['metrics']['MAE'] * 100)
        print(f"   - Mejora: {mae_improvement:.2f}%")
        
        print(f"\n3️⃣  Política de inventario:")
        print(f"   - Mejora: {mae_improvement:.2f}%")
        
        print(f"\n3️⃣  Política de inventario:")
        print(f"   - SKUs con política: {len(policy_df)}")
        print(f"   - Safety stock promedio: {policy_df['safety_stock'].mean():.2f} unidades")
        print(f"   - Reorder point promedio: {policy_df['reorder_point'].mean():.2f} unidades")
        
        print(f"\n4️⃣  Resultados de simulación:")
        kpis = simulation_results['kpis']
        print(f"   - Service Level: {kpis['Service Level (%)']:.2f}%")
        print(f"   - Stockout Rate: {kpis['Stockout Rate (%)']:.2f}%")
        print(f"   - Waste Rate: {kpis['Waste Rate (%)']:.2f}%")
        print(f"   - Costo Total: ${kpis['Total Cost ($)']:,.2f}")
        
        print(f"\n📁 ARCHIVOS GENERADOS:")
        print(f"   - Datos transformados: {config.DATA_TRANSFORMED}/")
        print(f"   - Modelo ML: {config.RESULTS_DIR}/lightgbm_model.txt")
        
        print(f"\n💾 ARCHIVOS CSV PARA BI:")
        print(f"   ✓ {config.CLEANED_DATA}")
        print(f"   ✓ {config.FEATURES_DATA}")
        print(f"   ✓ {config.REORDER_POINTS}")
        print(f"   ✓ {config.PREDICTIONS}")
        print(f"   ✓ {config.SIMULATION_RESULTS}")
        
        print_section_header("✅ PIPELINE ML COMPLETADO EXITOSAMENTE")
        print("\n🎯 Próximos pasos recomendados:")
        print("   1. Importar CSVs a herramienta de BI (Power BI, Tableau, etc.)")
        print("   2. Revisar predicciones del modelo en retail_predictions.csv")
        print("   3. Analizar política de inventario por SKU")
        print("   4. Evaluar KPIs de simulación")
        print("   5. Ajustar hiperparámetros del modelo si es necesario")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
