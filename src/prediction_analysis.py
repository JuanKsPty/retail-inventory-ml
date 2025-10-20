"""
Módulo de análisis de predicciones - Convierte predicciones en información accionable
Genera insights, alertas y recomendaciones basadas en el modelo ML
"""

import pandas as pd
import numpy as np
import config
from src.utils import print_section_header, timer, save_with_message


@timer
def analyze_prediction_accuracy(df_pred: pd.DataFrame):
    """Analiza la precisión de las predicciones por diferentes segmentos"""
    print_section_header("ANÁLISIS DE PRECISIÓN DEL MODELO")
    
    # Calcular errores
    df_pred['error'] = df_pred[config.TARGET_COL] - df_pred['predictions']
    df_pred['abs_error'] = np.abs(df_pred['error'])
    df_pred['pct_error'] = (df_pred['abs_error'] / (df_pred[config.TARGET_COL] + 1)) * 100
    df_pred['over_predicted'] = df_pred['predictions'] > df_pred[config.TARGET_COL]
    
    print(f"\n📊 MÉTRICAS GENERALES:")
    print(f"   MAE (Error Absoluto Medio): {df_pred['abs_error'].mean():.2f} unidades")
    print(f"   RMSE: {np.sqrt((df_pred['error']**2).mean()):.2f} unidades")
    print(f"   Error % promedio: {df_pred['pct_error'].mean():.2f}%")
    print(f"   Sobre-predicciones: {df_pred['over_predicted'].sum():,} ({df_pred['over_predicted'].mean()*100:.1f}%)")
    print(f"   Sub-predicciones: {(~df_pred['over_predicted']).sum():,} ({(~df_pred['over_predicted']).mean()*100:.1f}%)")
    
    # Por tienda
    print(f"\n🏪 PRECISIÓN POR TIENDA:")
    store_accuracy = df_pred.groupby(config.STORE_COL).agg({
        'abs_error': ['mean', 'std'],
        'pct_error': 'mean',
        config.TARGET_COL: 'mean',
        'predictions': 'mean'
    }).round(2)
    store_accuracy.columns = ['MAE', 'Std_Error', 'Error_%', 'Real_Avg', 'Pred_Avg']
    print(store_accuracy)
    
    # Identificar mejor y peor tienda
    best_store = store_accuracy['MAE'].idxmin()
    worst_store = store_accuracy['MAE'].idxmax()
    print(f"\n   ✅ Mejor predicción: {best_store} (MAE: {store_accuracy.loc[best_store, 'MAE']:.2f})")
    print(f"   ⚠️  Peor predicción: {worst_store} (MAE: {store_accuracy.loc[worst_store, 'MAE']:.2f})")
    
    # Por producto
    print(f"\n📦 TOP 10 PRODUCTOS - MEJOR PREDICCIÓN:")
    product_accuracy = df_pred.groupby(config.PRODUCT_COL).agg({
        'abs_error': 'mean',
        config.TARGET_COL: 'mean',
        'predictions': 'mean'
    }).round(2)
    product_accuracy.columns = ['MAE', 'Real_Avg', 'Pred_Avg']
    product_accuracy['Accuracy_%'] = ((1 - product_accuracy['MAE'] / product_accuracy['Real_Avg']) * 100).round(2)
    best_products = product_accuracy.nsmallest(10, 'MAE')
    print(best_products)
    
    print(f"\n⚠️  TOP 10 PRODUCTOS - PEOR PREDICCIÓN:")
    worst_products = product_accuracy.nlargest(10, 'MAE')
    print(worst_products)
    
    return df_pred, store_accuracy, product_accuracy


@timer
def generate_demand_alerts(df_pred: pd.DataFrame):
    """Genera alertas basadas en predicciones vs histórico"""
    print_section_header("ALERTAS DE DEMANDA")
    
    df_pred[config.DATE_COL] = pd.to_datetime(df_pred[config.DATE_COL])
    
    # Calcular estadísticas históricas
    historical_stats = df_pred.groupby([config.STORE_COL, config.PRODUCT_COL])[config.TARGET_COL].agg([
        'mean', 'std'
    ]).reset_index()
    historical_stats.columns = [config.STORE_COL, config.PRODUCT_COL, 'hist_mean', 'hist_std']
    
    # Merge con predicciones
    df_alerts = df_pred.merge(historical_stats, on=[config.STORE_COL, config.PRODUCT_COL])
    
    # Detectar anomalías
    df_alerts['z_score'] = (df_alerts['predictions'] - df_alerts['hist_mean']) / (df_alerts['hist_std'] + 1)
    df_alerts['is_spike'] = df_alerts['z_score'] > 2  # Demanda alta inusual
    df_alerts['is_drop'] = df_alerts['z_score'] < -2  # Demanda baja inusual
    
    # Resumen de alertas
    n_spikes = df_alerts['is_spike'].sum()
    n_drops = df_alerts['is_drop'].sum()
    
    print(f"\n🚨 RESUMEN DE ALERTAS:")
    print(f"   📈 Picos de demanda detectados: {n_spikes:,} ({n_spikes/len(df_alerts)*100:.2f}%)")
    print(f"   📉 Caídas de demanda detectadas: {n_drops:,} ({n_drops/len(df_alerts)*100:.2f}%)")
    
    if n_spikes > 0:
        print(f"\n📈 TOP 10 PICOS DE DEMANDA MÁS ALTOS:")
        spikes = df_alerts[df_alerts['is_spike']].nlargest(10, 'z_score')[[
            config.DATE_COL, config.STORE_COL, config.PRODUCT_COL, 
            'predictions', 'hist_mean', 'z_score'
        ]]
        spikes['aumento_%'] = ((spikes['predictions'] / spikes['hist_mean'] - 1) * 100).round(1)
        print(spikes.to_string(index=False))
    
    if n_drops > 0:
        print(f"\n📉 TOP 10 CAÍDAS DE DEMANDA MÁS PRONUNCIADAS:")
        drops = df_alerts[df_alerts['is_drop']].nsmallest(10, 'z_score')[[
            config.DATE_COL, config.STORE_COL, config.PRODUCT_COL, 
            'predictions', 'hist_mean', 'z_score'
        ]]
        drops['caida_%'] = ((1 - drops['predictions'] / drops['hist_mean']) * 100).round(1)
        print(drops.to_string(index=False))
    
    return df_alerts


@timer
def generate_inventory_recommendations(df_pred: pd.DataFrame):
    """Genera recomendaciones de inventario basadas en predicciones"""
    print_section_header("RECOMENDACIONES DE INVENTARIO")
    
    # Cargar política de inventario
    policy_df = pd.read_csv(config.REORDER_POINTS)
    
    # Agregar predicciones promedio por SKU
    pred_summary = df_pred.groupby([config.STORE_COL, config.PRODUCT_COL]).agg({
        'predictions': ['mean', 'std', 'min', 'max']
    }).reset_index()
    pred_summary.columns = [config.STORE_COL, config.PRODUCT_COL, 
                           'pred_mean', 'pred_std', 'pred_min', 'pred_max']
    
    # Merge con política
    recommendations = policy_df.merge(pred_summary, on=[config.STORE_COL, config.PRODUCT_COL], how='left')
    
    # Calcular métricas
    recommendations['days_coverage'] = recommendations['safety_stock'] / (recommendations['pred_mean'] + 1)
    recommendations['risk_level'] = pd.cut(
        recommendations['days_coverage'],
        bins=[0, 1, 3, 7, np.inf],
        labels=['CRÍTICO', 'BAJO', 'ÓPTIMO', 'EXCESO']
    )
    
    # Recomendaciones
    recommendations['action'] = 'MANTENER'
    recommendations.loc[recommendations['risk_level'] == 'CRÍTICO', 'action'] = 'AUMENTAR STOCK'
    recommendations.loc[recommendations['risk_level'] == 'EXCESO', 'action'] = 'REDUCIR STOCK'
    
    recommendations['new_safety_stock'] = recommendations['safety_stock']
    recommendations.loc[recommendations['risk_level'] == 'CRÍTICO', 'new_safety_stock'] = (
        recommendations['pred_mean'] * 3
    ).round(0)
    recommendations.loc[recommendations['risk_level'] == 'EXCESO', 'new_safety_stock'] = (
        recommendations['pred_mean'] * 4
    ).round(0)
    
    print(f"\n📊 DISTRIBUCIÓN DE NIVELES DE RIESGO:")
    risk_counts = recommendations['risk_level'].value_counts()
    for level in ['CRÍTICO', 'BAJO', 'ÓPTIMO', 'EXCESO']:
        if level in risk_counts.index:
            count = risk_counts[level]
            pct = count / len(recommendations) * 100
            emoji = '🔴' if level == 'CRÍTICO' else '🟡' if level == 'BAJO' else '🟢' if level == 'ÓPTIMO' else '🔵'
            print(f"   {emoji} {level}: {count} SKUs ({pct:.1f}%)")
    
    # SKUs críticos
    critical = recommendations[recommendations['risk_level'] == 'CRÍTICO']
    if len(critical) > 0:
        print(f"\n🔴 ACCIÓN URGENTE - {len(critical)} SKUs CRÍTICOS:")
        print(critical[[config.STORE_COL, config.PRODUCT_COL, 'pred_mean', 
                       'safety_stock', 'new_safety_stock', 'days_coverage']].to_string(index=False))
    
    # SKUs con exceso
    excess = recommendations[recommendations['risk_level'] == 'EXCESO']
    if len(excess) > 0:
        print(f"\n🔵 OPTIMIZACIÓN - {len(excess)} SKUs CON EXCESO:")
        print(excess[[config.STORE_COL, config.PRODUCT_COL, 'pred_mean', 
                     'safety_stock', 'new_safety_stock', 'days_coverage']].head(10).to_string(index=False))
    
    return recommendations


@timer
def generate_business_insights(df_pred: pd.DataFrame):
    """Genera insights de negocio accionables"""
    print_section_header("INSIGHTS DE NEGOCIO")
    
    df_pred[config.DATE_COL] = pd.to_datetime(df_pred[config.DATE_COL])
    
    # 1. Tendencias temporales
    print(f"\n📅 TENDENCIAS TEMPORALES:")
    df_pred['week'] = df_pred[config.DATE_COL].dt.isocalendar().week
    df_pred['month'] = df_pred[config.DATE_COL].dt.month
    
    weekly_trend = df_pred.groupby('week')['predictions'].mean()
    trend_direction = "CRECIENTE ⬆️" if weekly_trend.iloc[-1] > weekly_trend.iloc[0] else "DECRECIENTE ⬇️"
    print(f"   Tendencia general: {trend_direction}")
    print(f"   Demanda promedio semana inicial: {weekly_trend.iloc[0]:.2f}")
    print(f"   Demanda promedio semana final: {weekly_trend.iloc[-1]:.2f}")
    print(f"   Cambio: {((weekly_trend.iloc[-1] / weekly_trend.iloc[0] - 1) * 100):+.2f}%")
    
    # 2. Productos con mayor crecimiento
    print(f"\n📈 TOP 5 PRODUCTOS CON MAYOR CRECIMIENTO PREVISTO:")
    product_trend = df_pred.groupby([config.PRODUCT_COL, 'month'])['predictions'].mean().reset_index()
    product_trend_pivot = product_trend.pivot(index=config.PRODUCT_COL, columns='month', values='predictions')
    
    if len(product_trend_pivot.columns) >= 2:
        growth = ((product_trend_pivot.iloc[:, -1] / product_trend_pivot.iloc[:, 0] - 1) * 100).sort_values(ascending=False)
        print(growth.head(5).to_string())
    
    # 3. Tiendas con mejor desempeño proyectado
    print(f"\n🏪 RANKING DE TIENDAS POR DEMANDA PROYECTADA:")
    store_performance = df_pred.groupby(config.STORE_COL).agg({
        'predictions': ['sum', 'mean'],
        config.TARGET_COL: 'mean'
    }).round(2)
    store_performance.columns = ['Total_Proyectado', 'Promedio_Proyectado', 'Promedio_Real']
    store_performance['Diferencia_%'] = ((store_performance['Promedio_Proyectado'] / 
                                          store_performance['Promedio_Real'] - 1) * 100).round(2)
    store_performance = store_performance.sort_values('Total_Proyectado', ascending=False)
    print(store_performance)
    
    # 4. Resumen ejecutivo
    print(f"\n💡 RESUMEN EJECUTIVO:")
    total_predicted = df_pred['predictions'].sum()
    total_real = df_pred[config.TARGET_COL].sum()
    variance = ((total_predicted / total_real - 1) * 100)
    
    print(f"   • Demanda total proyectada: {total_predicted:,.0f} unidades")
    print(f"   • Demanda real (histórica): {total_real:,.0f} unidades")
    print(f"   • Variación proyectada: {variance:+.2f}%")
    
    if variance > 5:
        print(f"   ⚠️  ALERTA: Se proyecta aumento significativo de demanda")
        print(f"      → Considerar aumentar inventario y capacidad operativa")
    elif variance < -5:
        print(f"   ⚠️  ALERTA: Se proyecta disminución significativa de demanda")
        print(f"      → Considerar reducir pedidos y optimizar inventario existente")
    else:
        print(f"   ✅ Demanda estable proyectada, mantener operaciones normales")


@timer
def create_actionable_report(df_pred: pd.DataFrame):
    """Crea reporte consolidado con todas las recomendaciones"""
    print_section_header("GENERANDO REPORTE CONSOLIDADO")
    
    # Análisis de precisión
    df_pred, store_accuracy, product_accuracy = analyze_prediction_accuracy(df_pred)
    
    # Alertas de demanda
    df_alerts = generate_demand_alerts(df_pred)
    
    # Recomendaciones de inventario
    recommendations = generate_inventory_recommendations(df_pred)
    
    # Insights de negocio
    generate_business_insights(df_pred)
    
    # Guardar reportes
    output_dir = f"{config.DATA_TRANSFORMED}/reports"
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Reporte de precisión
    precision_report = pd.DataFrame({
        'Store': store_accuracy.index,
        'MAE': store_accuracy['MAE'],
        'Error_%': store_accuracy['Error_%'],
        'Nivel': ['Excelente' if mae < 50 else 'Bueno' if mae < 70 else 'Regular' 
                 for mae in store_accuracy['MAE']]
    })
    save_with_message(precision_report, f"{output_dir}/precision_report.csv", "Reporte de precisión")
    
    # 2. Alertas de demanda
    alerts_report = df_alerts[df_alerts['is_spike'] | df_alerts['is_drop']][[
        config.DATE_COL, config.STORE_COL, config.PRODUCT_COL,
        'predictions', 'hist_mean', 'z_score', 'is_spike', 'is_drop'
    ]].sort_values('z_score', key=abs, ascending=False)
    save_with_message(alerts_report, f"{output_dir}/demand_alerts.csv", "Alertas de demanda")
    
    # 3. Recomendaciones de inventario
    save_with_message(recommendations, f"{output_dir}/inventory_recommendations.csv", 
                     "Recomendaciones de inventario")
    
    # 4. Predicciones enriquecidas
    predictions_enriched = df_pred[[
        config.DATE_COL, config.STORE_COL, config.PRODUCT_COL,
        config.TARGET_COL, 'predictions', 'error', 'abs_error', 'pct_error'
    ]]
    save_with_message(predictions_enriched, f"{output_dir}/predictions_enriched.csv", 
                     "Predicciones enriquecidas")
    
    print_section_header("✅ ANÁLISIS COMPLETADO")
    print(f"\n📁 Reportes guardados en: {output_dir}/")
    print(f"   1. precision_report.csv          - Precisión por tienda")
    print(f"   2. demand_alerts.csv             - Alertas de demanda anómala")
    print(f"   3. inventory_recommendations.csv - Recomendaciones de inventario")
    print(f"   4. predictions_enriched.csv      - Predicciones con análisis")
    
    return {
        'precision_report': precision_report,
        'alerts_report': alerts_report,
        'recommendations': recommendations,
        'predictions_enriched': predictions_enriched
    }


def run_prediction_analysis():
    """Ejecuta análisis completo de predicciones"""
    print_section_header("ANÁLISIS DE PREDICCIONES ML")
    print("🔍 Convirtiendo predicciones en información accionable...\n")
    
    # Cargar predicciones
    df_pred = pd.read_csv(config.PREDICTIONS)
    print(f"✅ Predicciones cargadas: {len(df_pred):,} registros\n")
    
    # Renombrar columna de predicciones si es necesario
    if 'lgbm_pred' in df_pred.columns and 'predictions' not in df_pred.columns:
        df_pred['predictions'] = df_pred['lgbm_pred']
        print("📝 Usando predicciones de LightGBM (lgbm_pred)\n")
    
    # Generar todos los análisis
    reports = create_actionable_report(df_pred)
    
    return reports


if __name__ == "__main__":
    run_prediction_analysis()
