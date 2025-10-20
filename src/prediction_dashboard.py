"""
Dashboard de Visualización de Predicciones ML
Muestra gráficamente qué está prediciendo el modelo y con qué precisión
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Agregar el directorio raíz al path
sys.path.append(str(Path(__file__).parent.parent))

from config import DATA_TRANSFORMED, RESULTS_DIR


def create_prediction_dashboard():
    """
    Crea un dashboard visual completo de las predicciones
    """
    print("\n" + "="*70)
    print("  📊 DASHBOARD DE PREDICCIONES ML")
    print("="*70)
    print("🎯 Mostrando QUÉ predice el modelo y con qué precisión...\n")
    
    # Cargar datos
    pred_file = Path(DATA_TRANSFORMED) / 'retail_predictions.csv'
    df_pred = pd.read_csv(pred_file)
    
    # Renombrar columna si es necesario
    if 'lgbm_pred' in df_pred.columns and 'predictions' not in df_pred.columns:
        df_pred['predictions'] = df_pred['lgbm_pred']
    
    df_pred['Date'] = pd.to_datetime(df_pred['Date'])
    df_pred['error'] = df_pred['Units Sold'] - df_pred['predictions']
    df_pred['abs_error'] = df_pred['error'].abs()
    
    # Crear directorio de gráficos
    plots_dir = Path(RESULTS_DIR) / 'prediction_plots'
    plots_dir.mkdir(exist_ok=True, parents=True)
    
    # Configurar estilo
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # 1. VISTA GENERAL: Real vs Predicho
    print("Grafico 1: Vista General - Real vs Predicho")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Dashboard de Predicciones ML - Que esta prediciendo?', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # 1.1 Scatter: Real vs Predicho
    ax = axes[0, 0]
    sample = df_pred.sample(min(1000, len(df_pred)))
    ax.scatter(sample['Units Sold'], sample['predictions'], 
               alpha=0.3, s=20, color='steelblue')
    max_val = max(df_pred['Units Sold'].max(), df_pred['predictions'].max())
    ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Predicción Perfecta')
    ax.set_xlabel('Unidades Vendidas REALES', fontsize=11, fontweight='bold')
    ax.set_ylabel('Unidades PREDICHAS por ML', fontsize=11, fontweight='bold')
    ax.set_title('Real vs Predicho (cada punto es una venta)', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 1.2 Distribución de errores
    ax = axes[0, 1]
    ax.hist(df_pred['error'], bins=50, color='coral', alpha=0.7, edgecolor='black')
    ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Error = 0 (perfecto)')
    ax.set_xlabel('Error de Predicción (Real - Predicho)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Frecuencia', fontsize=11, fontweight='bold')
    ax.set_title('Distribución de Errores', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 1.3 Serie temporal por tienda
    ax = axes[1, 0]
    for store in df_pred['Store ID'].unique()[:3]:  # Top 3 tiendas
        store_data = df_pred[df_pred['Store ID'] == store].groupby('Date').agg({
            'Units Sold': 'sum',
            'predictions': 'sum'
        }).reset_index()
        ax.plot(store_data['Date'], store_data['Units Sold'], 
                label=f'{store} - Real', linestyle='-', linewidth=2, alpha=0.7)
        ax.plot(store_data['Date'], store_data['predictions'], 
                label=f'{store} - Predicho', linestyle='--', linewidth=1.5, alpha=0.7)
    
    ax.set_xlabel('Fecha', fontsize=11, fontweight='bold')
    ax.set_ylabel('Unidades Totales', fontsize=11, fontweight='bold')
    ax.set_title('Series Temporales: Real vs Predicho por Tienda', fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # 1.4 Precisión por tienda
    ax = axes[1, 1]
    store_accuracy = df_pred.groupby('Store ID').agg({
        'abs_error': 'mean',
        'Units Sold': 'mean'
    }).reset_index()
    store_accuracy['Accuracy_%'] = 100 - (store_accuracy['abs_error'] / store_accuracy['Units Sold'] * 100)
    
    bars = ax.bar(store_accuracy['Store ID'], store_accuracy['Accuracy_%'], 
                   color='lightgreen', edgecolor='black', alpha=0.8)
    ax.set_xlabel('Tienda', fontsize=11, fontweight='bold')
    ax.set_ylabel('Precisión (%)', fontsize=11, fontweight='bold')
    ax.set_title('Precisión del Modelo por Tienda', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.axhline(50, color='red', linestyle='--', linewidth=1, label='50% precisión')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Agregar valores sobre las barras
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(plots_dir / '01_dashboard_general.png', dpi=300, bbox_inches='tight')
    print(f"   Guardado: {plots_dir / '01_dashboard_general.png'}")
    
    
    # 2. ANÁLISIS POR PRODUCTO
    print("\nGrafico 2: Analisis Detallado por Producto")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Analisis por Producto - Que productos predice mejor?', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # 2.1 Top 10 productos más vendidos
    ax = axes[0, 0]
    top_products = df_pred.groupby('Product ID')['Units Sold'].sum().nlargest(10).reset_index()
    ax.barh(top_products['Product ID'], top_products['Units Sold'], 
            color='skyblue', edgecolor='black')
    ax.set_xlabel('Unidades Vendidas Totales', fontsize=11, fontweight='bold')
    ax.set_ylabel('Producto', fontsize=11, fontweight='bold')
    ax.set_title('Top 10 Productos Más Vendidos (REAL)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # 2.2 Precisión por producto
    ax = axes[0, 1]
    product_accuracy = df_pred.groupby('Product ID').agg({
        'abs_error': 'mean',
        'Units Sold': 'mean'
    }).reset_index()
    product_accuracy['MAE'] = product_accuracy['abs_error']
    product_accuracy_sorted = product_accuracy.nsmallest(10, 'MAE')
    
    ax.barh(product_accuracy_sorted['Product ID'], product_accuracy_sorted['MAE'], 
            color='lightcoral', edgecolor='black')
    ax.set_xlabel('Error Absoluto Medio (MAE)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Producto', fontsize=11, fontweight='bold')
    ax.set_title('Top 10 Productos con MEJOR Predicción (menor error)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # 2.3 Evolución temporal de producto específico
    ax = axes[1, 0]
    top_product = top_products.iloc[0]['Product ID']
    product_data = df_pred[df_pred['Product ID'] == top_product].copy()
    product_data = product_data.sort_values('Date')
    
    ax.plot(product_data['Date'], product_data['Units Sold'], 
            label='Ventas REALES', marker='o', linewidth=2, markersize=4, color='blue')
    ax.plot(product_data['Date'], product_data['predictions'], 
            label='PREDICCIÓN del modelo', marker='s', linewidth=2, markersize=4, 
            color='red', linestyle='--', alpha=0.7)
    ax.fill_between(product_data['Date'], product_data['Units Sold'], 
                     product_data['predictions'], alpha=0.2, color='purple')
    
    ax.set_xlabel('Fecha', fontsize=11, fontweight='bold')
    ax.set_ylabel('Unidades', fontsize=11, fontweight='bold')
    ax.set_title(f'Evolución Temporal: {top_product} (producto más vendido)', 
                 fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # 2.4 Heatmap de error por producto y tienda
    ax = axes[1, 1]
    error_matrix = df_pred.groupby(['Store ID', 'Product ID'])['abs_error'].mean().reset_index()
    error_pivot = error_matrix.pivot(index='Product ID', columns='Store ID', values='abs_error')
    
    # Mostrar solo top 10 productos
    top_10_products = df_pred.groupby('Product ID')['Units Sold'].sum().nlargest(10).index
    error_pivot_top = error_pivot.loc[error_pivot.index.isin(top_10_products)]
    
    sns.heatmap(error_pivot_top, annot=True, fmt='.1f', cmap='RdYlGn_r', 
                ax=ax, cbar_kws={'label': 'Error Absoluto Medio'})
    ax.set_xlabel('Tienda', fontsize=11, fontweight='bold')
    ax.set_ylabel('Producto', fontsize=11, fontweight='bold')
    ax.set_title('Mapa de Calor: Error por Producto x Tienda', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(plots_dir / '02_analisis_productos.png', dpi=300, bbox_inches='tight')
    print(f"   Guardado: {plots_dir / '02_analisis_productos.png'}")
    
    
    # 3. ANÁLISIS TEMPORAL
    print("\nGrafico 3: Patrones Temporales")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Analisis Temporal - Como evoluciona la prediccion?', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # 3.1 Evolución del error en el tiempo
    ax = axes[0, 0]
    temporal_error = df_pred.groupby('Date')['abs_error'].mean().reset_index()
    ax.plot(temporal_error['Date'], temporal_error['abs_error'], 
            color='darkred', linewidth=2, marker='o', markersize=3)
    ax.axhline(temporal_error['abs_error'].mean(), color='blue', 
               linestyle='--', linewidth=2, label=f'Promedio: {temporal_error["abs_error"].mean():.2f}')
    ax.set_xlabel('Fecha', fontsize=11, fontweight='bold')
    ax.set_ylabel('Error Absoluto Medio', fontsize=11, fontweight='bold')
    ax.set_title('Evolución del Error en el Tiempo', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # 3.2 Volumen total: Real vs Predicho
    ax = axes[0, 1]
    temporal_volume = df_pred.groupby('Date').agg({
        'Units Sold': 'sum',
        'predictions': 'sum'
    }).reset_index()
    
    ax.plot(temporal_volume['Date'], temporal_volume['Units Sold'], 
            label='Volumen REAL', linewidth=3, color='green', alpha=0.8)
    ax.plot(temporal_volume['Date'], temporal_volume['predictions'], 
            label='Volumen PREDICHO', linewidth=2, color='orange', 
            linestyle='--', alpha=0.8)
    ax.fill_between(temporal_volume['Date'], temporal_volume['Units Sold'], 
                     temporal_volume['predictions'], alpha=0.2, color='gray')
    
    ax.set_xlabel('Fecha', fontsize=11, fontweight='bold')
    ax.set_ylabel('Unidades Totales', fontsize=11, fontweight='bold')
    ax.set_title('Volumen Total: Real vs Predicho', fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # 3.3 Distribución de ventas por semana
    ax = axes[1, 0]
    df_pred['Week'] = df_pred['Date'].dt.isocalendar().week
    weekly_sales = df_pred.groupby('Week').agg({
        'Units Sold': 'mean',
        'predictions': 'mean'
    }).reset_index()
    
    x = range(len(weekly_sales))
    width = 0.35
    ax.bar([i - width/2 for i in x], weekly_sales['Units Sold'], 
           width, label='Real', color='steelblue', alpha=0.8)
    ax.bar([i + width/2 for i in x], weekly_sales['predictions'], 
           width, label='Predicho', color='orange', alpha=0.8)
    
    ax.set_xlabel('Semana del Año', fontsize=11, fontweight='bold')
    ax.set_ylabel('Unidades Promedio', fontsize=11, fontweight='bold')
    ax.set_title('Patrón Semanal: Real vs Predicho', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(weekly_sales['Week'].astype(int), rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 3.4 Precisión por período
    ax = axes[1, 1]
    df_pred['Month'] = df_pred['Date'].dt.to_period('M').astype(str)
    monthly_accuracy = df_pred.groupby('Month').agg({
        'abs_error': 'mean',
        'Units Sold': 'count'
    }).reset_index()
    monthly_accuracy.columns = ['Month', 'MAE', 'N_Predictions']
    
    ax.plot(monthly_accuracy['Month'], monthly_accuracy['MAE'], 
            marker='o', linewidth=2, markersize=8, color='purple')
    ax.set_xlabel('Mes', fontsize=11, fontweight='bold')
    ax.set_ylabel('Error Absoluto Medio (MAE)', fontsize=11, fontweight='bold')
    ax.set_title('Precisión del Modelo por Mes', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # Agregar número de predicciones como texto
    for i, row in monthly_accuracy.iterrows():
        ax.text(i, row['MAE'], f"n={row['N_Predictions']}", 
                ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(plots_dir / '03_analisis_temporal.png', dpi=300, bbox_inches='tight')
    print(f"   Guardado: {plots_dir / '03_analisis_temporal.png'}")
    
    
    # 4. RESUMEN EJECUTIVO
    print("\nGrafico 4: Resumen Ejecutivo")
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    fig.suptitle('Resumen Ejecutivo - Que tan buenas son las predicciones?', 
                 fontsize=16, fontweight='bold')
    
    # Métricas principales
    mae_global = df_pred['abs_error'].mean()
    rmse_global = (df_pred['error'] ** 2).mean() ** 0.5
    mape_global = (df_pred['abs_error'] / df_pred['Units Sold'] * 100).median()
    
    # 4.1 Métrica: MAE
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.text(0.5, 0.5, f'{mae_global:.2f}', 
             ha='center', va='center', fontsize=48, fontweight='bold', color='darkred')
    ax1.text(0.5, 0.2, 'Error Absoluto Medio\n(MAE)', 
             ha='center', va='center', fontsize=12, color='black')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    
    # 4.2 Métrica: RMSE
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.text(0.5, 0.5, f'{rmse_global:.2f}', 
             ha='center', va='center', fontsize=48, fontweight='bold', color='darkorange')
    ax2.text(0.5, 0.2, 'Raíz del Error\nCuadrático Medio (RMSE)', 
             ha='center', va='center', fontsize=12, color='black')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    
    # 4.3 Métrica: MAPE
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.text(0.5, 0.5, f'{mape_global:.1f}%', 
             ha='center', va='center', fontsize=48, fontweight='bold', color='darkgreen')
    ax3.text(0.5, 0.2, 'Error Porcentual\nAbsoluto Mediano (MAPE)', 
             ha='center', va='center', fontsize=12, color='black')
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis('off')
    
    # 4.4 Gráfico de radar de precisión por tienda
    ax4 = fig.add_subplot(gs[1, :], projection='polar')
    store_mae = df_pred.groupby('Store ID')['abs_error'].mean()
    angles = np.linspace(0, 2 * np.pi, len(store_mae), endpoint=False).tolist()
    values = store_mae.values.tolist()
    angles += angles[:1]
    values += values[:1]
    
    ax4.plot(angles, values, 'o-', linewidth=2, color='blue')
    ax4.fill(angles, values, alpha=0.25, color='blue')
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(store_mae.index)
    ax4.set_ylabel('MAE', fontsize=10)
    ax4.set_title('Precisión por Tienda (menor es mejor)', fontsize=12, fontweight='bold', pad=20)
    ax4.grid(True)
    
    # 4.5 Top insights
    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis('off')
    
    # Calcular insights
    best_store = store_mae.idxmin()
    worst_store = store_mae.idxmax()
    best_product = product_accuracy.nsmallest(1, 'MAE').iloc[0]['Product ID']
    total_predictions = len(df_pred)
    avg_real = df_pred['Units Sold'].mean()
    avg_pred = df_pred['predictions'].mean()
    
    insights_text = f"""
    INSIGHTS CLAVE:
    
    El modelo realizo {total_predictions:,} predicciones
    Promedio real: {avg_real:.2f} unidades | Promedio predicho: {avg_pred:.2f} unidades
    
    MEJOR DESEMPENO:
       * Tienda: {best_store} (MAE: {store_mae[best_store]:.2f})
       * Producto: {best_product}
    
    MAYOR OPORTUNIDAD DE MEJORA:
       * Tienda: {worst_store} (MAE: {store_mae[worst_store]:.2f})
    
    CONCLUSION:
       El modelo predice las ventas con un error promedio de {mae_global:.2f} unidades.
       Esto representa aproximadamente un {mape_global:.1f}% de error respecto a las ventas reales.
    """
    
    ax5.text(0.1, 0.5, insights_text, fontsize=11, verticalalignment='center',
             family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.savefig(plots_dir / '04_resumen_ejecutivo.png', dpi=300, bbox_inches='tight')
    print(f"   Guardado: {plots_dir / '04_resumen_ejecutivo.png'}")
    
    plt.close('all')
    
    # Resumen final
    print("\n" + "="*70)
    print("  DASHBOARD COMPLETADO")
    print("="*70)
    print(f"\nGraficos guardados en: {plots_dir}/")
    print("\nArchivos generados:")
    print("   1. 01_dashboard_general.png       - Vista general de predicciones")
    print("   2. 02_analisis_productos.png      - Analisis por producto")
    print("   3. 03_analisis_temporal.png       - Patrones temporales")
    print("   4. 04_resumen_ejecutivo.png       - Resumen con metricas clave")
    print("\nRESUMEN:")
    print(f"   * El modelo predice UNIDADES VENDIDAS futuras")
    print(f"   * Error promedio: {mae_global:.2f} unidades")
    print(f"   * Mejor tienda: {best_store}")
    print(f"   * Peor tienda: {worst_store}")
    print(f"   * Total predicciones: {total_predictions:,}")
    

if __name__ == "__main__":
    import numpy as np
    create_prediction_dashboard()
