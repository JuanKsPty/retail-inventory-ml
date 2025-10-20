"""
Explicación de la Línea de Tiempo de Predicciones
Muestra QUÉ período predice el modelo y CÓMO se divide
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import DATA_RAW, DATA_TRANSFORMED, RESULTS_DIR

def explain_prediction_timeline():
    """
    Crea una visualización clara de la línea de tiempo
    """
    print("\n" + "="*70)
    print("  ⏰ EXPLICACIÓN DE LA LÍNEA DE TIEMPO")
    print("="*70)
    
    # Cargar datos originales y predicciones
    df_raw = pd.read_csv(DATA_RAW, parse_dates=['Date'])
    df_pred = pd.read_csv(Path(DATA_TRANSFORMED) / 'retail_predictions.csv', parse_dates=['Date'])
    
    # Fechas importantes
    fecha_inicio_datos = df_raw['Date'].min()
    fecha_fin_datos = df_raw['Date'].max()
    fecha_inicio_pred = df_pred['Date'].min()
    fecha_fin_pred = df_pred['Date'].max()
    
    total_dias_datos = (fecha_fin_datos - fecha_inicio_datos).days + 1
    total_dias_pred = (fecha_fin_pred - fecha_inicio_pred).days + 1
    
    # Calcular split train/test
    test_size = 0.2
    split_point = int(len(df_raw) * (1 - test_size))
    df_raw_sorted = df_raw.sort_values('Date')
    fecha_split = df_raw_sorted.iloc[split_point]['Date']
    
    print(f"\n📊 RESUMEN DE DATOS:")
    print(f"   • Dataset original: {len(df_raw):,} registros")
    print(f"   • Período completo: {fecha_inicio_datos.date()} → {fecha_fin_datos.date()}")
    print(f"   • Total de días: {total_dias_datos} días")
    
    print(f"\n🔀 DIVISIÓN TRAIN/TEST:")
    print(f"   • Train (80%): {fecha_inicio_datos.date()} → {fecha_split.date()}")
    print(f"   • Test (20%):  {fecha_split.date()} → {fecha_fin_datos.date()}")
    print(f"   • El modelo SE ENTRENA con los primeros 80% de datos")
    print(f"   • El modelo SE EVALÚA con los últimos 20% de datos")
    
    print(f"\n🎯 PERÍODO DE PREDICCIÓN:")
    print(f"   • Primera predicción: {fecha_inicio_pred.date()}")
    print(f"   • Última predicción:  {fecha_fin_pred.date()}")
    print(f"   • Total predicciones: {len(df_pred):,} registros")
    print(f"   • Días predichos:     {total_dias_pred} días")
    
    print(f"\n💡 INTERPRETACIÓN:")
    if fecha_inicio_pred >= fecha_split:
        print(f"   ✅ Las predicciones son sobre el período de TEST (últimos 20%)")
        print(f"   ✅ El modelo NUNCA vio estos datos durante el entrenamiento")
        print(f"   ✅ Por eso podemos medir qué tan bueno es comparando con lo real")
    else:
        print(f"   ℹ️  Las predicciones incluyen datos del período de entrenamiento")
    
    # Crear visualización de línea de tiempo
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Configurar eje temporal
    y_pos = 5
    
    # Línea completa de datos
    ax.barh(y_pos + 3, total_dias_datos, left=0, height=0.8, 
            color='lightblue', edgecolor='black', linewidth=2, label='Dataset completo')
    
    # Split train/test
    dias_train = (fecha_split - fecha_inicio_datos).days
    dias_test = (fecha_fin_datos - fecha_split).days
    
    ax.barh(y_pos + 1.5, dias_train, left=0, height=0.6, 
            color='green', alpha=0.6, edgecolor='black', linewidth=1.5, label='TRAIN (80%)')
    ax.barh(y_pos + 1.5, dias_test, left=dias_train, height=0.6, 
            color='orange', alpha=0.6, edgecolor='black', linewidth=1.5, label='TEST (20%)')
    
    # Período de predicción
    dias_pred_offset = (fecha_inicio_pred - fecha_inicio_datos).days
    ax.barh(y_pos, total_dias_pred, left=dias_pred_offset, height=0.6, 
            color='red', alpha=0.7, edgecolor='black', linewidth=2, label='Predicciones')
    
    # Añadir textos explicativos
    ax.text(dias_train/2, y_pos + 1.5, f'ENTRENAMIENTO\n{dias_train} días', 
            ha='center', va='center', fontsize=11, fontweight='bold', color='white',
            bbox=dict(boxstyle='round', facecolor='green', alpha=0.8))
    
    ax.text(dias_train + dias_test/2, y_pos + 1.5, f'TEST\n{dias_test} días', 
            ha='center', va='center', fontsize=11, fontweight='bold', color='white',
            bbox=dict(boxstyle='round', facecolor='orange', alpha=0.8))
    
    ax.text(dias_pred_offset + total_dias_pred/2, y_pos, 
            f'PREDICCIONES\n{total_dias_pred} días\n({len(df_pred):,} registros)', 
            ha='center', va='center', fontsize=11, fontweight='bold', color='white',
            bbox=dict(boxstyle='round', facecolor='red', alpha=0.8))
    
    # Fechas importantes
    ax.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.axvline(dias_train, color='purple', linestyle='--', linewidth=2, alpha=0.7)
    ax.axvline(total_dias_datos, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.text(0, y_pos + 4, f'{fecha_inicio_datos.date()}', 
            ha='center', va='bottom', fontsize=10, fontweight='bold', rotation=45)
    ax.text(dias_train, y_pos + 4, f'{fecha_split.date()}\n(SPLIT)', 
            ha='center', va='bottom', fontsize=10, fontweight='bold', 
            rotation=45, color='purple')
    ax.text(total_dias_datos, y_pos + 4, f'{fecha_fin_datos.date()}', 
            ha='center', va='bottom', fontsize=10, fontweight='bold', rotation=45)
    
    # Configurar gráfico
    ax.set_ylim(4, 9)
    ax.set_xlim(-20, total_dias_datos + 20)
    ax.set_xlabel('Dias desde el inicio del dataset', fontsize=12, fontweight='bold')
    ax.set_title('LINEA DE TIEMPO: Que Periodo Predice el Modelo?', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_yticks([])
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, axis='x', alpha=0.3)
    
    # Añadir explicación en el gráfico
    explanation_text = f"""
EXPLICACION:

(1) Dataset completo: {fecha_inicio_datos.date()} a {fecha_fin_datos.date()} ({total_dias_datos} dias)

(2) Division Train/Test (80/20):
    * TRAIN: El modelo aprende de {dias_train} dias ({fecha_inicio_datos.date()} a {fecha_split.date()})
    * TEST: El modelo se evalua en {dias_test} dias ({fecha_split.date()} a {fecha_fin_datos.date()})

(3) Predicciones: {total_dias_pred} dias ({fecha_inicio_pred.date()} a {fecha_fin_pred.date()})
    * El modelo predice ventas para {len(df_pred):,} combinaciones (tienda x producto x fecha)
    * Estas predicciones estan en el periodo de TEST (datos nunca vistos)
    * Por eso podemos comparar: prediccion vs realidad

Cada prediccion es:
    "Cuantas unidades se venderan del Producto X en la Tienda Y en la Fecha Z?"
    """
    
    ax.text(0.02, 0.02, explanation_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='bottom', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            family='monospace')
    
    # Guardar
    plots_dir = Path(RESULTS_DIR) / 'prediction_plots'
    plots_dir.mkdir(exist_ok=True, parents=True)
    plt.tight_layout()
    plt.savefig(plots_dir / '00_timeline_explicacion.png', dpi=300, bbox_inches='tight')
    print(f"\n✅ Gráfico guardado: {plots_dir / '00_timeline_explicacion.png'}")
    
    # Crear segundo gráfico: Ejemplo concreto día a día
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Tomar una muestra de 30 días
    sample_days = df_pred['Date'].unique()[:30]
    sample_data = df_pred[df_pred['Date'].isin(sample_days)].copy()
    sample_data = sample_data.groupby('Date').agg({
        'Units Sold': 'sum',
        'lgbm_pred': 'sum' if 'lgbm_pred' in sample_data.columns else 'predictions'
    }).reset_index()
    
    if 'lgbm_pred' in df_pred.columns:
        sample_data['predictions'] = sample_data['lgbm_pred']
    
    # Gráfico de barras
    x = range(len(sample_data))
    width = 0.35
    
    bars1 = ax.bar([i - width/2 for i in x], sample_data['Units Sold'], 
                    width, label='Ventas REALES', color='steelblue', alpha=0.8)
    bars2 = ax.bar([i + width/2 for i in x], sample_data['predictions'], 
                    width, label='PREDICCIONES', color='coral', alpha=0.8)
    
    ax.set_xlabel('Fecha', fontsize=12, fontweight='bold')
    ax.set_ylabel('Unidades Totales (todas las tiendas y productos)', fontsize=12, fontweight='bold')
    ax.set_title('Ejemplo Concreto: Predicciones Dia a Dia (primeros 30 dias)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime('%Y-%m-%d') for d in sample_data['Date']], 
                        rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Añadir ejemplo específico
    ejemplo_dia = sample_data.iloc[0]
    ejemplo_text = f"""
EJEMPLO DEL PRIMER DIA ({ejemplo_dia['Date'].strftime('%Y-%m-%d')}):

* Ventas REALES ese dia: {ejemplo_dia['Units Sold']:.0f} unidades
* PREDICCION del modelo:  {ejemplo_dia['predictions']:.0f} unidades
* Diferencia: {abs(ejemplo_dia['Units Sold'] - ejemplo_dia['predictions']):.0f} unidades

Esto suma TODAS las ventas de:
  - 5 tiendas (S001, S002, S003, S004, S005)
  - 20 productos (P0001 a P0020)
  - 1 dia especifico

El modelo hace {len(df_pred):,} predicciones individuales
(cada combinacion: tienda x producto x dia)
    """
    
    ax.text(0.98, 0.97, ejemplo_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9),
            family='monospace')
    
    plt.tight_layout()
    plt.savefig(plots_dir / '00_ejemplo_diario.png', dpi=300, bbox_inches='tight')
    print(f"Grafico guardado: {plots_dir / '00_ejemplo_diario.png'}")
    
    plt.close('all')
    
    print("\n" + "="*70)
    print("  EXPLICACION COMPLETADA")
    print("="*70)
    print(f"\nGraficos guardados en: {plots_dir}/")
    print("   * 00_timeline_explicacion.png - Linea de tiempo completa")
    print("   * 00_ejemplo_diario.png       - Ejemplo dia a dia")

if __name__ == "__main__":
    explain_prediction_timeline()
