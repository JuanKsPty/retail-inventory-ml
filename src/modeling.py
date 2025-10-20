"""
Módulo para entrenamiento y evaluación de modelos ML
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.utils import (timer, save_with_message, print_section_header, 
                       print_dataframe_info, calculate_metrics, print_metrics,
                       create_temporal_split)
import config
import joblib


def prepare_features(df: pd.DataFrame) -> tuple:
    """
    Prepara features y target para modelado
    
    Args:
        df: DataFrame con features
        
    Returns:
        Tupla (X, y, feature_names)
    """
    print("\n🔧 Preparando features para modelado...")
    
    # Columnas a excluir
    exclude_cols = [
        config.DATE_COL, 
        config.TARGET_COL,
        config.STORE_COL,  # Store ID - tipo object
        config.PRODUCT_COL,  # Product ID - tipo object
        'Category',  # Ya codificada (mantener dummies)
        'Region',    # Ya codificada (mantener dummies)
        'Weather Condition',  # Ya codificada (mantener dummies)
        'Seasonality',  # Ya codificada (mantener dummies)
        'Demand Forecast',  # No usar pronóstico del dataset
        'Units Ordered'  # Variable derivada
    ]
    
    # Seleccionar features
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df[config.TARGET_COL]
    
    # Asegurar que todas las columnas sean numéricas
    print(f"   Verificando tipos de datos...")
    for col in X.columns:
        if X[col].dtype == 'object':
            print(f"   ⚠️  Convirtiendo columna '{col}' de object a numérico")
            X[col] = pd.to_numeric(X[col], errors='coerce')
        elif X[col].dtype == 'bool':
            print(f"   ✓ Convirtiendo columna '{col}' de bool a int")
            X[col] = X[col].astype(int)
    
    # Verificar que no queden columnas object
    non_numeric = X.select_dtypes(include=['object']).columns.tolist()
    if non_numeric:
        print(f"   ⚠️  Eliminando columnas object restantes: {non_numeric}")
        X = X.drop(columns=non_numeric)
        feature_cols = X.columns.tolist()
    
    print(f"   ✓ Features seleccionadas: {len(feature_cols)}")
    print(f"   ✓ Primeras 10: {feature_cols[:10]}")
    print(f"   ✓ Tipos de datos únicos: {X.dtypes.value_counts().to_dict()}")
    
    return X, y, feature_cols


@timer
def train_baseline_model(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """
    Entrena modelo baseline (media móvil 7 días)
    
    Args:
        train_df: Datos de entrenamiento
        test_df: Datos de prueba
        
    Returns:
        Diccionario con predicciones y métricas
    """
    print_section_header("MODELO BASELINE (Media Móvil 7 días)")
    
    # Usar el rolling mean como predicción
    lag_col = f'{config.TARGET_COL}_roll_mean_{config.ROLLING_WINDOW}'
    
    if lag_col not in test_df.columns:
        print(f"⚠️  Columna {lag_col} no encontrada, usando media simple")
        train_mean = train_df[config.TARGET_COL].mean()
        test_df['baseline_pred'] = train_mean
    else:
        test_df['baseline_pred'] = test_df[lag_col]
        # Rellenar NaN con media del train
        train_mean = train_df[config.TARGET_COL].mean()
        test_df['baseline_pred'].fillna(train_mean, inplace=True)
    
    # Calcular métricas
    y_true = test_df[config.TARGET_COL].values
    y_pred = test_df['baseline_pred'].values
    
    metrics = calculate_metrics(y_true, y_pred)
    print_metrics(metrics, "Baseline")
    
    return {
        'predictions': y_pred,
        'metrics': metrics,
        'model_name': 'Baseline (7-day MA)'
    }


@timer
def train_lightgbm_model(X_train: pd.DataFrame, y_train: pd.Series,
                        X_test: pd.DataFrame, y_test: pd.Series,
                        feature_names: list) -> dict:
    """
    Entrena modelo LightGBM
    
    Args:
        X_train: Features de entrenamiento
        y_train: Target de entrenamiento
        X_test: Features de prueba
        y_test: Target de prueba
        feature_names: Nombres de features
        
    Returns:
        Diccionario con modelo, predicciones y métricas
    """
    print_section_header("MODELO LIGHTGBM")
    
    print(f"📊 Dimensiones del conjunto de entrenamiento: {X_train.shape}")
    print(f"📊 Dimensiones del conjunto de prueba: {X_test.shape}")
    
    # Crear datasets de LightGBM
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data, feature_name=feature_names)
    
    # Entrenar modelo
    print("\n🚀 Entrenando LightGBM...")
    model = lgb.train(
        config.LGBM_PARAMS,
        train_data,
        valid_sets=[train_data, test_data],
        valid_names=['train', 'test'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=50)
        ]
    )
    
    # Predicciones
    print("\n🔮 Generando predicciones...")
    y_pred_train = model.predict(X_train, num_iteration=model.best_iteration)
    y_pred_test = model.predict(X_test, num_iteration=model.best_iteration)
    
    # Métricas en train
    train_metrics = calculate_metrics(y_train.values, y_pred_train)
    print_metrics(train_metrics, "LightGBM - Train")
    
    # Métricas en test
    test_metrics = calculate_metrics(y_test.values, y_pred_test)
    print_metrics(test_metrics, "LightGBM - Test")
    
    # Feature importance
    print("\n📊 Top 15 features más importantes:")
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False).head(15)
    print(importance_df.to_string(index=False))
    
    return {
        'model': model,
        'predictions_train': y_pred_train,
        'predictions_test': y_pred_test,
        'metrics_train': train_metrics,
        'metrics_test': test_metrics,
        'feature_importance': importance_df,
        'model_name': 'LightGBM'
    }


def compare_models(baseline_results: dict, lgbm_results: dict):
    """
    Compara resultados de baseline vs LightGBM
    
    Args:
        baseline_results: Resultados del baseline
        lgbm_results: Resultados de LightGBM
    """
    print_section_header("COMPARACIÓN DE MODELOS")
    
    # Crear tabla comparativa
    comparison = pd.DataFrame({
        'Modelo': ['Baseline (7-day MA)', 'LightGBM'],
        'MAE': [baseline_results['metrics']['MAE'], lgbm_results['metrics_test']['MAE']],
        'RMSE': [baseline_results['metrics']['RMSE'], lgbm_results['metrics_test']['RMSE']],
        'MAPE': [baseline_results['metrics']['MAPE'], lgbm_results['metrics_test']['MAPE']]
    })
    
    print(comparison.to_string(index=False))
    
    # Calcular mejora
    mae_improvement = ((baseline_results['metrics']['MAE'] - lgbm_results['metrics_test']['MAE']) / 
                       baseline_results['metrics']['MAE'] * 100)
    rmse_improvement = ((baseline_results['metrics']['RMSE'] - lgbm_results['metrics_test']['RMSE']) / 
                        baseline_results['metrics']['RMSE'] * 100)
    
    print(f"\n🎯 Mejora de LightGBM vs Baseline:")
    print(f"   MAE:  {mae_improvement:.2f}%")
    print(f"   RMSE: {rmse_improvement:.2f}%")
    
    # Guardar comparación
    comparison.to_csv(f"{config.RESULTS_DIR}/model_comparison.csv", index=False)
    print(f"\n💾 Comparación guardada en: {config.RESULTS_DIR}/model_comparison.csv")


def run_modeling(df: pd.DataFrame, save_model: bool = True) -> dict:
    """
    Pipeline completo de modelado
    
    Args:
        df: DataFrame con features
        save_model: Si True, guarda el modelo entrenado
        
    Returns:
        Diccionario con resultados
    """
    print_section_header("INICIANDO MODELADO")
    
    # Split temporal
    train_df, test_df = create_temporal_split(df, config.DATE_COL, config.TEST_SIZE)
    
    # Preparar features
    X_train, y_train, feature_names = prepare_features(train_df)
    X_test, y_test, _ = prepare_features(test_df)
    
    # Baseline
    baseline_results = train_baseline_model(train_df, test_df.copy())
    
    # LightGBM
    lgbm_results = train_lightgbm_model(X_train, y_train, X_test, y_test, feature_names)
    
    # Comparar modelos
    compare_models(baseline_results, lgbm_results)
    
    # Guardar predicciones
    predictions_df = test_df[[config.DATE_COL, config.STORE_COL, 
                             config.PRODUCT_COL, config.TARGET_COL]].copy()
    predictions_df['baseline_pred'] = baseline_results['predictions']
    predictions_df['lgbm_pred'] = lgbm_results['predictions_test']
    
    save_with_message(predictions_df, config.PREDICTIONS, 
                     "Predicciones guardadas")
    
    # Guardar modelo
    if save_model:
        model_path = f"{config.RESULTS_DIR}/lightgbm_model.txt"
        lgbm_results['model'].save_model(model_path)
        print(f"\n💾 Modelo guardado en: {model_path}")
    
    return {
        'train_df': train_df,
        'test_df': test_df,
        'baseline': baseline_results,
        'lgbm': lgbm_results,
        'predictions_df': predictions_df
    }


if __name__ == "__main__":
    # Cargar datos con features
    print("📂 Cargando datos con features...")
    df = pd.read_csv(config.FEATURES_DATA)
    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL])
    
    # Ejecutar modelado
    results = run_modeling(df, save_model=True)
    
    print("\n✅ Modelado completado exitosamente!")
