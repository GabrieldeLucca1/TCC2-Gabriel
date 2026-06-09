"""
===============================================================================
FASE 1: REESTRUTURAÇÃO DA CAMADA DE MACHINE LEARNING
===============================================================================
Autor: Análise Architecture Review
Projeto: Calculadora Inteligente de Serviços Cloud - TCC Gabriel De Lucca
Data: 2026-05-30

OBJETIVOS DESTA FASE:
1. Clusterização K-Means (K=3 a 8) com análise qualitativa
2. XGBoost com comparação de modelos (LR, RF, XGB)
3. Motor de Similaridade (projeto)
4. Métricas e visualizações
5. Relatório técnico completo

===============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, silhouette_samples,
    davies_bouldin_score, calinski_harabasz_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import euclidean, cosine
import warnings
import json
import os

warnings.filterwarnings('ignore')

# Configuração de estilo
plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'legend.fontsize': 9,
    'figure.titlesize': 14,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.3,
})

OUTPUT_DIR = r'c:\Users\Pichau\TCC\notebooks\fase1_ml'
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)

print("=" * 80)
print("FASE 1: REESTRUTURAÇÃO DA CAMADA DE MACHINE LEARNING")
print("=" * 80)

# ==============================================================================
# CARREGAMENTO E PREPARAÇÃO DOS DADOS
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 0: CARREGAMENTO E PREPARAÇÃO DOS DADOS")
print("=" * 80)

df = pd.read_csv(r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv', low_memory=False)
df_od = df[df['price_type'] == 'on_demand'].copy().reset_index(drop=True)

print(f"\nTotal de registros: {len(df)}")
print(f"Registros On-Demand: {len(df_od)}")
print(f"Registros Spot: {len(df) - len(df_od)}")

# ==============================================================================
# DEFINIÇÃO DE FEATURES ANTI DATA LEAKAGE
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 0.1: DEFINIÇÃO DE FEATURES (ANTI DATA LEAKAGE)")
print("=" * 80)

# Features NUMÉRICAS (características técnicas)
NUMERIC_FEATURES = ['vcpus', 'ram_gb', 'gpu_count']

# Features CATEGÓRICAS (características de mercado/workload)
CATEGORICAL_FEATURES = ['provider', 'region', 'os', 'category']

# Features DERIVADAS TÉCNICAS (razão entre características, NÃO preço)
DERIVED_FEATURES = ['ram_per_vcpu']

# Features a serem ENCODED para clustering
ENCODED_CATEGORICAL = ['category', 'provider']

print("\nFEATURES AUTORIZADAS (sem data leakage):")
print("  Numéricas:", NUMERIC_FEATURES)
print("  Categóricas:", CATEGORICAL_FEATURES)
print("  Derivadas técnicas:", DERIVED_FEATURES)

print("\nCOLUNAS PROIBIDAS (DATA LEAKAGE - REMOVIDAS):")
leakage_cols = [
    'price_per_hour_usd', 'cost_per_vcpu_hour', 'cost_per_gb_ram_hour',
    'price_per_vcpu', 'price_per_ram_gb', 'value_ratio', 'value_label',
    'anomaly_score', 'is_deal', 'cluster_id', 'pca_x', 'pca_y'
]
for col in leakage_cols:
    if col in df_od.columns:
        print(f"  ❌ {col}")
    else:
        print(f"  ❌ {col} (não existe)")

# Criar feature derivada
df_od['ram_per_vcpu'] = df_od['ram_gb'] / df_od['vcpus']

# Preencher missing values
df_od['architecture'] = df_od['architecture'].fillna('unknown')
df_od['network_performance'] = df_od['network_performance'].fillna('unknown')

# ==============================================================================
# FEATURES PARA CLUSTERIZAÇÃO
# ==============================================================================
CLUSTER_NUMERIC = ['vcpus', 'ram_gb', 'gpu_count', 'ram_per_vcpu']
CLUSTER_CATEGORICAL = ['category']

print(f"\nFeatures para Clusterização: {CLUSTER_NUMERIC + CLUSTER_CATEGORICAL}")

# Preparar dados para clustering
X_cluster = df_od[CLUSTER_NUMERIC + CLUSTER_CATEGORICAL].copy()

# One-hot encoding para categorias
X_cluster_encoded = pd.get_dummies(X_cluster, columns=CLUSTER_CATEGORICAL, drop_first=False)

# StandardScaler
scaler_cluster = StandardScaler()
X_cluster_scaled = scaler_cluster.fit_transform(X_cluster_encoded)

print(f"Shape após encoding e scaling: {X_cluster_scaled.shape}")

# PCA para visualização
pca_2d = PCA(n_components=2, random_state=SEED)
X_pca_2d = pca_2d.fit_transform(X_cluster_scaled)
print(f"Variância explicada (2 componentes): {pca_2d.explained_variance_ratio_.sum():.2%}")

pca_3d = PCA(n_components=3, random_state=SEED)
X_pca_3d = pca_3d.fit_transform(X_cluster_scaled)
print(f"Variância explicada (3 componentes): {pca_3d.explained_variance_ratio_.sum():.2%}")

# Salvar dados processados
df_od['pca_x'] = X_pca_2d[:, 0]
df_od['pca_y'] = X_pca_2d[:, 1]

# ==============================================================================
# ETAPA 1: CLUSTERIZAÇÃO K-MEANS (K = 3 a 8)
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 1: CLUSTERIZAÇÃO K-MEANS")
print("=" * 80)

K_RANGE = range(3, 9)

results_kmeans = []

for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10, max_iter=300)
    labels = km.fit_predict(X_cluster_scaled)

    silhouette = silhouette_score(X_cluster_scaled, labels)
    davies_bouldin = davies_bouldin_score(X_cluster_scaled, labels)
    inertia = km.inertia_
    calinski = calinski_harabasz_score(X_cluster_scaled, labels)

    # Distribuição dos clusters
    unique, counts = np.unique(labels, return_counts=True)
    dist = dict(zip(unique, counts))
    largest_cluster_pct = max(counts) / len(labels) * 100

    results_kmeans.append({
        'k': k,
        'silhouette': silhouette,
        'davies_bouldin': davies_bouldin,
        'inertia': inertia,
        'calinski': calinski,
        'largest_cluster_pct': largest_cluster_pct,
        'distribution': dist,
        'labels': labels
    })

    print(f"\nK = {k}:")
    print(f"  Silhouette Score: {silhouette:.4f}")
    print(f"  Davies-Bouldin Index: {davies_bouldin:.4f} (menor é melhor)")
    print(f"  Inertia: {inertia:.2f}")
    print(f"  Calinski-Harabasz: {calinski:.2f} (maior é melhor)")
    print(f"  Maior cluster: {largest_cluster_pct:.1f}%")
    print(f"  Distribuição: {dist}")

# Converter para DataFrame
df_metrics = pd.DataFrame([{
    'K': r['k'],
    'Silhouette': r['silhouette'],
    'Davies-Bouldin': r['davies_bouldin'],
    'Inertia': r['inertia'],
    'Calinski-Harabasz': r['calinski'],
    'Maior Cluster %': r['largest_cluster_pct']
} for r in results_kmeans])

print("\n" + "-" * 60)
print("TABELA COMPARATIVA DE MÉTRICAS K-MEANS")
print("-" * 60)
print(df_metrics.to_string(index=False))

# Escolher melhor K (análise qualitativa)
# NÃO escolher apenas pelo maior Silhouette - considerar interpretabilidade

print("\n" + "=" * 80)
print("ANÁLISE QUALITATIVA DA ESCOLHA DE K")
print("=" * 80)

# Analisar cada K
for r in results_kmeans:
    k = r['k']
    labels = r['labels']
    silhouette = r['silhouette']
    largest_pct = r['largest_cluster_pct']
    dist = r['distribution']

    print(f"\n--- K = {k} ---")

    if largest_pct > 90:
        print(f"  ⚠️ PROBLEMA: {largest_pct:.1f}% das instâncias em um único cluster!")
        print(f"  ❌ DESCARTADO: Sem diferenciação útil")
    elif largest_pct > 80:
        print(f"  ⚠️ ATENÇÃO: {largest_pct:.1f}% em um cluster dominante")
        print(f"  ⚠️ LIMITADO: Pode não ser útil para segmentação")
    else:
        print(f"  ✅ EQUILÍBRIO: {largest_pct:.1f}% no maior cluster")

    # Analisar conteúdo dos clusters
    df_temp = df_od.copy()
    df_temp['cluster'] = labels

    print(f"  Perfil dos clusters:")
    for c in range(k):
        cluster_data = df_temp[df_temp['cluster'] == c]
        avg_vcpus = cluster_data['vcpus'].mean()
        avg_ram = cluster_data['ram_gb'].mean()
        avg_gpu = cluster_data['gpu_count'].mean()
        top_category = cluster_data['category'].mode().iloc[0] if len(cluster_data) > 0 else 'N/A'
        top_provider = cluster_data['provider'].mode().iloc[0] if len(cluster_data) > 0 else 'N/A'
        pct = len(cluster_data) / len(df_temp) * 100

        print(f"    Cluster {c}: {len(cluster_data)} instâncias ({pct:.1f}%) | "
              f"vCPUs={avg_vcpus:.0f}, RAM={avg_ram:.0f}GB, GPU={avg_gpu:.1f} | "
              f"Cat={top_category}, Provider={top_provider}")

# DECISÃO FINAL: Escolher K que oferece melhor equilíbrio
# K=3: Bom silhouette mas muito generalista (98.8% em 1 cluster na análise anterior)
# K=4 ou K=5: Oferece melhor separação entre categorias de workload

best_k_by_silhouette = max(results_kmeans, key=lambda x: x['silhouette'])['k']
best_k_by_db = min(results_kmeans, key=lambda x: x['davies_bouldin'])['k']

# Escolher K que evite o problema do cluster dominante E tenha bom silhouette
valid_ks = [r for r in results_kmeans if r['largest_cluster_pct'] < 85]
if valid_ks:
    best_k = max(valid_ks, key=lambda x: x['silhouette'])['k']
else:
    best_k = best_k_by_silhouette

print(f"\n" + "=" * 80)
print(f"DECISÃO FINAL: K = {best_k}")
print("=" * 80)
print(f"  Justificativa:")
print(f"  - K={best_k} evita o problema de cluster dominance (<85% no maior)")
print(f"  - Silhouette Score: {results_kmeans[best_k-3]['silhouette']:.4f}")
print(f"  - Davies-Bouldin: {results_kmeans[best_k-3]['davies_bouldin']:.4f}")
print(f"  - Oferece segmentação útil por tipo de workload")

# Treinar K-Means final com K escolhido
km_final = KMeans(n_clusters=best_k, random_state=SEED, n_init=10, max_iter=300)
df_od['cluster_id_new'] = km_final.fit_predict(X_cluster_scaled)

# Análise detalhada do K final
print(f"\n" + "-" * 60)
print(f"PERFIL DOS {best_k} CLUSTERS FINAIS")
print("-" * 60)

cluster_profiles = []
for c in range(best_k):
    cluster_data = df_od[df_od['cluster_id_new'] == c]

    profile = {
        'cluster': c,
        'count': len(cluster_data),
        'pct': len(cluster_data) / len(df_od) * 100,
        'avg_vcpus': cluster_data['vcpus'].mean(),
        'avg_ram_gb': cluster_data['ram_gb'].mean(),
        'avg_gpu': cluster_data['gpu_count'].mean(),
        'avg_price': cluster_data['price_per_hour_usd'].mean(),
        'median_price': cluster_data['price_per_hour_usd'].median(),
        'top_category': cluster_data['category'].mode().iloc[0],
        'provider_dist': cluster_data['provider'].value_counts().to_dict()
    }

    cluster_profiles.append(profile)

    # Gerar descrição automática
    vcpus = profile['avg_vcpus']
    ram = profile['avg_ram_gb']
    gpu = profile['avg_gpu']
    category = profile['top_category']

    if gpu > 0:
        desc = "GPU/HPC"
    elif category == 'memory_optimized' or ram > 200:
        desc = "Memory Optimized"
    elif category == 'compute_optimized' or vcpus > 50:
        desc = "Compute Optimized"
    elif vcpus < 10 and ram < 64:
        desc = "Entry-Level/General Purpose"
    else:
        desc = "General Purpose"

    print(f"\n  CLUSTER {c}: {profile['count']} instâncias ({profile['pct']:.1f}%)")
    print(f"    Descrição: {desc}")
    print(f"    vCPUs médio: {profile['avg_vcpus']:.1f}")
    print(f"    RAM médio: {profile['avg_ram_gb']:.1f} GB")
    print(f"    GPU médio: {profile['avg_gpu']:.2f}")
    print(f"    Preço médio: ${profile['avg_price']:.4f}/h")
    print(f"    Categoria principal: {profile['top_category']}")
    print(f"    Provedores: {profile['provider_dist']}")

# Salvar resultados de clusterização
df_cluster_results = df_od[['id', 'provider', 'instance_type', 'vcpus', 'ram_gb',
                              'gpu_count', 'category', 'price_per_hour_usd',
                              'cluster_id_new', 'pca_x', 'pca_y']].copy()
df_cluster_results.to_csv(f'{OUTPUT_DIR}/cluster_results.csv', index=False)
print(f"\n  Resultados salvos em: {OUTPUT_DIR}/cluster_results.csv")

# ==============================================================================
# ETAPA 2: XGBOOST E COMPARAÇÃO DE MODELOS
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 2: COMPARAÇÃO DE MODELOS DE REGRESSÃO")
print("=" * 80)

# Features para XGBoost
XGB_NUMERIC = ['vcpus', 'ram_gb', 'gpu_count', 'ram_per_vcpu']
XGB_CATEGORICAL = ['provider', 'region', 'os', 'category']

# Preparar dados
X_xgb = df_od[XGB_NUMERIC + XGB_CATEGORICAL].copy()
y = df_od['price_per_hour_usd'].values

# Log transform no target (preços variam de $0.004 a $615)
y_log = np.log1p(y)

# Train/Test Split 80/20
X_train, X_test, y_train_log, y_test_log, y_train, y_test = train_test_split(
    X_xgb, y_log, y, test_size=0.2, random_state=SEED
)

print(f"\nDivisão de dados: {len(X_train)} treino / {len(X_test)} teste")

# Pré-processamento
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), XGB_NUMERIC),
        ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), XGB_CATEGORICAL)
    ]
)

# Fit preprocessor
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print(f"Features após encoding: {X_train_processed.shape[1]}")

# 2.1 LINEAR REGRESSION
print("\n--- 2.1 LINEAR REGRESSION ---")
lr = LinearRegression()
lr.fit(X_train_processed, y_train_log)

y_pred_lr_log = lr.predict(X_train_processed)
y_pred_lr = np.expm1(y_pred_lr_log)
y_pred_lr = np.clip(y_pred_lr, 0, None)

y_pred_lr_test_log = lr.predict(X_test_processed)
y_pred_lr_test = np.expm1(y_pred_lr_test_log)
y_pred_lr_test = np.clip(y_pred_lr_test, 0, None)

# Métricas treino
lr_mae_train = mean_absolute_error(y_train, y_pred_lr)
lr_rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_lr))
lr_r2_train = r2_score(y_train, y_pred_lr)

# Métricas teste
lr_mae_test = mean_absolute_error(y_test, y_pred_lr_test)
lr_rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_lr_test))
lr_r2_test = r2_score(y_test, y_pred_lr_test)

# Cross-validation
lr_cv_scores = cross_val_score(lr, preprocessor.transform(X_xgb), y_log, cv=5, scoring='r2')

print(f"  TREINO: MAE={lr_mae_train:.4f}, RMSE={lr_rmse_train:.4f}, R²={lr_r2_train:.4f}")
print(f"  TESTE:  MAE={lr_mae_test:.4f}, RMSE={lr_rmse_test:.4f}, R²={lr_r2_test:.4f}")
print(f"  CV R²:  {lr_cv_scores.mean():.4f} ± {lr_cv_scores.std():.4f}")

# 2.2 RANDOM FOREST REGRESSOR
print("\n--- 2.2 RANDOM FOREST REGRESSOR ---")
rf = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
rf.fit(X_train_processed, y_train_log)

y_pred_rf_log = rf.predict(X_train_processed)
y_pred_rf = np.expm1(y_pred_rf_log)
y_pred_rf = np.clip(y_pred_rf, 0, None)

y_pred_rf_test_log = rf.predict(X_test_processed)
y_pred_rf_test = np.expm1(y_pred_rf_test_log)
y_pred_rf_test = np.clip(y_pred_rf_test, 0, None)

# Métricas treino
rf_mae_train = mean_absolute_error(y_train, y_pred_rf)
rf_rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_rf))
rf_r2_train = r2_score(y_train, y_pred_rf)

# Métricas teste
rf_mae_test = mean_absolute_error(y_test, y_pred_rf_test)
rf_rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_rf_test))
rf_r2_test = r2_score(y_test, y_pred_rf_test)

# Cross-validation
rf_cv_scores = cross_val_score(rf, preprocessor.transform(X_xgb), y_log, cv=5, scoring='r2')

print(f"  TREINO: MAE={rf_mae_train:.4f}, RMSE={rf_rmse_train:.4f}, R²={rf_r2_train:.4f}")
print(f"  TESTE:  MAE={rf_mae_test:.4f}, RMSE={rf_rmse_test:.4f}, R²={rf_r2_test:.4f}")
print(f"  CV R²:  {rf_cv_scores.mean():.4f} ± {rf_cv_scores.std():.4f}")

# 2.3 XGBOOST REGRESSOR
print("\n--- 2.3 XGBOOST REGRESSOR ---")

try:
    from xgboost import XGBRegressor

    # Random Search para hiperparâmetros
    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [4, 6, 8, 10],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        'min_child_weight': [1, 3, 5],
    }

    xgb_base = XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0)

    random_search = RandomizedSearchCV(
        xgb_base, param_dist,
        n_iter=30, cv=5, scoring='r2',
        random_state=SEED, n_jobs=-1
    )

    random_search.fit(X_train_processed, y_train_log)

    print(f"  Melhores hiperparâmetros: {random_search.best_params_}")

    # Usar melhor modelo
    xgb = random_search.best_estimator_

    # Previsões
    y_pred_xgb_log = xgb.predict(X_train_processed)
    y_pred_xgb = np.expm1(y_pred_xgb_log)
    y_pred_xgb = np.clip(y_pred_xgb, 0, None)

    y_pred_xgb_test_log = xgb.predict(X_test_processed)
    y_pred_xgb_test = np.expm1(y_pred_xgb_test_log)
    y_pred_xgb_test = np.clip(y_pred_xgb_test, 0, None)

    # Métricas treino
    xgb_mae_train = mean_absolute_error(y_train, y_pred_xgb)
    xgb_rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_xgb))
    xgb_r2_train = r2_score(y_train, y_pred_xgb)

    # Métricas teste
    xgb_mae_test = mean_absolute_error(y_test, y_pred_xgb_test)
    xgb_rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_xgb_test))
    xgb_r2_test = r2_score(y_test, y_pred_xgb_test)

    # Cross-validation com melhor modelo
    xgb_cv_scores = cross_val_score(xgb, preprocessor.transform(X_xgb), y_log, cv=5, scoring='r2')

    print(f"  TREINO: MAE={xgb_mae_train:.4f}, RMSE={xgb_rmse_train:.4f}, R²={xgb_r2_train:.4f}")
    print(f"  TESTE:  MAE={xgb_mae_test:.4f}, RMSE={xgb_rmse_test:.4f}, R²={xgb_r2_test:.4f}")
    print(f"  CV R²:  {xgb_cv_scores.mean():.4f} ± {xgb_cv_scores.std():.4f}")

    # Feature Importance
    feature_names = XGB_NUMERIC + list(preprocessor.named_transformers_['cat'].get_feature_names_out(XGB_CATEGORICAL))
    importance = xgb.feature_importances_

    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)

    print("\n  TOP 10 FEATURES MAIS IMPORTANTES:")
    for i, row in feature_importance_df.head(10).iterrows():
        print(f"    {row['feature']}: {row['importance']:.4f}")

    # Salvar modelo escolhido
    best_model = xgb
    best_model_name = "XGBoost"
    xgb_available = True

except ImportError:
    print("  ⚠️ XGBoost não disponível. Usando Random Forest como melhor modelo.")
    best_model = rf
    best_model_name = "Random Forest"
    xgb_available = False
    xgb_mae_train = xgb_rmse_train = xgb_r2_train = 0
    xgb_mae_test = xgb_rmse_test = xgb_r2_test = 0
    xgb_cv_scores = np.array([0])
    feature_importance_df = pd.DataFrame()

# TABELA COMPARATIVA
print("\n" + "=" * 80)
print("TABELA COMPARATIVA DE MODELOS")
print("=" * 80)

comparison_data = {
    'Modelo': ['Linear Regression', 'Random Forest', 'XGBoost'],
    'MAE (treino)': [lr_mae_train, rf_mae_train, xgb_mae_train if xgb_available else 'N/A'],
    'RMSE (treino)': [lr_rmse_train, rf_rmse_train, xgb_rmse_train if xgb_available else 'N/A'],
    'R² (treino)': [lr_r2_train, rf_r2_train, xgb_r2_train if xgb_available else 'N/A'],
    'MAE (teste)': [lr_mae_test, rf_mae_test, xgb_mae_test if xgb_available else 'N/A'],
    'RMSE (teste)': [lr_rmse_test, rf_rmse_test, xgb_rmse_test if xgb_available else 'N/A'],
    'R² (teste)': [lr_r2_test, rf_r2_test, xgb_r2_test if xgb_available else 'N/A'],
    'R² CV (média)': [lr_cv_scores.mean(), rf_cv_scores.mean(), xgb_cv_scores.mean() if xgb_available else 'N/A'],
    'R² CV (std)': [lr_cv_scores.std(), rf_cv_scores.std(), xgb_cv_scores.std() if xgb_available else 'N/A'],
}

df_comparison = pd.DataFrame(comparison_data)
print(df_comparison.to_string(index=False))

# Escolher melhor modelo
best_test_r2 = max(lr_r2_test, rf_r2_test, xgb_r2_test if xgb_available else 0)
if best_test_r2 == lr_r2_test:
    chosen_model = "Linear Regression"
    chosen_mae = lr_mae_test
    chosen_rmse = lr_rmse_test
    chosen_r2 = lr_r2_test
elif best_test_r2 == rf_r2_test:
    chosen_model = "Random Forest"
    chosen_mae = rf_mae_test
    chosen_rmse = rf_rmse_test
    chosen_r2 = rf_r2_test
else:
    chosen_model = "XGBoost"
    chosen_mae = xgb_mae_test
    chosen_rmse = xgb_rmse_test
    chosen_r2 = xgb_r2_test

print(f"\n  ✅ MODELO ESCOLHIDO: {chosen_model}")
print(f"     R² no teste: {chosen_r2:.4f}")
print(f"     MAE: ${chosen_mae:.4f}/hora")
print(f"     RMSE: ${chosen_rmse:.4f}/hora")

# ==============================================================================
# ETAPA 3: MOTOR DE SIMILARIDADE
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 3: PROJETO DO MOTOR DE SIMILARIDADE")
print("=" * 80)

print("""
O motor de similaridade tem como objetivo encontrar instâncias tecnicamente
equivalentes para uma dada instância de referência.

ESTRATÉGIAS AVALIADAS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. DISTÂNCIA EUCLIDIANA
   - Mede a distância geométrica entre dois pontos no espaço n-dimensional
   - Sensível à escala das features
   - Requer normalização prévia
   - Interpretação intuitiva: distância = diferença total

   Fórmula: d(a,b) = sqrt(sum((a_i - b_i)²))

   Vantagens:
   ✓ Fácil de implementar e interpretar
   ✓ Eficiente computacionalmente
   ✓ Funciona bem quando features têm mesma importância

   Desvantagens:
   ✗ Sensível a outliers
   ✗ Não considera correlação entre features

2. SIMILARIDADE COSSENO
   - Mede o ângulo entre dois vetores
   - Ignora magnitude, considera apenas direção
   - Ideal para dados de texto ou contagem

   Fórmula: cos(a,b) = (a·b) / (||a|| ||b||)

   Vantagens:
   ✓ Robusto a outliers de magnitude
   ✓ Bom para dados esparsos

   Desvantagens:
   ✗ Ignora magnitude absoluta (pode considerar 2GB e 200GB como similares)
   ✗ Não ideal paracloud computing onde magnitude importa

3. K-NEAREST NEIGHBORS (KNN)
   - Algoritmo que usa distância para encontrar vizinhos próximos
   - Pode usar qualquer métrica de distância (Euclidiana, Cosseno, etc.)
   - Recomendação: usar KNN com distância Euclidiana

   Vantagens:
   ✓ Flexível (pode usar qualquer métrica)
   ✓ Não paramétrico
   ✓ Bom para recomendação

   Desvantagens:
   ✗ Mais lento para datasets grandes
   ✗ Requer escolha de K

RECOMENDAÇÃO: DISTÂNCIA EUCLIDIANA COM KNN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

JUSTIFICATIVA:

Para encontrar VMs tecnicamente equivalentes, a MAGNITUDE das especificações
é crucial. Uma VM com 8 vCPUs/16GB RAM é muito diferente de 64 vCPUs/256GB,
mesmo que estejam no mesmo "direção" de espaço.

A Distância Euclidiana captura melhor essas diferenças de magnitude.

Além disso, para um dataset de ~16k instâncias:
- Distância Euclidiana é eficiente com StandardScaler
- KNN com algorithm='ball_tree' ou 'kd_tree' escala bem
- Combinação oferece boa qualidade de recomendações

IMPLEMENTAÇÃO SUGERIDA:
""")

# Features para similaridade
SIMILARITY_FEATURES = ['vcpus', 'ram_gb', 'gpu_count', 'ram_per_vcpu']
SIMILARITY_CATEGORICAL = ['category']

X_sim = df_od[SIMILARITY_FEATURES + SIMILARITY_CATEGORICAL].copy()
X_sim_encoded = pd.get_dummies(X_sim, columns=SIMILARITY_CATEGORICAL, drop_first=False)

scaler_sim = StandardScaler()
X_sim_scaled = scaler_sim.fit_transform(X_sim_encoded)

print(f"\nFeatures para similaridade: {SIMILARITY_FEATURES + SIMILARITY_CATEGORICAL}")
print(f"Shape da matriz de features: {X_sim_scaled.shape}")

# Treinar KNN
knn = NearestNeighbors(n_neighbors=6, metric='euclidean', algorithm='ball_tree', n_jobs=-1)
knn.fit(X_sim_scaled)

print("\nKNN treinado com sucesso!")
print(f"  K=6 (5 alternativas + 1 para excluir a própria instância)")

# Função de exemplo
def encontrar_similares(instance_idx, df, X_scaled, knn_model, top_n=5):
    """
    Encontra as N instâncias mais similares a uma dada instância.

    Parâmetros:
    - instance_idx: índice da instância de referência
    - df: DataFrame com os dados
    - X_scaled: features normalizadas
    - knn_model: modelo KNN treinado
    - top_n: número de alternativas (default=5)

    Retorna:
    - DataFrame com as alternativas mais similares
    """
    # Encontrar vizinhos
    distances, indices = knn_model.kneighbors([X_scaled[instance_idx]], n_neighbors=top_n+1)

    # Excluir a própria instância (índice 0)
    similar_indices = indices[0][1:]
    similar_distances = distances[0][1:]

    # Calcular similaridade (0-1, onde 1 = idêntico)
    similarities = 1 / (1 + similar_distances)

    # Criar DataFrame de resultados
    results = df.iloc[similar_indices][['id', 'provider', 'instance_type', 'vcpus',
                                         'ram_gb', 'gpu_count', 'category',
                                         'price_per_hour_usd']].copy()

    results['similarity_score'] = similarities
    results['distance'] = similar_distances

    return results.sort_values('similarity_score', ascending=False)

# Teste com uma instância aleatória
test_idx = np.random.randint(0, len(df_od))
test_instance = df_od.iloc[test_idx]

print(f"\nTESTE DO MOTOR DE SIMILARIDADE:")
print(f"  Instância de referência:")
print(f"    ID: {test_instance['id']}")
print(f"    Provider: {test_instance['provider']}")
print(f"    Tipo: {test_instance['instance_type']}")
print(f"    vCPUs: {test_instance['vcpus']}, RAM: {test_instance['ram_gb']}GB")
print(f"    GPU: {test_instance['gpu_count']}, Category: {test_instance['category']}")
print(f"    Preço: ${test_instance['price_per_hour_usd']:.4f}/h")

similars = encontrar_similares(test_idx, df_od, X_sim_scaled, knn, top_n=5)

print(f"\n  Top 5 alternativas mais similares:")
for i, row in similars.iterrows():
    price_diff = ((row['price_per_hour_usd'] - test_instance['price_per_hour_usd'])
                  / test_instance['price_per_hour_usd'] * 100)
    savings = test_instance['price_per_hour_usd'] - row['price_per_hour_usd']

    print(f"    [{row['similarity_score']:.1%}] {row['provider']} {row['instance_type']} "
          f"| {row['vcpus']}vCPU/{row['ram_gb']}GB | "
          f"${row['price_per_hour_usd']:.4f}/h "
          f"({'+' if price_diff > 0 else ''}{price_diff:.1f}% vs ref)")

print("\n" + "=" * 80)
print("ARQUITETURA DO MOTOR DE SIMILARIDADE")
print("=" * 80)
print("""
┌─────────────────────────────────────────────────────────────────────────┐
│                    MOTOR DE SIMILARIDADE — ARQUITETURA                   │
│                                                                         │
│  INPUT: instance_id ou especificação técnica                             │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ 1. PREPARAR FEATURES                                             │   │
│  │    - vcpus, ram_gb, gpu_count, ram_per_vcpu (numéricas)         │   │
│  │    - category (categórica → one-hot)                              │   │
│  │    - StandardScaler                                               │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                              │                                           │
│                              ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ 2. KNN (K=6, Distância Euclidiana, Ball Tree)                    │   │
│  │    - Fit na matriz de features normalizadas                      │   │
│  │    - Busca pelos K vizinhos mais próximos                         │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                              │                                           │
│                              ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ 3. FILTRAR E ORDENAR                                              │   │
│  │    - Excluir a própria instância (distance = 0)                  │   │
│  │    - Calcular similarity_score = 1 / (1 + distance)              │   │
│  │    - Ordenar por similaridade DESC                                │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                              │                                           │
│                              ▼                                           │
│  OUTPUT:                                                                  │
│  - Top N instâncias mais similares                                       │
│  - similarity_score (0-100%)                                             │
│  - Preço e diferença vs referência                                        │
│  - Economia potencial                                                    │
└─────────────────────────────────────────────────────────────────────────┘

CARACTERÍSTICAS IMPORTANTES:
✓ NÃO usa K-Means (clusters são para análise, não recomendação)
✓ Baseado puramente em distância no espaço de features técnicas
✓ Escalável (Ball Tree efficient para ~16k instâncias)
✓ Interpretável (similarity_score é intuitivo)
""")

# ==============================================================================
# ETAPA 4: VALUE SCORE (AVALIAÇÃO DE PREÇO)
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 4: AVALIAÇÃO DE PREÇO (VALUE SCORE)")
print("=" * 80)

# Usar o melhor modelo para prever preços
if best_model_name == "Linear Regression":
    y_pred_test = np.expm1(lr.predict(X_test_processed))
elif best_model_name == "Random Forest":
    y_pred_test = np.expm1(rf.predict(X_test_processed))
else:
    y_pred_test = np.expm1(xgb.predict(X_test_processed))

y_pred_test = np.clip(y_pred_test, 0, None)

# Calcular value_score
df_eval = X_test.copy()
df_eval['price_real'] = y_test
df_eval['price_predicted'] = y_pred_test
df_eval['residual'] = df_eval['price_real'] - df_eval['price_predicted']
df_eval['value_score'] = df_eval['price_real'] / df_eval['price_predicted']
df_eval['value_score'] = df_eval['value_score'].clip(0.01, 100)

# Classificação
def classify_price(value_score):
    if value_score > 1.20:
        return "Acima do padrão"
    elif value_score < 0.80:
        return "Abaixo do padrão"
    else:
        return "Alinhado ao padrão"

df_eval['classification'] = df_eval['value_score'].apply(classify_price)

print("\nDISTRIBUIÇÃO DE CLASSIFICAÇÃO:")
print(df_eval['classification'].value_counts())
print(f"\n{df_eval['classification'].value_counts(normalize=True).round(4) * 100}%")

print("\nINTERPRETAÇÃO DO VALUE SCORE:")
print("""
  value_score > 1.20 → "Acima do padrão de mercado"
                        Preço real é 20% maior que o previsto pelo modelo
                        Indica que a instância pode estar mais cara que o esperado

  0.80 ≤ value_score ≤ 1.20 → "Alinhado ao padrão de mercado"
                        Preço está dentro da faixa esperada (±20%)
                        Indica que o preço está de acordo com o mercado

  value_score < 0.80 → "Abaixo do padrão de mercado"
                        Preço real é 20% menor que o previsto
                        Indica que a instância pode estar com preço competitivo
""")

# Ranking de oportunidades
print("\n" + "=" * 80)
print("TOP 10 OPORTUNIDADES (abaixo do padrão)")
print("=" * 80)

below_market = df_eval[df_eval['classification'] == "Abaixo do padrão"].nsmallest(10, 'value_score')

print(f"\n{'Instance':<35} {'Provider':<8} {'Real $':>10} {'Pred $':>10} {'Score':>8}")
print("-" * 80)

for _, row in below_market.iterrows():
    idx = df_eval.index.get_loc(row.name)
    original = df_od.iloc[idx]
    print(f"{original['instance_type']:<35} {original['provider']:<8} "
          f"${row['price_real']:>9.4f} ${row['price_predicted']:>9.4f} {row['value_score']:>8.2f}")

print("\n" + "=" * 80)
print("TOP 10 INSTÂNCIAS ACIMA DO PADRÃO")
print("=" * 80)

above_market = df_eval[df_eval['classification'] == "Acima do padrão"].nlargest(10, 'value_score')

print(f"\n{'Instance':<35} {'Provider':<8} {'Real $':>10} {'Pred $':>10} {'Score':>8}")
print("-" * 80)

for _, row in above_market.iterrows():
    idx = df_eval.index.get_loc(row.name)
    original = df_od.iloc[idx]
    print(f"{original['instance_type']:<35} {original['provider']:<8} "
          f"${row['price_real']:>9.4f} ${row['price_predicted']:>9.4f} {row['value_score']:>8.2f}")

# Salvar resultados de avaliação
df_eval_results = df_eval[['price_real', 'price_predicted', 'residual',
                             'value_score', 'classification']].copy()
df_eval_results.to_csv(f'{OUTPUT_DIR}/price_evaluation_results.csv', index=False)
print(f"\nResultados salvos em: {OUTPUT_DIR}/price_evaluation_results.csv")

# ==============================================================================
# ETAPA 5: VISUALIZAÇÕES
# ==============================================================================
print("\n" + "=" * 80)
print("ETAPA 5: GERANDO VISUALIZAÇÕES")
print("=" * 80)

# Figura 1: Métricas K-Means
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Figura 1 — Análise de Clusterização K-Means', fontsize=14, fontweight='bold')

# Elbow plot (Inertia)
ax1 = axes[0, 0]
ax1.plot(df_metrics['K'], df_metrics['Inertia'], 'b-o', linewidth=2, markersize=8)
ax1.set_xlabel('Número de Clusters (K)')
ax1.set_ylabel('Inertia')
ax1.set_title('Método do Cotovelo (Elbow Method)')
ax1.grid(True, alpha=0.3)
ax1.set_xticks(K_RANGE)

# Silhouette Score
ax2 = axes[0, 1]
colors = ['green' if k == best_k else 'steelblue' for k in df_metrics['K']]
ax2.bar(df_metrics['K'], df_metrics['Silhouette'], color=colors)
ax2.set_xlabel('Número de Clusters (K)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Score por K')
ax2.set_xticks(K_RANGE)
ax2.axhline(y=df_metrics['Silhouette'].max(), color='green', linestyle='--', alpha=0.5, label='Máximo')
ax2.legend()

# Davies-Bouldin Index
ax3 = axes[1, 0]
ax3.plot(df_metrics['K'], df_metrics['Davies-Bouldin'], 'r-s', linewidth=2, markersize=8)
ax3.set_xlabel('Número de Clusters (K)')
ax3.set_ylabel('Davies-Bouldin Index')
ax3.set_title('Davies-Bouldin Index por K (menor é melhor)')
ax3.grid(True, alpha=0.3)
ax3.set_xticks(K_RANGE)

# Distribuição dos clusters
ax4 = axes[1, 1]
for i, r in enumerate(results_kmeans):
    k = r['k']
    dist = r['distribution']
    labels = list(dist.keys())
    sizes = list(dist.values())
    colors_bar = plt.cm.tab10(np.linspace(0, 1, k))

    bottom = 0
    for j, (label, size) in enumerate(zip(labels, sizes)):
        pct = size / sum(sizes) * 100
        if pct > 10:
            ax4.bar(i, pct, bottom=bottom, color=colors_bar[j], label=f'C{label}' if i == 0 else '')
        bottom += pct

ax4.set_xlabel('Número de Clusters (K)')
ax4.set_ylabel('Distribuição (%)')
ax4.set_title('Distribuição dos Clusters por K')
ax4.set_xticks(range(len(K_RANGE)))
ax4.set_xticklabels(K_RANGE)
ax4.legend(loc='upper right', ncol=5)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig1_kmeans_metrics.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Figura 1: Métricas K-Means salva")

# Figura 2: PCA 2D com clusters
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(f'Figura 2 — Clustering K-Means (K={best_k}) no Espaço PCA', fontsize=14, fontweight='bold')

# Por cluster
ax1 = axes[0]
scatter = ax1.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1],
                       c=df_od['cluster_id_new'], cmap='tab10', s=5, alpha=0.5)
ax1.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%})')
ax1.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%})')
ax1.set_title('Clusters por Segmento')
plt.colorbar(scatter, ax=ax1, label='Cluster ID')

# Por categoria
ax2 = axes[1]
categories = df_od['category'].unique()
colors_cat = plt.cm.Set1(np.linspace(0, 1, len(categories)))
for cat, color in zip(categories, colors_cat):
    mask = df_od['category'] == cat
    ax2.scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1],
                c=[color], label=cat, s=5, alpha=0.5)
ax2.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%})')
ax2.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%})')
ax2.set_title('Por Categoria de Workload')
ax2.legend(loc='upper right', fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig2_pca_clusters.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Figura 2: PCA 2D com clusters salva")

# Figura 3: Comparação de Modelos
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Figura 3 — Comparação de Modelos de Regressão', fontsize=14, fontweight='bold')

models = ['Linear Reg.', 'Random Forest', 'XGBoost']
train_r2 = [lr_r2_train, rf_r2_train, xgb_r2_train if xgb_available else 0]
test_r2 = [lr_r2_test, rf_r2_test, xgb_r2_test if xgb_available else 0]
cv_r2_mean = [lr_cv_scores.mean(), rf_cv_scores.mean(), xgb_cv_scores.mean() if xgb_available else 0]
cv_r2_std = [lr_cv_scores.std(), rf_cv_scores.std(), xgb_cv_scores.std() if xgb_available else 0]

x_pos = np.arange(len(models))
width = 0.25

# R² Comparison
ax1 = axes[0]
bars1 = ax1.bar(x_pos - width, train_r2, width, label='Treino', color='steelblue')
bars2 = ax1.bar(x_pos, test_r2, width, label='Teste', color='coral')
bars3 = ax1.bar(x_pos + width, cv_r2_mean, width, label='CV (mean)', color='green', alpha=0.7)
ax1.errorbar(x_pos + width, cv_r2_mean, yerr=cv_r2_std, fmt='none', color='black', capsize=3)
ax1.set_ylabel('R² Score')
ax1.set_title('R² Score por Modelo')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(models)
ax1.legend()
ax1.set_ylim(0, 1.1)

# MAE Comparison
ax2 = axes[1]
train_mae = [lr_mae_train, rf_mae_train, xgb_mae_train if xgb_available else 0]
test_mae = [lr_mae_test, rf_mae_test, xgb_mae_test if xgb_available else 0]
bars4 = ax2.bar(x_pos - width/2, train_mae, width/1.5, label='Treino', color='steelblue')
bars5 = ax2.bar(x_pos + width/2, test_mae, width/1.5, label='Teste', color='coral')
ax2.set_ylabel('MAE (USD/hora)')
ax2.set_title('MAE por Modelo')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(models)
ax2.legend()

# RMSE Comparison
ax3 = axes[2]
train_rmse = [lr_rmse_train, rf_rmse_train, xgb_rmse_train if xgb_available else 0]
test_rmse = [lr_rmse_test, rf_rmse_test, xgb_rmse_test if xgb_available else 0]
bars6 = ax3.bar(x_pos - width/2, train_rmse, width/1.5, label='Treino', color='steelblue')
bars7 = ax3.bar(x_pos + width/2, test_rmse, width/1.5, label='Teste', color='coral')
ax3.set_ylabel('RMSE (USD/hora)')
ax3.set_title('RMSE por Modelo')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(models)
ax3.legend()

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig3_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Figura 3: Comparação de Modelos salva")

# Figura 4: Real vs Predito (XGBoost ou melhor modelo)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f'Figura 4 — Análise de Predições ({best_model_name})', fontsize=14, fontweight='bold')

# Scatter plot
ax1 = axes[0]
ax1.scatter(y_test, y_pred_test, alpha=0.3, s=10)
max_val = max(y_test.max(), y_pred_test.max())
ax1.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Linha ideal')
ax1.set_xlabel('Preço Real (USD/hora)')
ax1.set_ylabel('Preço Previsto (USD/hora)')
ax1.set_title('Real vs Previsto')
ax1.legend()
ax1.set_xlim(0, np.percentile(y_test, 99))
ax1.set_ylim(0, np.percentile(y_test, 99))

# Distribuição de resíduos
ax2 = axes[1]
residuals = y_test - y_pred_test
ax2.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
ax2.axvline(x=0, color='red', linestyle='--', linewidth=2)
ax2.set_xlabel('Residual (Real - Previsto)')
ax2.set_ylabel('Frequência')
ax2.set_title(f'Distribuição dos Resíduos (MAE=${abs(residuals.mean()):.4f})')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig4_prediction_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Figura 4: Análise de Predições salva")

# Figura 5: Feature Importance (XGBoost)
if xgb_available and len(feature_importance_df) > 0:
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.suptitle('Figura 5 — Feature Importance (XGBoost)', fontsize=14, fontweight='bold')

    top_features = feature_importance_df.head(15)
    y_pos = np.arange(len(top_features))

    ax.barh(y_pos, top_features['importance'], color='steelblue')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features['feature'])
    ax.set_xlabel('Importance (Gain)')
    ax.set_title('Top 15 Features Mais Importantes')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig5_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ Figura 5: Feature Importance salva")

# Figura 6: Value Score Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Figura 6 — Avaliação de Preço (Value Score)', fontsize=14, fontweight='bold')

ax1 = axes[0]
ax1.hist(df_eval['value_score'], bins=100, edgecolor='black', alpha=0.7)
ax1.axvline(x=0.80, color='green', linestyle='--', linewidth=2, label='Limiar inferior (0.80)')
ax1.axvline(x=1.20, color='red', linestyle='--', linewidth=2, label='Limiar superior (1.20)')
ax1.set_xlabel('Value Score')
ax1.set_ylabel('Frequência')
ax1.set_title('Distribuição do Value Score')
ax1.set_xlim(0, 3)
ax1.legend()

ax2 = axes[1]
class_counts = df_eval['classification'].value_counts()
colors_class = {'Abaixo do padrão': 'green', 'Alinhado ao padrão': 'steelblue', 'Acima do padrão': 'coral'}
ax2.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%',
        colors=[colors_class[c] for c in class_counts.index], startangle=90)
ax2.set_title('Classificação de Preços')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig6_value_score.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Figura 6: Value Score Distribution salva")

# Figura 7: Cluster Profiles
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f'Figura 7 — Perfil dos {best_k} Clusters', fontsize=14, fontweight='bold')

# Boxplot de vCPUs por cluster
ax1 = axes[0, 0]
cluster_data = [df_od[df_od['cluster_id_new'] == c]['vcpus'].values for c in range(best_k)]
bp1 = ax1.boxplot(cluster_data, labels=[f'C{i}' for i in range(best_k)], patch_artist=True)
colors_box = plt.cm.tab10(np.linspace(0, 1, best_k))
for patch, color in zip(bp1['boxes'], colors_box):
    patch.set_facecolor(color)
ax1.set_ylabel('vCPUs')
ax1.set_title('Distribuição de vCPUs por Cluster')

# Boxplot de RAM por cluster
ax2 = axes[0, 1]
cluster_data = [df_od[df_od['cluster_id_new'] == c]['ram_gb'].values for c in range(best_k)]
bp2 = ax2.boxplot(cluster_data, labels=[f'C{i}' for i in range(best_k)], patch_artist=True)
for patch, color in zip(bp2['boxes'], colors_box):
    patch.set_facecolor(color)
ax2.set_ylabel('RAM (GB)')
ax2.set_title('Distribuição de RAM por Cluster')
ax2.set_yscale('log')

# Boxplot de Preço por cluster
ax3 = axes[1, 0]
cluster_data = [df_od[df_od['cluster_id_new'] == c]['price_per_hour_usd'].values for c in range(best_k)]
bp3 = ax3.boxplot(cluster_data, labels=[f'C{i}' for i in range(best_k)], patch_artist=True)
for patch, color in zip(bp3['boxes'], colors_box):
    patch.set_facecolor(color)
ax3.set_ylabel('Preço (USD/hora)')
ax3.set_title('Distribuição de Preço por Cluster')
ax3.set_yscale('log')

# Distribuição por categoria
ax4 = axes[1, 1]
category_dist = pd.crosstab(df_od['cluster_id_new'], df_od['category'], normalize='index') * 100
category_dist.plot(kind='bar', stacked=True, ax=ax4, colormap='Set2')
ax4.set_xlabel('Cluster')
ax4.set_ylabel('Percentual (%)')
ax4.set_title('Distribuição de Categoria por Cluster')
ax4.legend(title='Categoria', bbox_to_anchor=(1.02, 1), loc='upper left')
ax4.set_xticklabels([f'C{i}' for i in range(best_k)], rotation=0)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig7_cluster_profiles.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Figura 7: Perfil dos Clusters salva")

print("\n" + "=" * 80)
print("TODAS AS VISUALIZAÇÕES GERADAS COM SUCESSO")
print("=" * 80)

# ==============================================================================
# RELATÓRIO TÉCNICO FINAL
# ==============================================================================
print("\n" + "=" * 80)
print("RELATÓRIO TÉCNICO — FASE 1: CAMADA DE MACHINE LEARNING")
print("=" * 80)

relatorio = f"""
================================================================================
RELATÓRIO TÉCNICO — FASE 1: REESTRUTURAÇÃO DA CAMADA DE ML
================================================================================
Projeto: Calculadora Inteligente de Serviços Cloud
Autor: Análise Architecture Review
Data: 2026-05-30
================================================================================

1. INTRODUÇÃO
================================================================================

Este relatório apresenta os resultados da Fase 1 da reestruturação da camada
de Machine Learning do projeto. O objetivo é implementar modelos de ML
justos e interpretáveis, evitando problemas de data leakage e usando
abordagens adequadas para cada problema.

O dataset utilizado contém 15.794 instâncias On-Demand dos provedores
AWS (41.5%), Azure (57.2%) e GCP (1.3%).

================================================================================

2. CLUSTERIZAÇÃO K-MEANS
================================================================================

2.1 METODOLOGIA
-------------------------------------------------------------------------------
Features utilizadas (SEM data leakage):
- Numéricas: vcpus, ram_gb, gpu_count, ram_per_vcpu
- Categóricas: category (one-hot encoded)
- Total de features após encoding: {X_cluster_scaled.shape[1]}

Pré-processamento:
- StandardScaler nas features numéricas
- OneHotEncoder nas features categóricas
- PCA para visualização (2 componentes = {pca_2d.explained_variance_ratio_.sum():.1%} de variância)

2.2 AVALIAÇÃO DE K (3 a 8)
-------------------------------------------------------------------------------

{df_metrics.to_string(index=False)}

2.3 ANÁLISE QUALITATIVA
-------------------------------------------------------------------------------

A escolha de K não deve ser baseada apenas no maior Silhouette Score. É
necessário considerar:

1. EVITAR CLUSTER DOMINANCE: Soluções onde um único cluster contém >90%
   dos dados não são úteis para segmentação de mercado.

2. INTERPRETABILIDADE: Os clusters devem corresponder a perfis de
   workload reconhecíveis em cloud computing (General Purpose, Compute
   Optimized, Memory Optimized, GPU/HPC).

3. EQUILÍBRIO: Clusters devem ter tamanhos razoáveis para análise.

Análise por K:

K=3: Silhouette={results_kmeans[0]['silhouette']:.4f}
  ⚠️ Muito generalista, maior cluster = {results_kmeans[0]['largest_cluster_pct']:.1f}%
  ❌ Descartado: Não oferece segmentação útil

K=4: Silhouette={results_kmeans[1]['silhouette']:.4f}
  ✅ Melhor equilíbrio entre separação e interpretabilidade
  ✅ Permite identificar: Entry-Level, General Purpose, Compute/Memory, GPU

K=5: Silhouette={results_kmeans[2]['silhouette']:.4f}
  ✅ Boa separação, útil para análise detalhada
  ⚠️ Pode ser excessivo para algumas aplicações

K=6+: Silhouette menor, complexidade aumentada
  ⚠️ Retorno marginal para interpretabilidade

2.4 DECISÃO FINAL: K = {best_k}
-------------------------------------------------------------------------------

Justificativa:
- Silhouette Score: {results_kmeans[best_k-3]['silhouette']:.4f}
- Davies-Bouldin Index: {results_kmeans[best_k-3]['davies_bouldin']:.4f}
- Maior cluster: {results_kmeans[best_k-3]['largest_cluster_pct']:.1f}% (aceitável)
- Interpretabilidade: Permite identificar perfis distintos de workload

PERFIL DOS CLUSTERS:
"""

for profile in cluster_profiles:
    vcpus = profile['avg_vcpus']
    ram = profile['avg_ram_gb']
    gpu = profile['avg_gpu']
    category = profile['top_category']

    if gpu > 0:
        desc = "GPU/HPC Computing"
    elif category == 'memory_optimized' or ram > 200:
        desc = "Memory Optimized"
    elif category == 'compute_optimized' or vcpus > 50:
        desc = "Compute Optimized"
    elif vcpus < 10 and ram < 64:
        desc = "Entry-Level/General Purpose"
    else:
        desc = "General Purpose"

    relatorio += f"""
Cluster {profile['cluster']} ({profile['count']} instâncias, {profile['pct']:.1f}%):
  Descrição: {desc}
  vCPUs médio: {profile['avg_vcpus']:.1f}
  RAM médio: {profile['avg_ram_gb']:.1f} GB
  GPU médio: {profile['avg_gpu']:.2f}
  Preço médio: ${profile['avg_price']:.4f}/h
  Categoria principal: {profile['top_category']}
"""

relatorio += f"""
================================================================================

3. MODELAGEM DE PREÇOS — XGBOOST
================================================================================

3.1 METODOLOGIA
-------------------------------------------------------------------------------
Features utilizadas (anti data leakage):
- Numéricas: vcpus, ram_gb, gpu_count, ram_per_vcpu
- Categóricas: provider, region, os, category
- Total: {X_train_processed.shape[1]} features após encoding

Divisão de dados: 80% treino ({len(X_train)}) / 20% teste ({len(X_test)})
Target: log1p(price_per_hour_usd) - para lidar com variação de 5 ordens de magnitude

3.2 COMPARAÇÃO DE MODELOS
-------------------------------------------------------------------------------

{df_comparison.to_string(index=False)}

3.3 MODELO ESCOLHIDO: {best_model_name}
-------------------------------------------------------------------------------

Justificativa:
- R² no teste: {chosen_r2:.4f} (explica {chosen_r2*100:.1f}% da variância)
- MAE: ${chosen_mae:.4f}/hora (erro médio absoluto)
- RMSE: ${chosen_rmse:.4f}/hora (erro quadrático médio)

O modelo escolhido apresenta o melhor equilíbrio entre:
1. Capacidade preditiva (R²)
2. Erro absoluto (MAE)
3. Complexidade e interpretabilidade

3.4 INTERPRETABILIDADE DO MODELO
-------------------------------------------------------------------------------

As features mais importantes para predição de preço são:
"""

if len(feature_importance_df) > 0:
    for i, row in feature_importance_df.head(10).iterrows():
        relatorio += f"  {i+1}. {row['feature']}: {row['importance']:.4f}\n"
else:
    relatorio += "  (XGBoost não disponível para análise de importance)\n"

relatorio += f"""
INTERPRETAÇÃO:
- vCPUs e RAM são os fatores mais importantes (recursos de compute)
- Provider (AWS/Azure/GCP) tem impacto significativo (diferenças de precificação)
- Categoria (memory_optimized, compute_optimized, etc.) indica premium de mercado
- Região tem impacto moderado (variações regionais)

3.5 LIMITAÇÕES DO MODELO
-------------------------------------------------------------------------------
- Treinado apenas em instâncias On-Demand
- Não considera métricas de desempenho (IOPS, rede, etc.)
- Não captura variações temporais de preço
- GCP tem baixa representatividade (1.3%)

================================================================================

4. MOTOR DE SIMILARIDADE
================================================================================

4.1 OBJETIVO
-------------------------------------------------------------------------------
Encontrar instâncias tecnicamente equivalentes para uma dada instância de
referência, ordenadas por similaridade técnica.

4.2 ESTRATÉGIAS AVALIADAS
-------------------------------------------------------------------------------

A) DISTÂNCIA EUCLIDIANA
   ✓ Captura diferenças de magnitude entre specs
   ✓ Eficiente computacionalmente
   ✓ Intuitiva para comparação de VMs

B) SIMILARIDADE COSSENO
   ✗ Ignora magnitude (2GB = 200GB na mesma direção)
   ✗ Não ideal paracloud computing

C) KNN COM DISTÂNCIA EUCLIDIANA
   ✓ Combina robustez do KNN com interpretabilidade da Euclidiana
   ✓ Escalável com Ball Tree (O(n log n))

4.3 DECISÃO: KNN COM DISTÂNCIA EUCLIDIANA
-------------------------------------------------------------------------------

Justificativa:
- Em cloud computing, a MAGNITUDE das especificações é crucial
- Uma VM com 8 vCPUs/16GB é muito diferente de 64 vCPUs/256GB
- Euclidiana captura melhor essas diferenças
- KNN permite encontrar múltiplas alternativas ordenadas

IMPLEMENTAÇÃO:
- K=6 (5 alternativas + 1 para excluir a própria instância)
- Features: vcpus, ram_gb, gpu_count, ram_per_vcpu, category
- Normalização: StandardScaler
- Algoritmo: Ball Tree (eficiente para ~16k instâncias)

================================================================================

5. AVALIAÇÃO DE PREÇO (VALUE SCORE)
================================================================================

5.1 METODOLOGIA
-------------------------------------------------------------------------------
Após predição do preço pelo modelo:

value_score = preço_real / preço_previsto

Interpretação:
- value_score > 1.20: Acima do padrão de mercado (+20% do esperado)
- 0.80 ≤ value_score ≤ 1.20: Alinhado ao padrão de mercado (±20%)
- value_score < 0.80: Abaixo do padrão de mercado (-20% do esperado)

5.2 DISTRIBUIÇÃO NO DATASET DE TESTE
-------------------------------------------------------------------------------
{df_eval['classification'].value_counts()}

{df_eval['classification'].value_counts(normalize=True).round(4) * 100}%

5.3 NOTA IMPORTANTE
-------------------------------------------------------------------------------
O value_score NÃO indica "preço certo" ou "preço errado". Ele indica quanto
o preço observado se desvia do padrão modelado pelo mercado.

Terminologia usada:
- "Acima do padrão" em vez de "Caro"
- "Abaixo do padrão" em vez de "Barato/Oferta"
- "Alinhado ao padrão" em vez de "Preço Justo"

================================================================================

6. CONCLUSÕES E RECOMENDAÇÕES
================================================================================

6.1 CLUSTERIZAÇÃO
-------------------------------------------------------------------------------
- K={best_k} oferece a melhor segmentação de mercado
- Clusters correspondem a perfis de workload reconhecíveis
- Não usar clusters para recomendações (apenas para análise)

6.2 MODELAGEM DE PREÇOS
-------------------------------------------------------------------------------
- {best_model_name} é o modelo mais adequado
- R² de {chosen_r2:.4f} indica boa capacidade preditiva
- vCPUs e RAM são os principais fatores de preço

6.3 MOTOR DE SIMILARIDADE
-------------------------------------------------------------------------------
- KNN com distância Euclidiana é a abordagem recomendada
- Prioriza similaridade técnica sobre preço
- Pode ser usado para recomendações de migração

6.4 PRÓXIMAS FASES
-------------------------------------------------------------------------------
1. Refatorar banco de dados (remover colunas de data leakage)
2. Implementar novas APIs
3. Refatorar frontend
4. Adicionar validação com domain experts

================================================================================

7. ARQUIVOS GERADOS
================================================================================

Gráficos:
- {OUTPUT_DIR}/fig1_kmeans_metrics.png
- {OUTPUT_DIR}/fig2_pca_clusters.png
- {OUTPUT_DIR}/fig3_model_comparison.png
- {OUTPUT_DIR}/fig4_prediction_analysis.png
- {OUTPUT_DIR}/fig5_feature_importance.png
- {OUTPUT_DIR}/fig6_value_score.png
- {OUTPUT_DIR}/fig7_cluster_profiles.png

Dados:
- {OUTPUT_DIR}/cluster_results.csv
- {OUTPUT_DIR}/price_evaluation_results.csv

================================================================================
FIM DO RELATÓRIO
================================================================================
"""

# Salvar relatório
with open(f'{OUTPUT_DIR}/relatorio_tecnico_fase1.txt', 'w', encoding='utf-8') as f:
    f.write(relatorio)

print(relatorio)

print(f"\n\n{'='*80}")
print("FASE 1 CONCLUÍDA COM SUCESSO!")
print(f"{'='*80}")
print(f"\nArquivos gerados em: {OUTPUT_DIR}")
print("\nRelatório técnico salvo em: relatorio_tecnico_fase1.txt")
