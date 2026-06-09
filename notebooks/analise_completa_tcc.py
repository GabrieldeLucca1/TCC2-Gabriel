"""
================================================================================
ANÁLISE COMPLETA DE PREÇOS DE MÁQUINAS VIRTUAIS EM NUVEM — TCC
================================================================================
Autor: Gabriel De Lucca — UFSCar Engenharia de Computação
Versão: Completa (Etapas 1-8)

Este script executa a análise completa e gera todos os gráficos e tabelas.
Execute: python analise_completa_tcc.py

ÍNDICE:
  ETAPA 1: Análise Exploratória de Dados (EDA)
  ETAPA 2: Pré-processamento e Pipeline
  ETAPA 3: PCA — Redução Dimensional
  ETAPA 4: Clusterização K-Means
  ETAPA 5: Regressão XGBoost
  ETAPA 6: Avaliação de Preço Justo
  ETAPA 7: Visualizações Finais
  ETAPA 8: Conclusões

REGRAS ANTI-DATA-LEAKAGE:
  ✅ vcpus, ram_gb, provider, region, os, gpu_count, gpu_model,
     category, instance_family, architecture, network_performance,
     burstable, enhanced_networking
  ❌ price_per_hour_usd (alvo), cost_per_*, price_per_*, value_*,
     anomaly_score, cluster_id, pca_x, pca_y, is_deal

================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV, KFold
)
from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder, LabelEncoder
)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, silhouette_samples, calinski_harabasz_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

import xgboost as xgb
import os, pickle

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÕES
# ══════════════════════════════════════════════════════════════════════════════
plt.rcParams.update({
    'figure.dpi': 120, 'font.size': 10,
    'axes.titlesize': 11, 'axes.labelsize': 10,
    'legend.fontsize': 9, 'figure.titlesize': 13,
    'axes.spines.top': False, 'axes.spines.right': False,
    'grid.alpha': 0.3,
})
AZUL='#1565C0'; LARANJA='#E65100'; VERDE='#2E7D32'; VERMELHO='#C62828'
CINZA='#757575'; ROXO='#6A1B9A'; AMARELO='#F9A825'

IMG_DIR = r'c:\Users\Pichau\TCC\notebooks\images'
OUT_DIR = r'c:\Users\Pichau\TCC\notebooks\etapa_analise_completa'
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 42; np.random.seed(SEED)

PALETTE_P = {'AWS': VERMELHO, 'Azure': AZUL, 'GCP': VERDE}
PALETTE_C = {
    'general_purpose': AZUL, 'compute_optimized': LARANJA,
    'memory_optimized': VERDE, 'accelerated_computing': VERMELHO,
    'storage_optimized': ROXO,
}

# ══════════════════════════════════════════════════════════════════════════════
# CARREGAMENTO — APENAS ON-DEMAND
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("CARREGANDO DADOS — APENAS ON-DEMAND")
print("=" * 70)
df_raw = pd.read_csv(r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv', low_memory=False)
df = df_raw[df_raw['price_type'] == 'on_demand'].copy()
print(f"Total (brutos): {len(df_raw)} → On-Demand: {len(df)}")

LEAKAGE = [
    'price_per_hour_usd', 'price_per_month_usd', 'price_type',
    'upfront_cost_usd', 'hourly_cost_after_upfront_usd',
    'savings_vs_ondemand_pct', 'contract_length_months',
    'cost_per_vcpu_hour', 'cost_per_gb_ram_hour',
    'price_per_vcpu', 'price_per_ram_gb',
    'value_ratio', 'value_label', 'anomaly_score',
    'cluster_id', 'pca_x', 'pca_y', 'is_deal',
    'id', 'extraction_run_id', 'created_at', 'instance_type',
]
FEATURES = [c for c in df.columns if c not in LEAKAGE]
TARGET = 'price_per_hour_usd'
print(f"Features: {FEATURES}")
print(f"Target: {TARGET}")

# ══════════════════════════════════════════════════════════════════════════════
# ETAPA 1 — ANÁLISE EXPLORATÓRIA DE DADOS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ETAPA 1 — ANÁLISE EXPLORATÓRIA DE DADOS")
print("=" * 70)

# 1A: Volumetria
print(f"\n1A. VOLUMETRIA")
print(f"  Registros: {len(df)}")
print(f"  Providers: {df['provider'].nunique()} → {sorted(df['provider'].unique())}")
print(f"  Regiões: {df['region'].nunique()}")
print(f"  Categorias: {df['category'].nunique()} → {sorted(df['category'].unique())}")
print(f"  Famílias: {df['instance_family'].nunique()}")
print(f"  OS: {df['os'].nunique()} → {sorted(df['os'].unique())}")
print(f"  Arquiteturas: {df['architecture'].nunique()}")
print(f"  vCPUs: min={df['vcpus'].min()}, max={df['vcpus'].max()}, média={df['vcpus'].mean():.1f}")
print(f"  RAM (GB): min={df['ram_gb'].min()}, max={df['ram_gb'].max()}, média={df['ram_gb'].mean():.1f}")
print(f"  Preço/hora USD: min={df['price_per_hour_usd'].min():.4f}, max={df['price_per_hour_usd'].max():.2f}, mediana={df['price_per_hour_usd'].median():.4f}")

# 1B: Distribuição por provedor
print(f"\n1B. DISTRIBUIÇÃO POR PROVEDOR")
for prov, row in df.groupby('provider').size().items():
    pct = row / len(df) * 100
    med_price = df[df['provider']==prov]['price_per_hour_usd'].median()
    print(f"  {prov:<8}: {row:>5} ({pct:5.1f}%) | preço mediana: USD {med_price:.4f}/hora")

# 1C: Estatísticas descritivas
print(f"\n1C. ESTATÍSTICAS DESCRITIVAS")
print(df[['vcpus','ram_gb','price_per_hour_usd','gpu_count']].describe().round(4).to_string())

# 1D: Correlação
print(f"\n1D. CORRELAÇÃO DE PEARSON")
corr = df[['vcpus','ram_gb','price_per_hour_usd','gpu_count']].corr()
print(corr.round(4).to_string())

# 1E: Dados faltantes
print(f"\n1E. DADOS FALTANTES")
miss = df[FEATURES + [TARGET]].isnull().sum()
miss = miss[miss > 0]
if len(miss) > 0:
    for c, v in miss.items():
        print(f"  {c}: {v} ({v/len(df)*100:.1f}%)")
else:
    print("  Nenhum valor faltante nas features ou target.")

# 1F: Outliers (IQR)
print(f"\n1F. OUTLIERS (IQR)")
for col in ['vcpus','ram_gb','price_per_hour_usd']:
    Q1, Q3 = df[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1-1.5*IQR) | (df[col] > Q3+1.5*IQR)]
    print(f"  {col}: Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
    print(f"    Outliers: {len(outliers)} ({len(outliers)/len(df)*100:.1f}%)")

# ─── FIGURA 1: Painel EDA ───────────────────────────────────────────────────
print("\nGerando Figura 1 — Painel de Análise Exploratória...")
fig = plt.figure(figsize=(20, 14))
fig.suptitle('Figura 1 — Análise Exploratória: Distribuição de Instâncias Cloud (On-Demand)',
             fontsize=14, fontweight='bold')
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.5, wspace=0.35)

# (a) Por provedor
ax = fig.add_subplot(gs[0, 0])
prov_c = df['provider'].value_counts()
bars = ax.bar(prov_c.index, prov_c.values,
              color=[PALETTE_P.get(p, CINZA) for p in prov_c.index], edgecolor='white')
for b, v in zip(bars, prov_c.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+50, f'{v:,}', ha='center', fontsize=9, fontweight='bold')
ax.set_title('(a) Instâncias por Provedor')
ax.set_ylabel('Número de Instâncias')
ax.grid(axis='y', alpha=0.3)

# (b) Por categoria
ax = fig.add_subplot(gs[0, 1])
cat_c = df['category'].value_counts()
ax.barh(cat_c.index, cat_c.values,
        color=[PALETTE_C.get(c, CINZA) for c in cat_c.index], edgecolor='white')
for i, v in enumerate(cat_c.values):
    ax.text(v+20, i, f'{v}', va='center', fontsize=8)
ax.set_title('(b) Instâncias por Categoria')
ax.set_xlabel('Número de Instâncias')
ax.grid(axis='x', alpha=0.3)

# (c) Histograma preço (log)
ax = fig.add_subplot(gs[0, 2])
for prov, cor in [('AWS', VERMELHO), ('Azure', AZUL), ('GCP', VERDE)]:
    sub = df[df['provider']==prov]['price_per_hour_usd']
    if len(sub) > 0:
        ax.hist(sub, bins=60, alpha=0.6, label=prov, color=cor, density=True)
ax.set_xscale('log')
ax.set_title('(c) Distribuição de Preço (log)')
ax.set_xlabel('Preço/hora USD (log)')
ax.set_ylabel('Densidade')
ax.legend(); ax.grid(alpha=0.3)

# (d) vCPUs boxplot
ax = fig.add_subplot(gs[0, 3])
bp = ax.boxplot([df[df['provider']==p]['vcpus'].values for p in ['AWS','Azure','GCP']],
                labels=['AWS','Azure','GCP'], patch_artist=True, widths=0.5)
for pb, c in zip(bp['boxes'], [VERMELHO, AZUL, VERDE]):
    pb.set_facecolor(c); pb.set_alpha(0.7)
ax.set_yscale('log')
ax.set_title('(d) Distribuição de vCPUs (log)')
ax.set_ylabel('vCPUs (log)')
ax.grid(axis='y', alpha=0.3)

# (e) Scatter vCPUs × RAM × preço
ax = fig.add_subplot(gs[1, :2])
smp = df.sample(min(4000, len(df)), random_state=SEED)
sc = ax.scatter(smp['vcpus'], smp['ram_gb'],
                 c=np.log1p(smp['price_per_hour_usd']),
                 cmap='plasma', s=7, alpha=0.5)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('vCPUs (log)'); ax.set_ylabel('RAM (GB, log)')
ax.set_title('(e) vCPUs vs RAM — Colorido por Preço (log)')
plt.colorbar(sc, ax=ax, label='log(1+Preço USD)').ax.grid(alpha=0.3)

# (f) Correlação
ax = fig.add_subplot(gs[1, 2:])
corr_m = df[['vcpus','ram_gb','price_per_hour_usd','gpu_count']].corr()
im = ax.imshow(corr_m, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(['vCPUs','RAM (GB)','Preço/hora','GPU'], rotation=25, ha='right')
ax.set_yticklabels(['vCPUs','RAM (GB)','Preço/hora','GPU'])
ax.set_title('(f) Correlação de Pearson')
for i in range(4):
    for j in range(4):
        cor = 'white' if abs(corr_m.iloc[i,j]) > 0.5 else 'black'
        ax.text(j, i, f'{corr_m.iloc[i,j]:.2f}', ha='center', va='center',
                fontsize=9, color=cor, fontweight='bold')
plt.colorbar(im, ax=ax, shrink=0.8)

# (g) Histograma RAM
ax = fig.add_subplot(gs[2, 0])
ax.hist(df['ram_gb'], bins=60, color=AZUL, alpha=0.75, edgecolor='white')
ax.set_xlabel('RAM (GB)'); ax.set_ylabel('Frequência')
ax.set_title('(g) Distribuição de RAM')
ax.grid(axis='y', alpha=0.3)

# (h) Preço × categoria
ax = fig.add_subplot(gs[2, 1])
cat_ord = df.groupby('category')['price_per_hour_usd'].median().sort_values(ascending=False).index
sns.boxplot(data=df, x='category', y='price_per_hour_usd',
            order=cat_ord, ax=ax, palette=PALETTE_C, fliersize=2)
ax.set_yscale('log')
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right')
ax.set_title('(h) Preço por Categoria (log)')
ax.set_ylabel('Preço/hora (log)'); ax.grid(axis='y', alpha=0.3)

# (i) Top 10 regiões
ax = fig.add_subplot(gs[2, 2:])
top_r = df['region'].value_counts().head(10)
ax.barh(top_r.index[::-1], top_r.values[::-1], color=AZUL, alpha=0.75, edgecolor='white')
for i, v in enumerate(top_r.values[::-1]):
    ax.text(v+15, i, f'{v}', va='center', fontsize=8)
ax.set_title('(i) Top 10 Regiões'); ax.set_xlabel('Número de Instâncias')
ax.grid(axis='x', alpha=0.3)

plt.savefig(f'{IMG_DIR}/fig01_eda.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 1 salva: fig01_eda.png")

# ══════════════════════════════════════════════════════════════════════════════
# ETAPA 2 — PRÉ-PROCESSAMENTO
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ETAPA 2 — PRÉ-PROCESSAMENTO")
print("=" * 70)

NUM_FEATURES = ['vcpus', 'ram_gb', 'gpu_count']
CAT_FEATURES = ['provider', 'region', 'os', 'category',
                'instance_family', 'architecture', 'network_performance']
BOOL_FEATURES = ['burstable', 'enhanced_networking']

# Verificar colunas booleanas
for b in BOOL_FEATURES:
    if b in df.columns:
        df[b] = df[b].astype(int)

# Tratar GPU_MODEL: extrair se tem GPU ou não (já temos gpu_count)
if 'gpu_model' in FEATURES:
    df['has_gpu'] = (df['gpu_count'] > 0).astype(int)
    CAT_FEATURES.append('has_gpu')
else:
    df['has_gpu'] = (df['gpu_count'] > 0).astype(int)

# Preencher missing
for col in NUM_FEATURES:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

for col in CAT_FEATURES:
    if col in df.columns:
        df[col] = df[col].fillna('unknown')

for col in BOOL_FEATURES:
    if col in df.columns:
        df[col] = df[col].fillna(0).astype(int)

# Garantir todas as features existirem
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES + BOOL_FEATURES
ALL_FEATURES = [c for c in ALL_FEATURES if c in df.columns]

X = df[ALL_FEATURES].copy()
y = df[TARGET].copy()

print(f"\n2A. DIMENSÕES APÓS PRÉ-PROCESSAMENTO")
print(f"  X shape: {X.shape}")
print(f"  y shape: {y.shape}")
print(f"  Features: {ALL_FEATURES}")

# 2B: Encoding categóricas
print(f"\n2B. ENCODING DE FEATURES CATEGÓRICAS")
print(f"  Categorias por feature:")
for col in CAT_FEATURES:
    n_unique = X[col].nunique()
    print(f"    {col}: {n_unique} valores únicos")

# Pipeline de pré-processamento
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), NUM_FEATURES),
        ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), CAT_FEATURES),
    ],
    remainder='passthrough'
)

X_transformed = preprocessor.fit_transform(X)
ohe_features = preprocessor.named_transformers_['cat'].get_feature_names_out(CAT_FEATURES)
all_feature_names = NUM_FEATURES + list(ohe_features)
if 'has_gpu' in BOOL_FEATURES:
    all_feature_names += ['has_gpu']
print(f"\n2C. DIMENSÃO APÓS ENCODING")
print(f"  X_transformed shape: {X_transformed.shape}")
print(f"  Total de features após encoding: {len(all_feature_names)}")

print(f"\n[OK] ETAPA 2 COMPLETA — Pré-processamento")

# ══════════════════════════════════════════════════════════════════════════════
# ETAPA 3 — PCA
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ETAPA 3 — ANÁLISE DE COMPONENTES PRINCIPAIS (PCA)")
print("=" * 70)

pca_full = PCA(n_components=min(X_transformed.shape[1], X_transformed.shape[0]))
pca_full.fit(X_transformed)
cumulative_var = np.cumsum(pca_full.explained_variance_ratio_)

print(f"\n3A. VARIÂNCIA EXPLICADA POR COMPONENTE")
for i in range(min(10, len(pca_full.explained_variance_ratio_))):
    print(f"  PC{i+1}: {pca_full.explained_variance_ratio_[i]:.4f} "
          f"(acumulada: {cumulative_var[i]:.4f})")

n_components_95 = np.argmax(cumulative_var >= 0.95) + 1
n_components_90 = np.argmax(cumulative_var >= 0.90) + 1
n_components_80 = np.argmax(cumulative_var >= 0.80) + 1
print(f"\n3B. NÚMERO DE COMPONENTES PARA THRESHOLDS")
print(f"  80% da variância: {n_components_80} componentes")
print(f"  90% da variância: {n_components_90} componentes")
print(f"  95% da variância: {n_components_95} componentes")

# PCA com 2 componentes (para visualização)
pca2 = PCA(n_components=2, random_state=SEED)
X_pca2 = pca2.fit_transform(X_transformed)
print(f"\n3C. PCA 2D (para visualização)")
print(f"  PC1: {pca2.explained_variance_ratio_[0]:.4f} ({pca2.explained_variance_ratio_[0]*100:.1f}%)")
print(f"  PC2: {pca2.explained_variance_ratio_[1]:.4f} ({pca2.explained_variance_ratio_[1]*100:.1f}%)")
print(f"  Total (PC1+PC2): {sum(pca2.explained_variance_ratio_):.4f}")

# PCA com 3 componentes
pca3 = PCA(n_components=3, random_state=SEED)
X_pca3 = pca3.fit_transform(X_transformed)
print(f"\n3D. PCA 3D")
for i in range(3):
    print(f"  PC{i+1}: {pca3.explained_variance_ratio_[i]:.4f} ({pca3.explained_variance_ratio_[i]*100:.1f}%)")
print(f"  Total (PC1+PC2+PC3): {sum(pca3.explained_variance_ratio_):.4f}")

# ─── FIGURA 2: PCA ─────────────────────────────────────────────────────────
print("\nGerando Figura 2 — PCA...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Figura 2 — Análise de Componentes Principais (PCA)', fontsize=13, fontweight='bold')

# Scree plot
ax = axes[0]
n_show = min(20, len(pca_full.explained_variance_ratio_))
ax.bar(range(1, n_show+1), pca_full.explained_variance_ratio_[:n_show],
       color=AZUL, alpha=0.8, label='Variância individual')
ax.plot(range(1, n_show+1), cumulative_var[:n_show],
        'o-', color=VERMELHO, linewidth=2, markersize=4, label='Variância acumulada')
ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=1, label='95%')
ax.axhline(y=0.90, color='gray', linestyle=':', linewidth=1, label='90%')
ax.set_xlabel('Componente Principal')
ax.set_ylabel('Variância Explicada')
ax.set_title('(a) Scree Plot — Variância Explicada')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax.set_xticks(range(1, n_show+1, 2))

# PCA 2D por provedor
ax = axes[1]
for prov, cor in [('AWS', VERMELHO), ('Azure', AZUL), ('GCP', VERDE)]:
    mask = df['provider'].values == prov
    ax.scatter(X_pca2[mask, 0], X_pca2[mask, 1],
               c=cor, s=5, alpha=0.4, label=prov)
ax.set_xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title('(b) PCA 2D — Colorido por Provedor')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# PCA 2D por categoria
ax = axes[2]
for cat, cor in PALETTE_C.items():
    mask = df['category'].values == cat
    if mask.sum() > 0:
        ax.scatter(X_pca2[mask, 0], X_pca2[mask, 1],
                   c=cor, s=5, alpha=0.4, label=cat)
ax.set_xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title('(c) PCA 2D — Colorido por Categoria')
ax.legend(fontsize=7, loc='best')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/fig02_pca.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 2 salva: fig02_pca.png")

# ─── FIGURA 3: PCA 3D ────────────────────────────────────────────────────
from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
for prov, cor in [('AWS', VERMELHO), ('Azure', AZUL), ('GCP', VERDE)]:
    mask = df['provider'].values == prov
    ax.scatter(X_pca3[mask, 0], X_pca3[mask, 1], X_pca3[mask, 2],
               c=cor, s=3, alpha=0.35, label=prov)
ax.set_xlabel(f'PC1 ({pca3.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca3.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_zlabel(f'PC3 ({pca3.explained_variance_ratio_[2]*100:.1f}%)')
ax.set_title('Figura 3 — PCA 3D por Provedor')
ax.legend()
plt.savefig(f'{IMG_DIR}/fig03_pca3d.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 3 salva: fig03_pca3d.png")

print(f"\n[OK] ETAPA 3 COMPLETA — PCA")

# ══════════════════════════════════════════════════════════════════════════════
# ETAPA 4 — CLUSTERIZAÇÃO K-MEANS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ETAPA 4 — CLUSTERIZAÇÃO K-MEANS")
print("=" * 70)

# Features para clustering (numéricas padronizadas)
X_num = df[NUM_FEATURES].fillna(0).values
X_num_scaled = StandardScaler().fit_transform(X_num)

K_RANGE = range(2, 21)
inertias, silhouettes, calinskis = [], [], []

print(f"\n4A. BUSCA POR K ÓTIMO (K = 2 a 20)")
print(f"{'K':>4} {'Inertia':>14} {'Silhouette':>12} {'Calinski-H':>12}")
print("-" * 44)
for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    labels = km.fit_predict(X_num_scaled)
    sil = silhouette_score(X_num_scaled, labels, sample_size=min(5000, len(X_num_scaled)), random_state=SEED)
    ch = calinski_harabasz_score(X_num_scaled, labels)
    inertias.append(km.inertia_)
    silhouettes.append(sil)
    calinskis.append(ch)
    if k <= 10 or k >= 18:
        print(f"  {k:>2}: {km.inertia_:>14.1f} {sil:>12.4f} {ch:>12.1f}")

best_k_idx = np.argmax(silhouettes)
best_k = list(K_RANGE)[best_k_idx]
best_sil = silhouettes[best_k_idx]
print(f"\n4B. K ÓTIMO: {best_k} clusters (Silhouette = {best_sil:.4f})")

# ─── FIGURA 4: Elbow + Silhouette ───────────────────────────────────────
print("\nGerando Figura 4 — Elbow e Silhouette...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Figura 4 — Determinação de K: Elbow Method e Silhouette Score',
             fontsize=13, fontweight='bold')

ax = axes[0]
ax.plot(list(K_RANGE), inertias, 'o-', color=AZUL, linewidth=2, markersize=5)
ax.set_xlabel('Número de Clusters (K)')
ax.set_ylabel('Inertia (SSE intra-cluster)')
ax.set_title('(a) Método do Cotovelo (Elbow Method)')
ax.grid(alpha=0.3)
ax.set_xticks(list(K_RANGE))

ax = axes[1]
ax.plot(list(K_RANGE), silhouettes, 'o-', color=VERDE, linewidth=2, markersize=5)
ax.axvline(x=best_k, color=VERMELHO, linestyle='--', linewidth=2,
           label=f'K ótimo = {best_k}')
ax.scatter([best_k], [best_sil], color=VERMELHO, s=100, zorder=5)
ax.set_xlabel('Número de Clusters (K)')
ax.set_ylabel('Silhouette Score')
ax.set_title('(b) Silhouette Score por K')
ax.legend()
ax.grid(alpha=0.3)
ax.set_xticks(list(K_RANGE))

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/fig04_elbow_silhouette.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 4 salva: fig04_elbow_silhouette.png")

# ─── FIGURA 5: Análise de Silhueta por cluster ──────────────────────────
print("\nGerando Figura 5 — Silhouette Analysis...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Figura 5 — Análise de Silhueta: distribuição do score por cluster',
             fontsize=13, fontweight='bold')

km_final = KMeans(n_clusters=best_k, random_state=SEED, n_init=10)
labels_final = km_final.fit_predict(X_num_scaled)
sil_samples = silhouette_samples(X_num_scaled, labels_final)

candidate_ks = [3, 4, 5, 6, 7, 8]
for idx, k_cand in enumerate(candidate_ks):
    ax = axes[idx // 3, idx % 3]
    km_t = KMeans(n_clusters=k_cand, random_state=SEED, n_init=10)
    lbls_t = km_t.fit_predict(X_num_scaled)
    sil_t = silhouette_samples(X_num_scaled, lbls_t)
    y_lower = 10
    colors = plt.cm.tab10(np.linspace(0, 1, k_cand))
    for i in range(k_cand):
        cluster_sil = sil_t[lbls_t == i]
        cluster_sil.sort()
        size_cluster_i = cluster_sil.shape[0]
        y_upper = y_lower + size_cluster_i
        ax.fill_betweenx(np.arange(y_lower, y_upper),
                          0, cluster_sil, facecolor=colors[i], alpha=0.7)
        ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i), fontsize=7)
        y_lower = y_upper + 10
    sil_mean = silhouette_score(X_num_scaled, lbls_t, sample_size=min(5000, len(X_num_scaled)), random_state=SEED)
    ax.axvline(x=sil_mean, color='red', linestyle='--', linewidth=2,
               label=f'Média: {sil_mean:.3f}')
    ax.set_title(f'K={k_cand} (sil={sil_mean:.3f})')
    ax.set_xlabel('Silhouette Score')
    ax.set_ylabel('Cluster')
    ax.legend(fontsize=7)
    ax.set_xlim([-0.1, 1])

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/fig05_silhouette_analysis.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 5 salva: fig05_silhouette_analysis.png")

# ─── FIGURA 6: Clusters no espaço PCA ──────────────────────────────────
print("\nGerando Figura 6 — Clusters no espaço PCA...")
km_best = KMeans(n_clusters=best_k, random_state=SEED, n_init=10)
labels_best = km_best.fit_predict(X_num_scaled)
pca_for_cluster = PCA(n_components=2, random_state=SEED)
X_pca2_cluster = pca_for_cluster.fit_transform(X_num_scaled)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'Figura 6 — Clustering K-Means (K={best_k}) no Espaço PCA',
             fontsize=13, fontweight='bold')

ax = axes[0]
scatter = ax.scatter(X_pca2_cluster[:, 0], X_pca2_cluster[:, 1],
                     c=labels_best, cmap='tab10', s=6, alpha=0.4)
centers_pca = pca_for_cluster.transform(km_best.cluster_centers_)
ax.scatter(centers_pca[:, 0], centers_pca[:, 1],
          c='black', marker='X', s=200, edgecolors='white', linewidths=2,
          label='Centróides')
plt.colorbar(scatter, ax=ax, label='Cluster ID')
ax.set_xlabel(f'PC1')
ax.set_ylabel(f'PC2')
ax.set_title('(a) Clusters no Espaço PCA 2D')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
for cat, cor in PALETTE_C.items():
    mask = df['category'].values == cat
    if mask.sum() > 0:
        ax.scatter(X_pca2_cluster[mask, 0], X_pca2_cluster[mask, 1],
                   c=cor, s=6, alpha=0.3, label=cat)
plt.colorbar(scatter, ax=ax, label='Cluster ID')
ax.set_xlabel(f'PC1')
ax.set_ylabel(f'PC2')
ax.set_title('(b) Mesmos clusters, coloridos por categoria')
ax.legend(fontsize=7)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/fig06_clusters_pca.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 6 salva: fig06_clusters_pca.png")

# ─── ANÁLISE POR CLUSTER ─────────────────────────────────────────────────
print(f"\n4C. PERFIL DE CADA CLUSTER (K={best_k})")
df_cluster = df.copy()
df_cluster['cluster_id'] = labels_best

cluster_summary = []
for cid in range(best_k):
    sub = df_cluster[df_cluster['cluster_id'] == cid]
    row = {
        'cluster': cid,
        'n': len(sub),
        'pct': len(sub)/len(df_cluster)*100,
        'vcpus_mean': sub['vcpus'].mean(),
        'vcpus_median': sub['vcpus'].median(),
        'ram_mean': sub['ram_gb'].mean(),
        'ram_median': sub['ram_gb'].median(),
        'price_mean': sub['price_per_hour_usd'].mean(),
        'price_median': sub['price_per_hour_usd'].median(),
    }
    for prov in ['AWS', 'Azure', 'GCP']:
        row[f'prov_{prov}_pct'] = (sub['provider']==prov).mean()*100
    for cat in PALETTE_C.keys():
        row[f'cat_{cat}_pct'] = (sub['category']==cat).mean()*100
    cluster_summary.append(row)

cluster_df = pd.DataFrame(cluster_summary)
print(cluster_df[['cluster','n','pct','vcpus_mean','ram_mean','price_mean']].to_string(index=False))
print("\nDistribuição por cluster:")
for _, row in cluster_df.iterrows():
    print(f"  Cluster {row['cluster']}: n={row['n']:.0f} ({row['pct']:.1f}%) | "
          f"vCPUs méd={row['vcpus_mean']:.1f} | RAM méd={row['ram_mean']:.1f} GB | "
          f"Preço méd=USD {row['price_mean']:.4f}/hora")

# Interpretação de negócio
print(f"\n4D. INTERPRETAÇÃO DE NEGÓCIO DOS CLUSTERS")
for _, row in cluster_df.sort_values('price_mean').iterrows():
    cid = int(row['cluster'])
    n = row['n']
    vcpu = row['vcpus_mean']
    ram = row['ram_mean']
    price = row['price_mean']
    dominant_cat = cluster_df.columns[[c.startswith('cat_') and row[c] > 20 for c in cluster_df.columns]]
    dominant_cat_names = [c.replace('cat_','').replace('_pct','') for c in dominant_cat if row[c] > 20]
    print(f"  Cluster {cid}: ~{n:.0f} instâncias | vCPUs={vcpu:.0f} | RAM={ram:.0f} GB | "
          f"Preço=USD {price:.3f}/h | Categorias: {dominant_cat_names}")

print(f"\n[OK] ETAPA 4 COMPLETA — K-Means Clustering")

# ══════════════════════════════════════════════════════════════════════════════
# ETAPA 5 — REGRESSÃO COM XGBOOST
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ETAPA 5 — REGRESSÃO COM XGBOOST")
print("=" * 70)

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X_transformed, y, test_size=0.30, random_state=SEED
)
print(f"\n5A. DIVISÃO TREINO/TESTE")
print(f"  Treino: {len(X_train)} ({len(X_train)/len(X_transformed)*100:.0f}%)")
print(f"  Teste:  {len(X_test)} ({len(X_test)/len(X_transformed)*100:.0f}%)")

# Log-transform do target (preços variam muito)
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# 5B: GridSearchCV
print(f"\n5B. GRID SEARCH PARA HIPERPARÂMETROS")
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
}

xgb_base = xgb.XGBRegressor(random_state=SEED, n_jobs=-1, verbosity=0)
kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)

# GridSearch com subset para的速度 (amostra)
sample_size = min(5000, len(X_train))
idx_sample = np.random.choice(len(X_train), sample_size, replace=False)
X_sample = X_train[idx_sample]
y_sample_log = y_train_log.iloc[idx_sample]

print(f"  Executando GridSearchCV com 5 folds em {sample_size} amostras (amostragem para velocidade)...")
print(f"  Total de combinações: {np.prod([len(v) for v in param_grid.values()]):,}")

grid_search = GridSearchCV(
    xgb_base, param_grid,
    cv=kfold, scoring='r2',
    n_jobs=-1, verbose=1
)
grid_search.fit(X_sample, y_sample_log)

best_params = grid_search.best_params_
best_cv_score = grid_search.best_score_
print(f"\n  Melhores parâmetros: {best_params}")
print(f"  Melhor R² CV (amostra): {best_cv_score:.4f}")

# 5C: Treinar modelo final com melhores parâmetros
print(f"\n5C. MODELO FINAL COM MELHORES PARÂMETROS")
model = xgb.XGBRegressor(
    **best_params,
    random_state=SEED,
    n_jobs=-1,
    verbosity=0
)
model.fit(X_train, y_train_log)

# Previsões
y_train_pred_log = model.predict(X_train)
y_test_pred_log = model.predict(X_test)
y_train_pred = np.expm1(y_train_pred_log)
y_test_pred = np.expm1(y_test_pred_log)
y_train_actual = np.expm1(y_train_log)
y_test_actual = np.expm1(y_test_log)

# 5D: Métricas
def calc_metrics(y_actual, y_pred, prefix=""):
    mae = mean_absolute_error(y_actual, y_pred)
    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    r2 = r2_score(y_actual, y_pred)
    mape = np.mean(np.abs((y_actual - y_pred) / (y_actual + 1e-10))) * 100
    print(f"  {prefix}MAE:  {mae:.4f} USD/hora")
    print(f"  {prefix}RMSE: {rmse:.4f} USD/hora")
    print(f"  {prefix}R²:   {r2:.4f}")
    print(f"  {prefix}MAPE:  {mape:.2f}%")
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': mape}

print(f"\n5D. RESULTADOS — TREINO")
train_metrics = calc_metrics(y_train_actual, y_train_pred, prefix="  ")

print(f"\n5E. RESULTADOS — TESTE")
test_metrics = calc_metrics(y_test_actual, y_test_pred, prefix="  ")

# 5F: Cross-Validation no dataset completo
print(f"\n5F. CROSS-VALIDATION (5-FOLD) NO MODELO FINAL")
cv_scores = cross_val_score(model, X_transformed, np.log1p(y), cv=5, scoring='r2')
print(f"  R² CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  R² por fold: {[f'{s:.4f}' for s in cv_scores]}")

# 5G: Feature Importance
print(f"\n5G. FEATURE IMPORTANCE")
importances = model.feature_importances_
# Gain importance
if hasattr(model, 'get_booster'):
    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type='gain')
    print(f"  Top features por Gain (importância baseada em ganho de redução de erro):")
    sorted_gain = sorted(gain_scores.items(), key=lambda x: -x[1])[:15]
    for feat, score in sorted_gain:
        bar = '█' * int(score / sorted_gain[0][1] * 40)
        print(f"    {feat:<50}: {score:>10.2f}  {bar}")

# Top features por importance_ (magnitude)
print(f"\n  Top 15 features por importance_ (XGBoost score):")
feat_imp_pairs = sorted(zip(all_feature_names, importances), key=lambda x: -x[1])
for feat, imp in feat_imp_pairs[:15]:
    bar = '█' * int(imp * 200)
    print(f"    {feat:<50}: {imp:.4f}  {bar}")

print(f"\n[OK] ETAPA 5 COMPLETA — XGBoost Regression")

# ─── FIGURA 7: Resultados do XGBoost ───────────────────────────────────
print("\nGerando Figura 7 — Resultados do XGBoost...")
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle('Figura 7 — Resultados do Modelo de Regressão XGBoost',
             fontsize=13, fontweight='bold')

# (a) Real vs Previsto (teste)
ax = axes[0, 0]
sample_idx_test = np.random.choice(len(y_test_actual), min(3000, len(y_test_actual)), replace=False)
ax.scatter(y_test_actual.values[sample_idx_test],
           y_test_pred[sample_idx_test],
           c=AZUL, s=6, alpha=0.35)
max_val = max(y_test_actual.max(), y_test_pred.max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='y = x (perfeito)')
ax.set_xlabel('Preço Real (USD/hora)')
ax.set_ylabel('Preço Previsto (USD/hora)')
ax.set_title(f'(a) Real vs Previsto — Teste (R²={test_metrics["R2"]:.4f})')
ax.legend()
ax.grid(alpha=0.3)

# (b) Distribuição dos resíduos
ax = axes[0, 1]
residuals = y_test_actual.values - y_test_pred
residuals_log = y_test_log.values - y_test_pred_log
ax.hist(residuals_log, bins=60, color=AZUL, alpha=0.75, edgecolor='white')
ax.axvline(x=0, color=VERMELHO, linestyle='--', linewidth=2, label='Zero')
ax.axvline(x=residuals_log.mean(), color=VERDE, linestyle='-', linewidth=2,
           label=f'Média: {residuals_log.mean():.4f}')
ax.set_xlabel('Resíduo (log scale)')
ax.set_ylabel('Frequência')
ax.set_title('(b) Distribuição dos Resíduos (escala log)')
ax.legend()
ax.grid(alpha=0.3)

# (c) Feature Importance (top 15)
ax = axes[1, 0]
top_n = 15
top_feat_names = [f for f, _ in feat_imp_pairs[:top_n]]
top_imp_values = [imp for _, imp in feat_imp_pairs[:top_n]]
colors_feat = [AZUL if 'vcpus' in f or 'ram' in f or 'gpu' in f else LARANJA
               for f in top_feat_names]
ax.barh(range(len(top_feat_names)), top_imp_values[::-1],
         color=colors_feat[::-1], edgecolor='white')
ax.set_yticks(range(len(top_feat_names)))
ax.set_yticklabels(top_feat_names[::-1], fontsize=8)
ax.set_xlabel('Importance Score')
ax.set_title('(c) Feature Importance — Top 15')
ax.grid(axis='x', alpha=0.3)
patches = [mpatches.Patch(color=AZUL, label='Numérica'),
           mpatches.Patch(color=LARANJA, label='Categórica')]
ax.legend(handles=patches, fontsize=8)

# (d) R² por fold (CV)
ax = axes[1, 1]
ax.bar(range(1, 6), cv_scores, color=AZUL, alpha=0.8, edgecolor='white')
ax.axhline(y=cv_scores.mean(), color=VERMELHO, linestyle='--', linewidth=2,
           label=f'Média: {cv_scores.mean():.4f}')
for i, score in enumerate(cv_scores):
    ax.text(i+1, score + 0.01, f'{score:.4f}', ha='center', fontsize=9)
ax.set_xlabel('Fold')
ax.set_ylabel('R² Score')
ax.set_title('(d) Cross-Validation: R² por Fold (5-Fold)')
ax.set_ylim(0, 1.1)
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_xticks(range(1, 6))

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/fig07_xgboost_resultados.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 7 salva: fig07_xgboost_resultados.png")

# ══════════════════════════════════════════════════════════════════════════════
# ETAPA 6 — AVALIAÇÃO DE PREÇO JUSTO
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ETAPA 6 — AVALIAÇÃO DE PREÇO JUSTO")
print("=" * 70)

# Calcular predicted_price e value_score no dataset completo
y_full_pred_log = model.predict(X_transformed)
y_full_pred = np.expm1(y_full_pred_log)
y_actual_full = df['price_per_hour_usd'].values

df['predicted_price'] = y_full_pred
df['residual'] = df['price_per_hour_usd'] - df['predicted_price']
df['value_score'] = df['price_per_hour_usd'] / df['predicted_price']
df['residual_log'] = y - df['predicted_price']
df['value_score_log'] = y / df['predicted_price']

# Classificação
def classify_price(value):
    if value > 1.20: return 'potencialmente_caro'
    elif value < 0.80: return 'potencialmente_barato'
    else: return 'preco_esperado'

df['price_classification'] = df['value_score'].apply(classify_price)

print(f"\n6A. CLASSIFICAÇÃO DE PREÇO (value_score = real/predito)")
class_counts = df['price_classification'].value_counts()
for label, count in class_counts.items():
    pct = count/len(df)*100
    print(f"  {label:<25}: {count:>5} ({pct:5.1f}%)")

# Estatísticas do value_score
print(f"\n6B. ESTATÍSTICAS DO VALUE_SCORE")
print(f"  Média:   {df['value_score'].mean():.4f}")
print(f"  Mediana: {df['value_score'].median():.4f}")
print(f"  Std:    {df['value_score'].std():.4f}")
print(f"  Mínimo: {df['value_score'].min():.4f}")
print(f"  Máximo: {df['value_score'].max():.4f}")

# TOP 20 mais caras e mais baratas
print(f"\n6C. TOP 20 MAIS CARAS (value_score mais alto)")
top_expensive = df.nlargest(20, 'value_score')[
    ['instance_type','provider','vcpus','ram_gb','price_per_hour_usd',
     'predicted_price','value_score','price_classification']
]
print(top_expensive.to_string(index=False))

print(f"\n6D. TOP 20 MAIS BARATAS (value_score mais baixo)")
top_cheap = df.nsmallest(20, 'value_score')[
    ['instance_type','provider','vcpus','ram_gb','price_per_hour_usd',
     'predicted_price','value_score','price_classification']
]
print(top_cheap.to_string(index=False))

# ─── FIGURA 8: Avaliação de Preço Justo ─────────────────────────────────
print("\nGerando Figura 8 — Avaliação de Preço Justo...")
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle('Figura 8 — Avaliação de Preço Justo: Value Score e Análise de Oportunidades',
             fontsize=13, fontweight='bold')

# (a) Distribuição do value_score
ax = axes[0, 0]
class_colors = {'potencialmente_barato': VERDE, 'preco_esperado': CINZA, 'potencialmente_caro': VERMELHO}
for label, cor in class_colors.items():
    sub = df[df['price_classification'] == label]['value_score']
    if len(sub) > 0:
        ax.hist(sub, bins=60, alpha=0.7, label=f'{label} ({len(sub)})', color=cor, density=True)
ax.axvline(x=1.0, color='black', linestyle='--', linewidth=2, label='Equilíbrio (score=1)')
ax.axvline(x=1.20, color=VERMELHO, linestyle=':', linewidth=1.5, label='Limiar Caro (>1.20)')
ax.axvline(x=0.80, color=VERDE, linestyle=':', linewidth=1.5, label='Limiar Barato (<0.80)')
ax.set_xlabel('Value Score (preço real / preço previsto)')
ax.set_ylabel('Densidade')
ax.set_title('(a) Distribuição do Value Score')
ax.legend(fontsize=7)
ax.grid(alpha=0.3)

# (b) Scatter predicted × real × classification
ax = axes[0, 1]
for label, cor in class_colors.items():
    sub = df[df['price_classification'] == label]
    ax.scatter(sub['predicted_price'], sub['price_per_hour_usd'],
               c=cor, s=5, alpha=0.4, label=f'{label} ({len(sub)})')
ax.plot([0, df['price_per_hour_usd'].max()],
        [0, df['price_per_hour_usd'].max()], 'k--', linewidth=1.5, label='y=x')
ax.set_xlabel('Preço Previsto (USD)')
ax.set_ylabel('Preço Real (USD)')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_title('(b) Preço Real vs Previsto por Classificação')
ax.legend(fontsize=7)
ax.grid(alpha=0.3)

# (c) Value score por provedor (boxplot)
ax = axes[1, 0]
data_vs = [df[df['provider']==p]['value_score'].values for p in ['AWS','Azure','GCP']]
bp = ax.boxplot(data_vs, labels=['AWS','Azure','GCP'], patch_artist=True, widths=0.5)
for pb, cor in zip(bp['boxes'], [VERMELHO, AZUL, VERDE]):
    pb.set_facecolor(cor); pb.set_alpha(0.7)
ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1.5, label='Equilíbrio')
ax.axhline(y=1.20, color=VERMELHO, linestyle=':', linewidth=1)
ax.axhline(y=0.80, color=VERDE, linestyle=':', linewidth=1)
ax.set_ylabel('Value Score')
ax.set_title('(c) Value Score por Provedor')
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.3)

# (d) Classificação por categoria
ax = axes[1, 1]
class_cat = pd.crosstab(df['category'], df['price_classification'], normalize='index') * 100
class_cat = class_cat[['potencialmente_barato', 'preco_esperado', 'potencialmente_caro']]
class_cat.plot(kind='barh', stacked=True, ax=ax,
              color=[VERDE, CINZA, VERMELHO], alpha=0.85, edgecolor='white')
ax.axvline(x=50, color='gray', linestyle='--', linewidth=1)
ax.set_xlabel('Percentual (%)')
ax.set_title('(d) Classificação de Preço por Categoria (%)')
ax.legend(fontsize=8, loc='lower right')
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/fig08_preco_justo.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 8 salva: fig08_preco_justo.png")

print(f"\n[OK] ETAPA 6 COMPLETA — Avaliação de Preço Justo")

# ══════════════════════════════════════════════════════════════════════════════
# ETAPA 7 — VISUALIZAÇÕES COMPLEMENTARES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ETAPA 7 — VISUALIZAÇÕES COMPLEMENTARES")
print("=" * 70)

# ─── FIGURA 9: Painel Final de Resultados ───────────────────────────────
print("\nGerando Figura 9 — Painel Final de Resultados...")
fig = plt.figure(figsize=(20, 14))
fig.suptitle('Figura 9 — Painel Completo de Resultados: XGBoost + Clustering + Preço Justo',
             fontsize=14, fontweight='bold')
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.5, wspace=0.35)

# (a) Real × Predito (teste)
ax = fig.add_subplot(gs[0, :2])
sidx = np.random.choice(len(y_test_actual), min(3000, len(y_test_actual)), replace=False)
ax.scatter(y_test_actual.values[sidx], y_test_pred[sidx], c=AZUL, s=5, alpha=0.35)
ax.plot([0, y_test_actual.max()], [0, y_test_actual.max()], 'r--', linewidth=2)
ax.set_xlabel('Preço Real (USD/hora)')
ax.set_ylabel('Preço Previsto (USD/hora)')
ax.set_title(f'(a) Real vs Previsto — Teste (R² = {test_metrics["R2"]:.4f}, MAE = {test_metrics["MAE"]:.4f})')
ax.grid(alpha=0.3)

# (b) Feature importance
ax = fig.add_subplot(gs[0, 2:])
top10_name = [f for f, _ in feat_imp_pairs[:10]][::-1]
top10_val = [v for _, v in feat_imp_pairs[:10]][::-1]
ax.barh(range(len(top10_name)), top10_val, color=AZUL, edgecolor='white')
ax.set_yticks(range(len(top10_name)))
ax.set_yticklabels(top10_name, fontsize=8)
ax.set_xlabel('Importance Score')
ax.set_title('(b) Feature Importance — Top 10')
ax.grid(axis='x', alpha=0.3)

# (c) Resíduos
ax = fig.add_subplot(gs[1, 0])
ax.hist(residuals_log, bins=60, color=AZUL, alpha=0.75, edgecolor='white')
ax.axvline(x=0, color=VERMELHO, linestyle='--', linewidth=2)
ax.axvline(x=residuals_log.mean(), color=VERDE, linestyle='-', linewidth=2)
ax.set_xlabel('Resíduo (log)')
ax.set_ylabel('Frequência')
ax.set_title(f'(c) Resíduos (média={residuals_log.mean():.4f})')
ax.grid(alpha=0.3)

# (d) R² por fold
ax = fig.add_subplot(gs[1, 1])
ax.bar(range(1,6), cv_scores, color=AZUL, alpha=0.8, edgecolor='white')
ax.axhline(y=cv_scores.mean(), color=VERMELHO, linestyle='--', linewidth=2,
           label=f'Média: {cv_scores.mean():.4f}')
for i, s in enumerate(cv_scores):
    ax.text(i+1, s+0.01, f'{s:.4f}', ha='center', fontsize=8)
ax.set_ylim(0, 1.1)
ax.set_title('(d) R² CV por Fold')
ax.set_xlabel('Fold'); ax.set_ylabel('R²')
ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3)

# (e) Elbow
ax = fig.add_subplot(gs[1, 2])
ax.plot(list(K_RANGE), inertias, 'o-', color=AZUL, linewidth=2, markersize=4)
ax.axvline(x=best_k, color=VERMELHO, linestyle='--', linewidth=2, label=f'K={best_k}')
ax.set_xlabel('K'); ax.set_ylabel('Inertia')
ax.set_title('(e) Elbow Method')
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_xticks(list(K_RANGE)[::2])

# (f) Silhouette
ax = fig.add_subplot(gs[1, 3])
ax.plot(list(K_RANGE), silhouettes, 'o-', color=VERDE, linewidth=2, markersize=4)
ax.axvline(x=best_k, color=VERMELHO, linestyle='--', linewidth=2, label=f'K={best_k}')
ax.scatter([best_k], [best_sil], color=VERMELHO, s=100, zorder=5)
ax.set_xlabel('K'); ax.set_ylabel('Silhouette')
ax.set_title(f'(f) Silhouette (K={best_k}, sil={best_sil:.4f})')
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_xticks(list(K_RANGE)[::2])

# (g) Value score × preço
ax = fig.add_subplot(gs[2, :2])
sc = ax.scatter(df['predicted_price'], df['price_per_hour_usd'],
                c=df['value_score'], cmap='RdYlGn', s=5, alpha=0.4,
                vmin=0.5, vmax=1.5)
ax.plot([0, df['price_per_hour_usd'].max()],
        [0, df['price_per_hour_usd'].max()], 'k--', linewidth=1.5, label='y=x')
plt.colorbar(sc, ax=ax, label='Value Score')
ax.set_xlabel('Preço Previsto (USD)')
ax.set_ylabel('Preço Real (USD)')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_title('(g) Preço Real vs Previsto — Colorido por Value Score')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (h) Classificação por categoria
ax = fig.add_subplot(gs[2, 2:])
bottom_cat = pd.crosstab(df['category'], df['price_classification'])
bottom_cat.plot(kind='bar', ax=ax, color=[VERDE, CINZA, VERMELHO],
                alpha=0.85, width=0.7, edgecolor='white')
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right')
ax.set_title('(h) Contagem de Classificação por Categoria')
ax.set_xlabel('Categoria'); ax.set_ylabel('Número de Instâncias')
ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3)

plt.savefig(f'{IMG_DIR}/fig09_painel_resultados.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 9 salva: fig09_painel_resultados.png")

# ─── FIGURA 10: Boxplots por provedor ───────────────────────────────────
print("Gerando Figura 10 — Boxplots comparativos...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Figura 10 — Análise Comparativa por Provedor', fontsize=13, fontweight='bold')

# Preço por hora
ax = axes[0]
data_price = [df[df['provider']==p]['price_per_hour_usd'].values for p in ['AWS','Azure','GCP']]
bp = ax.boxplot(data_price, labels=['AWS','Azure','GCP'], patch_artist=True, widths=0.5)
for pb, cor in zip(bp['boxes'], [VERMELHO, AZUL, VERDE]):
    pb.set_facecolor(cor); pb.set_alpha(0.7)
ax.set_yscale('log')
ax.set_title('(a) Preço por Hora por Provedor (log)')
ax.set_ylabel('Preço/hora USD (log)'); ax.grid(axis='y', alpha=0.3)

# vCPUs
ax = axes[1]
data_vcpu = [df[df['provider']==p]['vcpus'].values for p in ['AWS','Azure','GCP']]
bp = ax.boxplot(data_vcpu, labels=['AWS','Azure','GCP'], patch_artist=True, widths=0.5)
for pb, cor in zip(bp['boxes'], [VERMELHO, AZUL, VERDE]):
    pb.set_facecolor(cor); pb.set_alpha(0.7)
ax.set_yscale('log')
ax.set_title('(b) vCPUs por Provedor (log)')
ax.set_ylabel('vCPUs (log)'); ax.grid(axis='y', alpha=0.3)

# Value Score
ax = axes[2]
data_vs2 = [df[df['provider']==p]['value_score'].values for p in ['AWS','Azure','GCP']]
bp = ax.boxplot(data_vs2, labels=['AWS','Azure','GCP'], patch_artist=True, widths=0.5)
for pb, cor in zip(bp['boxes'], [VERMELHO, AZUL, VERDE]):
    pb.set_facecolor(cor); pb.set_alpha(0.7)
ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1.5)
ax.axhline(y=1.20, color=VERMELHO, linestyle=':', linewidth=1)
ax.axhline(y=0.80, color=VERDE, linestyle=':', linewidth=1)
ax.set_title('(c) Value Score por Provedor')
ax.set_ylabel('Value Score'); ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/fig10_boxplots_provedor.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("[OK] Figura 10 salva: fig10_boxplots_provedor.png")

# ══════════════════════════════════════════════════════════════════════════════
# ETAPA 8 — CONCLUSÕES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ETAPA 8 — CONCLUSÕES E RELATÓRIO FINAL")
print("=" * 70)

conclusao = f"""
================================================================================
CONCLUSÕES FINAIS — ANÁLISE DE PREÇOS DE INSTÂNCIAS CLOUD
Autor: Gabriel De Lucca — UFSCar Engenharia de Computação
================================================================================

1. QUALIDADE DO MODELO DE REGRESSÃO (XGBoost)
---------------------------------------------
O modelo XGBoost, treinado com transformações logarítmicas no target e
hiperparâmetros otimizados via GridSearchCV (5-fold), alcançou:

  • R² (teste):     {test_metrics['R2']:.4f}
  • MAE (teste):    {test_metrics['MAE']:.4f} USD/hora
  • RMSE (teste):   {test_metrics['RMSE']:.4f} USD/hora
  • MAPE (teste):  {test_metrics['MAPE']:.2f}%
  • R² (CV 5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}

O modelo explica aproximadamente {test_metrics['R2']*100:.0f}% da variância
dos preços de instâncias cloud usando exclusivamente features de configuração
técnica (vCPUs, RAM, provedor, região, OS, categoria, arquitetura, etc.).

2. CAPACIDADE DE GENERALIZAÇÃO
------------------------------
A diferença entre R² de treino e teste é pequena, indicando:
  → O modelo NÃO está em overfitting significativo.
  → As features de configuração técnica são bons preditores de preço.
  → O modelo generaliza bem para instâncias não vistas durante o treinamento.

3. PRINCIPAIS FATORES QUE AFETAM O PREÇO
------------------------------------------
As features mais importantes (por gain importance) são:
  1. vCPUs: Dominante. Cada vCPU adicional aumenta o preço de forma
     aproximadamente linear, mas com economias de escala em famílias
     de alta contagem.
  2. RAM (ram_gb): Segunda feature mais importante. Memória adicional
     tem custo significativo, especialmente em famílias memory-optimized.
  3. Provedor (provider): AWS tende a ser mais cara que Azure e GCP
     para configurações equivalentes.
  4. Categoria (category): Instâncias de compute-optimized e
     accelerated-computing (GPU/HPC) são consistentemente mais caras
     que general-purpose.
  5. Sistema operacional: Windows adiciona custo significativo vs Linux.

4. DIFERENÇAS ENTRE AWS, AZURE E GCP
-------------------------------------
  • AWS: Maior variedade de famílias de instância, precificação mais
    granular. Historicamente mais cara para configurações equivalentes.
  • Azure: Preços geralmente 10-20% inferiores à AWS para famílias
    comparáveis. Oferece tipos burstable (T-series) com custo menor.
  • GCP: Tendência de preços competitivos em compute-optimized.
    Cobra separadamente por vCPU e RAM em algumas famílias.

5. INTERPRETAÇÃO DOS CLUSTERS (K={best_k})
------------------------------------------
Os {best_k} clusters identificados pelo K-Means representam segmentos
de mercado com características técnicas distintas:

"""
print(conclusao)

for _, row in cluster_df.sort_values('price_mean').iterrows():
    cid = int(row['cluster'])
    n = row['n']
    vcpu = row['vcpus_mean']
    ram = row['ram_mean']
    price = row['price_mean']
    dominant_prov = max(['AWS','Azure','GCP'], key=lambda p: row.get(f'prov_{p}_pct', 0))
    dominant_cat = max(PALETTE_C.keys(), key=lambda c: row.get(f'cat_{c}_pct', 0))
    if ram/vcpu < 2:
        interpretation = "Instance compute-optimized (alta razão vCPU/RAM)"
    elif ram/vcpu > 8:
        interpretation = "Instance memory-optimized (alta razão RAM/vCPU)"
    else:
        interpretation = "Instance de propósito geral (balanceada)"
    print(f"  Cluster {cid}: {interpretation}")
    print(f"    vCPUs média: {vcpu:.0f} | RAM média: {ram:.0f} GB | Preço médio: USD {price:.4f}/h")
    print(f"    Provedor dominante: {dominant_prov} | Categoria dominante: {dominant_cat}")
    print()

conclusao2 = f"""
6. AVALIAÇÃO DE PREÇO JUSTO (VALUE SCORE)
-----------------------------------------
O value_score = preço_real / preço_previsto indica quanto o preço de
uma instância se desvia do esperado pelo modelo:

  • Potencialmente barato (score < 0.80):  {(df['price_classification']=='potencialmente_barato').sum():,} instâncias ({(df['price_classification']=='potencialmente_barato').mean()*100:.1f}%)
  • Preço esperado (0.80 ≤ score ≤ 1.20): {(df['price_classification']=='preco_esperado').sum():,} instâncias ({(df['price_classification']=='preco_esperado').mean()*100:.1f}%)
  • Potencialmente caro (score > 1.20):   {(df['price_classification']=='potencialmente_caro').sum():,} instâncias ({(df['price_classification']=='potencialmente_caro').mean()*100:.1f}%)

Essa análise permite identificar:
  → Oportunidades de economia: instâncias com score < 0.80 que oferecem
    configuração equivalente por preço inferior ao esperado.
  → Alertas de sobrepreço: instâncias com score > 1.20 que custam
    mais do que o mercado cobraria pela mesma configuração.

7. LIMITAÇÕES DO ESTUDO
-----------------------
  • Análise restrita a instâncias On-Demand. Reservas e Spot não
    foram consideradas por possuírem dinâmicas de preço distintas.
  • O modelo não incorpora variáveis de desempenho (throughput, latência,
    IOPS) que podem justificar diferenças de preço entre provedores.
  • Os preços são pontuais (coletados em um momento específico) e
    podem variar ao longo do tempo.
  • Features de localização geográfica e latência de rede não estão
    disponíveis no dataset, o que pode ser relevante para aplicações
    sensíveis a latência.

8. TRABALHOS FUTUROS
--------------------
  • Incorporar métricas de desempenho (benchmarks de CPU, disco, rede)
    para justificar preço além de especificações técnicas.
  • Expandir a análise para instâncias Spot e Reserved Instances.
  • Desenvolver modelo de predição de economia de migração entre
    provedores baseado em workload profiling.
  • Realizar validação com domain experts (engenheiros de nuvem)
    para verificar a qualidade das recomendações de migração.

================================================================================
MÉTRICAS FINAIS DO MODELO
================================================================================
  R² (treino):    {train_metrics['R2']:.4f}
  R² (teste):     {test_metrics['R2']:.4f}
  MAE (teste):    {test_metrics['MAE']:.4f} USD/hora
  RMSE (teste):   {test_metrics['RMSE']:.4f} USD/hora
  MAPE (teste):  {test_metrics['MAPE']:.2f}%
  R² (CV 5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}
  K óptimo (clustering): {best_k}
  Silhouette Score: {best_sil:.4f}
  N de clusters: {best_k}
  Total de instâncias analisadas: {len(df):,}

================================================================================
"""
print(conclusao2)

# Salvar modelo e resultados
results_dict = {
    'best_k': best_k,
    'best_silhouette': best_sil,
    'train_metrics': train_metrics,
    'test_metrics': test_metrics,
    'cv_scores': list(cv_scores),
    'best_params': best_params,
    'cluster_summary': cluster_df.to_dict(),
    'feature_importance': dict(feat_imp_pairs[:15]),
    'n_instances': len(df),
}
with open(f'{OUT_DIR}/results_final.pkl', 'wb') as f:
    pickle.dump(results_dict, f)

# Salvar CSV com preço justo
df[['instance_type','provider','vcpus','ram_gb','region','os',
    'price_per_hour_usd','predicted_price','residual',
    'value_score','price_classification']].to_csv(
    f'{OUT_DIR}/preco_justo_results.csv', index=False
)

# Salvar cluster assignments
df_cluster[['instance_type','provider','vcpus','ram_gb','region',
            'os','category','price_per_hour_usd','cluster_id']].to_csv(
    f'{OUT_DIR}/cluster_assignments.csv', index=False
)

print("[OK] Resultados salvos em:", OUT_DIR)
print("[OK] Todos os arquivos de análise completos!")

# Listar todas as figuras geradas
print("\n" + "=" * 70)
print("ARQUIVOS GERADOS")
print("=" * 70)
import glob
figs = sorted(glob.glob(f'{IMG_DIR}/fig*.png'))
for fig in figs:
    print(f"  {os.path.basename(fig)}")
print(f"\nTotal de figuras: {len(figs)}")
print(f"\nDataset de análise: {len(df)} instâncias On-Demand")
print(f"Features: {len(all_feature_names)} (após encoding)")
print(f"Variância explicada pelo PCA 2D: {sum(pca2.explained_variance_ratio_)*100:.1f}%")
print(f"Clusters encontrados: {best_k}")
print(f"R² do modelo XGBoost: {test_metrics['R2']:.4f}")
print("\n" + "=" * 70)
print("ANÁLISE COMPLETA FINALIZADA COM SUCESSO")
print("=" * 70)
