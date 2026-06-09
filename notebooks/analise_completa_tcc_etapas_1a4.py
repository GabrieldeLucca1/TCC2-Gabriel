"""
================================================================================
ANÁLISE COMPLETA DE PREÇOS DE MÁQUINAS VIRTUAIS EM NUVEM
================================================================================
Autor: Gabriel De Lucca — UFSCar Engenharia de Computação
Objetivo: Análise rigorosa de preços de instâncias cloud (AWS, Azure, GCP)
         utilizando técnicas de ML supervisionado e não-supervisionado.

ETAPAS:
  1. Análise Exploratória de Dados (EDA)
  2. Pré-processamento e Pipeline de Transformação
  3. Análise de Componentes Principais (PCA)
  4. Clusterização K-Means
  5. Regressão com XGBoost
  6. Avaliação de Preço Justo
  7. Visualizações Acadêmicas
  8. Conclusões

REGRAS DE DATA LEAKAGE:
  ✅ Features permitidas: provider, vcpus, ram_gb, region, os, gpu_count,
     gpu_model, category, instance_family, architecture, network_performance,
     burstable, enhanced_networking
  ❌ Proibidas (derivadas do preço): cost_per_vcpu_hour, cost_per_gb_ram_hour,
     price_per_vcpu, price_per_ram_gb, value_ratio, value_label, anomaly_score,
     cluster_id, pca_x, pca_y, is_deal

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

from sklearn.model_selection import train_test_split, cross_val_score, \
    GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, silhouette_samples,
    calinski_harabasz_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

import xgboost as xgb

import pickle
import os

# ==============================================================================
# CONFIGURAÇÕES GLOBAIS
# ==============================================================================
plt.rcParams.update({
    'figure.dpi': 120,
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 13,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.3,
})

AZUL    = '#1565C0'
LARANJA = '#E65100'
VERDE   = '#2E7D32'
VERMELHO= '#C62828'
CINZA   = '#757575'
ROXO    = '#6A1B9A'
AMARELO = '#F9A825'
ciano   = '#00838F'

IMG_DIR = r'c:\Users\Pichau\TCC\notebooks\images'
OUT_DIR = r'c:\Users\Pichau\TCC\notebooks\etapa_analise_completa'
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)

# Paletas
PALETTE_PROVIDER = {'AWS': VERMELHO, 'Azure': AZUL, 'GCP': VERDE}
PALETTE_CAT = {
    'general_purpose': AZUL,
    'compute_optimized': LARANJA,
    'memory_optimized': VERDE,
    'accelerated_computing': VERMELHO,
    'storage_optimized': ROXO,
}

# ==============================================================================
# 1. CARREGAMENTO E FILTRAGEM ON-DEMAND ONLY
# ==============================================================================
print("=" * 70)
print("ETAPA 1 — CARREGAMENTO E ANÁLISE EXPLORATÓRIA")
print("=" * 70)

df_raw = pd.read_csv(
    r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv',
    low_memory=False
)
print(f"Total de registros (brutos): {len(df_raw)}")

# FILTRAGEM: Apenas On-Demand
df = df_raw[df_raw['price_type'] == 'on_demand'].copy()
print(f"Após filtro On-Demand: {len(df)}")
print(f"  (Removidos: {len(df_raw) - len(df)} registros não-On-Demand)")

# Colunas que NÃO podem ser usadas como feature (DATA LEAKAGE)
LEAKAGE_COLS = [
    'price_per_hour_usd', 'price_per_month_usd', 'price_type',
    'upfront_cost_usd', 'hourly_cost_after_upfront_usd',
    'savings_vs_ondemand_pct', 'contract_length_months',
    'cost_per_vcpu_hour', 'cost_per_gb_ram_hour',
    'price_per_vcpu', 'price_per_ram_gb',
    'value_ratio', 'value_label', 'anomaly_score',
    'cluster_id', 'pca_x', 'pca_y', 'is_deal',
    'id', 'extraction_run_id', 'created_at', 'instance_type',
]

FEATURE_COLS = [c for c in df.columns if c not in LEAKAGE_COLS]
TARGET = 'price_per_hour_usd'

print(f"\nFeatures disponíveis ({len(FEATURE_COLS)}):")
for c in FEATURE_COLS:
    print(f"  - {c}: {df[c].dtype}")

# Resumo do dataset
print(f"\nDataset final de análise: {len(df)} registros × {len(df.columns)} colunas")
print(f"Variável alvo: {TARGET}")

# ==============================================================================
# 1.1. VOLUMETRIA E ESTRUTURA
# ==============================================================================
print("\n1.1. VOLUMETRIA")
print("-" * 50)
print(f"  Total de registros:         {len(df):>6}")
print(f"  Provedores:                {df['provider'].nunique():>6}")
print(f"  Regiões:                   {df['region'].nunique():>6}")
print(f"  Categorias (famílias):     {df['category'].nunique():>6}")
print(f"  Famílias de instância:     {df['instance_family'].nunique():>6}")
print(f"  Sistemas operacionais:     {df['os'].nunique():>6}")
print(f"  Arquiteturas:              {df['architecture'].nunique():>6}")
print(f"  Tipos de instance_type:     {df['instance_type'].nunique():>6}")

# ==============================================================================
# 1.2. DISTRIBUIÇÃO POR PROVEDOR
# ==============================================================================
print("\n1.2. DISTRIBUIÇÃO POR PROVEDOR")
print("-" * 50)
prov_dist = df['provider'].value_counts()
for prov, count in prov_dist.items():
    pct = count / len(df) * 100
    print(f"  {prov:<8}: {count:>6} ({pct:5.1f}%)")

# ==============================================================================
# 1.3. DISTRIBUIÇÃO POR REGIÃO
# ==============================================================================
print("\n1.3. DISTRIBUIÇÃO POR REGIÃO")
print("-" * 50)
region_dist = df['region'].value_counts()
for region, count in region_dist.items():
    pct = count / len(df) * 100
    print(f"  {region:<20}: {count:>5} ({pct:5.1f}%)")

# ==============================================================================
# 1.4. DISTRIBUIÇÃO POR CATEGORIA
# ==============================================================================
print("\n1.4. DISTRIBUIÇÃO POR CATEGORIA")
print("-" * 50)
cat_dist = df['category'].value_counts()
for cat, count in cat_dist.items():
    pct = count / len(df) * 100
    print(f"  {cat:<30}: {count:>5} ({pct:5.1f}%)")

# ==============================================================================
# 1.5. ESTATÍSTICAS DESCRITIVAS
# ==============================================================================
print("\n1.5. ESTATÍSTICAS DESCRITIVAS — VARIÁVEIS NUMÉRICAS")
print("-" * 50)
numeric_cols = ['vcpus', 'ram_gb', 'price_per_hour_usd', 'gpu_count']
print(df[numeric_cols].describe().round(4).to_string())

# ==============================================================================
# 1.6. DADOS FALTANTES
# ==============================================================================
print("\n1.6. DADOS FALTANTES")
print("-" * 50)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    'Faltantes': missing,
    '%': missing_pct
}).sort_values('%', ascending=False)
missing_df = missing_df[missing_df['Faltantes'] > 0]
if len(missing_df) > 0:
    print(missing_df.to_string())
else:
    print("  Nenhum valor faltante encontrado.")

# ==============================================================================
# 1.7. CORRELAÇÃO ENTRE VARIÁVEIS NUMÉRICAS
# ==============================================================================
print("\n1.7. CORRELAÇÃO (Pearson) — VARIÁVEIS NUMÉRICAS")
print("-" * 50)
corr_cols = ['vcpus', 'ram_gb', 'price_per_hour_usd', 'gpu_count']
corr_matrix = df[corr_cols].corr()
print(corr_matrix.round(4).to_string())

# ==============================================================================
# 1.8. IDENTIFICAÇÃO DE OUTLIERS
# ==============================================================================
print("\n1.8. IDENTIFICAÇÃO DE OUTLIERS (IQR method)")
print("-" * 50)
for col in ['vcpus', 'ram_gb', 'price_per_hour_usd']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"  {col}:")
    print(f"    Q1={Q1:.2f} | Q3={Q3:.2f} | IQR={IQR:.2f}")
    print(f"    Limiar inferior: {lower:.2f} | superior: {upper:.2f}")
    print(f"    Outliers: {len(outliers)} ({len(outliers)/len(df)*100:.1f}%)")

# ==============================================================================
# FIGURA 1 — PAINEL DE ANÁLISE EXPLORATÓRIA
# ==============================================================================
print("\nGerando Figura 1: Painel de Análise Exploratória...")
fig = plt.figure(figsize=(20, 16))
fig.suptitle(
    'Figura 1 — Análise Exploratória: Distribuição de Preços e Especificações de Instâncias Cloud',
    fontsize=14, fontweight='bold', y=0.99
)
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

# 1a: Distribuição por provedor (barras)
ax1 = fig.add_subplot(gs[0, 0])
prov_counts = df['provider'].value_counts()
colors_p = [PALETTE_PROVIDER.get(p, CINZA) for p in prov_counts.index]
bars = ax1.bar(prov_counts.index, prov_counts.values, color=colors_p, edgecolor='white', width=0.6)
for bar, val in zip(bars, prov_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
             f'{val:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax1.set_title('(a) Instâncias por Provedor')
ax1.set_ylabel('Número de Instâncias')
ax1.grid(axis='y', alpha=0.3)

# 1b: Distribuição por categoria
ax2 = fig.add_subplot(gs[0, 1])
cat_counts = df['category'].value_counts()
cat_colors = [PALETTE_CAT.get(c, CINZA) for c in cat_counts.index]
ax2.barh(cat_counts.index, cat_counts.values, color=cat_colors, edgecolor='white')
for i, (val, cat) in enumerate(zip(cat_counts.values, cat_counts.index)):
    ax2.text(val + 30, i, f'{val}', va='center', fontsize=8)
ax2.set_title('(b) Instâncias por Categoria')
ax2.set_xlabel('Número de Instâncias')
ax2.grid(axis='x', alpha=0.3)

# 1c: Distribuição de preço (histograma log)
ax3 = fig.add_subplot(gs[0, 2])
for prov in ['AWS', 'Azure', 'GCP']:
    sub = df[df['provider'] == prov]['price_per_hour_usd']
    if len(sub) > 0:
        ax3.hist(sub, bins=60, alpha=0.6, label=prov, color=PALETTE_PROVIDER[prov], density=True)
ax3.set_xscale('log')
ax3.set_title('(c) Distribuição de Preço por Hora (log)')
ax3.set_xlabel('Preço por hora (USD) — log')
ax3.set_ylabel('Densidade')
ax3.legend()
ax3.grid(alpha=0.3)

# 1d: Distribuição de vCPUs (boxplot por provedor)
ax4 = fig.add_subplot(gs[0, 3])
data_vcpu = [df[df['provider'] == p]['vcpus'].values for p in ['AWS', 'Azure', 'GCP']]
bp = ax4.boxplot(data_vcpu, labels=['AWS', 'Azure', 'GCP'], patch_artist=True, widths=0.5)
for patch, color in zip(bp['boxes'], [VERMELHO, AZUL, VERDE]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax4.set_yscale('log')
ax4.set_title('(d) Distribuição de vCPUs por Provedor (log)')
ax4.set_ylabel('vCPUs (log)')
ax4.grid(axis='y', alpha=0.3)

# 1e: Scatter vCPUs × RAM colorido por preço
ax5 = fig.add_subplot(gs[1, :2])
sample = df.sample(min(5000, len(df)), random_state=SEED)
scatter = ax5.scatter(
    sample['vcpus'], sample['ram_gb'],
    c=np.log1p(sample['price_per_hour_usd']),
    cmap='plasma', s=8, alpha=0.5
)
ax5.set_xscale('log')
ax5.set_yscale('log')
ax5.set_xlabel('vCPUs (escala log)')
ax5.set_ylabel('RAM (GB, escala log)')
ax5.set_title('(e) vCPUs vs RAM — Colorido por Preço (log)')
plt.colorbar(scatter, ax=ax5, label='log(1 + Preço/hora USD)')
ax5.grid(alpha=0.3)

# 1f: Heatmap de correlação
ax6 = fig.add_subplot(gs[1, 2:])
corr_sub = df[['vcpus', 'ram_gb', 'price_per_hour_usd', 'gpu_count']].corr()
im = ax6.imshow(corr_sub, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax6.set_xticks(range(len(corr_sub.columns)))
ax6.set_yticks(range(len(corr_sub.columns)))
ax6.set_xticklabels(corr_sub.columns, rotation=30, ha='right')
ax6.set_yticklabels(corr_sub.columns)
ax6.set_title('(f) Correlação de Pearson — Variáveis Numéricas')
for i in range(len(corr_sub)):
    for j in range(len(corr_sub)):
        val = corr_sub.iloc[i, j]
        color = 'white' if abs(val) > 0.5 else 'black'
        ax6.text(j, i, f'{val:.2f}', ha='center', va='center',
                 fontsize=9, color=color, fontweight='bold')
plt.colorbar(im, ax=ax6, shrink=0.8)

# 1g: Distribuição de RAM (histograma)
ax7 = fig.add_subplot(gs[2, 0])
ax7.hist(df['ram_gb'], bins=60, color=AZUL, alpha=0.75, edgecolor='white')
ax7.set_xlabel('RAM (GB)')
ax7.set_ylabel('Frequência')
ax7.set_title('(g) Distribuição de RAM')
ax7.grid(alpha=0.3, axis='y')

# 1h: Boxplot preço por categoria
ax8 = fig.add_subplot(gs[2, 1])
cat_order = df.groupby('category')['price_per_hour_usd'].median().sort_values(ascending=False).index
sns.boxplot(data=df, x='category', y='price_per_hour_usd',
            order=cat_order, ax=ax8, palette=PALETTE_CAT, fliersize=2)
ax8.set_yscale('log')
ax8.set_xticklabels(ax8.get_xticklabels(), rotation=35, ha='right')
ax8.set_title('(h) Preço por Hora por Categoria (log)')
ax8.set_ylabel('Preço/hora (USD, log)')
ax8.grid(axis='y', alpha=0.3)

# 1i: Distribuição por região (top 10)
ax9 = fig.add_subplot(gs[2, 2:])
top_regions = df['region'].value_counts().head(10)
ax9.barh(top_regions.index[::-1], top_regions.values[::-1],
         color=AZUL, alpha=0.75, edgecolor='white')
for i, val in enumerate(top_regions.values[::-1]):
    ax9.text(val + 20, i, f'{val}', va='center', fontsize=8)
ax9.set_title('(i) Top 10 Regiões por Número de Instâncias')
ax9.set_xlabel('Número de Instâncias')
ax9.grid(axis='x', alpha=0.3)

plt.savefig(f'{IMG_DIR}/fig01_analise_exploratoria.png', dpi=150, bbox_inches='tight')
plt.show()
plt.close()
print(f"[OK] Figura 1 salva: fig01_analise_exploratoria.png")

# ==============================================================================
# FIGURA 2 — DISTRIBUIÇÃO DE PREÇO E ESTATÍSTICAS AVANÇADAS
# ==============================================================================
print("\nGerando Figura 2: Distribuição de Preço e Análise de Outliers...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(
    'Figura 2 — Análise de Preço e Características Técnicas das Instâncias',
    fontsize=14, fontweight='bold'
)

# 2a: Histograma de preço por provedor
ax = axes[0, 0]
for prov, color in [('AWS', VERMELHO), ('Azure', AZUL), ('GCP', VERDE)]:
    sub = df[df['provider'] == prov]['price_per_hour_usd']
    if len(sub) > 0:
        ax.hist(sub, bins=50, alpha=0.6, label=prov, color=color, density=True)
ax.set_xscale('log')
ax.set_xlabel('Preço por hora (USD) — log')
ax.set_ylabel('Densidade')
ax.set_title('(a) Distribuição de Preço por Provedor')
ax.legend()
ax.grid(alpha=0.3)

# 2b: Preço vs vCPUs (scatter)
ax = axes[0, 1]
for prov, color in [('AWS', VERMELHO), ('Azure', AZUL), ('GCP', VERDE)]:
    sub = df[df['provider'] == prov]
    ax.scatter(sub['vcpus'], sub['price_per_hour_usd'],
               c=color, s=5, alpha=0.4, label=prov)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('vCPUs (log)')
ax.set_ylabel('Preço por hora (USD, log)')
ax.set_title('(b) Preço vs vCPUs por Provedor')
ax.legend()
ax.grid(alpha=0.3)

# 2c: RAM vs vCPUs
ax = axes[0, 2]
for prov, color in [('AWS', VERMELHO), ('Azure', AZUL), ('GCP', VERDE)]:
    sub = df[df['provider'] == prov]
    ax.scatter(sub['vcpus'], sub['ram_gb'],
               c=color, s=5, alpha=0.4, label=prov)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('vCPUs (log)')
ax.set_ylabel('RAM (GB, log)')
ax.set_title('(c) RAM vs vCPUs por Provedor')
ax.legend()
ax.grid(alpha=0.3)

# 2d: Boxplot de preço por OS
ax = axes[1, 0]
os_data = [df[df['os'] == o]['price_per_hour_usd'].values for o in df['os'].unique()]
bp = ax.boxplot(os_data, labels=df['os'].unique(), patch_artist=True, widths=0.5)
colors_os = [AZUL, LARANJA]
for patch, color in zip(bp['boxes'], colors_os[:len(bp['boxes'])]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_yscale('log')
ax.set_title('(d) Preço por Sistema Operacional')
ax.set_ylabel('Preço/hora (USD, log)')
ax.grid(axis='y', alpha=0.3)

# 2e: Média de preço por categoria
ax = axes[1, 1]
cat_mean = df.groupby('category')['price_per_hour_usd'].agg(['mean', 'median', 'std'])
cat_mean = cat_mean.sort_values('mean', ascending=False)
x_pos = range(len(cat_mean))
ax.bar(x_pos, cat_mean['mean'], yerr=cat_mean['std'],
       color=[PALETTE_CAT.get(c, CINZA) for c in cat_mean.index],
       alpha=0.8, capsize=4, error_kw={'linewidth': 1})
ax.set_xticks(x_pos)
ax.set_xticklabels(cat_mean.index, rotation=35, ha='right')
ax.set_yscale('log')
ax.set_title('(e) Preço Médio por Categoria (±1 DP)')
ax.set_ylabel('Preço/hora (USD, log)')
ax.grid(axis='y', alpha=0.3)

# 2f: scatter RAM × preço
ax = axes[1, 2]
for prov, color in [('AWS', VERMELHO), ('Azure', AZUL), ('GCP', VERDE)]:
    sub = df[df['provider'] == prov]
    ax.scatter(sub['ram_gb'], sub['price_per_hour_usd'],
               c=color, s=5, alpha=0.4, label=prov)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('RAM (GB, log)')
ax.set_ylabel('Preço por hora (USD, log)')
ax.set_title('(f) Preço vs RAM por Provedor')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/fig02_distribuicao_preco.png', dpi=150, bbox_inches='tight')
plt.show()
plt.close()
print(f"[OK] Figura 2 salva: fig02_distribuicao_preco.png")

# Atualizar TODO
from todo_helpers import mark_done
mark_done('E1')
print("\n[OK] ETAPA 1 COMPLETA — Análise Exploratória")
