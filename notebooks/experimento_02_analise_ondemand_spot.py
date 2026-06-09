"""
Experimento 02: Análise de Separação On-Demand vs Spot
========================================================
Objetivo: Entender o impacto de misturar vs separar On-Demand e Spot
         no treinamento dos modelos de ML.

Esse script gera os dados e análises para o capítulo de metodologia e resultados.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. CARREGAR DADOS
# ============================================================
df = pd.read_csv(r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv', low_memory=False)
od = df[df['price_type'] == 'on_demand'].copy()
sp = df[df['price_type'] == 'spot'].copy()

print("=" * 60)
print("SEPARAÇÃO DO DATASET")
print("=" * 60)
print(f"Total:          {len(df):>8} instancias")
print(f"On-Demand:      {len(od):>8} instancias ({len(od)/len(df)*100:.1f}%)")
print(f"Spot:           {len(sp):>8} instancias ({len(sp)/len(df)*100:.1f}%)")
print(f"Providers:      {df['provider'].nunique()} -> {sorted(df['provider'].unique())}")
print(f"Regioes:        {df['region'].nunique()}")
print(f"Instance types: {df['instance_type'].nunique()}")
print()

# ============================================================
# 2. DISTRIBUIÇÃO DE PREÇOS: ON-DEMAND vs SPOT
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Distribuicao de Preco On-Demand vs Spot', fontsize=14, fontweight='bold')

# 2a. Histograma de preco (log scale)
ax = axes[0]
ax.hist(od['price_per_hour_usd'], bins=50, alpha=0.7, label='On-Demand', color='#2196F3', density=True)
ax.hist(sp['price_per_hour_usd'], bins=50, alpha=0.7, label='Spot', color='#FF9800', density=True)
ax.set_xlabel('Preco por hora (USD)')
ax.set_ylabel('Densidade')
ax.set_xscale('log')
ax.legend()
ax.set_title('Histograma (escala log)')
ax.grid(alpha=0.3)

# 2b. Boxplot por price_type
ax = axes[1]
data_to_plot = [od['price_per_hour_usd'].values, sp['price_per_hour_usd'].values]
bp = ax.boxplot(data_to_plot, labels=['On-Demand', 'Spot'], patch_artist=True)
bp['boxes'][0].set_facecolor('#2196F3')
bp['boxes'][1].set_facecolor('#FF9800')
ax.set_yscale('log')
ax.set_ylabel('Preco por hora (USD) - log')
ax.set_title('Boxplot (escala log)')
ax.grid(alpha=0.3, axis='y')

# 2c. Savings distribution (onde ha par on-demand + spot)
merged = od.merge(
    sp,
    on=['provider', 'instance_type', 'region', 'os', 'vcpus', 'ram_gb'],
    suffixes=('_od', '_sp')
)
merged['savings_pct'] = (
    (merged['price_per_hour_usd_od'] - merged['price_per_hour_usd_sp'])
    / merged['price_per_hour_usd_od'] * 100
)

ax = axes[2]
ax.hist(merged['savings_pct'], bins=50, alpha=0.8, color='#4CAF50', edgecolor='white')
ax.axvline(x=merged['savings_pct'].mean(), color='red', linestyle='--', linewidth=2,
           label=f'Media: {merged["savings_pct"].mean():.1f}%')
ax.axvline(x=75, color='orange', linestyle=':', linewidth=2, label='Desconto tipico Azure: 75%')
ax.set_xlabel('Economia Spot (%)')
ax.set_ylabel('Frequencia')
ax.set_title('Economia Spot vs On-Demand (mesma config)')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(r'c:\Users\Pichau\TCC\notebooks\images\experimento_02_distribuicao_preco.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Figura 02a salva: experimento_02_distribuicao_preco.png")

# ============================================================
# 3. COMPARAÇÃO POR PROVEDOR: On-Demand vs Spot
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Distribuicao de Precos por Provedor e Tipo', fontsize=14, fontweight='bold')

for idx, (provider, group) in enumerate(df.groupby('provider')):
    ax = axes[idx]
    od_p = group[group['price_type'] == 'on_demand']['price_per_hour_usd']
    sp_p = group[group['price_type'] == 'spot']['price_per_hour_usd']
    ax.boxplot([od_p.values, sp_p.values], labels=['On-Demand', 'Spot'], patch_artist=True)
    ax.set_yscale('log')
    ax.set_title(f'{provider}')
    ax.set_ylabel('Preco por hora (USD) - log')
    ax.grid(alpha=0.3, axis='y')
    bp['boxes'][0].set_facecolor('#2196F3')
    bp['boxes'][1].set_facecolor('#FF9800')

plt.tight_layout()
plt.savefig(r'c:\Users\Pichau\TCC\notebooks\images\experimento_02_por_provedor.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Figura 02b salva: experimento_02_por_provedor.png")

# ============================================================
# 4. ESTATÍSTICAS POR GRUPO
# ============================================================
print()
print("=" * 60)
print("ESTATISTICAS: ON-DEMAND vs SPOT")
print("=" * 60)

stats = []
for name, group in [('On-Demand', od), ('Spot', sp)]:
    p = group['price_per_hour_usd']
    stats.append({
        'tipo': name,
        'count': len(group),
        'mean': round(p.mean(), 4),
        'median': round(p.median(), 4),
        'std': round(p.std(), 4),
        'min': round(p.min(), 4),
        'max': round(p.max(), 4),
        'q25': round(p.quantile(0.25), 4),
        'q75': round(p.quantile(0.75), 4),
    })

stats_df = pd.DataFrame(stats)
print(stats_df.to_string(index=False))
print()

# Por provedor
print("=" * 60)
print("ESTATISTICAS POR PROVEDOR")
print("=" * 60)
for provider, group in df.groupby('provider'):
    for ptype in ['on_demand', 'spot']:
        sub = group[group['price_type'] == ptype]['price_per_hour_usd']
        if len(sub) > 0:
            print(f"  {provider:<6} | {ptype:<10} | n={len(sub):>6} | mean={sub.mean():.4f} | median={sub.median():.4f}")

print()
print("=" * 60)
print("SABINGS: SPOT vs ON-DEMAND (mesma configuracao)")
print("=" * 60)
print(f"Pares encontrados: {len(merged)}")
print(f"Media savings:     {merged['savings_pct'].mean():.1f}%")
print(f"Std savings:       {merged['savings_pct'].std():.1f}%")
print(f"Min savings:       {merged['savings_pct'].min():.1f}%")
print(f"Max savings:       {merged['savings_pct'].max():.1f}%")
print(f"% com savings > 0: {(merged['savings_pct'] > 0).mean()*100:.1f}%")

# Savings por provider
print()
print(" savings por provider:")
for provider, mg in merged.groupby('provider'):
    print(f"  {provider:<6}: n={len(mg)}, mean={mg['savings_pct'].mean():.1f}%, "
          f"median={mg['savings_pct'].median():.1f}%")

print()
print("[OK] Experimento 02 completo.")
