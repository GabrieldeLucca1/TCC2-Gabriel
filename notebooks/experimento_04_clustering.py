"""
Experimento 04: Clustering K-Means
===================================
Valida o clustering em 3 cenários:
  A) Todos os dados (On-Demand + Spot)
  B) Apenas On-Demand
  C) Apenas Spot

Para cada cenário:
  - Encontra K ótimo via Silhouette Score
  - Avalia Inertia e Calinski-Harabasz
  - Projeta em 2D via PCA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = [
    "vcpus", "ram_gb", "price_per_hour_usd",
    "ram_per_vcpu", "cost_per_vcpu_hour", "cost_per_gb_ram_hour",
    "price_per_vcpu", "price_per_ram_gb",
]


def run_clustering_experiment(df_in, label, k_range=range(5, 31)):
    """Roda K-Means para diferentes valores de k e retorna metricas."""
    X = df_in[CLUSTER_FEATURES].fillna(0).values
    X_scaled = StandardScaler().fit_transform(X)

    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)

        sil = silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)), random_state=42)
        ch = calinski_harabasz_score(X_scaled, labels)

        results.append({
            'k': k,
            'inertia': km.inertia_,
            'silhouette': sil,
            'calinski_harabasz': ch,
        })

    results_df = pd.DataFrame(results)

    # K otimo = melhor silhouette
    best_row = results_df.loc[results_df['silhouette'].idxmax()]
    best_k = int(best_row['k'])
    best_sil = best_row['silhouette']
    best_inertia = best_row['inertia']

    # PCA projection com melhor k
    km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels_best = km_best.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    return {
        'label': label,
        'n': len(df_in),
        'k_optimo': best_k,
        'silhouette_otimo': best_sil,
        'inertia_otima': best_inertia,
        'results_df': results_df,
        'labels': labels_best,
        'coords': coords,
        'pca_explained_var': float(sum(pca.explained_variance_ratio_)),
        'calinski_otimo': best_row['calinski_harabasz'],
    }


# ============================================================
# CARREGAR DADOS
# ============================================================
df_all = pd.read_csv(r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv', low_memory=False)
df_od  = df_all[df_all['price_type'] == 'on_demand'].copy()
df_sp  = df_all[df_all['price_type'] == 'spot'].copy()

print("=" * 65)
print("EXPERIMENTO 04: CLUSTERING K-MEANS")
print("=" * 65)
print()

# ============================================================
# EXPERIEMENTOS
# ============================================================
print("[A] Clustering com TODOS os dados (On-Demand + Spot)...")
exp_a = run_clustering_experiment(df_all, "Todos (OD+Spot)")
print(f"    K otimo:        {exp_a['k_optimo']}")
print(f"    Silhouette:     {exp_a['silhouette_otimo']:.4f}")
print(f"    Inertia:        {exp_a['inertia_otima']:.2f}")
print(f"    Calinski-H:     {exp_a['calinski_otimo']:.2f}")
print(f"    PCA var expl:   {exp_a['pca_explained_var']:.4f}")
print()

print("[B] Clustering com APENAS On-Demand...")
exp_b = run_clustering_experiment(df_od, "Apenas On-Demand")
print(f"    K otimo:        {exp_b['k_optimo']}")
print(f"    Silhouette:     {exp_b['silhouette_otimo']:.4f}")
print(f"    Inertia:        {exp_b['inertia_otima']:.2f}")
print(f"    Calinski-H:     {exp_b['calinski_otimo']:.2f}")
print(f"    PCA var expl:   {exp_b['pca_explained_var']:.4f}")
print()

print("[C] Clustering com APENAS Spot...")
exp_sp = run_clustering_experiment(df_sp, "Apenas Spot")
print(f"    K otimo:        {exp_sp['k_optimo']}")
print(f"    Silhouette:     {exp_sp['silhouette_otimo']:.4f}")
print(f"    Inertia:        {exp_sp['inertia_otima']:.2f}")
print(f"    Calinski-H:     {exp_sp['calinski_otimo']:.2f}")
print(f"    PCA var expl:   {exp_sp['pca_explained_var']:.4f}")
print()

# ============================================================
# GRAFICO 1: Silhouette Score por K (comparativo)
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Experimento 04: Clustering K-Means - Comparativo de K',
             fontsize=13, fontweight='bold')

ax = axes[0, 0]
for exp, color, marker in [(exp_a, '#FF5722', 'o'), (exp_b, '#2196F3', 's'), (exp_sp, '#4CAF50', '^')]:
    df_r = exp['results_df']
    ax.plot(df_r['k'], df_r['silhouette'], f'{marker}-', color=color,
            label=f"{exp['label']} (k={exp['k_optimo']}, sil={exp['silhouette_otimo']:.3f})",
            linewidth=2, markersize=5)
ax.set_xlabel('Numero de Clusters (k)')
ax.set_ylabel('Silhouette Score')
ax.set_title('Silhouette Score por K')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax.set_xticks(range(5, 31, 5))

# Grafico 2: Inertia (Elbow) comparativo
ax = axes[0, 1]
for exp, color in [(exp_a, '#FF5722'), (exp_b, '#2196F3'), (exp_sp, '#4CAF50')]:
    df_r = exp['results_df']
    ax.plot(df_r['k'], df_r['inertia'], '-', color=color,
            label=exp['label'], linewidth=2)
ax.set_xlabel('Numero de Clusters (k)')
ax.set_ylabel('Inertia (SSE)')
ax.set_title('Elbow Method - Inertia por K')
ax.legend()
ax.grid(alpha=0.3)
ax.set_xticks(range(5, 31, 5))

# Grafico 3: PCA - Todos os dados
ax = axes[1, 0]
scatter = ax.scatter(exp_a['coords'][:, 0], exp_a['coords'][:, 1],
                     c=exp_a['labels'], cmap='tab20', s=3, alpha=0.4)
ax.set_xlabel(f'PC1 ({exp_a["pca_explained_var"]*100:.1f}% var expl.)')
ax.set_ylabel('PC2')
ax.set_title(f"Todos: K={exp_a['k_optimo']}, Sil={exp_a['silhouette_otimo']:.3f}")
plt.colorbar(scatter, ax=ax, label='Cluster')

# Grafico 4: PCA - On-Demand vs Spot separados
ax = axes[1, 1]

# PCA no dataset unificado mas colorido por tipo
X_all = df_all[CLUSTER_FEATURES].fillna(0).values
X_all_scaled = StandardScaler().fit_transform(X_all)

# Re-rodar PCA no dataset completo
pca_all = PCA(n_components=2, random_state=42)
coords_all = pca_all.fit_transform(X_all_scaled)
var_expl = float(sum(pca_all.explained_variance_ratio_))

colors_map = {'on_demand': '#2196F3', 'spot': '#FF9800'}
for ptype, color in [('on_demand', '#2196F3'), ('spot', '#FF9800')]:
    mask = df_all['price_type'].values == ptype
    ax.scatter(coords_all[mask, 0], coords_all[mask, 1],
               c=color, label=ptype, s=3, alpha=0.3)

ax.set_xlabel(f'PC1 ({var_expl*100:.1f}% var expl.)')
ax.set_ylabel('PC2')
ax.set_title('PCA: On-Demand (azul) vs Spot (laranja) - K=25')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(r'c:\Users\Pichau\TCC\notebooks\images\experimento_04_clustering_comparativo.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Figura salva: experimento_04_clustering_comparativo.png")

# ============================================================
# GRAFICO 2: Distribuicao de clusters por tipo
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Experimento 04: Distribuicao de Clusters por Populacao',
             fontsize=13, fontweight='bold')

for idx, (exp, title) in enumerate([
    (exp_a, f'Todos (k={exp_a["k_optimo"]})'),
    (exp_b, f'On-Demand (k={exp_b["k_optimo"]})'),
    (exp_sp, f'Spot (k={exp_sp["k_optimo"]})'),
]):
    ax = axes[idx]
    cluster_counts = pd.Series(exp['labels']).value_counts().sort_index()
    ax.bar(cluster_counts.index, cluster_counts.values, color='steelblue', alpha=0.8, edgecolor='white')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Numero de instancias')
    ax.set_title(f'{title}\nSilhouette: {exp["silhouette_otimo"]:.4f}')
    ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(r'c:\Users\Pichau\TCC\notebooks\images\experimento_04_clustering_distribuicao.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Figura salva: experimento_04_clustering_distribuicao.png")

# ============================================================
# TABELA COMPARATIVA FINAL
# ============================================================
print()
print("=" * 65)
print("COMPARATIVO DE CLUSTERING")
print("=" * 65)
print(f"{'Dataset':<22} {'N':>6} {'K':>4} {'Silhouette':>12} {'Inertia':>14} {'Calinski-H':>12}")
print("-" * 65)
for exp in [exp_a, exp_b, exp_sp]:
    print(f"{exp['label']:<22} {exp['n']:>6} {exp['k_optimo']:>4} "
          f"{exp['silhouette_otimo']:>12.4f} {exp['inertia_otima']:>14.2f} "
          f"{exp['calinski_otimo']:>12.2f}")
print()
print("[OK] Experimento 04 completo.")

import pickle
with open(r'c:\Users\Pichau\TCC\notebooks\experimento_04_results.pkl', 'wb') as f:
    pickle.dump({'exp_a': exp_a, 'exp_b': exp_b, 'exp_sp': exp_sp}, f)
print("[OK] Resultados salvos em experimento_04_results.pkl")
