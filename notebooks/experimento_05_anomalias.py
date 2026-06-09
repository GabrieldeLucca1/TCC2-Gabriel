"""
Experimento 05: Deteccao de Anomalias
======================================
Isolamento de 3 cenários:
  A) Isolation Forest treinado em TODOS os dados
  B) Isolation Forest treinado apenas em On-Demand
  C) Isolation Forest treinado apenas em Spot

A interpretacao correta:
  - IF treinado em On-Demand -> identifica anomalias dentro do mercado regular
  - IF treinado em Spot     -> identifica anomalias dentro do mercado Spot
  - is_deal combina anomalia + value_ratio (no cenario A, misturado)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ANOMALY_FEATURES = [
    "vcpus", "ram_gb", "price_per_hour_usd",
    "cost_per_vcpu_hour", "cost_per_gb_ram_hour",
    "ram_per_vcpu", "price_per_vcpu", "price_per_ram_gb",
]

def run_anomaly_experiment(df_in, label, contamination=0.05):
    """Roda IF + LOF e retorna metricas."""
    X = df_in[ANOMALY_FEATURES].fillna(0).values

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X)
    iso_scores = iso.decision_function(X)
    iso_pred = iso.predict(X)
    is_anomaly = iso_pred == -1

    # LOF
    try:
        lof = LocalOutlierFactor(
            n_neighbors=20,
            contamination=contamination,
            novelty=False,
        )
        lof_pred = lof.fit_predict(X)
        lof_scores = lof.negative_outlier_factor_
        lof_anomaly = lof_pred == -1
        use_lof = True
    except Exception:
        use_lof = False
        lof_scores = np.zeros(len(X))
        lof_anomaly = np.zeros(len(X), dtype=bool)

    # Intersection de IF + LOF
    both_anomaly = is_anomaly & lof_anomaly

    return {
        'label': label,
        'n': len(df_in),
        'iso_anomalies': int(is_anomaly.sum()),
        'lof_anomalies': int(lof_anomaly.sum()) if use_lof else 0,
        'both_anomalies': int(both_anomaly.sum()),
        'iso_score_mean': float(iso_scores.mean()),
        'iso_score_std': float(iso_scores.std()),
        'iso_scores': iso_scores,
        'is_anomaly': is_anomaly,
        'lof_scores': lof_scores if use_lof else None,
        'use_lof': use_lof,
    }


# ============================================================
# CARREGAR DADOS
# ============================================================
df_all = pd.read_csv(r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv', low_memory=False)
df_od  = df_all[df_all['price_type'] == 'on_demand'].copy()
df_sp  = df_all[df_all['price_type'] == 'spot'].copy()

print("=" * 65)
print("EXPERIMENTO 05: DETECCAO DE ANOMALIAS")
print("=" * 65)
print()

# ============================================================
# Treinar modelo de preco (value_ratio) em On-Demand para usar
# ============================================================
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import numpy as np

NUMERIC_COLS  = ["vcpus", "ram_gb", "ram_per_vcpu", "gpu_count"]
CATEGORICAL_COLS = ["provider", "region", "os", "category"]

kf = KFold(n_splits=5, shuffle=True, random_state=42)
y_all = np.log1p(df_od["price_per_hour_usd"].values)
r2_scores = []

for train_idx, val_idx in kf.split(df_od):
    train_df, val_df = df_od.iloc[train_idx], df_od.iloc[val_idx]
    y_train, y_val = y_all[train_idx], y_all[val_idx]

    scaler = StandardScaler()
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_train = np.hstack([
        scaler.fit_transform(train_df[NUMERIC_COLS].fillna(0).values),
        encoder.fit_transform(train_df[CATEGORICAL_COLS].fillna("unknown").values),
    ])
    X_val = np.hstack([
        scaler.transform(val_df[NUMERIC_COLS].fillna(0).values),
        encoder.transform(val_df[CATEGORICAL_COLS].fillna("unknown").values),
    ])

    gb = GradientBoostingRegressor(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8, random_state=42)
    gb.fit(X_train, y_train)
    r2_scores.append(r2_score(y_val, gb.predict(X_val)))

r2_cv = np.mean(r2_scores)
print(f"Modelo de preco (On-Demand) R2 CV: {r2_cv:.4f}")
print()

# Treinar preco final em todos os On-Demand
scaler_full = StandardScaler()
encoder_full = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_full = np.hstack([
    scaler_full.fit_transform(df_od[NUMERIC_COLS].fillna(0).values),
    encoder_full.fit_transform(df_od[CATEGORICAL_COLS].fillna("unknown").values),
])
y_full = np.log1p(df_od["price_per_hour_usd"].values)
gb_full = GradientBoostingRegressor(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8, random_state=42)
gb_full.fit(X_full, y_full)
y_pred_log = gb_full.predict(X_full)
y_pred_price = np.expm1(y_pred_log)
value_ratios_od = np.where(df_od["price_per_hour_usd"].values > 0,
                           y_pred_price / df_od["price_per_hour_usd"].values, 1.0)

# ============================================================
# EXPERIMENTOS DE ANOMALIA
# ============================================================
print("[A] IF + LOF com TODOS os dados (misturado)...")
exp_a = run_anomaly_experiment(df_all, "Todos (OD+Spot)")
print(f"    Anomalias IF:  {exp_a['iso_anomalies']} ({exp_a['iso_anomalies']/exp_a['n']*100:.1f}%)")
if exp_a['use_lof']:
    print(f"    Anomalias LOF: {exp_a['lof_anomalies']} ({exp_a['lof_anomalies']/exp_a['n']*100:.1f}%)")
    print(f"    Ambas:         {exp_a['both_anomalies']}")
print()

print("[B] IF + LOF com APENAS On-Demand...")
exp_b = run_anomaly_experiment(df_od, "Apenas On-Demand")
print(f"    Anomalias IF:  {exp_b['iso_anomalies']} ({exp_b['iso_anomalies']/exp_b['n']*100:.1f}%)")
if exp_b['use_lof']:
    print(f"    Anomalias LOF: {exp_b['lof_anomalies']} ({exp_b['lof_anomalies']/exp_b['n']*100:.1f}%)")
    print(f"    Ambas:         {exp_b['both_anomalies']}")
print()

print("[C] IF + LOF com APENAS Spot...")
exp_sp = run_anomaly_experiment(df_sp, "Apenas Spot")
print(f"    Anomalias IF:  {exp_sp['iso_anomalies']} ({exp_sp['iso_anomalies']/exp_sp['n']*100:.1f}%)")
if exp_sp['use_lof']:
    print(f"    Anomalias LOF: {exp_sp['lof_anomalies']} ({exp_sp['lof_anomalies']/exp_sp['n']*100:.1f}%)")
    print(f"    Ambas:         {exp_sp['both_anomalies']}")
print()

# ============================================================
# is_deal: Anomalia + value_ratio alto
# ============================================================
print("=" * 65)
print("IS_DEAL: COMBINACAO DE ANOMALIA + VALUE_RATIO")
print("=" * 65)

# Experimento A: is_deal no dataset misturado
iso_pred_a = exp_a['is_anomaly']
vr_all = np.where(df_all['price_per_hour_usd'].values > 0,
                  np.nanmean([value_ratios_od.mean()]) * np.ones(len(df_all)), 1.0)
# Para A, calcular value_ratio individualmente
X_all_sc = StandardScaler().fit_transform(df_all[ANOMALY_FEATURES].fillna(0).values)
iso_a_scores = IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1)
iso_a_scores.fit(X_all_sc)
iso_a_dec = iso_a_scores.decision_function(X_all_sc)

# Para mostrar corretamente, calcular ratio usando modelo OD
# (preco previsto / preco real)
y_pred_all = []
for i in range(len(df_all)):
    row = df_all.iloc[[i]]
    try:
        X_row = np.hstack([
            scaler_full.transform(row[NUMERIC_COLS].fillna(0).values),
            encoder_full.transform(row[CATEGORICAL_COLS].fillna("unknown").values),
        ])
        pred = float(np.expm1(gb_full.predict(X_row)))
    except:
        pred = row['price_per_hour_usd'].values[0]
    y_pred_all.append(pred)
y_pred_all = np.array(y_pred_all)
vr_all_real = np.where(df_all['price_per_hour_usd'].values > 0,
                        y_pred_all / df_all['price_per_hour_usd'].values, 1.0)

# is_deal: anomalia E ratio > 1.1
is_deal_a = iso_pred_a & (vr_all_real > 1.1)
is_deal_b = exp_b['is_anomaly'] & (value_ratios_od > 1.1)
is_deal_sp = exp_sp['is_anomaly']  # Spot nao tem ratio ainda

print(f"[A] is_deal (todos):       {is_deal_a.sum()} ({is_deal_a.sum()/len(df_all)*100:.1f}%)")
print(f"    - Anomalias:            {iso_pred_a.sum()}")
print(f"    - Com ratio > 1.1:      {(vr_all_real > 1.1).sum()}")
print(f"    - Intersecao:           {is_deal_a.sum()}")
print()
print(f"[B] is_deal (On-Demand):    {is_deal_b.sum()} ({is_deal_b.sum()/len(df_od)*100:.1f}%)")
print(f"    - Anomalias:            {exp_b['iso_anomalies']}")
print(f"    - Com ratio > 1.1:      {(value_ratios_od > 1.1).sum()}")
print(f"    - Intersecao:           {is_deal_b.sum()}")
print()

# ============================================================
# GRAFICO: Distribuicao de scores de anomalia
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Experimento 05: Deteccao de Anomalias - Comparativo',
             fontsize=13, fontweight='bold')

# Score distributions
ax = axes[0, 0]
ax.hist(exp_a['iso_scores'], bins=60, alpha=0.6, label=f'Todos (n={exp_a["n"]})', color='#FF5722', density=True)
ax.hist(exp_b['iso_scores'], bins=60, alpha=0.6, label=f'On-Demand (n={exp_b["n"]})', color='#2196F3', density=True)
ax.hist(exp_sp['iso_scores'], bins=60, alpha=0.6, label=f'Spot (n={exp_sp["n"]})', color='#4CAF50', density=True)
ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Limiar (score=0)')
ax.set_xlabel('Anomaly Score (decision function)')
ax.set_ylabel('Densidade')
ax.set_title('Distribuicao de Scores - Isolation Forest')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Boxplot de scores
ax = axes[0, 1]
data = [exp_a['iso_scores'], exp_b['iso_scores'], exp_sp['iso_scores']]
bp = ax.boxplot(data, labels=['Todos', 'On-Demand', 'Spot'], patch_artist=True)
bp['boxes'][0].set_facecolor('#FF5722')
bp['boxes'][1].set_facecolor('#2196F3')
bp['boxes'][2].set_facecolor('#4CAF50')
ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
ax.set_ylabel('Anomaly Score')
ax.set_title('Boxplot - Scores de Anomalia')
ax.grid(alpha=0.3, axis='y')

# Value Ratio vs Anomaly Score (On-Demand)
ax = axes[1, 0]
mask_normal = ~exp_b['is_anomaly']
mask_anomaly = exp_b['is_anomaly']
ax.scatter(value_ratios_od[mask_normal], exp_b['iso_scores'][mask_normal],
           s=5, alpha=0.2, c='#2196F3', label='Normal')
ax.scatter(value_ratios_od[mask_anomaly], exp_b['iso_scores'][mask_anomaly],
           s=15, alpha=0.7, c='red', label='Anomalia')
ax.axvline(x=1.1, color='orange', linestyle='--', linewidth=1.5, label='Ratio=1.1')
ax.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax.set_xlabel('Value Ratio (On-Demand)')
ax.set_ylabel('Anomaly Score')
ax.set_title(f'On-Demand: Value Ratio vs Anomaly Score\nAnomalias: {exp_b["iso_anomalies"]} | is_deal: {is_deal_b.sum()}')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Comparativo de counts
ax = axes[1, 1]
labels_exp = ['Todos', 'On-Demand', 'Spot']
n_total = [exp_a['n'], exp_b['n'], exp_sp['n']]
n_anomaly = [exp_a['iso_anomalies'], exp_b['iso_anomalies'], exp_sp['iso_anomalies']]
n_deal = [int(is_deal_a.sum()), int(is_deal_b.sum()), int(exp_sp['iso_anomalies'])]

x = np.arange(len(labels_exp))
width = 0.25
bars1 = ax.bar(x - width, [a/b*100 for a, b in zip(n_anomaly, n_total)],
               width, label='Anomalias (%)', color='#FF5722', alpha=0.8)
bars2 = ax.bar(x, [d/b*100 for d, b in zip(n_deal, n_total)],
               width, label='is_deal (%)', color='#4CAF50', alpha=0.8)
bars3 = ax.bar(x + width, [50.0] * 3,
               width, label='Esperado (cont=5%)', color='gray', alpha=0.4)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=8)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=8)

ax.set_ylabel('Percentual do dataset (%)')
ax.set_title('Anomalias e Ofertas Detectadas por Populacao')
ax.set_xticks(x)
ax.set_xticklabels(labels_exp)
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(r'c:\Users\Pichau\TCC\notebooks\images\experimento_05_anomalias.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Figura salva: experimento_05_anomalias.png")

# ============================================================
# TABELA COMPARATIVA FINAL
# ============================================================
print()
print("=" * 65)
print("COMPARATIVO DE ANOMALIAS")
print("=" * 65)
print(f"{'Dataset':<22} {'N':>6} {'IF Anom':>9} {'IF %':>8} {'LOF Anom':>9} {'Both':>8} {'is_deal':>9}")
print("-" * 65)
for exp, deal_count, total in [
    (exp_a, int(is_deal_a.sum()), len(df_all)),
    (exp_b, int(is_deal_b.sum()), len(df_od)),
    (exp_sp, int(exp_sp['iso_anomalies']), len(df_sp)),
]:
    label = exp['label']
    n = exp['n']
    iso_n = exp['iso_anomalies']
    iso_pct = iso_n / n * 100
    lof_n = exp['lof_anomalies'] if exp['use_lof'] else 0
    both_n = exp['both_anomalies']
    print(f"{label:<22} {n:>6} {iso_n:>9} {iso_pct:>7.1f}% {lof_n:>9} {both_n:>8} {deal_count:>9}")
print()
print("[OK] Experimento 05 completo.")

import pickle
with open(r'c:\Users\Pichau\TCC\notebooks\experimento_05_results.pkl', 'wb') as f:
    pickle.dump({
        'exp_a': exp_a, 'exp_b': exp_b, 'exp_sp': exp_sp,
        'is_deal_a': is_deal_a, 'is_deal_b': is_deal_b,
        'value_ratios_od': value_ratios_od,
    }, f)
print("[OK] Resultados salvos em experimento_05_results.pkl")
