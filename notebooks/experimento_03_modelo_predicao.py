"""
Experimento 03: Modelo de Predição de Preço
============================================
Este script treinna e valida o modelo de predição de preço
de duas formas:
  A) Todos os dados (On-Demand + Spot) [MODO ANTIGO]
  B) Apenas On-Demand                                 [MODO RECOMENDADO]

Validacao: 5-Fold Cross-Validation
Metricas:  R2, MAE, RMSE (em escala logarítmica)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ============================================================
# FEATURES (exatamente como no price_model.py)
# ============================================================
NUMERIC_COLS  = ["vcpus", "ram_gb", "ram_per_vcpu", "gpu_count"]
CATEGORICAL_COLS = ["provider", "region", "os", "category"]

# ============================================================
# FUNCAO: Cross-Validation
# ============================================================
def cross_validate(df_in, n_folds=5, label="Experimento"):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    y_all = np.log1p(df_in["price_per_hour_usd"].values)

    r2_scores, mae_scores, rmse_scores = [], [], []

    for fold, (train_idx, val_idx) in enumerate(kf.split(df_in)):
        train_df, val_df = df_in.iloc[train_idx], df_in.iloc[val_idx]
        y_train, y_val   = y_all[train_idx], y_all[val_idx]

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

        # Ensemble: GB + RF (XGBoost importado se disponivel)
        try:
            from xgboost import XGBRegressor
            xgb_model = XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1, verbosity=0
            )
            xgb_model.fit(X_train, y_train)
            has_xgb = True
        except ImportError:
            has_xgb = False

        gb = GradientBoostingRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.08,
            subsample=0.8, random_state=42
        )
        gb.fit(X_train, y_train)

        rf = RandomForestRegressor(
            n_estimators=150, max_depth=6, min_samples_split=5,
            random_state=42, n_jobs=-1
        )
        rf.fit(X_train, y_train)

        if has_xgb:
            y_pred = (gb.predict(X_val) + rf.predict(X_val) + xgb_model.predict(X_val)) / 3
        else:
            y_pred = (gb.predict(X_val) + rf.predict(X_val)) / 2

        r2_scores.append(r2_score(y_val, y_pred))
        mae_scores.append(mean_absolute_error(y_val, y_pred))
        rmse_scores.append(np.sqrt(mean_squared_error(y_val, y_pred)))

    return {
        "label": label,
        "n": len(df_in),
        "r2_mean": np.mean(r2_scores),
        "r2_std":  np.std(r2_scores),
        "mae_mean": np.mean(mae_scores),
        "rmse_mean": np.mean(rmse_scores),
        "r2_per_fold": r2_scores,
        "mae_per_fold": mae_scores,
        "rmse_per_fold": rmse_scores,
        "has_xgb": has_xgb,
    }


# ============================================================
# CARREGAR DADOS
# ============================================================
df_all  = pd.read_csv(r'c:\Users\Pichau\TCC\data\cloud_instances_training_data.csv', low_memory=False)
df_od   = df_all[df_all['price_type'] == 'on_demand'].copy()
df_sp   = df_all[df_all['price_type'] == 'spot'].copy()

print("=" * 65)
print("EXPERIMENTO 03: MODELO DE PREDICAO DE PRECO")
print("=" * 65)
print()

# ============================================================
# EXPERIEMENTO A: Todos os dados (Misturados)
# ============================================================
print("[A] Treinando com TODOS os dados (On-Demand + Spot)...")
exp_a = cross_validate(df_all, label="Todos (OD+Spot)")
print(f"    R2  = {exp_a['r2_mean']:.4f} (+/- {exp_a['r2_std']:.4f})")
print(f"    MAE = {exp_a['mae_mean']:.4f}")
print(f"    RMSE= {exp_a['rmse_mean']:.4f}")
print(f"    XGBoost disponivel: {exp_a['has_xgb']}")
print()

# ============================================================
# EXPERIEMENTO B: Apenas On-Demand
# ============================================================
print("[B] Treinando com APENAS On-Demand...")
exp_b = cross_validate(df_od, label="Apenas On-Demand")
print(f"    R2  = {exp_b['r2_mean']:.4f} (+/- {exp_b['r2_std']:.4f})")
print(f"    MAE = {exp_b['mae_mean']:.4f}")
print(f"    RMSE= {exp_b['rmse_mean']:.4f}")
print(f"    XGBoost disponivel: {exp_b['has_xgb']}")
print()

# ============================================================
# TABELA COMPARATIVA
# ============================================================
print("=" * 65)
print("COMPARATIVO")
print("=" * 65)
print(f"{'Experimento':<25} {'N':>6} {'R2 Mean':>10} {'R2 Std':>10} {'MAE':>10} {'RMSE':>10}")
print("-" * 65)
for exp in [exp_a, exp_b]:
    print(f"{exp['label']:<25} {exp['n']:>6} {exp['r2_mean']:>10.4f} {exp['r2_std']:>10.4f} "
          f"{exp['mae_mean']:>10.4f} {exp['rmse_mean']:>10.4f}")

diff_r2 = exp_b['r2_mean'] - exp_a['r2_mean']
print("-" * 65)
print(f"  Delta R2 (B - A): {diff_r2:+.4f}  ({'Melhorou' if diff_r2 > 0 else 'Piorou'})")
print()

# ============================================================
# GRAFICO: Comparativo de Fold a Fold
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Experimento 03: Validacao Cruzada - Modelo de Predicao de Preco',
             fontsize=13, fontweight='bold')

# 3a. R2 por fold
ax = axes[0]
folds = range(1, 6)
ax.plot(folds, exp_a['r2_per_fold'], 'o-', color='#FF5722', label=f'Todos (n={exp_a["n"]})', linewidth=2, markersize=7)
ax.plot(folds, exp_b['r2_per_fold'], 'o-', color='#2196F3', label=f'So On-Demand (n={exp_b["n"]})', linewidth=2, markersize=7)
ax.axhline(y=exp_a['r2_mean'], color='#FF5722', linestyle='--', alpha=0.5, linewidth=1.5)
ax.axhline(y=exp_b['r2_mean'], color='#2196F3', linestyle='--', alpha=0.5, linewidth=1.5)
ax.set_xlabel('Fold')
ax.set_ylabel('R2 Score')
ax.set_title('R2 por Fold (validacao cruzada 5-fold)')
ax.legend()
ax.set_xticks(folds)
ax.set_ylim(0.5, 1.0)
ax.grid(alpha=0.3)

# 3b. Barras comparativas de metrica
ax = axes[1]
metrics_labels = ['R2', 'MAE', 'RMSE']
x = np.arange(len(metrics_labels))
width = 0.35

vals_a = [exp_a['r2_mean'], exp_a['mae_mean'], exp_a['rmse_mean']]
vals_b = [exp_b['r2_mean'], exp_b['mae_mean'], exp_b['rmse_mean']]

# Normalizar para visualizacao (todas na mesma escala 0-1)
max_vals = [max(vals_a[i], vals_b[i]) for i in range(3)]
vals_a_norm = [v/max_vals[i] for i, v in enumerate(vals_a)]
vals_b_norm = [v/max_vals[i] for i, v in enumerate(vals_b)]

bars1 = ax.bar(x - width/2, vals_a_norm, width, label=f'Todos ({exp_a["n"]})', color='#FF5722', alpha=0.8)
bars2 = ax.bar(x + width/2, vals_b_norm, width, label=f'So On-Demand ({exp_b["n"]})', color='#2196F3', alpha=0.8)

# Colocar valores reais em cima das barras
for bar, val, norm in zip(bars1, vals_a, vals_a_norm):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.3f}', ha='center', va='bottom', fontsize=8, color='#FF5722')
for bar, val, norm in zip(bars2, vals_b, vals_b_norm):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.3f}', ha='center', va='bottom', fontsize=8, color='#2196F3')

ax.set_ylabel('Valor normalizado')
ax.set_title('Metricas (valores reais encima das barras)')
ax.set_xticks(x)
ax.set_xticklabels(['R2\n(maior=melhor)', 'MAE\n(menor=melhor)', 'RMSE\n(menor=melhor)'])
ax.legend()
ax.set_ylim(0, 1.15)
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(r'c:\Users\Pichau\TCC\notebooks\images\experimento_03_modelo_preco_cv.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Figura salva: experimento_03_modelo_preco_cv.png")

# ============================================================
# GRAFICO: Distribution of value_ratio (On-Demand only)
# ============================================================
# Treina modelo final em todos os dados On-Demand para ver distribuicao
print()
print("[C] Calculando value_ratio com modelo treinado em On-Demand...")

scaler = StandardScaler()
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_full = np.hstack([
    scaler.fit_transform(df_od[NUMERIC_COLS].fillna(0).values),
    encoder.fit_transform(df_od[CATEGORICAL_COLS].fillna("unknown").values),
])
y_full = np.log1p(df_od["price_per_hour_usd"].values)

gb_final = GradientBoostingRegressor(
    n_estimators=300, max_depth=6, learning_rate=0.08,
    subsample=0.8, random_state=42
)
gb_final.fit(X_full, y_full)
y_pred_log = gb_final.predict(X_full)
y_pred_price = np.expm1(y_pred_log)
y_actual_price = df_od["price_per_hour_usd"].values
value_ratios = np.where(y_actual_price > 0, y_pred_price / y_actual_price, 1.0)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Experimento 03: Value Ratio - On-Demand (Modelo Final)',
             fontsize=13, fontweight='bold')

ax = axes[0]
ax.hist(value_ratios, bins=60, alpha=0.8, color='#2196F3', edgecolor='white')
ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Ponto de equilibrio (ratio=1)')
ax.axvline(x=value_ratios.mean(), color='orange', linestyle='-', linewidth=2,
           label=f'Media: {value_ratios.mean():.3f}')
ax.set_xlabel('Value Ratio (previsto / real)')
ax.set_ylabel('Frequencia')
ax.set_title('Distribuicao do Value Ratio (On-Demand)')
ax.legend()
ax.grid(alpha=0.3)

# Distribuicao por provider
ax = axes[1]
for provider, color in [('AWS', '#FF9800'), ('Azure', '#2196F3'), ('GCP', '#4CAF50')]:
    sub = value_ratios[df_od['provider'].values == provider]
    if len(sub) > 0:
        ax.hist(sub, bins=40, alpha=0.5, label=f'{provider} (n={len(sub)})', color=color, density=True)
ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Equilibrio')
ax.set_xlabel('Value Ratio')
ax.set_ylabel('Densidade')
ax.set_title('Value Ratio por Provedor')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(r'c:\Users\Pichau\TCC\notebooks\images\experimento_03_value_ratio.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] Figura salva: experimento_03_value_ratio.png")

# Estatisticas do value_ratio
print()
print("=" * 65)
print("VALUE RATIO (On-Demand) - ESTATISTICAS")
print("=" * 65)
for threshold, label in [(1.3, 'Excelente valor'), (1.1, 'Bom valor'),
                          (0.9, 'Preco justo'), (0.0, 'Caro')]:
    if threshold == 0:
        count = (value_ratios < 0.9).sum()
    else:
        count = (value_ratios >= threshold).sum()
    pct = count / len(value_ratios) * 100
    print(f"  {label:<20}: {count:>6} ({pct:.1f}%)")

print()
print("[OK] Experimento 03 completo.")
print()

# Exportar resultados para consulta
results_exp3 = {
    "exp_a": exp_a,
    "exp_b": exp_b,
    "diff_r2": diff_r2,
    "value_ratios_stats": {
        "mean": float(value_ratios.mean()),
        "median": float(np.median(value_ratios)),
        "std": float(value_ratios.std()),
        "min": float(value_ratios.min()),
        "max": float(value_ratios.max()),
    }
}
import pickle
with open(r'c:\Users\Pichau\TCC\notebooks\experimento_03_results.pkl', 'wb') as f:
    pickle.dump(results_exp3, f)
print("[OK] Resultados salvos em experimento_03_results.pkl")
