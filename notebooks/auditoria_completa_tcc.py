"""
==========================================================================
AUDITORIA CIENTÍFICA COMPLETA DO TCC — Multi-Cloud VM Price Analysis
Pesquisador Sênior em ML, Ciência de Dados e Cloud Computing
==========================================================================
Este script reproduz integralmente os experimentos e audita:
  - Dataset (distribuições, outliers, desequilíbrios)
  - Data leakage (prova matemática)
  - K-Means (K=2..15 com 4 métricas)
  - Modelos de regressão (LR, RF, XGBoost) com seed=42
  - Gap CV vs hold-out (overfitting)
  - Feature importance
  - Consistência interna
==========================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import json
from pathlib import Path

# ── Versões das bibliotecas ──────────────────────────────────────────────
import sklearn
import xgboost as xgb
print(f"sklearn={sklearn.__version__}  xgboost={xgb.__version__}  pandas={pd.__version__}  numpy={np.__version__}")

# ── Paths ────────────────────────────────────────────────────────────────
ROOT = Path(r"C:\Users\Pichau\TCC")
DATA_CSV = ROOT / "data" / "cloud_instances_training_data.csv"
OUTPUT_DIR = ROOT / "notebooks" / "auditoria_output"
OUTPUT_DIR.mkdir(exist_ok=True)

SEED = 42
results = {}   # dict final exportado como JSON

# ============================================================
# 1. CARGA E INSPEÇÃO DO DATASET
# ============================================================
print("\n" + "="*60)
print("FASE 1 — DATASET")
print("="*60)

df_raw = pd.read_csv(DATA_CSV)
print(f"Shape bruto: {df_raw.shape}")
print(f"Colunas: {list(df_raw.columns)}")

# Tipos e nulos
null_counts = df_raw.isnull().sum()
null_pct = (null_counts / len(df_raw) * 100).round(2)
dtype_map = df_raw.dtypes.astype(str)

null_summary = pd.DataFrame({
    "dtype": dtype_map,
    "null_count": null_counts,
    "null_pct": null_pct
}).to_dict()

# Filtra On-Demand
df_od = df_raw[df_raw["price_type"] == "on_demand"].copy()
print(f"\nOn-Demand: {len(df_od)} instâncias")
print(f"Spot:      {len(df_raw) - len(df_od)} instâncias")

# Distribuições críticas
provider_dist = df_od["provider"].value_counts().to_dict()
category_dist = df_od["category"].value_counts().to_dict()
arch_dist = df_od.get("architecture", pd.Series()).value_counts().to_dict()
os_dist = df_od["os"].value_counts().to_dict()
region_dist = df_od["region"].value_counts().nlargest(15).to_dict()

# Duplicatas (por instance_type + provider + region + os)
dup_cols = ["instance_type", "provider", "region", "os"]
n_dup = df_od.duplicated(subset=dup_cols).sum()
print(f"Duplicatas (instance_type×provider×region×os): {n_dup}")

# Outliers preço (IQR e Z-score)
price = df_od["price_per_hour_usd"].dropna()
Q1, Q3 = price.quantile(0.25), price.quantile(0.75)
IQR = Q3 - Q1
n_iqr_outliers = ((price < Q1 - 3*IQR) | (price > Q3 + 3*IQR)).sum()
zscore_outliers = (np.abs((price - price.mean()) / price.std()) > 3).sum()
price_stats = price.describe().round(4).to_dict()
price_stats["skewness"] = float(price.skew().round(4))
price_stats["kurtosis"] = float(price.kurtosis().round(4))
price_stats["n_iqr_outliers_3x"] = int(n_iqr_outliers)
price_stats["n_zscore_outliers_3std"] = int(zscore_outliers)
price_stats["pct_outliers_iqr"] = round(n_iqr_outliers / len(price) * 100, 2)

print(f"\nDistribuição preço: mean={price.mean():.2f}, median={price.median():.2f}, skew={price.skew():.2f}")
print(f"Outliers IQR×3: {n_iqr_outliers} ({price_stats['pct_outliers_iqr']}%)")

# GCP sub-representação
gcp_pct = provider_dist.get("gcp", 0) / len(df_od) * 100
print(f"\nGCP: {gcp_pct:.1f}% das instâncias OD — verificar sub-representação")

results["dataset"] = {
    "shape_raw": df_raw.shape,
    "n_on_demand": len(df_od),
    "n_spot": len(df_raw) - len(df_od),
    "n_duplicates": int(n_dup),
    "provider_dist": provider_dist,
    "category_dist": category_dist,
    "architecture_dist": arch_dist,
    "os_dist": os_dist,
    "price_stats": price_stats,
    "null_pct_by_col": null_pct.to_dict(),
}

# ============================================================
# 2. DATA LEAKAGE — PROVA MATEMÁTICA
# ============================================================
print("\n" + "="*60)
print("FASE 2 — DATA LEAKAGE")
print("="*60)

# Features suspeitas derivadas diretamente de price_per_hour_usd
leakage_candidates = ["cost_per_vcpu_hour", "cost_per_gb_ram_hour", "price_per_vcpu", "price_per_ram_gb"]

leakage_results = {}
for col in leakage_candidates:
    if col not in df_od.columns:
        leakage_results[col] = {"present": False}
        continue

    mask = df_od[col].notna() & df_od["price_per_hour_usd"].notna()
    sub = df_od[mask].copy()

    # Calcula correlação com target
    corr_pearson = sub[col].corr(sub["price_per_hour_usd"])
    corr_log = np.log1p(sub[col]).corr(np.log1p(sub["price_per_hour_usd"]))

    # Prova: recalcula cost_per_vcpu_hour do zero e compara
    if col == "cost_per_vcpu_hour":
        recalc = sub["price_per_hour_usd"] / sub["vcpus"]
        mae_recalc = (sub[col] - recalc).abs().mean()
        leakage_results[col] = {
            "present": True,
            "formula": "price_per_hour_usd / vcpus",
            "corr_with_target_pearson": round(float(corr_pearson), 6),
            "corr_log_log": round(float(corr_log), 6),
            "reconstruction_mae": round(float(mae_recalc), 8),
            "is_deterministic_function_of_target": mae_recalc < 1e-6,
        }
    elif col == "cost_per_gb_ram_hour":
        recalc = sub["price_per_hour_usd"] / sub["ram_gb"]
        mae_recalc = (sub[col] - recalc).abs().mean()
        leakage_results[col] = {
            "present": True,
            "formula": "price_per_hour_usd / ram_gb",
            "corr_with_target_pearson": round(float(corr_pearson), 6),
            "corr_log_log": round(float(corr_log), 6),
            "reconstruction_mae": round(float(mae_recalc), 8),
            "is_deterministic_function_of_target": mae_recalc < 1e-6,
        }
    elif col == "price_per_vcpu":
        recalc = sub["price_per_hour_usd"] / sub["vcpus"]
        mae_recalc = (sub[col] - recalc).abs().mean()
        leakage_results[col] = {
            "present": True,
            "formula": "price_per_hour_usd / vcpus (alias de cost_per_vcpu_hour)",
            "corr_with_target_pearson": round(float(corr_pearson), 6),
            "reconstruction_mae": round(float(mae_recalc), 8),
            "is_deterministic_function_of_target": mae_recalc < 1e-6,
        }
    elif col == "price_per_ram_gb":
        recalc = sub["price_per_hour_usd"] / sub["ram_gb"]
        mae_recalc = (sub[col] - recalc).abs().mean()
        leakage_results[col] = {
            "present": True,
            "formula": "price_per_hour_usd / ram_gb (alias de cost_per_gb_ram_hour)",
            "corr_with_target_pearson": round(float(corr_pearson), 6),
            "reconstruction_mae": round(float(mae_recalc), 8),
            "is_deterministic_function_of_target": mae_recalc < 1e-6,
        }
    print(f"  {col}: corr={corr_pearson:.4f}, deterministic={leakage_results[col].get('is_deterministic_function_of_target')}")

results["data_leakage"] = leakage_results

# ============================================================
# 3. PRÉ-PROCESSAMENTO PADRÃO (ANTI-LEAKAGE)
# ============================================================
print("\n" + "="*60)
print("FASE 3 — PRÉ-PROCESSAMENTO E REPRODUÇÃO")
print("="*60)

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Features canônicas (anti-leakage, conforme fase1_ml_pipeline.py)
NUM_FEATURES = ["vcpus", "ram_gb", "gpu_count", "ram_per_vcpu"]
CAT_FEATURES = ["provider", "region", "os", "category"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "price_per_hour_usd"

# Filtra e preenche NAs
df_model = df_od[ALL_FEATURES + [TARGET]].dropna(subset=[TARGET])
# Preenche numericas com 0
for c in NUM_FEATURES:
    df_model[c] = pd.to_numeric(df_model[c], errors="coerce").fillna(0)

# Label encoding das categóricas
df_enc = df_model.copy()
encoders = {}
for c in CAT_FEATURES:
    le = LabelEncoder()
    df_enc[c] = le.fit_transform(df_enc[c].astype(str))
    encoders[c] = le

print(f"Dataset para modelagem: {df_enc.shape}")
print(f"Features: {ALL_FEATURES}")
print(f"Target range: {df_model[TARGET].min():.4f} – {df_model[TARGET].max():.4f}")

X = df_enc[ALL_FEATURES].values
y_raw = df_enc[TARGET].values
y_log = np.log1p(y_raw)

# ── Split 80/20 com seed=42 ──────────────────────────────────────────────
X_train, X_test, y_train_log, y_test_log, y_train_raw, y_test_raw = train_test_split(
    X, y_log, y_raw, test_size=0.2, random_state=SEED
)
print(f"Treino: {X_train.shape[0]}  Teste: {X_test.shape[0]}")

results["preprocessing"] = {
    "n_samples": int(len(df_enc)),
    "n_train": int(X_train.shape[0]),
    "n_test": int(X_test.shape[0]),
    "features": ALL_FEATURES,
    "target": TARGET,
    "target_log_transform": "log1p",
    "seed": SEED,
    "split": "80/20",
}

# ============================================================
# 4. REGRESSÃO — LR, RF, XGB (REPRODUÇÃO COMPLETA)
# ============================================================
print("\n" + "="*60)
print("FASE 4 — REGRESSÃO")
print("="*60)

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

model_specs = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1),
    "XGBoost": xgb.XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1, verbosity=0
    ),
}

model_results = {}
for name, model in model_specs.items():
    print(f"\n  Treinando {name}...")

    # CV no treino (escala log)
    cv_scores = cross_val_score(model, X_train, y_train_log, cv=kf, scoring="r2", n_jobs=-1)
    cv_r2_mean = float(cv_scores.mean().round(6))
    cv_r2_std = float(cv_scores.std().round(6))

    # Treino completo
    model.fit(X_train, y_train_log)

    # Predição escala log
    y_pred_train_log = model.predict(X_train)
    y_pred_test_log = model.predict(X_test)

    # Inverte para USD
    y_pred_train_usd = np.expm1(y_pred_train_log)
    y_pred_test_usd = np.expm1(y_pred_test_log)

    # Métricas treino (USD)
    mae_train = float(mean_absolute_error(y_train_raw, y_pred_train_usd))
    rmse_train = float(np.sqrt(mean_squared_error(y_train_raw, y_pred_train_usd)))
    r2_train = float(r2_score(y_train_raw, y_pred_train_usd))

    # Métricas teste (USD)
    mae_test = float(mean_absolute_error(y_test_raw, y_pred_test_usd))
    rmse_test = float(np.sqrt(mean_squared_error(y_test_raw, y_pred_test_usd)))
    r2_test = float(r2_score(y_test_raw, y_pred_test_usd))

    # Métricas escala LOG
    r2_train_log = float(r2_score(y_train_log, y_pred_train_log))
    r2_test_log = float(r2_score(y_test_log, y_pred_test_log))
    mae_test_log = float(mean_absolute_error(y_test_log, y_pred_test_log))

    # Gap overfitting
    gap_cv_vs_test = round(cv_r2_mean - r2_test_log, 4)

    model_results[name] = {
        "cv_r2_mean": round(cv_r2_mean, 4),
        "cv_r2_std": round(cv_r2_std, 4),
        "cv_r2_folds": [round(float(s), 4) for s in cv_scores],
        "r2_train_log": round(r2_train_log, 4),
        "r2_test_log": round(r2_test_log, 4),
        "r2_train_usd": round(r2_train, 4),
        "r2_test_usd": round(r2_test, 4),
        "mae_test_usd": round(mae_test, 4),
        "rmse_test_usd": round(rmse_test, 4),
        "mae_test_log": round(mae_test_log, 4),
        "overfitting_gap_cv_vs_test": round(gap_cv_vs_test, 4),
    }
    print(f"    CV R² (log): {cv_r2_mean:.4f} ± {cv_r2_std:.4f}  |  folds={[round(float(s),4) for s in cv_scores]}")
    print(f"    R² train (log): {r2_train_log:.4f}  R² test (log): {r2_test_log:.4f}")
    print(f"    R² train (USD): {r2_train:.4f}  R² test (USD): {r2_test:.4f}")
    print(f"    MAE test (USD): {mae_test:.4f}  RMSE test (USD): {rmse_test:.4f}")
    print(f"    Overfitting gap (CV-test log): {gap_cv_vs_test:.4f}")

results["regression"] = model_results

# ── Feature importance XGBoost ──────────────────────────────────────────
xgb_model = model_specs["XGBoost"]
if hasattr(xgb_model, "feature_importances_"):
    importances = dict(zip(ALL_FEATURES, xgb_model.feature_importances_.tolist()))
    results["xgb_feature_importance"] = importances
    print(f"\n  XGBoost feature importance: {importances}")

# ── Análise por provedor ────────────────────────────────────────────────
xgb_trained = model_specs["XGBoost"]
df_test = df_enc.iloc[X_test.shape[0] * -1:].copy()   # aproximação — refaz no split correto

# Refaz split com índices
idx_train, idx_test = train_test_split(
    np.arange(len(df_enc)), test_size=0.2, random_state=SEED
)
df_test_proper = df_enc.iloc[idx_test].copy()
df_test_proper["y_true_raw"] = y_test_raw
df_test_proper["y_pred_usd"] = np.expm1(xgb_trained.predict(X_test))

provider_r2 = {}
for prov_code in df_test_proper["provider"].unique():
    sub = df_test_proper[df_test_proper["provider"] == prov_code]
    if len(sub) > 10:
        r2_prov = r2_score(sub["y_true_raw"], sub["y_pred_usd"])
        provider_r2[str(encoders["provider"].inverse_transform([prov_code])[0])] = round(r2_prov, 4)
results["xgb_r2_by_provider"] = provider_r2
print(f"\n  R² por provedor (XGBoost, USD): {provider_r2}")

# ============================================================
# 5. K-MEANS AUDITORIA (K=2..15, 4 métricas)
# ============================================================
print("\n" + "="*60)
print("FASE 5 — K-MEANS AUDITORIA")
print("="*60)

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Features de clustering (anti-leakage, só técnicas)
CLUSTER_FEATURES = ["vcpus", "ram_gb", "gpu_count", "ram_per_vcpu"]

# Monta dataset de clustering
df_clust = df_od[CLUSTER_FEATURES + ["category"]].dropna()
# One-hot na categoria (igual ao fase1_ml_pipeline)
cat_ohe = pd.get_dummies(df_clust["category"], prefix="cat")
X_clust_raw = pd.concat([df_clust[CLUSTER_FEATURES], cat_ohe], axis=1).values

# Normaliza
scaler = StandardScaler()
X_clust = scaler.fit_transform(X_clust_raw)
print(f"Dataset clustering: {X_clust.shape}")

K_range = range(2, 16)
kmeans_metrics = {}

for k in K_range:
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    labels = km.fit_predict(X_clust)
    sil = float(silhouette_score(X_clust, labels, sample_size=5000, random_state=SEED))
    db = float(davies_bouldin_score(X_clust, labels))
    ch = float(calinski_harabasz_score(X_clust, labels))
    inertia = float(km.inertia_)
    cluster_sizes = pd.Series(labels).value_counts().sort_values(ascending=False)
    dominant_pct = float(cluster_sizes.iloc[0] / len(labels) * 100)

    kmeans_metrics[k] = {
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
        "inertia": round(inertia, 2),
        "dominant_cluster_pct": round(dominant_pct, 2),
        "cluster_sizes": cluster_sizes.tolist(),
    }
    print(f"  K={k:2d}: Silhouette={sil:.4f}  DB={db:.4f}  CH={ch:.1f}  Inertia={inertia:.0f}  Dominant={dominant_pct:.1f}%")

results["kmeans"] = kmeans_metrics

# Melhor K por Silhouette
best_k_sil = max(kmeans_metrics, key=lambda k: kmeans_metrics[k]["silhouette"])
best_k_db  = min(kmeans_metrics, key=lambda k: kmeans_metrics[k]["davies_bouldin"])
print(f"\n  Melhor K por Silhouette: K={best_k_sil}  ({kmeans_metrics[best_k_sil]['silhouette']:.4f})")
print(f"  Melhor K por Davies-Bouldin: K={best_k_db}  ({kmeans_metrics[best_k_db]['davies_bouldin']:.4f})")
results["kmeans_best_k"] = {"silhouette": best_k_sil, "davies_bouldin": best_k_db}

# Perfis para K=8 e K=11 (os dois citados na monografia)
cluster_profiles = {}
for k_target in [best_k_sil, 8, 11]:
    km_t = KMeans(n_clusters=k_target, random_state=SEED, n_init=10)
    labels_t = km_t.fit_predict(X_clust)
    df_clust_temp = df_clust.copy()
    df_clust_temp["cluster"] = labels_t
    profile = df_clust_temp.groupby("cluster")[CLUSTER_FEATURES].mean().round(2)
    size_dist = df_clust_temp["cluster"].value_counts().to_dict()
    cluster_profiles[k_target] = {
        "profile_means": profile.to_dict(),
        "size_dist": {int(k): int(v) for k, v in size_dist.items()},
        "dominant_pct": round(max(size_dist.values()) / len(df_clust_temp) * 100, 2),
    }
print(f"\n  Perfis cluster: K={best_k_sil}, K=8, K=11 calculados")
results["cluster_profiles"] = cluster_profiles

# ============================================================
# 6. ANÁLISE DE CONSISTÊNCIA INTERNA
# ============================================================
print("\n" + "="*60)
print("FASE 6 — CONSISTÊNCIA ENTRE PIPELINES")
print("="*60)

# Valores do relatório técnico fase1
fase1_report = {
    "n_od": 15794,
    "xgb_cv_r2": 0.8968,
    "xgb_r2_test": 0.7154,
    "xgb_mae_test": 2.49,
    "kmeans_k": 8,
    "kmeans_silhouette": 0.6962,
}

# Valores da monografia (build_tcc_final / resultados.tex)
monografia_report = {
    "n_od": 15249,
    "model": "Random Forest",
    "rf_cv_r2": 0.5718,
    "rf_mae_cv": 88.06,
    "kmeans_k": 11,
    "kmeans_silhouette": 0.4431,
}

# Valores da nossa reprodução
reprod = {
    "n_od": len(df_od),
    "xgb_cv_r2": results["regression"]["XGBoost"]["cv_r2_mean"],
    "xgb_r2_test_log": results["regression"]["XGBoost"]["r2_test_log"],
    "xgb_r2_test_usd": results["regression"]["XGBoost"]["r2_test_usd"],
    "xgb_mae_test_usd": results["regression"]["XGBoost"]["mae_test_usd"],
    "rf_cv_r2": results["regression"]["Random Forest"]["cv_r2_mean"],
    "kmeans_best_k_silhouette": best_k_sil,
    "kmeans_best_silhouette_score": kmeans_metrics[best_k_sil]["silhouette"],
    "kmeans_k8_silhouette": kmeans_metrics.get(8, {}).get("silhouette"),
    "kmeans_k11_silhouette": kmeans_metrics.get(11, {}).get("silhouette"),
}
print(f"  Reprodução: {reprod}")

inconsistencies = []
if abs(reprod["n_od"] - fase1_report["n_od"]) > 100:
    inconsistencies.append(f"N amostras OD: reprodução={reprod['n_od']} vs fase1={fase1_report['n_od']}")
if abs(reprod["n_od"] - monografia_report["n_od"]) > 100:
    inconsistencies.append(f"N amostras OD: reprodução={reprod['n_od']} vs monografia={monografia_report['n_od']}")
if abs(reprod["rf_cv_r2"] - monografia_report["rf_cv_r2"]) > 0.05:
    inconsistencies.append(f"RF CV R²: reprodução={reprod['rf_cv_r2']:.4f} vs monografia={monografia_report['rf_cv_r2']}")

print(f"\n  Inconsistências detectadas: {len(inconsistencies)}")
for inc in inconsistencies:
    print(f"    ! {inc}")

results["consistency"] = {
    "fase1_report": fase1_report,
    "monografia_report": monografia_report,
    "reproduction": reprod,
    "inconsistencies": inconsistencies,
}

# ============================================================
# 7. PROVA DE DATA LEAKAGE — EXPERIMENTO CONTROLADO
# ============================================================
print("\n" + "="*60)
print("FASE 7 — PROVA EXPERIMENTAL DO LEAKAGE")
print("="*60)

leakage_cols = [c for c in ["cost_per_vcpu_hour", "cost_per_gb_ram_hour", "price_per_vcpu", "price_per_ram_gb"]
                if c in df_od.columns]

if leakage_cols:
    df_leak = df_od[ALL_FEATURES + leakage_cols + [TARGET]].dropna(subset=[TARGET])
    for c in NUM_FEATURES + leakage_cols:
        df_leak[c] = pd.to_numeric(df_leak[c], errors="coerce").fillna(0)
    for c in CAT_FEATURES:
        le2 = LabelEncoder()
        df_leak[c] = le2.fit_transform(df_leak[c].astype(str))

    X_leak_only = df_leak[leakage_cols].values
    X_leak_all = df_leak[ALL_FEATURES + leakage_cols].values
    y_l = np.log1p(df_leak[TARGET].values)

    Xl_train, Xl_test, yl_train, yl_test = train_test_split(X_leak_all, y_l, test_size=0.2, random_state=SEED)

    xgb_leak = xgb.XGBRegressor(n_estimators=100, random_state=SEED, verbosity=0, n_jobs=-1)
    cv_leak = cross_val_score(xgb_leak, Xl_train, yl_train, cv=5, scoring="r2")
    xgb_leak.fit(Xl_train, yl_train)
    r2_leak_test = r2_score(yl_test, xgb_leak.predict(Xl_test))

    print(f"  XGBoost COM leakage features:")
    print(f"    CV R² (log): {cv_leak.mean():.4f} ± {cv_leak.std():.4f}")
    print(f"    R² test (log): {r2_leak_test:.4f}")
    print(f"  XGBoost SEM leakage:")
    print(f"    CV R² (log): {results['regression']['XGBoost']['cv_r2_mean']:.4f}")
    print(f"    R² test (log): {results['regression']['XGBoost']['r2_test_log']:.4f}")

    delta_cv = cv_leak.mean() - results["regression"]["XGBoost"]["cv_r2_mean"]
    delta_test = r2_leak_test - results["regression"]["XGBoost"]["r2_test_log"]
    print(f"  Δ CV R² (leakage - clean): {delta_cv:+.4f}")
    print(f"  Δ Test R² (leakage - clean): {delta_test:+.4f}")

    results["leakage_experiment"] = {
        "with_leakage_cv_r2": round(float(cv_leak.mean()), 4),
        "with_leakage_test_r2_log": round(float(r2_leak_test), 4),
        "without_leakage_cv_r2": results["regression"]["XGBoost"]["cv_r2_mean"],
        "without_leakage_test_r2_log": results["regression"]["XGBoost"]["r2_test_log"],
        "delta_cv_r2": round(float(delta_cv), 4),
        "delta_test_r2": round(float(delta_test), 4),
        "conclusion": "Leakage inflaciona R² artificialmente" if delta_cv > 0.05 else "Impacto do leakage relativamente baixo",
    }
else:
    print("  Colunas de leakage não encontradas no dataset (podem ter sido removidas)")
    results["leakage_experiment"] = {"note": "leakage columns not in CSV"}

# ============================================================
# 8. ANÁLISE DE OVERFITTING
# ============================================================
print("\n" + "="*60)
print("FASE 8 — ANÁLISE DE OVERFITTING")
print("="*60)

overfitting_analysis = {}
for name, res in model_results.items():
    gap = res["r2_train_log"] - res["r2_test_log"]
    cv_vs_holdout = res["cv_r2_mean"] - res["r2_test_log"]
    status = "OK"
    if gap > 0.10:
        status = "OVERFITTING (treino >> teste)"
    elif res["r2_test_log"] < 0.5:
        status = "UNDERFITTING"
    overfitting_analysis[name] = {
        "gap_train_vs_test": round(gap, 4),
        "gap_cv_vs_holdout": round(cv_vs_holdout, 4),
        "status": status,
    }
    print(f"  {name}: gap_train_test={gap:.4f}  gap_cv_holdout={cv_vs_holdout:.4f}  → {status}")

results["overfitting"] = overfitting_analysis

# ============================================================
# 9. ANÁLISE R² POR ESTRATOS (PROVEDOR, CATEGORIA)
# ============================================================
print("\n" + "="*60)
print("FASE 9 — R² ESTRATIFICADO")
print("="*60)

xgb_final = xgb.XGBRegressor(
    n_estimators=300, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    random_state=SEED, n_jobs=-1, verbosity=0
)
xgb_final.fit(X_train, y_train_log)
y_pred_usd_full = np.expm1(xgb_final.predict(X_test))

df_strat = df_enc.iloc[idx_test].copy()
df_strat["y_true_usd"] = y_test_raw
df_strat["y_pred_usd"] = y_pred_usd_full

# Por provedor
r2_by_provider = {}
for prov_code in df_strat["provider"].unique():
    sub = df_strat[df_strat["provider"] == prov_code]
    prov_name = str(encoders["provider"].inverse_transform([prov_code])[0])
    r2_by_provider[prov_name] = {
        "n": int(len(sub)),
        "r2": round(r2_score(sub["y_true_usd"], sub["y_pred_usd"]), 4) if len(sub) > 5 else None,
        "mae": round(mean_absolute_error(sub["y_true_usd"], sub["y_pred_usd"]), 4) if len(sub) > 5 else None,
    }

# Por categoria
r2_by_category = {}
for cat_code in df_strat["category"].unique():
    sub = df_strat[df_strat["category"] == cat_code]
    cat_name = str(encoders["category"].inverse_transform([cat_code])[0])
    r2_by_category[cat_name] = {
        "n": int(len(sub)),
        "r2": round(r2_score(sub["y_true_usd"], sub["y_pred_usd"]), 4) if len(sub) > 5 else None,
        "mae": round(mean_absolute_error(sub["y_true_usd"], sub["y_pred_usd"]), 4) if len(sub) > 5 else None,
    }

results["r2_stratified"] = {
    "by_provider": r2_by_provider,
    "by_category": r2_by_category,
}
print(f"  R² por provedor: {r2_by_provider}")
print(f"  R² por categoria (top 5): {dict(list(r2_by_category.items())[:5])}")

# ============================================================
# 10. SALVA RESULTADOS
# ============================================================
output_file = OUTPUT_DIR / "auditoria_resultados.json"
# Converte numpy types para serializáveis
def convert(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, tuple): return list(obj)
    return obj

import json
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=convert)

print(f"\n{'='*60}")
print(f"AUDITORIA CONCLUÍDA")
print(f"Resultados salvos em: {output_file}")
print(f"{'='*60}")
