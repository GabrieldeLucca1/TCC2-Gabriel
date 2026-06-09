"""Configuração central — protocolo experimental do TCC."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTOS = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "app" / "data" / "cloud_instances_training_data.csv"

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

REG_NUMERIC = ["vcpus", "ram_gb", "ram_per_vcpu", "gpu_count"]
REG_CATEGORICAL = ["provider", "region", "os", "category"]
TARGET_COL = "price_per_hour_usd"

CLUST_NUMERIC = ["vcpus", "ram_gb", "gpu_count", "ram_per_vcpu"]
CLUST_CATEGORICAL = ["os"]
K_MIN = 2
K_MAX = 20
K_DEFAULT = 10

RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "min_samples_split": 5,
    "random_state": SEED,
    "n_jobs": -1,
}
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.08,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "n_jobs": -1,
    "verbosity": 0,
}

PALETTE = ["#2563EB", "#16A34A", "#DC2626", "#D97706", "#7C3AED", "#0891B2", "#BE185D", "#65A30D"]
PROV_COL = {"AWS": "#FF9900", "Azure": "#0089D6", "GCP": "#4285F4"}

CAT_PT = {
    "general_purpose": "Propósito Geral",
    "memory_optimized": "Memória Otimizada",
    "compute_optimized": "Computação Otimizada",
    "accelerated_computing": "Computação Acelerada",
}

ALG_DIRS = {
    "regressao_linear": EXPERIMENTOS / "01_regressao_linear",
    "random_forest": EXPERIMENTOS / "02_random_forest",
    "xgboost": EXPERIMENTOS / "03_xgboost",
    "kmeans": EXPERIMENTOS / "04_kmeans",
    "gmm": EXPERIMENTOS / "05_gmm",
}
