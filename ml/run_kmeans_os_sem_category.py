"""
K-Means K=2..20 — variáveis numéricas + SO (one-hot), sem category.
Gera metricas_por_k.csv e gráficos em resultados/kmeans_os_sem_category/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _shared.config import DATA_CSV, K_MAX, K_MIN, PALETTE, SEED  # noqa: E402
from _shared.metrics import clustering_row, save_json  # noqa: E402
from _shared.plots import apply_style_publication, save_fig  # noqa: E402

NUMERIC = ["vcpus", "ram_gb", "gpu_count", "ram_per_vcpu"]
CATEGORICAL = ["os"]

SIL_MIN = 0.48
DB_MAX = 0.75
MAIOR_MAX = 45.0

OUT_DIR = ROOT / "resultados" / "kmeans_os_sem_category"


def load_work() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV, low_memory=False)
    df = df[df["price_type"] == "on_demand"].copy()
    df["ram_per_vcpu"] = df["ram_gb"] / df["vcpus"].replace(0, np.nan)
    df["gpu_count"] = df["gpu_count"].fillna(0)
    df["os"] = df["os"].fillna("unknown").astype(str)
    work = df[NUMERIC + CATEGORICAL].dropna(subset=NUMERIC).copy()
    work[NUMERIC] = work[NUMERIC].fillna(0)
    return work


def build_xy(work: pd.DataFrame) -> np.ndarray:
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return pre.fit_transform(work[NUMERIC + CATEGORICAL])


def criterios_ok(row: pd.Series) -> bool:
    return (
        row["silhouette"] >= SIL_MIN
        and row["davies_bouldin"] <= DB_MAX
        and row["maior_cluster_pct"] <= MAIOR_MAX
    )


def main() -> None:
    apply_style_publication()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    work = load_work()
    X = build_xy(work)
    n = len(work)

    rows = []
    for k in range(K_MIN, K_MAX + 1):
        model = KMeans(n_clusters=k, random_state=SEED, n_init=10, max_iter=300)
        labels = model.fit_predict(X)
        row = clustering_row(k, X, labels, model.inertia_)
        row["algoritmo"] = "K-Means"
        row["features"] = "numericos+os"
        row["criterios"] = "Sim" if criterios_ok(pd.Series(row)) else "Não"
        rows.append(row)

    df_k = pd.DataFrame(rows)
    csv_path = OUT_DIR / "metricas_por_k.csv"
    df_k.to_csv(csv_path, index=False, float_format="%.6f")

    aceitos = df_k[df_k["criterios"] == "Sim"]
    menor_k = int(aceitos["k"].min()) if len(aceitos) else None
    best_sil = df_k.loc[df_k["silhouette"].idxmax()]
    best_db = df_k.loc[df_k["davies_bouldin"].idxmin()]

    summary = {
        "n_amostras": n,
        "features": NUMERIC + CATEGORICAL,
        "excluido": ["category"],
        "k_min": K_MIN,
        "k_max": K_MAX,
        "criterios": {
            "silhouette_min": SIL_MIN,
            "davies_bouldin_max": DB_MAX,
            "maior_cluster_pct_max": MAIOR_MAX,
        },
        "menor_k_aceitavel": menor_k,
        "melhor_k_silhouette": int(best_sil["k"]),
        "melhor_silhouette": float(best_sil["silhouette"]),
        "melhor_k_davies_bouldin": int(best_db["k"]),
        "melhor_davies_bouldin": float(best_db["davies_bouldin"]),
    }
    save_json(OUT_DIR / "metricas.json", summary)

    k_vals = df_k["k"].values
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        "K-Means — numéricos + SO, sem category (On-Demand, n={:,})".format(n),
        fontweight="bold",
    )
    specs = [
        ("silhouette", "Silhueta", True),
        ("davies_bouldin", "Davies-Bouldin", False),
        ("calinski_harabasz", "Calinski-Harabasz", True),
        ("maior_cluster_pct", "Maior cluster (%)", False),
    ]
    limiares = {
        "silhouette": (SIL_MIN, "≥ 0,48"),
        "davies_bouldin": (DB_MAX, "≤ 0,75"),
        "maior_cluster_pct": (MAIOR_MAX, "≤ 45%"),
    }
    for ax, (col, ylab, _higher) in zip(axes.flat, specs):
        ax.plot(k_vals, df_k[col], "o-", color=PALETTE[0], lw=2, ms=6)
        ax.set_xlabel("K")
        ax.set_ylabel(ylab)
        if col in limiares:
            val, lbl = limiares[col]
            ax.axhline(val, color="#DC2626", ls="--", alpha=0.7, label=lbl)
        if menor_k is not None:
            ax.axvline(menor_k, color="#16A34A", ls=":", alpha=0.8, label=f"Menor K ok = {menor_k}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig(fig, OUT_DIR / "metricas_por_k.png")

    print(f"Amostras: {n}")
    print(f"Features: {NUMERIC} + {CATEGORICAL} (sem category)")
    print(f"CSV: {csv_path}")
    print(f"Menor K que passa nos 3 criterios: {menor_k}")
    print()
    show = df_k.copy()
    show["silhouette"] = show["silhouette"].map(lambda x: f"{x:.4f}")
    show["davies_bouldin"] = show["davies_bouldin"].map(lambda x: f"{x:.4f}")
    show["maior_cluster_pct"] = show["maior_cluster_pct"].map(lambda x: f"{x:.1f}")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
