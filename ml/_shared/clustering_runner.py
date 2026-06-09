"""Pipeline comum de experimentos de clusterização."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _shared.config import (  # noqa: E402
    CAT_PT,
    K_DEFAULT,
    K_MAX,
    K_MIN,
    PALETTE,
    SEED,
)
from _shared.data import build_clustering_xy, load_on_demand  # noqa: E402
from _shared.metrics import clustering_row, save_json  # noqa: E402
from _shared.plots import apply_style_publication, save_fig  # noqa: E402


def _fit_labels(algo: str, X: np.ndarray, k: int):
    if algo == "kmeans":
        m = KMeans(n_clusters=k, random_state=SEED, n_init=10, max_iter=300)
        labels = m.fit_predict(X)
        return labels, m.inertia_
    m = GaussianMixture(n_components=k, random_state=SEED, n_init=5, max_iter=300)
    labels = m.fit_predict(X)
    return labels, None


def _cluster_profiles(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    work = df.copy()
    work["cluster"] = labels
    prof = (
        work.groupby("cluster")
        .agg(
            n=("cluster", "size"),
            pct=("cluster", lambda s: 100.0 * len(s) / len(work)),
            vcpus_medio=("vcpus", "mean"),
            ram_gb_medio=("ram_gb", "mean"),
            ram_per_vcpu_medio=("ram_per_vcpu", "mean"),
            gpu_medio=("gpu_count", "mean"),
            preco_medio_usd=("price_per_hour_usd", "mean"),
            preco_mediano_usd=("price_per_hour_usd", "median"),
        )
        .reset_index()
        .sort_values("cluster")
    )
    return prof


def _plot_tamanho_clusters(profiles: pd.DataFrame, fig_dir: Path, algo_name: str) -> None:
    """Barras com número e percentual de instâncias por cluster (K_DEFAULT)."""
    prof = profiles.sort_values("cluster").copy()
    cids = prof["cluster"].astype(int).tolist()
    ns = prof["n"].values
    pcts = prof["pct"].values
    colors = [PALETTE[c % len(PALETTE)] for c in cids]
    labels = [str(c) for c in cids]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(labels, ns, color=colors, alpha=0.9, edgecolor="white", linewidth=0.8)
    ax.set_ylabel("Número de instâncias")
    ax.set_title("Quantidade de instâncias por cluster", pad=12)
    ymax = ns.max() * 1.15
    ax.set_ylim(0, ymax)
    ax.tick_params(axis="x", rotation=0)
    for bar, n, pct in zip(bars, ns, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            n + ymax * 0.02,
            f"{int(n):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    save_fig(fig, fig_dir / "clustering_tamanho_clusters.png")


def _plot_perfil_completo(profiles: pd.DataFrame, fig_dir: Path, algo_name: str) -> None:
    """Painel único: tamanho dos clusters + heatmap de capacidade + preço (descritivo)."""
    prof = profiles.sort_values("n", ascending=True).copy()
    cids = prof["cluster"].astype(int).tolist()
    colors = [PALETTE[c % len(PALETTE)] for c in cids]
    ylabels = [f"Cluster {c}" for c in cids]

    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.85], height_ratios=[1, 1.05], hspace=0.32, wspace=0.28)
    fig.suptitle(
        f"{algo_name} — Perfis dos clusters ($K={K_DEFAULT}$, On-Demand)",
        fontweight="bold",
        y=0.98,
    )

    ax_cnt = fig.add_subplot(gs[:, 0])
    ns = prof["n"].values
    pcts = prof["pct"].values
    bars = ax_cnt.barh(ylabels, ns, color=colors, alpha=0.9, edgecolor="white", linewidth=0.6)
    ax_cnt.set_xlabel("Número de instâncias")
    ax_cnt.set_title("Tamanho de cada cluster", pad=10)
    xmax = ns.max() * 1.12
    ax_cnt.set_xlim(0, xmax)
    for bar, n, pct in zip(bars, ns, pcts):
        ax_cnt.text(
            n + xmax * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{int(n):,} ({pct:.1f}%)",
            va="center",
            fontsize=9,
        )

    feat_cols = [
        ("vcpus_medio", "vCPUs (méd.)"),
        ("ram_gb_medio", "RAM GB (méd.)"),
        ("ram_per_vcpu_medio", "RAM/vCPU (méd.)"),
        ("gpu_medio", "GPUs (méd.)"),
    ]
    mat = prof[[c[0] for c in feat_cols]].values.astype(float)
    mat_norm = (mat - mat.min(axis=0)) / (mat.max(axis=0) - mat.min(axis=0) + 1e-9)

    ax_hm = fig.add_subplot(gs[0, 1])
    im = ax_hm.imshow(mat_norm, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax_hm.set_xticks(range(len(feat_cols)))
    ax_hm.set_xticklabels([c[1] for c in feat_cols], rotation=25, ha="right")
    ax_hm.set_yticks(range(len(cids)))
    ax_hm.set_yticklabels(ylabels)
    ax_hm.set_title("Capacidade técnica (escala 0–1 por coluna)", pad=10)
    for i in range(len(cids)):
        for j, col in enumerate(feat_cols):
            val = mat[i, j]
            if col[0] == "ram_gb_medio" and val >= 1000:
                txt = f"{val:,.0f}"
            elif col[0] == "gpu_medio":
                txt = f"{val:.1f}" if val >= 1 else f"{val:.2f}"
            else:
                txt = f"{val:.1f}"
            ax_hm.text(j, i, txt, ha="center", va="center", fontsize=8, color="#1e293b")
    fig.colorbar(im, ax=ax_hm, label="Intensidade relativa", shrink=0.82)

    ax_price = fig.add_subplot(gs[1, 1])
    preco = prof["preco_mediano_usd"].values
    bars_p = ax_price.barh(ylabels, preco, color=colors, alpha=0.9, edgecolor="white", linewidth=0.6)
    ax_price.set_xlabel("Preço mediano (USD/h)")
    ax_price.set_title("Preço mediano por cluster (descritivo, não usado no agrupamento)", pad=10)
    if preco.max() > 0:
        ax_price.set_xscale("symlog", linthresh=0.5)
    for bar, val in zip(bars_p, preco):
        ax_price.text(
            val * 1.05 + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"${val:.2f}",
            va="center",
            fontsize=8,
        )

    fig.text(
        0.5,
        0.01,
        "Agrupamento por vCPUs, RAM, GPUs, RAM/vCPU e SO (one-hot). "
        "Cores por cluster; ordenação por tamanho (menor no topo).",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    save_fig(fig, fig_dir / "06_perfil_clusters_completo.png")


def _write_interpretacao_clusters(profiles: pd.DataFrame, res_dir: Path) -> None:
    """Gera texto de apoio à interpretação dos perfis (K_DEFAULT)."""
    prof = profiles.sort_values("n", ascending=False)
    lines = [
        f"# Interpretação dos clusters (K={K_DEFAULT}, K-Means, On-Demand)\n",
        "Preço é estatística descritiva pós-agrupamento.\n",
    ]
    for _, row in prof.iterrows():
        c = int(row["cluster"])
        label = _cluster_label(row)
        lines.append(
            f"## Cluster {c} — {label}\n"
            f"- Instâncias: {int(row['n']):,} ({row['pct']:.1f}%)\n"
            f"- vCPUs médios: {row['vcpus_medio']:.1f} | RAM média: {row['ram_gb_medio']:.1f} GB | "
            f"GPUs médias: {row['gpu_medio']:.2f} | RAM/vCPU: {row['ram_per_vcpu_medio']:.2f}\n"
            f"- Preço mediano: US$ {row['preco_mediano_usd']:.2f}/h\n\n"
        )
    (res_dir / f"interpretacao_clusters_k{K_DEFAULT}.md").write_text("".join(lines), encoding="utf-8")


def _cluster_label(row: pd.Series) -> str:
    g = row["gpu_medio"]
    v = row["vcpus_medio"]
    r = row["ram_gb_medio"]
    if v >= 400 and r >= 5000:
        return "Ultra grande porte / memória extrema"
    if v >= 400:
        return "Ultra grande porte (computação)"
    if g >= 10:
        return "Acelerado GPU (alta densidade)"
    if g >= 3:
        return "Com GPU"
    if r >= 800 and v >= 60:
        return "Memória ampliada"
    if v >= 80:
        return "Computação intensiva"
    if r >= 200 and v >= 20:
        return "Médio porte com mais RAM"
    if v >= 22:
        return "Médio porte"
    return "Compacto / generalista"


def run_clustering_experiment(algo_dir: Path, algo_name: str, algo_key: str) -> dict:
    apply_style_publication()
    fig_dir = algo_dir / "figuras"
    res_dir = algo_dir / "resultados"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_on_demand()
    work, X = build_clustering_xy(df)

    rows = []
    for k in range(K_MIN, K_MAX + 1):
        labels, inertia = _fit_labels(algo_key, X, k)
        row = clustering_row(k, X, labels, inertia)
        row["algoritmo"] = algo_name
        rows.append(row)
    df_k = pd.DataFrame(rows)
    df_k.to_csv(res_dir / "metricas_por_k.csv", index=False, float_format="%.6f")

    best_sil = df_k.loc[df_k["silhouette"].idxmax()]
    best_db = df_k.loc[df_k["davies_bouldin"].idxmin()]

    labels_k, _ = _fit_labels(algo_key, X, K_DEFAULT)
    profiles = _cluster_profiles(work, labels_k)
    profiles.to_csv(res_dir / f"perfil_clusters_k{K_DEFAULT}.csv", index=False, float_format="%.4f")
    _write_interpretacao_clusters(profiles, res_dir)
    _plot_tamanho_clusters(profiles, fig_dir, algo_name)

    summary = {
        "algoritmo": algo_name,
        "n_amostras": int(len(work)),
        "k_min": K_MIN,
        "k_max": K_MAX,
        "k_destaque": K_DEFAULT,
        "melhor_k_silhouette": int(best_sil["k"]),
        "melhor_silhouette": float(best_sil["silhouette"]),
        "melhor_k_davies_bouldin": int(best_db["k"]),
        "melhor_davies_bouldin": float(best_db["davies_bouldin"]),
        f"k{K_DEFAULT}_silhouette": float(df_k.loc[df_k["k"] == K_DEFAULT, "silhouette"].iloc[0]),
        f"k{K_DEFAULT}_davies_bouldin": float(df_k.loc[df_k["k"] == K_DEFAULT, "davies_bouldin"].iloc[0]),
    }
    save_json(res_dir / "metricas.json", summary)

    k_vals = df_k["k"].values

    def _save_k_curve(col, ylab, title, fname, best_row=None, higher_better=True):
        fig, ax = plt.subplots(figsize=(8, 5.5))
        if col == "inertia" and df_k["inertia"].notna().any():
            ax.plot(k_vals, df_k["inertia"], "o-", color=PALETTE[0], lw=2.2, ms=6)
            ax.set_ylabel("Inércia (WCSS)")
        else:
            ax.plot(k_vals, df_k[col], "s-", color=PALETTE[1], lw=2.2, ms=6)
            ax.set_ylabel(ylab)
            if best_row is not None:
                ax.axvline(best_row["k"], color=PALETTE[0], ls=":", alpha=0.75, label=f"Melhor K = {int(best_row['k'])}")
        ax.axvline(K_DEFAULT, color="#DC2626", ls="--", alpha=0.85, label=f"K adotado = {K_DEFAULT}")
        ax.set_xlabel("Número de clusters (K)")
        ax.set_title(title, pad=12)
        ax.set_xticks(list(k_vals))
        ax.legend(fontsize=10)
        save_fig(fig, fig_dir / fname)

    if "inertia" in df_k.columns and df_k["inertia"].notna().any():
        _save_k_curve("inertia", "", "Inércia do K-Means (método do cotovelo)", "clustering_inertia.png")
    _save_k_curve(
        "silhouette",
        "Silhueta (↑ melhor)",
        f"Silhueta do {algo_name}",
        "clustering_silhouette_k.png",
        best_sil,
    )
    _save_k_curve(
        "davies_bouldin",
        "Davies-Bouldin (↓ melhor)",
        f"Davies-Bouldin do {algo_name}",
        "clustering_davies_bouldin_k.png",
        best_db,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"{algo_name} — Seleção de K ({K_MIN} a {K_MAX})", fontweight="bold")

    if "inertia" in df_k.columns and df_k["inertia"].notna().any():
        axes[0].plot(k_vals, df_k["inertia"], "o-", color=PALETTE[0], lw=2, ms=6)
        axes[0].set_ylabel("Inércia (WCSS)")
        axes[0].set_title("Método do cotovelo")
    else:
        axes[0].text(0.5, 0.5, "Inércia não aplicável\n(GMM)", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("Inércia")
    axes[0].axvline(K_DEFAULT, color="#DC2626", ls="--", alpha=0.7)
    axes[0].set_xlabel("K")

    axes[1].plot(k_vals, df_k["silhouette"], "s-", color=PALETTE[1], lw=2, ms=6)
    axes[1].axvline(K_DEFAULT, color="#DC2626", ls="--", alpha=0.7, label=f"K = {K_DEFAULT}")
    axes[1].axvline(best_sil["k"], color=PALETTE[0], ls=":", alpha=0.7, label=f"Max sil. K={int(best_sil['k'])}")
    axes[1].set_ylabel("Silhueta (↑ melhor)")
    axes[1].set_title("Coeficiente de Silhueta")
    axes[1].legend(fontsize=8)
    axes[1].set_xlabel("K")

    axes[2].plot(k_vals, df_k["davies_bouldin"], "^-", color=PALETTE[2], lw=2, ms=6)
    axes[2].axvline(K_DEFAULT, color="#DC2626", ls="--", alpha=0.7)
    axes[2].set_ylabel("Davies-Bouldin (↓ melhor)")
    axes[2].set_title("Índice Davies-Bouldin")
    axes[2].set_xlabel("K")
    save_fig(fig, fig_dir / "01_selecao_k_metricas.png")

    pca = PCA(n_components=2, random_state=SEED)
    X_pca = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.suptitle(f"{algo_name} — Projeção PCA (K = {K_DEFAULT})", fontweight="bold", y=0.98)
    for cid in sorted(np.unique(labels_k)):
        m = labels_k == cid
        ax.scatter(
            X_pca[m, 0],
            X_pca[m, 1],
            s=16,
            alpha=0.5,
            color=PALETTE[int(cid) % len(PALETTE)],
            label=f"Cluster {cid} (n={m.sum():,})",
        )
    ax.set_xlabel(f"CP1 ({pca.explained_variance_ratio_[0]*100:.1f}% da variância)")
    ax.set_ylabel(f"CP2 ({pca.explained_variance_ratio_[1]*100:.1f}% da variância)")
    ax.set_title(f"Variância explicada acumulada: {pca.explained_variance_ratio_.sum()*100:.1f}%", pad=10)
    ax.legend(loc="best", fontsize=9, ncol=2, markerscale=1.2)
    save_fig(fig, fig_dir / f"02_pca_k{K_DEFAULT}.png")

    cids = profiles["cluster"].astype(int).tolist()
    lbl = [f"C{c}\n(n={profiles.loc[profiles.cluster==c,'n'].iloc[0]:,})" for c in cids]
    prof_specs = [
        ("vcpus_medio", "vCPUs médios por cluster", "clustering_perfil_vcpus.png", True),
        ("ram_gb_medio", "RAM média (GB) por cluster", "clustering_perfil_ram.png", True),
        ("preco_medio_usd", "Preço médio (USD/h) por cluster", "clustering_perfil_preco.png", True),
        ("pct", "Participação de cada cluster (%)", "clustering_perfil_participacao.png", False),
    ]
    for col, title, fname, logy in prof_specs:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        vals = profiles[col].values
        ax.bar(lbl, vals, color=[PALETTE[c % len(PALETTE)] for c in cids], alpha=0.88)
        ax.set_ylabel(title.split(" por")[0] if " por" in title else "%")
        ax.set_title(title, pad=12)
        if logy:
            ax.set_yscale("log")
        ax.tick_params(axis="x", labelsize=9)
        save_fig(fig, fig_dir / fname)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{algo_name} — Perfil dos clusters (K = {K_DEFAULT})", fontweight="bold")
    specs = [
        (axes[0, 0], "vcpus_medio", "vCPUs (média)", True),
        (axes[0, 1], "ram_gb_medio", "RAM GB (média)", True),
        (axes[1, 0], "preco_medio_usd", "Preço médio USD/h", True),
        (axes[1, 1], "pct", "Participação (%)", False),
    ]
    for ax, col, ylab, logy in specs:
        vals = profiles[col].values
        ax.bar(lbl, vals, color=[PALETTE[c % len(PALETTE)] for c in cids], alpha=0.88)
        ax.set_ylabel(ylab)
        ax.set_title(ylab)
        if logy:
            ax.set_yscale("log")
        ax.tick_params(axis="x", labelsize=7)
    save_fig(fig, fig_dir / "03_perfil_clusters.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{algo_name} — Distribuição (K = {K_DEFAULT})", fontweight="bold")
    ns = profiles["n"].values
    axes[0].pie(
        ns,
        labels=[f"C{c}" for c in cids],
        colors=[PALETTE[c % len(PALETTE)] for c in cids],
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.75,
    )
    axes[0].set_title("Proporção")
    bars = axes[1].barh(lbl, ns, color=[PALETTE[c % len(PALETTE)] for c in cids], alpha=0.88)
    axes[1].set_xlabel("Instâncias")
    axes[1].set_title("Contagem")
    for bar, val in zip(bars, ns):
        axes[1].text(val + 30, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=8)
    save_fig(fig, fig_dir / "04_distribuicao_clusters.png")

    ct = pd.crosstab(
        pd.Series(labels_k, name="cluster"),
        work["os"],
        normalize="index",
    ) * 100
    fig, ax = plt.subplots(figsize=(9, max(6, 0.55 * len(ct))))
    im = ax.imshow(ct.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(ct.columns, rotation=30, ha="right", fontsize=11)
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels([f"Cluster {i}" for i in ct.index], fontsize=11)
    ax.set_title(f"{algo_name} — Composição de SO por cluster (% por linha)", pad=12)
    for i in range(len(ct.index)):
        for j in range(len(ct.columns)):
            ax.text(j, i, f"{ct.values[i, j]:.0f}%", ha="center", va="center", fontsize=10)
    fig.colorbar(im, ax=ax, label="%", shrink=0.85)
    save_fig(fig, fig_dir / "05_cluster_vs_os.png")

    print(
        f"  [{algo_name}] K={K_DEFAULT} sil={summary[f'k{K_DEFAULT}_silhouette']:.4f} | "
        f"melhor sil K={summary['melhor_k_silhouette']}"
    )
    return summary
