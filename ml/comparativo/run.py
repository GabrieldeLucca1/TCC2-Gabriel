"""Consolida métricas e gráficos comparativos entre algoritmos."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _shared.config import K_MIN, K_MAX, PALETTE  # noqa: E402
from _shared.plots import apply_style_publication, save_fig  # noqa: E402

EXPERIMENTOS = ROOT
OUT = Path(__file__).resolve().parent


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _bar_metric(ax, names, vals, colors, ylab, title, ylim_top=None):
    bars = ax.bar(names, vals, color=colors, alpha=0.88, width=0.55)
    ax.set_ylabel(ylab)
    ax.set_title(title, pad=12)
    if ylim_top is not None:
        ax.set_ylim(0, ylim_top)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (ylim_top or max(vals)) * 0.02,
            f"{val:.3f}",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    ax.tick_params(axis="x", rotation=12)


def main() -> None:
    apply_style_publication()
    fig_dir = OUT / "figuras"
    res_dir = OUT / "resultados"
    res_dir.mkdir(parents=True, exist_ok=True)

    reg_dirs = [
        ("Reg. Linear", EXPERIMENTOS / "01_regressao_linear"),
        ("Random Forest", EXPERIMENTOS / "02_random_forest"),
        ("XGBoost", EXPERIMENTOS / "03_xgboost"),
    ]
    reg_rows = []
    for label, d in reg_dirs:
        m = _load_json(d / "resultados" / "metricas.json")
        reg_rows.append(
            {
                "modelo": label,
                "r2_teste": m["teste"]["r2"],
                "mae_teste": m["teste"]["mae"],
                "rmse_teste": m["teste"]["rmse"],
                "r2_cv_media": m["validacao_cruzada"]["r2_media"],
                "r2_cv_std": m["validacao_cruzada"]["r2_std"],
            }
        )
    df_reg = pd.DataFrame(reg_rows)
    df_reg.to_csv(res_dir / "comparacao_regressao.csv", index=False, float_format="%.6f")

    names = df_reg["modelo"].tolist()
    colors = PALETTE[:3]
    reg_specs = [
        ("mae_teste", "MAE (USD/h)", "Erro médio absoluto no teste", None, "regressao_mae.png"),
        ("rmse_teste", "RMSE (USD/h)", "Raiz do erro quadrático no teste", None, "regressao_rmse.png"),
        ("r2_teste", "R²", "Coeficiente de determinação no teste", 1.05, "regressao_r2.png"),
    ]
    for col, ylab, tit, ylim, fname in reg_specs:
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        _bar_metric(ax, names, df_reg[col].values, colors, ylab, tit, ylim)
        save_fig(fig, fig_dir / fname)

    fig, axes = plt.subplots(3, 1, figsize=(8, 12))
    for ax, col, ylab, tit in zip(
        axes,
        ["mae_teste", "rmse_teste", "r2_teste"],
        ["MAE (USD/h)", "RMSE (USD/h)", "R²"],
        ["Erro médio absoluto", "Raiz do erro quadrático", "Coeficiente de determinação"],
    ):
        vals = df_reg[col].values
        bars = ax.bar(names, vals, color=PALETTE[:3], alpha=0.88, width=0.55)
        ax.set_title(tit, pad=10)
        ax.set_ylabel(ylab)
        if col == "r2_teste":
            ax.set_ylim(0, 1.05)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{val:.3f}", ha="center", fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=12)
    fig.suptitle("Comparativo de Regressão — Conjunto de Teste (USD/h)", fontweight="bold", y=1.01)
    save_fig(fig, fig_dir / "regressao_comparacao.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col, ylab, tit in zip(
        axes,
        ["mae_teste", "rmse_teste", "r2_teste"],
        ["MAE (USD/h)", "RMSE (USD/h)", "R²"],
        ["Erro médio absoluto", "Raiz do erro quadrático", "Coeficiente de determinação"],
    ):
        vals = df_reg[col].values
        bars = ax.bar(names, vals, color=PALETTE[:3], alpha=0.88)
        ax.set_title(tit)
        ax.set_ylabel(ylab)
        if col == "r2_teste":
            ax.set_ylim(0, 1.05)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.tick_params(axis="x", rotation=15)
    save_fig(fig, fig_dir / "01_regressao_mae_rmse_r2.png")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = range(len(names))
    w = 0.35
    ax.bar([i - w / 2 for i in x], df_reg["r2_teste"], w, label="Teste", color=PALETTE[1], alpha=0.88)
    ax.bar(
        [i + w / 2 for i in x],
        df_reg["r2_cv_media"],
        w,
        label="CV 5-fold (média)",
        color=PALETTE[0],
        alpha=0.88,
        yerr=df_reg["r2_cv_std"],
        capsize=4,
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("R² (USD/h)")
    ax.set_ylim(0, 1.05)
    ax.set_title("R² — Teste vs Validação Cruzada")
    ax.legend()
    save_fig(fig, fig_dir / "02_regressao_cv.png")

    cl_dirs = [
        ("K-Means", EXPERIMENTOS / "04_kmeans"),
        ("GMM", EXPERIMENTOS / "05_gmm"),
    ]
    cl_frames = []
    for label, d in cl_dirs:
        df_k = pd.read_csv(d / "resultados" / "metricas_por_k.csv")
        df_k["algoritmo"] = label
        cl_frames.append(df_k)
    df_cl = pd.concat(cl_frames, ignore_index=True)
    df_cl.to_csv(res_dir / "comparacao_clustering.csv", index=False, float_format="%.6f")

    cl_specs = [
        ("silhouette", "Silhueta (↑ melhor)", "Coeficiente de Silhueta por K", "clustering_silhouette.png"),
        ("davies_bouldin", "Davies-Bouldin (↓ melhor)", "Índice Davies-Bouldin por K", "clustering_davies_bouldin.png"),
    ]
    for col, ylab, tit, fname in cl_specs:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for label, color, marker in [("K-Means", PALETTE[0], "o"), ("GMM", PALETTE[2], "s")]:
            sub = df_cl[df_cl["algoritmo"] == label]
            ax.plot(sub["k"], sub[col], f"{marker}-", color=color, lw=2.2, ms=6, label=label)
        ax.set_xlabel("Número de clusters (K)")
        ax.set_ylabel(ylab)
        ax.set_title(tit, pad=12)
        ax.legend()
        ax.set_xticks(range(K_MIN, K_MAX + 1))
        save_fig(fig, fig_dir / fname)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Comparativo de Clusterização — K = 5 a 20", fontweight="bold")
    for label, color, marker in [("K-Means", PALETTE[0], "o"), ("GMM", PALETTE[2], "s")]:
        sub = df_cl[df_cl["algoritmo"] == label]
        axes[0].plot(sub["k"], sub["silhouette"], f"{marker}-", color=color, lw=2, ms=5, label=label)
        axes[1].plot(sub["k"], sub["davies_bouldin"], f"{marker}-", color=color, lw=2, ms=5, label=label)
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Silhueta (↑ melhor)")
    axes[0].set_title("Coeficiente de Silhueta")
    axes[0].legend()
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Davies-Bouldin (↓ melhor)")
    axes[1].set_title("Índice Davies-Bouldin")
    axes[1].legend()
    save_fig(fig, fig_dir / "03_clustering_silhouette_db.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    best_reg = df_reg.loc[df_reg["r2_teste"].idxmax()]
    km = _load_json(EXPERIMENTOS / "04_kmeans" / "resultados" / "metricas.json")
    gm = _load_json(EXPERIMENTOS / "05_gmm" / "resultados" / "metricas.json")
    lines = [
        "Resumo experimental — TCC Multi-Cloud",
        "",
        "Regressão (teste, USD/h):",
        f"  • Melhor modelo: {best_reg['modelo']} — R² = {best_reg['r2_teste']:.4f}, MAE = {best_reg['mae_teste']:.4f} USD/h",
        "",
        "Clusterização (K = 5–20):",
        f"  • K-Means — melhor Silhueta: K={km['melhor_k_silhouette']} ({km['melhor_silhouette']:.4f})",
        f"  • GMM     — melhor Silhuette: K={gm['melhor_k_silhouette']} ({gm['melhor_silhouette']:.4f})",
    ]
    kd = km["k_destaque"]
    k_sel = f"k{kd}_silhouette"
    g_sel = f"k{kd}_silhouette"
    if k_sel in km and g_sel in gm:
        lines.append(
            f"  • K={kd} adotado — K-Means Silhueta: {km[k_sel]:.4f} | GMM: {gm[g_sel]:.4f}"
        )
    ax.text(0.02, 0.98, "\n".join(lines), va="top", fontsize=11, family="monospace")
    save_fig(fig, fig_dir / "04_resumo_tcc.png")

    print("Comparativo salvo em", OUT)


if __name__ == "__main__":
    main()
