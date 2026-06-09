"""Figuras de EDA para inclusão no LaTeX (docs/figuras/)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))

from _shared.config import CAT_PT, DATA_CSV, PALETTE, PROV_COL  # noqa: E402
from _shared.plots import apply_style_publication, save_fig  # noqa: E402

OUT = Path(__file__).resolve().parent / "figuras"
SPOT_GRAY = "#6B7280"


def plot_distribuicao_linear(
    price: pd.Series,
    *,
    title: str,
    color: str,
    outfile: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    clipped = price.clip(upper=50)
    ax.hist(clipped, bins=70, color=color, alpha=0.88, edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Preço por hora (USD)")
    ax.set_ylabel("Frequência")
    ax.set_title(title, pad=12)
    ax.axvline(
        price.median(),
        color="#DC2626",
        ls="--",
        lw=1.8,
        label=f"Mediana: {price.median():.2f} USD/h",
    )
    ax.axvline(
        price.mean(),
        color="#D97706",
        ls="--",
        lw=1.8,
        label=f"Média: {price.mean():.2f} USD/h",
    )
    ax.text(
        0.97,
        0.95,
        f"Assimetria: {price.skew():.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
    )
    ax.legend()
    save_fig(fig, outfile)


def matriz_correlacao(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cols = ["vcpus", "ram_gb", "gpu_count", "ram_per_vcpu", "price_per_hour_usd"]
    labels = ["vCPUs", "RAM (GB)", "Qtd. GPUs", "RAM/vCPU", "Preço/h (USD)"]
    return frame[cols].corr(), labels


def plot_matriz_correlacao(
    corr: pd.DataFrame,
    labels: list[str],
    *,
    title: str,
    outfile: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_title(title, pad=14)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i, j]
            ax.text(
                j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                color="white" if abs(v) > 0.55 else "black",
            )
    fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02, label="Correlação")
    save_fig(fig, outfile)


def preparar_correlacao(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ram_per_vcpu"] = out["ram_gb"] / out["vcpus"].replace(0, np.nan)
    return out


COMBINED_BOX_SPECS = [
    ("price_per_hour_usd", "Preço/h (USD)", "Distribuição de Preço", 50),
    ("vcpus", "vCPUs", "Distribuição de vCPUs", 128),
    ("ram_gb", "RAM (GB)", "Distribuição de RAM", 512),
]


def plot_boxplot_trio(
    frame: pd.DataFrame,
    *,
    provs: list[str],
    suptitle: str,
    outfile: Path,
    figsize: tuple[float, float] = (15, 5.5),
) -> None:
    by_p = {p: frame[frame["provider"] == p] for p in provs}
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, (col, ylab, subtitle, clip) in zip(axes, COMBINED_BOX_SPECS):
        data = [by_p[p][col].clip(upper=clip).values for p in provs]
        bp = ax.boxplot(
            data,
            tick_labels=provs,
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 2},
        )
        for patch, p in zip(bp["boxes"], provs):
            patch.set_facecolor(PROV_COL.get(p, PALETTE[0]))
            patch.set_alpha(0.75)
        ax.set_ylabel(ylab)
        ax.set_title(subtitle, pad=10)
    fig.suptitle(suptitle, fontweight="bold", y=1.02)
    save_fig(fig, outfile)


def plot_boxplot_ondemand_spot(
    od: pd.DataFrame,
    spot: pd.DataFrame,
    *,
    provs: list[str],
    outfile: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    row_frames = [("On-Demand", od), ("Spot", spot)]
    for row, (row_label, frame) in enumerate(row_frames):
        by_p = {p: frame[frame["provider"] == p] for p in provs}
        for col_idx, (col, ylab, subtitle, clip) in enumerate(COMBINED_BOX_SPECS):
            ax = axes[row, col_idx]
            data = [by_p[p][col].clip(upper=clip).values for p in provs]
            bp = ax.boxplot(
                data,
                tick_labels=provs,
                patch_artist=True,
                medianprops={"color": "black", "linewidth": 2},
            )
            for patch, p in zip(bp["boxes"], provs):
                patch.set_facecolor(PROV_COL.get(p, PALETTE[0]))
                patch.set_alpha(0.75)
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\n{ylab}")
            else:
                ax.set_ylabel(ylab)
            if row == 0:
                ax.set_title(subtitle, pad=10)
    fig.suptitle(
        "Boxplots de Preço, vCPUs e RAM por Provedor (On-Demand e Spot)",
        fontweight="bold",
        y=1.01,
    )
    save_fig(fig, outfile)


def main() -> None:
    apply_style_publication()
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_CSV, low_memory=False)
    od = df[df["price_type"] == "on_demand"].copy()
    spot = df[df["price_type"] == "spot"].copy()
    price_od = od["price_per_hour_usd"]
    price_sp = spot["price_per_hour_usd"]
    provs = ["AWS", "Azure", "GCP"]

    plot_distribuicao_linear(
        price_od,
        title="Instâncias On-Demand",
        color=PALETTE[0],
        outfile=OUT / "distribuicao_precos_linear.png",
    )
    plot_distribuicao_linear(
        price_sp,
        title="Instâncias Spot",
        color=SPOT_GRAY,
        outfile=OUT / "distribuicao_precos_spot_linear.png",
    )

    price = price_od
    fig, ax = plt.subplots(figsize=(8, 5.5))
    log_p = np.log1p(price)
    ax.hist(log_p, bins=55, color=PALETTE[1], alpha=0.88, edgecolor="white", linewidth=0.3)
    ax.set_xlabel("log(1 + preço por hora)")
    ax.set_ylabel("Frequência")
    ax.set_title("Distribuição de preços On-Demand após transformação log1p", pad=12)
    ax.axvline(log_p.median(), color="#DC2626", ls="--", lw=1.8, label=f"Mediana: {log_p.median():.3f}")
    ax.legend()
    save_fig(fig, OUT / "distribuicao_precos_log.png")

    od = preparar_correlacao(od)
    spot = preparar_correlacao(spot)
    by_p = {p: od[od["provider"] == p] for p in provs}
    cap_specs = [
        ("vcpus", "vCPUs", 128),
        ("ram_gb", "RAM (GB)", 512),
        ("ram_per_vcpu", "RAM por vCPU (GB)", 32),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (col, ylab, clip) in zip(axes, cap_specs):
        data = [by_p[p][col].clip(upper=clip).dropna().values for p in provs]
        bp = ax.boxplot(
            data,
            tick_labels=provs,
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 2},
            showfliers=False,
        )
        for patch, p in zip(bp["boxes"], provs):
            patch.set_facecolor(PROV_COL.get(p, PALETTE[0]))
            patch.set_alpha(0.75)
        ax.set_ylabel(ylab)
    fig.suptitle("Perfil de capacidade por provedor", fontweight="bold", y=1.02)
    save_fig(fig, OUT / "perfil_capacidade_provedor.png")

    cat_order = ["general_purpose", "memory_optimized", "compute_optimized", "accelerated_computing"]
    cat_labels = [CAT_PT.get(c, c) for c in cat_order]
    cat_colors = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]]
    pct = (
        od.groupby(["provider", "category"]).size()
        .groupby(level=0)
        .apply(lambda s: 100 * s / s.sum())
        .unstack(fill_value=0)
        .reindex(provs)
    )
    fig, ax = plt.subplots(figsize=(8, 5.5))
    bottom = np.zeros(len(provs))
    x = np.arange(len(provs))
    for cat, label, color in zip(cat_order, cat_labels, cat_colors):
        vals = pct[cat].values if cat in pct.columns else np.zeros(len(provs))
        ax.bar(x, vals, bottom=bottom, label=label, color=color, alpha=0.88, width=0.55)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(provs)
    ax.set_ylabel("Participação (%)")
    ax.set_title("Composição por categoria de otimização", pad=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, 100)
    save_fig(fig, OUT / "perfil_categoria_provedor.png")

    plot_boxplot_trio(
        od,
        provs=provs,
        suptitle="Boxplots de Preço, vCPUs e RAM por Provedor — On-Demand",
        outfile=OUT / "boxplot.png",
    )
    plot_boxplot_trio(
        spot,
        provs=provs,
        suptitle="Boxplots de Preço, vCPUs e RAM por Provedor — Spot",
        outfile=OUT / "boxplot_spot.png",
    )
    plot_boxplot_ondemand_spot(
        od,
        spot,
        provs=provs,
        outfile=OUT / "boxplot_ondemand_spot.png",
    )

    by_p = {p: od[od["provider"] == p] for p in provs}
    box_specs = [
        ("price_per_hour_usd", "log(1 + preço/h USD)", "Preço por hora por provedor", "boxplot_preco_provedor.png", True, None),
        ("vcpus", "vCPUs", "vCPUs por provedor", "boxplot_vcpu_provedor.png", False, 128),
        ("ram_gb", "RAM (GB)", "Memória RAM por provedor", "boxplot_ram_provedor.png", False, 512),
    ]
    for col, ylab, title, fname, logy, clip in box_specs:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        data = []
        for p in provs:
            s = by_p[p][col]
            if clip is not None:
                s = s.clip(upper=clip)
            data.append(s.values if not logy else np.log1p(by_p[p][col].values))
        bp = ax.boxplot(data, tick_labels=provs, patch_artist=True, medianprops={"color": "black", "linewidth": 2})
        for patch, p in zip(bp["boxes"], provs):
            patch.set_facecolor(PROV_COL.get(p, PALETTE[0]))
            patch.set_alpha(0.75)
        ax.set_ylabel(ylab)
        ax.set_title(title, pad=12)
        save_fig(fig, OUT / fname)

    full = preparar_correlacao(df)
    corr_full, corr_lbl = matriz_correlacao(full)
    plot_matriz_correlacao(
        corr_full,
        corr_lbl,
        title="Matriz de correlação",
        outfile=OUT / "matriz_correlacao.png",
    )
    print("\n=== Correlação catálogo completo (n=%d) ===" % len(full))
    for a, b in [
        ("vcpus", "price_per_hour_usd"),
        ("ram_gb", "price_per_hour_usd"),
        ("vcpus", "ram_gb"),
        ("ram_per_vcpu", "price_per_hour_usd"),
    ]:
        print(f"  {a} x {b}: {corr_full.loc[a, b]:.3f}")

    print(f"Figuras EDA salvas em {OUT}")


if __name__ == "__main__":
    main()
