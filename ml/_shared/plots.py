"""Estilo e helpers de gráficos."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import PALETTE


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "font.family": "DejaVu Sans",
        }
    )


def apply_style_publication() -> None:
    """Estilo para figuras incluídas em monografia (fontes maiores, uma métrica por painel)."""
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 200,
            "font.size": 13,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "font.family": "DejaVu Sans",
        }
    )


def save_fig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def scatter_real_pred(
    ax,
    y_true,
    y_pred,
    xlabel: str,
    ylabel: str,
    title: str,
    log_scale: bool = False,
    r2: float | None = None,
    *,
    mae: float | None = None,
    n: int | None = None,
) -> None:
    ax.scatter(y_true, y_pred, alpha=0.28, s=14, color=PALETTE[0], edgecolors="none", rasterized=True)
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    ax.plot([lo, hi], [lo, hi], "--", color="#DC2626", lw=1.8, label="Predição perfeita")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    subtitle = []
    if r2 is not None:
        subtitle.append(f"$R^2$ = {r2:.4f}")
    if mae is not None:
        subtitle.append(f"MAE = {mae:.3f} USD/h")
    if n is not None:
        subtitle.append(f"$n$ = {n:,}".replace(",", "."))
    if subtitle:
        title = f"{title}\n" + "  |  ".join(subtitle)
    ax.set_title(title, fontsize=12)
    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.25, ls=":")


def plot_residuals(
    ax,
    y_pred,
    residuals,
    xlabel: str,
    ylabel: str,
    title: str,
    *,
    log_x: bool = False,
) -> None:
    ax.scatter(y_pred, residuals, alpha=0.28, s=14, color=PALETTE[2], edgecolors="none", rasterized=True)
    ax.axhline(0, color="#374151", lw=1.2, ls="--", alpha=0.75)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12)
    if log_x:
        ax.set_xscale("log")
    ax.grid(True, alpha=0.25, ls=":")
