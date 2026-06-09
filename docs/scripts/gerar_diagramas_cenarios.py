# -*- coding: utf-8 -*-
"""Gera PNGs dos fluxos dos cenários 1 e 2 (nomes usados no LaTeX)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

COLORS = {
    "in": "#DBEAFE",
    "km": "#EDE9FE",
    "cat": "#CFFAFE",
    "ml": "#FFEDD5",
    "out": "#CCFBF1",
    "edge": "#334155",
    "arrow": "#475569",
}


def box(ax, x, y, w, h, title, subtitle=None, fill="#DBEAFE"):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.05",
            facecolor=fill,
            edgecolor=COLORS["edge"],
            linewidth=1.4,
        )
    )
    if subtitle:
        ax.text(x, y + h * 0.12, title, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x, y - h * 0.18, subtitle, ha="center", va="center", fontsize=8.5, color="#1e293b")
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=10, fontweight="bold")


def arrow_down(ax, x, y1, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x, y1),
            (x, y2),
            arrowstyle="-|>",
            mutation_scale=14,
            color=COLORS["arrow"],
            linewidth=1.6,
        )
    )


def draw_scenario1(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 9))
    ax.set_xlim(0, 7.5)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.set_title(
        "Cenário 1 — Auditoria de aderência de preço",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )

    cx, w, h = 3.75, 5.2, 1.05
    gaps = 0.35
    y = 7.8

    box(ax, cx, y, w, h, "Entrada", "VM: specs + $P_{real}$", COLORS["in"])
    y -= h / 2 + gaps + h / 2
    arrow_down(ax, cx, y + h / 2 + gaps, y - h / 2 - gaps + 0.05)

    box(ax, cx, y, w, h, "XGBoost", "Estima $\\hat{P}$ (USD/h)", COLORS["ml"])
    y -= h + gaps
    arrow_down(ax, cx, y + h / 2 + gaps + 0.05, y - h / 2 - gaps + 0.05)

    box(ax, cx, y, w, h, "Value Ratio", "$VR = P_{real} / \\hat{P}$", COLORS["ml"])
    y -= h + gaps
    arrow_down(ax, cx, y + h / 2 + gaps + 0.05, y - h / 2 - gaps + 0.05)

    box(ax, cx, y, w, h, "Catálogo", "Mesmo cluster: comparar candidatos", COLORS["cat"])
    y -= h + gaps
    arrow_down(ax, cx, y + h / 2 + gaps + 0.05, y - h / 2 - gaps + 0.05)

    box(ax, cx, y, w, h, "Saída", "Posição de preço vs. padrão", COLORS["out"])

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def draw_scenario2(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 8))
    ax.set_xlim(0, 7.5)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title(
        "Cenário 2 — Busca por alternativas equivalentes",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )

    cx, w, h = 3.75, 5.2, 1.05
    gaps = 0.35
    y = 6.8

    box(ax, cx, y, w, h, "Entrada", "VM de referência: specs", COLORS["in"])
    y -= h + gaps
    arrow_down(ax, cx, y + h / 2 + gaps + 0.05, y - h / 2 - gaps + 0.05)

    box(ax, cx, y, w, h, "K-Means", "Identifica cluster_id", COLORS["km"])
    y -= h + gaps
    arrow_down(ax, cx, y + h / 2 + gaps + 0.05, y - h / 2 - gaps + 0.05)

    box(ax, cx, y, w, h, "Catálogo On-Demand", "Candidatos AWS, Azure, GCP", COLORS["cat"])
    y -= h + gaps
    arrow_down(ax, cx, y + h / 2 + gaps + 0.05, y - h / 2 - gaps + 0.05)

    box(ax, cx, y, w, h, "Saída", "Tabela multi-provedor por preço", COLORS["out"])

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    draw_scenario1(OUT / "diagrama c1.png")
    draw_scenario2(OUT / "cenario2.png")
    print("Concluído.")
