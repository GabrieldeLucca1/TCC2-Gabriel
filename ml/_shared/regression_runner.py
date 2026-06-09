"""Pipeline comum de experimentos de regressão."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _shared.config import CV_FOLDS, PALETTE, SEED  # noqa: E402
from _shared.data import build_regression_xy, load_on_demand  # noqa: E402
from _shared.metrics import regression_metrics, save_json  # noqa: E402
from _shared.plots import apply_style_publication, plot_residuals, save_fig, scatter_real_pred  # noqa: E402


def run_regression_experiment(
    algo_dir: Path,
    model_name: str,
    model,
    *,
    plot_importance: bool = False,
    plot_provider_r2: bool = False,
) -> dict:
    apply_style_publication()
    fig_dir = algo_dir / "figuras"
    res_dir = algo_dir / "resultados"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_on_demand()
    data = build_regression_xy(df)
    model.fit(data["X_tr"], data["y_tr"])

    pred_tr = model.predict(data["X_tr"])
    pred_te = model.predict(data["X_te"])

    metrics = {
        "algoritmo": model_name,
        "target": "price_per_hour_usd",
        "n_amostras": data["n_samples"],
        "n_treino": data["n_train"],
        "n_teste": data["n_test"],
        "treino": regression_metrics(data["y_tr"], pred_tr),
        "teste": regression_metrics(data["y_te"], pred_te),
    }

    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(clone(model), data["X_tr"], data["y_tr"], cv=kf, scoring="r2")
    metrics["validacao_cruzada"] = {
        "r2_media": float(cv_scores.mean()),
        "r2_std": float(cv_scores.std()),
        "r2_por_dobra": [float(s) for s in cv_scores],
    }

    save_json(res_dir / "metricas.json", metrics)
    pd.DataFrame(
        [
            {"conjunto": "treino", **metrics["treino"]},
            {"conjunto": "teste", **metrics["teste"]},
        ]
    ).to_csv(res_dir / "metricas.csv", index=False, float_format="%.6f")

    r2_te = metrics["teste"]["r2"]
    mae_te = metrics["teste"]["mae"]
    n_te = data["n_test"]
    resid = data["y_te"] - pred_te

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    scatter_real_pred(
        ax,
        data["y_te"],
        pred_te,
        "Preço real (USD/h)",
        "Preço previsto (USD/h)",
        f"{model_name} — Conjunto de teste",
        log_scale=True,
        r2=r2_te,
        mae=mae_te,
        n=n_te,
    )
    save_fig(fig, fig_dir / "01_real_vs_predito_usd.png")

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    plot_residuals(
        ax,
        pred_te,
        resid,
        "Preço previsto (USD/h)",
        "Resíduo (real $-$ previsto, USD/h)",
        f"{model_name} — Resíduos (teste)",
        log_x=True,
    )
    save_fig(fig, fig_dir / "02_residuos_usd.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    scatter_real_pred(
        axes[0],
        data["y_te"],
        pred_te,
        "Preço real (USD/h)",
        "Preço previsto (USD/h)",
        "Ajuste no teste",
        log_scale=True,
        r2=r2_te,
        mae=mae_te,
        n=n_te,
    )
    plot_residuals(
        axes[1],
        pred_te,
        resid,
        "Preço previsto (USD/h)",
        "Resíduo (USD/h)",
        "Erro por faixa de preço",
        log_x=True,
    )
    fig.suptitle(f"{model_name} — Diagnóstico no conjunto de teste", fontsize=14, y=1.02)
    save_fig(fig, fig_dir / "01b_diagnostico_teste_usd.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    folds = metrics["validacao_cruzada"]["r2_por_dobra"]
    ax.plot(range(1, CV_FOLDS + 1), folds, "o-", color=PALETTE[0], lw=2, ms=8)
    ax.axhline(np.mean(folds), color=PALETTE[2], ls="--", label=f"Média = {np.mean(folds):.4f}")
    ax.fill_between(
        range(1, CV_FOLDS + 1),
        np.mean(folds) - cv_scores.std(),
        np.mean(folds) + cv_scores.std(),
        alpha=0.15,
        color=PALETTE[0],
    )
    ax.set_xlabel("Dobra")
    ax.set_ylabel("R² (USD/h)")
    ax.set_title(f"{model_name} — Validação cruzada ({CV_FOLDS} folds)")
    ax.set_xticks(range(1, CV_FOLDS + 1))
    ax.legend()
    save_fig(fig, fig_dir / "03_validacao_cruzada_r2.png")

    if plot_importance and hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        names = data["feature_names"]
        top = min(15, len(names))
        order = np.argsort(imp)[-top:]
        imp_top = imp[order]
        pct = 100.0 * imp_top / imp.sum()
        fig, ax = plt.subplots(figsize=(9.5, 7.5))
        bars = ax.barh([names[i] for i in order], pct, color=PALETTE[0], alpha=0.9)
        ax.set_xlabel("Participação na importância total (%)")
        ax.set_title(f"{model_name} — Variáveis que mais explicam o preço (top {top})")
        for bar, p in zip(bars, pct):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%", va="center", fontsize=9)
        save_fig(fig, fig_dir / "04_importancia_features.png")
        metrics["importancia_top15"] = [
            {"feature": names[i], "pct": round(float(100 * imp[i] / imp.sum()), 2)} for i in order[::-1]
        ]

    if plot_provider_r2 and hasattr(model, "feature_importances_"):
        meta = data["meta_te"]
        prov_r2 = {}
        for prov in sorted(meta["provider"].unique()):
            mask = meta["provider"].values == prov
            if mask.sum() < 10:
                continue
            prov_r2[prov] = float(r2_score(data["y_te"][mask], pred_te[mask]))
        if prov_r2:
            from .config import PROV_COL

            meta = data["meta_te"]
            fig, ax = plt.subplots(figsize=(7, 4.5))
            provs = list(prov_r2.keys())
            vals = [prov_r2[p] for p in provs]
            colors = [PROV_COL.get(p, PALETTE[i]) for i, p in enumerate(provs)]
            bars = ax.bar(provs, vals, color=colors, alpha=0.9, edgecolor="white", linewidth=0.8)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("$R^2$ no teste")
            ax.set_title(f"{model_name} — Generalização por provedor")
            for bar, p, v in zip(bars, provs, vals):
                n_p = int((meta["provider"] == p).sum())
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.03,
                    f"{v:.3f}\n($n={n_p}$)",
                    ha="center",
                    fontsize=9,
                    fontweight="bold",
                )
            save_fig(fig, fig_dir / "05_r2_por_provedor.png")
            metrics["r2_por_provedor_teste"] = prov_r2
            metrics["n_teste_por_provedor"] = {
                p: int((meta["provider"] == p).sum()) for p in provs
            }
            save_json(res_dir / "metricas.json", metrics)

    print(
        f"  [{model_name}] R² teste={metrics['teste']['r2']:.4f} | "
        f"MAE={metrics['teste']['mae']:.4f} USD/h | RMSE={metrics['teste']['rmse']:.4f} USD/h"
    )
    return metrics
