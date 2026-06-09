"""Compara métricas ML antes e depois da correção de preços AWS."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKUP = ROOT / "resultados_antes_correcao_precos"


def load(name: str) -> dict:
    return json.loads((BACKUP / name).read_text(encoding="utf-8"))


def load_new(folder: str) -> dict:
    return json.loads((ROOT / folder / "resultados" / "metricas.json").read_text(encoding="utf-8"))


def main() -> None:
    models = [
        ("01_regressao_linear", "Ridge"),
        ("02_random_forest", "Random Forest"),
        ("03_xgboost", "XGBoost"),
    ]

    print("=== REGRESSÃO — conjunto de teste ===")
    header = (
        f"{'Modelo':<16} {'R² log':>8} {'→':>3} {'R² log':>8} {'Δ':>8} "
        f"{'MAE log':>8} {'→':>3} {'MAE log':>8} {'R² USD':>8} {'→':>3} {'R² USD':>8}"
    )
    print(header)
    print("-" * len(header))

    for folder, name in models:
        old = load(f"{folder}_resultados_metricas.json")
        new = load_new(folder)
        ot, nt = old["teste"], new["teste"]
        print(
            f"{name:<16} {ot['r2_log']:8.4f}  →  {nt['r2_log']:8.4f} {nt['r2_log']-ot['r2_log']:+8.4f} "
            f"{ot['mae_log']:8.4f}  →  {nt['mae_log']:8.4f} "
            f"{ot['r2_usd']:8.4f}  →  {nt['r2_usd']:8.4f}"
        )

    print("\n=== REGRESSÃO — validação cruzada (R² médio) ===")
    for folder, name in models:
        old = load(f"{folder}_resultados_metricas.json")
        new = load_new(folder)
        o = old["validacao_cruzada"]["r2_media"]
        n = new["validacao_cruzada"]["r2_media"]
        print(f"  {name:<16} {o:.4f} → {n:.4f}  ({n - o:+.4f})")

    print("\n=== XGBoost — R² por provedor (teste) ===")
    old_x = load("03_xgboost_resultados_metricas.json")
    new_x = load_new("03_xgboost")
    for prov in ("AWS", "Azure", "GCP"):
        o = old_x["r2_por_provedor_teste"][prov]
        n = new_x["r2_por_provedor_teste"][prov]
        print(f"  {prov:<6} {o:.4f} → {n:.4f}  ({n - o:+.4f})")

    print("\n=== CLUSTERIZAÇÃO ===")
    for folder, name in (("04_kmeans", "K-Means"), ("05_gmm", "GMM")):
        old = load(f"{folder}_resultados_metricas.json")
        new = load_new(folder)
        print(f"  {name}:")
        print(
            f"    melhor Silhueta: K={old['melhor_k_silhouette']} ({old['melhor_silhouette']:.4f}) "
            f"→ K={new['melhor_k_silhouette']} ({new['melhor_silhouette']:.4f})"
        )
        print(
            f"    K=10 Silhueta: {old['k10_silhouette']:.4f} → {new['k10_silhouette']:.4f} "
            f"({new['k10_silhouette'] - old['k10_silhouette']:+.4f})"
        )


if __name__ == "__main__":
    main()
