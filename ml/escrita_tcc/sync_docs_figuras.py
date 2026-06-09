"""Publica figuras em docs/figuras/ com os nomes usados no tcc_escrita.tex."""
from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs" / "figuras"
EDA = REPO / "ml" / "escrita_tcc" / "figuras"
ML = REPO / "ml"
SCRIPTS_OUT = REPO / "docs" / "scripts" / "output"

# (origem relativa ao repo, nome no LaTeX)
AUTO_MAPPINGS: list[tuple[Path, str]] = [
    (EDA / "distribuicao_precos_linear.png", "on_demand_precos.png"),
    (EDA / "distribuicao_precos_spot_linear.png", "spot_precos.png"),
    (EDA / "boxplot_ondemand_spot.png", "boxplot_ondemand_spot.png"),
    (EDA / "matriz_correlacao.png", "matriz_correlacao.png"),
    (EDA / "regressao_xgb_log.png", "regressao_oficial.png"),
    (EDA / "regressao_xgb_importancia.png", "regresao_xgb_importancia.png"),
    (SCRIPTS_OUT / "diagrama c1.png", "diagrama c1.png"),
    (SCRIPTS_OUT / "cenario2.png", "cenario2.png"),
    (ML / "04_kmeans" / "figuras" / "clustering_distribuicao_k10.png", "clustering_distribuicao_k10.png"),
    (ML / "04_kmeans" / "figuras" / "02_pca_k10.png", "clustering_pca_k10.png"),
    (ML / "04_kmeans" / "figuras" / "clustering_tamanho_clusters.png", "clustering_tamanho_clusters.png"),
    (ML / "comparativo" / "figuras" / "clustering_silhouette.png", "clustering_separacao_k10.png"),
    (ML / "04_kmeans" / "figuras" / "clustering_tamanho_clusters.png", "clustering_perfil_completo.png"),
    (ML / "comparativo" / "figuras" / "regressao_comparacao.png", "regressao_comparacao.png"),
]

MANUAL_ASSETS = [
    "ETL_E_ML.png",
    "AWS.png",
    "Diagrama AWS.png",
    "Azure.png",
    "diagrama_azure.png",
    "GCP.png",
    "diagrama_gcp.png",
]


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    copied, missing = 0, []

    for src, dst in AUTO_MAPPINGS:
        if not src.exists():
            missing.append(str(src.relative_to(REPO)))
            continue
        shutil.copy2(src, DOCS / dst)
        print(f"  {dst}")
        copied += 1

    manual_missing = [name for name in MANUAL_ASSETS if not (DOCS / name).exists()]
    if manual_missing:
        print("\nFiguras manuais ausentes (copie para docs/figuras/ ou docs/figuras/manuais/):")
        for name in manual_missing:
            print(f"  - {name}")
        print("  Ver docs/figuras/manuais/README.md")

    if missing:
        print("\nFiguras automáticas ausentes (rode scripts/replicar_experimentos.py):")
        for m in missing:
            print(f"  - {m}")

    print(f"\n{copied} figuras publicadas em {DOCS}")


if __name__ == "__main__":
    main()
