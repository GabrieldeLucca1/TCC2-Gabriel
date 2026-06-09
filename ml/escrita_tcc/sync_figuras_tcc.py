"""Copia figuras dos experimentos para ml/escrita_tcc/figuras/."""
from __future__ import annotations

import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
ML = BASE.parent
OUT = BASE / "figuras"

MAPPINGS = [
    (ML / "comparativo" / "figuras" / "regressao_comparacao.png", "regressao_comparacao.png"),
    (ML / "comparativo" / "figuras" / "02_regressao_cv.png", "regressao_cv.png"),
    (ML / "03_xgboost" / "figuras" / "01_real_vs_predito_usd.png", "regressao_xgb_usd.png"),
    (ML / "03_xgboost" / "figuras" / "01_real_vs_predito_log.png", "regressao_xgb_log.png"),
    (ML / "03_xgboost" / "figuras" / "01b_diagnostico_teste_usd.png", "regressao_xgb_diagnostico.png"),
    (ML / "03_xgboost" / "figuras" / "02_residuos_usd.png", "regressao_xgb_residuos.png"),
    (ML / "03_xgboost" / "figuras" / "03_validacao_cruzada_r2.png", "regressao_xgb_cv.png"),
    (ML / "03_xgboost" / "figuras" / "04_importancia_features.png", "regressao_xgb_importancia.png"),
    (ML / "03_xgboost" / "figuras" / "05_r2_por_provedor.png", "regressao_xgb_r2_provedor.png"),
    (ML / "comparativo" / "figuras" / "clustering_silhouette.png", "clustering_silhouette.png"),
    (ML / "comparativo" / "figuras" / "clustering_davies_bouldin.png", "clustering_davies_bouldin.png"),
    (ML / "04_kmeans" / "figuras" / "clustering_inertia.png", "clustering_inertia.png"),
    (ML / "04_kmeans" / "figuras" / "clustering_tamanho_clusters.png", "clustering_tamanho_clusters.png"),
    (ML / "04_kmeans" / "figuras" / "clustering_tamanho_clusters.png", "clustering_perfil_completo.png"),
    (ML / "04_kmeans" / "figuras" / "02_pca_k11.png", "clustering_pca_k11.png"),
    (ML / "04_kmeans" / "figuras" / "05_cluster_vs_category.png", "clustering_categoria_k11.png"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    copied, missing = 0, []
    for src, dst in MAPPINGS:
        if not src.exists():
            missing.append(str(src.relative_to(ML.parent)))
            continue
        shutil.copy2(src, OUT / dst)
        print(f"  {dst}")
        copied += 1
    if missing:
        print("\nArquivos ausentes (rode python ml/run_todos.py antes):")
        for m in missing:
            print(f"  - {m}")
    print(f"\n{copied} figuras copiadas para {OUT}")


if __name__ == "__main__":
    main()
