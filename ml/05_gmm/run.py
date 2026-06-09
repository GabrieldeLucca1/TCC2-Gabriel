"""GMM — comparativo de clusterização."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _shared.clustering_runner import run_clustering_experiment

if __name__ == "__main__":
    print("05 — Gaussian Mixture Model (GMM)")
    run_clustering_experiment(
        Path(__file__).resolve().parent,
        "GMM",
        "gmm",
    )
