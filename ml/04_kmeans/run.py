"""K-Means — clusterização."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _shared.clustering_runner import run_clustering_experiment

if __name__ == "__main__":
    print("04 — K-Means")
    run_clustering_experiment(
        Path(__file__).resolve().parent,
        "K-Means",
        "kmeans",
    )
