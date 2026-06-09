"""Métricas e persistência de resultados."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def clustering_row(k: int, X: np.ndarray, labels: np.ndarray, inertia: float | None = None) -> dict:
    n = len(X)
    _, counts = np.unique(labels, return_counts=True)
    sample = min(5000, n)
    row = {
        "k": k,
        "silhouette": float(silhouette_score(X, labels, sample_size=sample, random_state=42)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        "maior_cluster_pct": float(100.0 * counts.max() / n),
    }
    if inertia is not None:
        row["inertia"] = float(inertia)
    return row


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
