"""Enhanced KMeans clustering + PCA dimensionality reduction for instance grouping.

Uses more features including price_per_vcpu, price_per_ram_gb, and GPU info.
Supports automatic K selection using silhouette score.
"""

from __future__ import annotations

import logging
import pickle

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

CLUSTER_FEATURES = [
    "vcpus",
    "ram_gb",
    "price_per_hour_usd",
    "ram_per_vcpu",
    "gpu_count",
]


class InstanceClusterer:
    def __init__(
        self,
        n_clusters: int | None = None,
        min_clusters: int = 5,
        max_clusters: int = 30,
    ) -> None:
        self.n_clusters = n_clusters
        self.min_clusters = min_clusters
        self.max_clusters = max_clusters
        self.kmeans = KMeans(random_state=42, n_init=10)
        self.pca = PCA(n_components=2, random_state=42)
        self.scaler = StandardScaler()
        self._best_silhouette: float = -1

    def _find_optimal_k(self, X_scaled: np.ndarray) -> int:
        """Find optimal K using silhouette score."""
        if len(X_scaled) < self.max_clusters:
            self.max_clusters = len(X_scaled) - 1

        best_k = self.min_clusters
        best_score = -1

        for k in range(self.min_clusters, min(self.max_clusters + 1, len(X_scaled))):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_scaled)
            score = silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)))

            if score > best_score:
                best_score = score
                best_k = k

        logger.info("Optimal K=%d with silhouette=%.4f", best_k, best_score)
        self._best_silhouette = best_score
        return best_k

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit clustering + PCA and return df with cluster_id, pca_x, pca_y."""
        X = df[CLUSTER_FEATURES].fillna(0).values
        X_scaled = self.scaler.fit_transform(X)

        if self.n_clusters is None:
            self.n_clusters = self._find_optimal_k(X_scaled)
            self.kmeans = KMeans(
                n_clusters=self.n_clusters, random_state=42, n_init=10
            )

        self.kmeans.fit(X_scaled)
        coords = self.pca.fit_transform(X_scaled)

        labels = self.kmeans.labels_

        result = df.copy()
        result["cluster_id"] = labels
        result["pca_x"] = np.round(coords[:, 0], 4)
        result["pca_y"] = np.round(coords[:, 1], 4)

        self._calculate_cluster_stats(result)

        logger.info(
            "Clustering: %d instances -> %d clusters (inertia=%.1f, silhouette=%.4f)",
            len(df), self.n_clusters, self.kmeans.inertia_, self._best_silhouette,
        )
        return result

    def _calculate_cluster_stats(self, df: pd.DataFrame) -> None:
        """Calculate statistics per cluster for better interpretation."""
        cluster_stats = df.groupby("cluster_id").agg({
            "price_per_hour_usd": ["mean", "std", "min", "max"],
            "vcpus": "mean",
            "ram_gb": "mean",
        }).round(4)

        cluster_stats.columns = [
            "cluster_avg_price",
            "cluster_std_price",
            "cluster_min_price",
            "cluster_max_price",
            "cluster_avg_vcpus",
            "cluster_avg_ram_gb",
        ]

        self.cluster_stats = cluster_stats.to_dict(orient="index")

    def find_alternatives(
        self, df: pd.DataFrame, instance_id: int, top_n: int = 5
    ) -> pd.DataFrame:
        """Find similar instances in the same cluster by feature distance."""
        row = df[df["id"] == instance_id]
        if row.empty:
            return pd.DataFrame()

        cluster = row.iloc[0]["cluster_id"]
        same_cluster = df[
            (df["cluster_id"] == cluster) & (df["id"] != instance_id)
        ].copy()

        if same_cluster.empty:
            return pd.DataFrame()

        ref = row[CLUSTER_FEATURES].fillna(0).values
        candidates = same_cluster[CLUSTER_FEATURES].fillna(0).values
        distances = np.linalg.norm(candidates - ref, axis=1)

        same_cluster["similarity"] = 1.0 / (1.0 + distances)
        return same_cluster.nlargest(top_n, "similarity")

    def find_cross_provider_alternatives(
        self, df: pd.DataFrame, instance_id: int, top_n: int = 5
    ) -> pd.DataFrame:
        """Find similar instances from DIFFERENT providers in same cluster."""
        row = df[df["id"] == instance_id]
        if row.empty:
            return pd.DataFrame()

        cluster = row.iloc[0]["cluster_id"]
        original_provider = row.iloc[0]["provider"]

        different_provider = df[
            (df["cluster_id"] == cluster)
            & (df["provider"] != original_provider)
            & (df["id"] != instance_id)
        ].copy()

        if different_provider.empty:
            return pd.DataFrame()

        ref = row[CLUSTER_FEATURES].fillna(0).values
        candidates = different_provider[CLUSTER_FEATURES].fillna(0).values
        distances = np.linalg.norm(candidates - ref, axis=1)

        different_provider["similarity"] = 1.0 / (1.0 + distances)
        different_provider["price_diff_pct"] = (
            (different_provider["price_per_hour_usd"] - row.iloc[0]["price_per_hour_usd"])
            / row.iloc[0]["price_per_hour_usd"] * 100
        ).round(2)

        return different_provider.nlargest(top_n, "similarity")

    def get_metrics(self) -> dict:
        return {
            "n_clusters": self.n_clusters,
            "inertia": round(float(self.kmeans.inertia_), 2),
            "silhouette_score": round(self._best_silhouette, 4),
            "pca_explained_variance": [
                round(float(v), 4) for v in self.pca.explained_variance_ratio_
            ],
            "pca_total_variance_explained": round(
                float(sum(self.pca.explained_variance_ratio_)), 4
            ),
        }

    def to_bytes(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> InstanceClusterer:
        return pickle.loads(data)
