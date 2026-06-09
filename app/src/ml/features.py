"""Feature engineering for ML models.

Builds numeric + encoded feature matrices from the cloud_instances table.
Enhanced with more features for better model performance.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

NUMERIC_FEATURES = [
    "vcpus",
    "ram_gb",
    "ram_per_vcpu",
    "cost_per_vcpu_hour",
    "cost_per_gb_ram_hour",
    "gpu_count",
    "price_per_vcpu",
    "price_per_ram_gb",
]

CATEGORICAL_FEATURES = ["provider", "os", "region", "category"]

CLUSTER_FEATURES = [
    "vcpus",
    "ram_gb",
    "price_per_hour_usd",
    "ram_per_vcpu",
    "cost_per_vcpu_hour",
    "cost_per_gb_ram_hour",
    "price_per_vcpu",
    "price_per_ram_gb",
]

ANOMALY_FEATURES = [
    "vcpus",
    "ram_gb",
    "price_per_hour_usd",
    "cost_per_vcpu_hour",
    "cost_per_gb_ram_hour",
    "ram_per_vcpu",
    "price_per_vcpu",
    "price_per_ram_gb",
]

WORKLOAD_FEATURES = [
    "vcpus",
    "ram_gb",
    "ram_per_vcpu",
    "cost_per_vcpu_hour",
    "cost_per_gb_ram_hour",
]


class FeatureBuilder:
    """Prepare feature matrices for the ML pipeline."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self._fitted = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on data and return the full feature matrix (numeric + encoded)."""
        numeric = df[NUMERIC_FEATURES].fillna(0).values
        categorical = df[CATEGORICAL_FEATURES].fillna("unknown").values

        numeric_scaled = self.scaler.fit_transform(numeric)
        cat_encoded = self.encoder.fit_transform(categorical)

        self._fitted = True
        return np.hstack([numeric_scaled, cat_encoded])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        numeric = df[NUMERIC_FEATURES].fillna(0).values
        categorical = df[CATEGORICAL_FEATURES].fillna("unknown").values

        numeric_scaled = self.scaler.transform(numeric)
        cat_encoded = self.encoder.transform(categorical)
        return np.hstack([numeric_scaled, cat_encoded])

    def get_feature_names(self) -> list[str]:
        cat_names = list(self.encoder.get_feature_names_out(CATEGORICAL_FEATURES))
        return NUMERIC_FEATURES + cat_names

    def scale_cluster_features(self, df: pd.DataFrame) -> np.ndarray:
        """Return scaled cluster features."""
        return StandardScaler().fit_transform(
            df[CLUSTER_FEATURES].fillna(0).values
        )

    def get_anomaly_matrix(self, df: pd.DataFrame) -> np.ndarray:
        return df[ANOMALY_FEATURES].fillna(0).values

    def get_workload_matrix(self, df: pd.DataFrame) -> np.ndarray:
        return df[WORKLOAD_FEATURES].fillna(0).values


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to the dataframe."""
    result = df.copy()

    result["ram_per_vcpu"] = result["ram_gb"] / result["vcpus"].replace(0, 1)
    result["cost_per_vcpu_hour"] = (
        result["price_per_hour_usd"] / result["vcpus"].replace(0, 1)
    )
    result["cost_per_gb_ram_hour"] = (
        result["price_per_hour_usd"] / result["ram_gb"].replace(0, 1)
    )
    result["price_per_vcpu"] = result["cost_per_vcpu_hour"]
    result["price_per_ram_gb"] = result["cost_per_gb_ram_hour"]

    result["compute_density"] = result["vcpus"] * result["ram_per_vcpu"]
    result["price_efficiency"] = (
        result["vcpus"] * result["ram_gb"] / result["price_per_hour_usd"].replace(0, 1)
    )

    return result
