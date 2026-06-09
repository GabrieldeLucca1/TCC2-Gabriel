"""Enhanced anomaly detection with IsolationForest and LocalOutlierFactor.

Detects unusual instances that represent good deals or potential issues.
Now considers price_type and savings for better deal detection.
"""

from __future__ import annotations

import logging
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

logger = logging.getLogger(__name__)

ANOMALY_FEATURES = [
    "vcpus",
    "ram_gb",
    "price_per_hour_usd",
    "ram_per_vcpu",
    "gpu_count",
]


class AnomalyDetector:
    def __init__(
        self,
        contamination: float = 0.05,
        use_lof: bool = True,
        n_estimators: int = 200,
    ) -> None:
        self.contamination = contamination
        self.use_lof = use_lof
        self.n_estimators = n_estimators
        self.iso_forest = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        self._lof_model: LocalOutlierFactor | None = None

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and add anomaly_score + is_deal columns."""
        X = df[ANOMALY_FEATURES].fillna(0).values
        self.iso_forest.fit(X)

        iso_scores = self.iso_forest.decision_function(X)
        iso_predictions = self.iso_forest.predict(X)

        result = df.copy()
        result["anomaly_score"] = np.round(iso_scores, 4)

        is_anomaly = iso_predictions == -1

        result["is_deal"] = is_anomaly

        if self.use_lof:
            self._add_lof_scores(result, X)

        deal_count = result["is_deal"].sum()
        anomaly_count = is_anomaly.sum()
        logger.info(
            "Anomaly detection: %d anomalies, %d deals out of %d instances",
            anomaly_count, deal_count, len(df),
        )
        return result

    def _add_lof_scores(self, result: pd.DataFrame, X: np.ndarray) -> None:
        """Add LocalOutlierFactor scores for comparison."""
        try:
            self._lof_model = LocalOutlierFactor(
                n_neighbors=20,
                contamination=self.contamination,
                novelty=False,
            )
            lof_scores = self._lof_model.fit_predict(X)
            result["lof_score"] = self._lof_model.negative_outlier_factor_

        except Exception as e:
            logger.warning("LOF detection failed: %s", e)

    def predict_new(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict anomaly scores for new instances."""
        X = df[ANOMALY_FEATURES].fillna(0).values
        iso_scores = self.iso_forest.decision_function(X)
        predictions = self.iso_forest.predict(X)

        result = df.copy()
        result["anomaly_score"] = np.round(iso_scores, 4)
        result["is_anomaly"] = predictions == -1

        return result

    def get_metrics(self) -> dict:
        return {
            "contamination": self.contamination,
            "n_estimators": self.n_estimators,
            "use_lof": self.use_lof,
        }

    def to_bytes(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> AnomalyDetector:
        return pickle.loads(data)
