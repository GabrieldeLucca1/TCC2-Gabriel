"""Unit tests for the ML models: PricePredictor, InstanceClusterer, AnomalyDetector.

Validates:
- Training doesn't crash
- Predictions have correct shape/range
- Serialization round-trip
- Feature importance output
- Cluster assignments and PCA dimensions
- Anomaly detection labels
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.price_model import PricePredictor, VALUE_LABELS
from src.ml.clustering import InstanceClusterer
from src.ml.anomaly import AnomalyDetector


class TestPricePredictor:

    @pytest.fixture
    def trained_model(self, sample_df_linux: pd.DataFrame):
        model = PricePredictor()
        model.fit(sample_df_linux)
        return model, sample_df_linux

    def test_fit_returns_metrics(self, sample_df_linux: pd.DataFrame):
        model = PricePredictor()
        metrics = model.fit(sample_df_linux)
        assert "r2" in metrics
        assert "mae" in metrics
        assert "rmse" in metrics
        assert metrics["r2"] > 0, "R² should be positive on training data"
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= 0

    def test_cross_validate(self, sample_df_linux: pd.DataFrame):
        model = PricePredictor()
        model.fit(sample_df_linux)
        cv = model.cross_validate(sample_df_linux)
        assert "cv_r2_mean" in cv
        assert "cv_r2_std" in cv
        assert "cv_mae_mean" in cv
        assert "cv_rmse_mean" in cv

    def test_predict_value_ratios_columns(self, trained_model):
        model, df = trained_model
        result = model.predict_value_ratios(df)
        assert "value_ratio" in result.columns
        assert "value_label" in result.columns
        assert len(result) == len(df)

    def test_value_ratio_positive(self, trained_model):
        model, df = trained_model
        result = model.predict_value_ratios(df)
        assert (result["value_ratio"] > 0).all(), "All value ratios should be positive"

    def test_value_labels_valid(self, trained_model):
        model, df = trained_model
        result = model.predict_value_ratios(df)
        valid_labels = {label for _, label in VALUE_LABELS}
        assert result["value_label"].isin(valid_labels).all()

    def test_feature_importance_keys(self, trained_model):
        model, _ = trained_model
        fi = model.get_feature_importance()
        assert len(fi) > 0
        assert "vcpus" in fi or any("vcpus" in k for k in fi)
        assert all(isinstance(v, float) for v in fi.values())
        total = sum(fi.values())
        assert abs(total - 1.0) < 0.01, f"Importances should sum to ~1.0, got {total}"

    def test_serialization_roundtrip(self, trained_model):
        model, df = trained_model
        data = model.to_bytes()
        loaded = PricePredictor.from_bytes(data)

        original_result = model.predict_value_ratios(df)
        loaded_result = loaded.predict_value_ratios(df)

        np.testing.assert_array_almost_equal(
            original_result["value_ratio"].values,
            loaded_result["value_ratio"].values,
            decimal=4,
        )


class TestInstanceClusterer:

    @pytest.fixture
    def clusterer(self):
        return InstanceClusterer(n_clusters=5)

    def test_fit_predict_adds_columns(self, clusterer, sample_df_linux: pd.DataFrame):
        result = clusterer.fit_predict(sample_df_linux)
        assert "cluster_id" in result.columns
        assert "pca_x" in result.columns
        assert "pca_y" in result.columns
        assert len(result) == len(sample_df_linux)

    def test_cluster_ids_valid(self, clusterer, sample_df_linux: pd.DataFrame):
        result = clusterer.fit_predict(sample_df_linux)
        assert result["cluster_id"].between(0, 4).all()
        assert result["cluster_id"].nunique() >= 2, "Should have at least 2 populated clusters"

    def test_pca_coordinates_finite(self, clusterer, sample_df_linux: pd.DataFrame):
        result = clusterer.fit_predict(sample_df_linux)
        assert np.isfinite(result["pca_x"]).all()
        assert np.isfinite(result["pca_y"]).all()

    def test_find_alternatives(self, clusterer, sample_df_linux: pd.DataFrame):
        result = clusterer.fit_predict(sample_df_linux)
        first_id = result.iloc[0]["id"]
        alts = clusterer.find_alternatives(result, int(first_id), top_n=3)

        if not alts.empty:
            assert "similarity" in alts.columns
            assert (alts["similarity"] >= 0).all()
            assert (alts["similarity"] <= 1).all()
            assert len(alts) <= 3

    def test_find_alternatives_excludes_self(self, clusterer, sample_df_linux: pd.DataFrame):
        result = clusterer.fit_predict(sample_df_linux)
        first_id = int(result.iloc[0]["id"])
        alts = clusterer.find_alternatives(result, first_id, top_n=5)
        if not alts.empty:
            assert first_id not in alts["id"].values

    def test_metrics(self, clusterer, sample_df_linux: pd.DataFrame):
        clusterer.fit_predict(sample_df_linux)
        metrics = clusterer.get_metrics()
        assert "n_clusters" in metrics
        assert "inertia" in metrics
        assert "pca_explained_variance" in metrics
        assert metrics["n_clusters"] == 5
        assert metrics["inertia"] > 0
        assert len(metrics["pca_explained_variance"]) == 2

    def test_serialization_roundtrip(self, clusterer, sample_df_linux: pd.DataFrame):
        result = clusterer.fit_predict(sample_df_linux)
        data = clusterer.to_bytes()
        loaded = InstanceClusterer.from_bytes(data)

        loaded_metrics = loaded.get_metrics()
        assert loaded_metrics["n_clusters"] == 5


class TestAnomalyDetector:

    @pytest.fixture
    def detector(self):
        return AnomalyDetector(contamination=0.10)

    def test_fit_predict_adds_columns(self, detector, sample_df_linux: pd.DataFrame):
        df = sample_df_linux.copy()
        df["value_ratio"] = 1.0
        result = detector.fit_predict(df)
        assert "anomaly_score" in result.columns
        assert "is_deal" in result.columns
        assert len(result) == len(df)

    def test_anomaly_scores_finite(self, detector, sample_df_linux: pd.DataFrame):
        df = sample_df_linux.copy()
        df["value_ratio"] = 1.0
        result = detector.fit_predict(df)
        assert np.isfinite(result["anomaly_score"]).all()

    def test_is_deal_boolean(self, detector, sample_df_linux: pd.DataFrame):
        df = sample_df_linux.copy()
        df["value_ratio"] = 1.0
        result = detector.fit_predict(df)
        assert result["is_deal"].dtype == bool

    def test_deals_require_high_value_ratio(self, sample_df_linux: pd.DataFrame):
        """Deals must be anomalies AND have value_ratio > 1.1."""
        detector = AnomalyDetector(contamination=0.10)
        df = sample_df_linux.copy()
        df["value_ratio"] = 0.5  # all low value ratio
        result = detector.fit_predict(df)
        assert result["is_deal"].sum() == 0, "No deals should exist when value_ratio is low"

    def test_metrics(self, detector, sample_df_linux: pd.DataFrame):
        df = sample_df_linux.copy()
        df["value_ratio"] = 1.0
        detector.fit_predict(df)
        metrics = detector.get_metrics()
        assert "contamination" in metrics
        assert metrics["contamination"] == 0.10

    def test_serialization(self, detector, sample_df_linux: pd.DataFrame):
        df = sample_df_linux.copy()
        df["value_ratio"] = 1.0
        detector.fit_predict(df)

        data = detector.to_bytes()
        loaded = AnomalyDetector.from_bytes(data)
        assert loaded.contamination == 0.10
