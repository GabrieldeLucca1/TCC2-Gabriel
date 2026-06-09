"""Orchestrate the full ML training pipeline.

1. Load instances from PostgreSQL
2. Train PricePredictor (ensemble) -> value_ratio, value_label
3. Train InstanceClusterer (auto K) -> cluster_id, pca_x, pca_y
4. Train AnomalyDetector (ISO + LOF) -> anomaly_score, is_deal
5. Save models to ml_models table
6. Update cloud_instances with ML-derived columns
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from src.database.repository import (
    get_all_instances_df,
    save_ml_model,
    update_ml_columns,
)
from src.ml.anomaly import AnomalyDetector
from src.ml.clustering import InstanceClusterer
from src.ml.price_model import PricePredictor

logger = logging.getLogger(__name__)

MIN_INSTANCES_FOR_TRAINING = 50


def train_all(db: Session, use_ensemble: bool = True) -> dict:
    """Run the full training pipeline. Returns a summary dict."""
    df = get_all_instances_df(db)
    if len(df) < MIN_INSTANCES_FOR_TRAINING:
        raise ValueError(
            f"Need at least {MIN_INSTANCES_FOR_TRAINING} instances to train, "
            f"got {len(df)}. Run the ETL pipeline first."
        )

    logger.info("Training pipeline started with %d instances", len(df))
    summary: dict = {"instance_count": len(df)}

    price_model = PricePredictor(use_ensemble=use_ensemble)
    logger.info("Step 1/3: Training PricePredictor (ensemble=%s) ...", use_ensemble)
    fit_metrics = price_model.fit(df)
    cv_metrics = price_model.cross_validate(df)
    cv_temporal = price_model.cross_validate(df, temporal=True)
    feature_importance = price_model.get_feature_importance()

    df = price_model.predict_value_ratios(df)

    save_ml_model(
        db,
        model_type="price_predictor",
        model_binary=price_model.to_bytes(),
        metrics={**fit_metrics, **cv_metrics, **cv_temporal},
        feature_importance=feature_importance,
        hyperparameters={
            "use_ensemble": use_ensemble,
            "n_estimators": price_model.n_estimators,
            "max_depth": price_model.max_depth,
            "learning_rate": price_model.learning_rate,
        },
    )
    summary["price_predictor"] = {**fit_metrics, **cv_metrics, "cv_temporal": cv_temporal}
    logger.info(
        "PricePredictor: R2=%.4f, CV_R2=%.4f (temporal CV R2=%.4f)",
        fit_metrics["r2"], cv_metrics["cv_r2_mean"], cv_temporal["cv_r2_mean"],
    )

    logger.info("Step 2/3: Training InstanceClusterer ...")
    clusterer = InstanceClusterer(
        min_clusters=5,
        max_clusters=min(30, len(df) // 10 or 10),
    )
    df = clusterer.fit_predict(df)

    cluster_metrics = clusterer.get_metrics()
    save_ml_model(
        db,
        model_type="clustering",
        model_binary=clusterer.to_bytes(),
        metrics=cluster_metrics,
        hyperparameters={"n_clusters": clusterer.n_clusters},
    )
    summary["clustering"] = cluster_metrics
    logger.info(
        "Clustering: K=%d (silhouette=%.4f), PCA variance=%.4f",
        cluster_metrics["n_clusters"],
        cluster_metrics["silhouette_score"],
        cluster_metrics["pca_total_variance_explained"],
    )

    logger.info("Step 3/3: Training AnomalyDetector ...")
    anomaly = AnomalyDetector(use_lof=True)
    df = anomaly.fit_predict(df)

    anomaly_metrics = anomaly.get_metrics()
    anomaly_metrics["deals_found"] = int(df["is_deal"].sum())
    anomaly_metrics["anomalies_found"] = int((df["anomaly_score"] < 0).sum())

    save_ml_model(
        db,
        model_type="anomaly_detector",
        model_binary=anomaly.to_bytes(),
        metrics=anomaly_metrics,
        hyperparameters={"contamination": anomaly.contamination},
    )
    summary["anomaly_detector"] = anomaly_metrics
    logger.info(
        "Anomaly detection: %d anomalies, %d deals found",
        anomaly_metrics["anomalies_found"], anomaly_metrics["deals_found"],
    )

    logger.info("Updating %d instances with ML columns ...", len(df))
    updates = []
    for _, row in df.iterrows():
        update = {
            "id": int(row["id"]),
            "cluster_id": int(row["cluster_id"]),
            "pca_x": round(float(row["pca_x"]), 4),
            "pca_y": round(float(row["pca_y"]), 4),
            "value_ratio": round(float(row.get("value_ratio", 1.0)), 4),
            "value_label": row.get("value_label", "Preco justo"),
            "anomaly_score": round(float(row.get("anomaly_score", 0)), 4),
            "is_deal": bool(row.get("is_deal", False)),
        }

        if "effective_price_ratio" in row:
            update["effective_price_ratio"] = round(float(row["effective_price_ratio"]), 4)

        updates.append(update)

    update_ml_columns(db, updates)
    logger.info("Training pipeline completed successfully")

    return summary
