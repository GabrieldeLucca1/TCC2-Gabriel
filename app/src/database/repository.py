from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Sequence

import pandas as pd
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from src.database.models import (
    CloudInstance,
    ExtractionRun,
    FinalVersion,
    MLModel,
    RecommendationLog,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Extraction runs
# ---------------------------------------------------------------------------

def create_extraction_run(db: Session, provider: str) -> ExtractionRun:
    run = ExtractionRun(provider=provider, status="running")
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def finish_extraction_run(
    db: Session,
    run: ExtractionRun,
    *,
    instance_count: int,
    status: str = "completed",
    error: str | None = None,
) -> None:
    run.finished_at = datetime.now(timezone.utc)
    run.instance_count = instance_count
    run.status = status
    run.error_message = error
    db.commit()


# ---------------------------------------------------------------------------
# Cloud instances
# ---------------------------------------------------------------------------

def bulk_insert_instances(
    db: Session, instances: list[dict], run_id: int
) -> int:
    if not instances:
        return 0

    for inst in instances:
        inst["extraction_run_id"] = run_id

    db.bulk_insert_mappings(CloudInstance, instances)  # type: ignore[arg-type]
    db.commit()
    return len(instances)


def bulk_insert_final_version(
    db: Session, instances: list[dict], run_id: int
) -> int:
    if not instances:
        return 0

    for inst in instances:
        inst["extraction_run_id"] = run_id

    db.bulk_insert_mappings(FinalVersion, instances)  # type: ignore[arg-type]
    db.commit()
    return len(instances)


def delete_instances_by_provider(db: Session, provider: str) -> int:
    result = db.query(CloudInstance).filter(
        CloudInstance.provider == provider
    ).delete()
    db.commit()
    return result


def delete_final_version_by_provider(db: Session, provider: str) -> int:
    result = db.query(FinalVersion).filter(
        FinalVersion.provider == provider
    ).delete()
    db.commit()
    return result


def get_all_instances_df(db: Session) -> pd.DataFrame:
    rows = db.execute(select(CloudInstance)).scalars().all()
    if not rows:
        return pd.DataFrame()

    data = [
        {c.name: getattr(r, c.name) for c in CloudInstance.__table__.columns}
        for r in rows
    ]
    return pd.DataFrame(data)


def get_instance_count(db: Session) -> int:
    return db.scalar(select(func.count(CloudInstance.id))) or 0


def get_stats(db: Session) -> dict:
    total = get_instance_count(db)
    if total == 0:
        return {"total_instances": 0, "providers": {}, "regions": []}

    providers_q = (
        db.query(CloudInstance.provider, func.count(CloudInstance.id))
        .group_by(CloudInstance.provider)
        .all()
    )
    providers = {p: c for p, c in providers_q}

    regions = [
        r[0]
        for r in db.query(CloudInstance.region).distinct().order_by(CloudInstance.region).all()
    ]

    price_min = db.scalar(select(func.min(CloudInstance.price_per_hour_usd))) or 0
    price_max = db.scalar(select(func.max(CloudInstance.price_per_hour_usd))) or 0
    vcpu_max = db.scalar(select(func.max(CloudInstance.vcpus))) or 0
    ram_max = db.scalar(select(func.max(CloudInstance.ram_gb))) or 0

    return {
        "total_instances": total,
        "providers": providers,
        "regions": regions,
        "price_range": {"min": round(price_min, 4), "max": round(price_max, 4)},
        "vcpu_max": vcpu_max,
        "ram_max": round(ram_max, 1),
    }


def update_ml_columns(db: Session, updates: list[dict]) -> None:
    """Batch-update ML-derived columns on cloud_instances.

    Each dict must have 'id' plus any subset of cluster_id, pca_x, pca_y,
    value_ratio, value_label, anomaly_score, is_deal.
    """
    if not updates:
        return
    db.execute(update(CloudInstance), updates)
    db.commit()


# ---------------------------------------------------------------------------
# ML models
# ---------------------------------------------------------------------------

def save_ml_model(
    db: Session,
    *,
    model_type: str,
    model_binary: bytes,
    metrics: dict | None = None,
    feature_importance: dict | None = None,
    hyperparameters: dict | None = None,
) -> MLModel:
    db.query(MLModel).filter(
        MLModel.model_type == model_type, MLModel.is_active == True  # noqa: E712
    ).update({"is_active": False})

    m = MLModel(
        model_type=model_type,
        model_binary=model_binary,
        metrics=metrics,
        feature_importance=feature_importance,
        hyperparameters=hyperparameters,
        is_active=True,
    )
    db.add(m)
    db.commit()
    db.refresh(m)
    return m


def load_active_ml_model(db: Session, model_type: str) -> MLModel | None:
    return db.scalar(
        select(MLModel)
        .where(MLModel.model_type == model_type, MLModel.is_active == True)  # noqa: E712
        .order_by(MLModel.trained_at.desc())
    )


def get_all_active_models_info(db: Session) -> list[dict]:
    rows = (
        db.query(MLModel)
        .filter(MLModel.is_active == True)  # noqa: E712
        .order_by(MLModel.model_type)
        .all()
    )
    return [
        {
            "model_type": m.model_type,
            "trained_at": m.trained_at.isoformat() if m.trained_at else None,
            "metrics": m.metrics,
            "feature_importance": m.feature_importance,
            "hyperparameters": m.hyperparameters,
        }
        for m in rows
    ]


# ---------------------------------------------------------------------------
# Recommendation log
# ---------------------------------------------------------------------------

def log_recommendation(db: Session, params: dict, results: dict) -> None:
    entry = RecommendationLog(request_params=params, results=results)
    db.add(entry)
    db.commit()
