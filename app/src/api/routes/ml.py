"""Routes for ML model information."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.database.connection import get_db
from src.database.repository import get_all_active_models_info, load_active_ml_model
from src.ml.price_model import PricePredictor

router = APIRouter(prefix="/api", tags=["ml"])


@router.get("/feature-importance")
def feature_importance(db: Session = Depends(get_db)):
    model_row = load_active_ml_model(db, "price_predictor")
    if not model_row:
        return {"features": {}, "message": "Price model not trained yet"}

    fi = model_row.feature_importance or {}
    return {"features": fi}


@router.get("/model-info")
def model_info(db: Session = Depends(get_db)):
    models = get_all_active_models_info(db)
    return {"models": models}


@router.get("/value-distribution")
def value_distribution(db: Session = Depends(get_db)):
    """Distribution of value labels across instances."""
    from sqlalchemy import func, select
    from src.database.models import CloudInstance

    rows = (
        db.query(CloudInstance.value_label, func.count(CloudInstance.id))
        .filter(CloudInstance.value_label.isnot(None))
        .group_by(CloudInstance.value_label)
        .all()
    )
    total = sum(c for _, c in rows)
    distribution = {
        label: {"count": count, "percentage": round(count / total * 100, 1) if total else 0}
        for label, count in rows
    }
    return {"distribution": distribution, "total": total}
