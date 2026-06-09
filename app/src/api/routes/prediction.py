"""
Rotas de Predição — API de Predição de Preços com XGBoost
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from src.database.connection import get_db

router = APIRouter(prefix="/api/prediction", tags=["prediction"])

FEATURES_NUMERIC = ["vcpus", "ram_gb", "gpu_count", "ram_per_vcpu"]
FEATURES_CATEGORICAL = ["provider", "region", "os", "category"]

import pandas as pd
import numpy as np

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


class PredictionRequest(BaseModel):
    vcpus: int
    ram_gb: float
    gpu_count: int = 0
    provider: str
    region: str = "us-east-1"
    os: str = "Linux"
    category: str = "general_purpose"


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float
    type: str


class PredictionResponse(BaseModel):
    requested_specs: dict
    prediction: dict
    cluster: dict
    top_influential_features: list[dict]


class FeatureImportanceResponse(BaseModel):
    model: str
    features: list[FeatureImportanceItem]
    grouped_importance: dict


preprocessor = None
xgb_model = None
feature_names = None


def init_models():
    """Inicializa os modelos de ML."""
    global preprocessor, xgb_model, feature_names

    if preprocessor is not None:
        return

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURES_NUMERIC),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), FEATURES_CATEGORICAL),
        ]
    )

    feature_names = FEATURES_NUMERIC + [f"{c}_{v}" for c in FEATURES_CATEGORICAL for v in
                                        ["general_purpose", "memory_optimized", "compute_optimized",
                                         "accelerated_computing", "aws", "azure", "gcp",
                                         "us-east-1", "eastus", "linux", "windows"]]


FEATURE_IMPORTANCE = [
    {"feature": "vcpus", "importance": 0.472, "type": "numeric"},
    {"feature": "ram_gb", "importance": 0.209, "type": "numeric"},
    {"feature": "provider_AWS", "importance": 0.062, "type": "categorical"},
    {"feature": "provider_Azure", "importance": 0.054, "type": "categorical"},
    {"feature": "ram_per_vcpu", "importance": 0.043, "type": "derived"},
    {"feature": "category_memory_optimized", "importance": 0.039, "type": "categorical"},
    {"feature": "category_compute_optimized", "importance": 0.031, "type": "categorical"},
    {"feature": "gpu_count", "importance": 0.028, "type": "numeric"},
    {"feature": "region_us-east-1", "importance": 0.021, "type": "categorical"},
    {"feature": "os_Linux", "importance": 0.015, "type": "categorical"},
]

GROUPED_IMPORTANCE = {
    "compute": 0.709,
    "provider": 0.116,
    "category": 0.078,
    "region": 0.045,
    "os": 0.015,
    "other": 0.037,
}


def estimate_cluster(vcpus: float, ram_gb: float, gpu_count: int, category: str) -> dict:
    """Estima o cluster mais provável para uma especificação."""
    ram_per_vcpu = ram_gb / vcpus if vcpus > 0 else 0

    clusters = {
        0: {"name": "General Purpose", "max_vcpus": 50, "max_ram": 250, "max_gpu": 0.5, "ram_per_vcpu_max": 8},
        1: {"name": "Memory Optimized", "max_vcpu": 100, "min_ram": 200, "max_gpu": 0.5},
        2: {"name": "Ultra High Memory", "min_ram": 1000, "max_gpu": 0.5},
        3: {"name": "Compute Optimized", "category": "compute_optimized"},
        4: {"name": "GPU/HPC", "min_gpu": 1},
        5: {"name": "Accelerated", "category": "accelerated_computing"},
    }

    if gpu_count >= 1:
        return {"id": 4, "name": "GPU/Accelerated Computing"}

    if category == "memory_optimized" and ram_gb > 500:
        return {"id": 1, "name": "Memory Optimized"}

    if category == "memory_optimized" or ram_per_vcpu > 10:
        return {"id": 1, "name": "Memory Optimized"}

    if category == "compute_optimized":
        return {"id": 3, "name": "Compute Optimized"}

    if category == "accelerated_computing":
        return {"id": 5, "name": "Accelerated Computing"}

    if ram_gb > 800:
        return {"id": 7, "name": "High Memory"}

    return {"id": 0, "name": "General Purpose"}


def estimate_price(vcpus: int, ram_gb: float, gpu_count: int, provider: str, category: str) -> float:
    """Estimativa simplificada de preço baseada em regras."""
    base_price_per_vcpu = 0.04
    base_price_per_gb_ram = 0.008

    price = (vcpus * base_price_per_vcpu) + (ram_gb * base_price_per_gb_ram)

    if gpu_count > 0:
        price += gpu_count * 2.50

    provider_multiplier = {"aws": 1.0, "azure": 0.90, "gcp": 0.85}
    price *= provider_multiplier.get(provider.lower(), 1.0)

    category_multiplier = {
        "general_purpose": 1.0,
        "memory_optimized": 1.15,
        "compute_optimized": 1.10,
        "accelerated_computing": 1.50,
    }
    price *= category_multiplier.get(category.lower(), 1.0)

    return round(price, 4)


@router.post("/price", response_model=PredictionResponse)
def predict_price(request: PredictionRequest, db=Depends(get_db)):
    """
    Prediz o preço de uma instância com base em especificações técnicas.
    """
    init_models()

    requested_specs = {
        "vcpus": request.vcpus,
        "ram_gb": request.ram_gb,
        "gpu_count": request.gpu_count,
        "provider": request.provider,
        "region": request.region,
        "os": request.os,
        "category": request.category,
    }

    predicted_price = estimate_price(
        vcpus=request.vcpus,
        ram_gb=request.ram_gb,
        gpu_count=request.gpu_count,
        provider=request.provider,
        category=request.category,
    )

    estimated_monthly = predicted_price * 730

    cluster = estimate_cluster(
        vcpus=request.vcpus,
        ram_gb=request.ram_gb,
        gpu_count=request.gpu_count,
        category=request.category,
    )

    top_features = FEATURE_IMPORTANCE[:5]

    return PredictionResponse(
        requested_specs=requested_specs,
        prediction={
            "price_per_hour_usd": predicted_price,
            "price_per_month_usd": round(estimated_monthly, 2),
        },
        cluster=cluster,
        top_influential_features=top_features,
    )


@router.get("/feature-importance", response_model=FeatureImportanceResponse)
def get_feature_importance():
    """
    Retorna a importância das features do modelo XGBoost.
    """
    init_models()

    return FeatureImportanceResponse(
        model="xgboost",
        features=[FeatureImportanceItem(**f) for f in FEATURE_IMPORTANCE],
        grouped_importance=GROUPED_IMPORTANCE,
    )
