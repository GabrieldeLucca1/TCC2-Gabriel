"""Routes for ML-powered recommendations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.api.schemas import (
    PricePredictionRequest,
    PricePredictionResponse,
    RecommendRequest,
    RecommendResponse,
)
from src.database.connection import get_db
from src.database.repository import get_all_instances_df, log_recommendation
from src.ml.clustering import InstanceClusterer
from src.ml.price_model import PricePredictor
from src.ml.recommender import WORKLOAD_PROFILES, recommend
from src.iac.terraform import generate_terraform

router = APIRouter(prefix="/api", tags=["recommendations"])

_clusterer: InstanceClusterer | None = None
_price_predictor: PricePredictor | None = None


def _get_price_predictor(db: Session) -> PricePredictor | None:
    global _price_predictor
    if _price_predictor is not None:
        return _price_predictor

    from src.database.repository import load_active_ml_model
    model_row = load_active_ml_model(db, "price_predictor")
    if model_row and model_row.model_binary:
        import pickle
        _price_predictor = pickle.loads(model_row.model_binary)
    return _price_predictor


def _get_clusterer(db: Session) -> InstanceClusterer | None:
    global _clusterer
    if _clusterer is not None:
        return _clusterer

    from src.database.repository import load_active_ml_model

    model_row = load_active_ml_model(db, "clustering")
    if model_row and model_row.model_binary:
        _clusterer = InstanceClusterer.from_bytes(model_row.model_binary)
    return _clusterer


@router.post("/recommend", response_model=RecommendResponse)
def get_recommendations(req: RecommendRequest, db: Session = Depends(get_db)):
    df = get_all_instances_df(db)
    if df.empty:
        return RecommendResponse(
            recommendations=[], total_candidates=0,
            workload_type=req.workload_type, weights=WORKLOAD_PROFILES.get(req.workload_type, {}),
        )

    results = recommend(
        df,
        min_vcpus=req.min_vcpus,
        min_ram_gb=req.min_ram_gb,
        max_monthly_budget=req.max_monthly_budget,
        usage_hours_per_day=req.usage_hours_per_day,
        workload_type=req.workload_type,
        os=req.os,
        providers=req.providers,
        regions=req.regions,
        price_types=req.price_types,
        top_n=req.top_n,
    )

    log_recommendation(db, req.model_dump(), {"count": len(results)})

    weights = WORKLOAD_PROFILES.get(req.workload_type, WORKLOAD_PROFILES["general"])
    return RecommendResponse(
        recommendations=results,
        total_candidates=len(results),
        workload_type=req.workload_type,
        weights=weights,
    )


@router.post("/predict-price", response_model=PricePredictionResponse)
def predict_price(req: PricePredictionRequest, db: Session = Depends(get_db)):
    predictor = _get_price_predictor(db)
    if predictor is None:
        raise HTTPException(status_code=500, detail="Price predictor model not trained")

    fair_price_per_hour = predictor.predict_custom(
        vcpus=req.vcpus,
        ram_gb=req.ram_gb,
        gpu_count=req.gpu_count,
        provider=req.provider,
        region=req.region,
        os=req.os,
    )

    fair_price_per_month = fair_price_per_hour * req.usage_hours_per_day * 30

    value_ratio = None
    value_label = None
    monthly_savings = None
    savings_pct = None
    message = "Preço justo estimado com sucesso."
    
    cheaper_same = 0
    cheaper_other = 0

    if req.current_monthly_price:
        # Check database for real cheaper options matching the specs
        df = get_all_instances_df(db)
        if not df.empty:
            max_hourly_price = req.current_monthly_price / (req.usage_hours_per_day * 30)
            valid_df = df[
                (df['vcpus'] >= req.vcpus) &
                (df['ram_gb'] >= req.ram_gb) &
                (df['os'].str.lower() == req.os.lower()) &
                (df['price_per_hour_usd'] < max_hourly_price)
            ]
            cheaper_same = len(valid_df[valid_df['provider'] == req.provider])
            cheaper_other = len(valid_df[valid_df['provider'] != req.provider])

        value_ratio = fair_price_per_month / req.current_monthly_price
        monthly_savings = req.current_monthly_price - fair_price_per_month
        savings_pct = (monthly_savings / req.current_monthly_price) * 100

        if value_ratio > 1.1:
            value_label = "Excelente valor"
            message = f"Você está pagando menos que o preço justo de mercado! Excelente negócio."
        elif value_ratio >= 0.9:
            value_label = "Preço justo"
            message = f"O valor que você paga está dentro da média do mercado global."
        else:
            value_label = "Caro"
            message = f"Você está pagando acima da média do mercado. Existem opções até {abs(savings_pct):.1f}% mais baratas."

    return PricePredictionResponse(
        fair_price_per_hour=fair_price_per_hour,
        fair_price_per_month=fair_price_per_month,
        current_price_per_month=req.current_monthly_price,
        value_ratio=value_ratio,
        value_label=value_label,
        monthly_savings=monthly_savings,
        savings_pct=savings_pct,
        message=message,
        cheaper_options_same_provider=cheaper_same,
        cheaper_options_other_providers=cheaper_other,
    )


@router.get("/alternatives/{instance_id}")
def get_alternatives(
    instance_id: int,
    top_n: int = 5,
    db: Session = Depends(get_db),
):
    clusterer = _get_clusterer(db)
    if clusterer is None:
        return {"alternatives": [], "message": "Clustering model not trained yet"}

    df = get_all_instances_df(db)
    if df.empty:
        return {"alternatives": []}

    alts = clusterer.find_alternatives(df, instance_id, top_n=top_n)
    if alts.empty:
        return {"alternatives": []}

    cols = [
        "id", "provider", "instance_type", "vcpus", "ram_gb",
        "price_per_hour_usd", "price_per_month_usd", "region",
        "os", "category", "value_label", "is_deal", "similarity",
    ]
    available = [c for c in cols if c in alts.columns]
    return {"alternatives": alts[available].to_dict(orient="records")}


@router.get("/iac/{instance_id}")
def get_iac(instance_id: int, db: Session = Depends(get_db)):
    """Gera código Terraform (IaC) para uma instância específica."""
    df = get_all_instances_df(db)
    if df.empty:
        raise HTTPException(status_code=404, detail="Database empty")
        
    instance_df = df[df["id"] == instance_id]
    if instance_df.empty:
        raise HTTPException(status_code=404, detail="Instance not found")
        
    instance_dict = instance_df.iloc[0].to_dict()
    
    terraform_code = generate_terraform(instance_dict)
    
    return {
        "iac_type": "terraform",
        "provider": instance_dict.get("provider", ""),
        "code": terraform_code
    }


@router.get("/scenarios")
def get_scenarios():
    presets = {
        "web_server": {
            "label": "Servidor Web",
            "min_vcpus": 2, "min_ram_gb": 4.0,
            "workload_type": "general",
            "description": "Aplicacoes web, APIs, microservicos",
        },
        "database": {
            "label": "Banco de Dados",
            "min_vcpus": 4, "min_ram_gb": 16.0,
            "workload_type": "memory",
            "description": "PostgreSQL, MySQL, MongoDB",
        },
        "ml_training": {
            "label": "ML / Data Science",
            "min_vcpus": 8, "min_ram_gb": 32.0,
            "workload_type": "compute",
            "description": "Treinamento de modelos, processamento de dados",
        },
        "ci_cd": {
            "label": "CI/CD",
            "min_vcpus": 4, "min_ram_gb": 8.0,
            "workload_type": "balanced",
            "description": "Build, testes, deploy automatizado",
        },
        "dev_environment": {
            "label": "Ambiente Dev",
            "min_vcpus": 2, "min_ram_gb": 8.0,
            "workload_type": "cost_optimized",
            "description": "Desenvolvimento, staging, testes",
        },
    }

    return {
        "scenarios": presets,
        "workload_profiles": list(WORKLOAD_PROFILES.keys()),
    }
