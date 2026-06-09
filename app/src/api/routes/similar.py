"""
Rotas de Similaridade — API do Motor de Similaridade
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from src.database.connection import get_db
from src.ml.similarity_engine import similarity_engine

router = APIRouter(prefix="/api/similar", tags=["similarity"])


class SimilarityRequest(BaseModel):
    vcpus: int
    ram_gb: float
    gpu_count: int = 0
    category: str = "general_purpose"
    top_n: int = 5
    exclude_providers: list[str] = []


class AlternativeInstance(BaseModel):
    rank: int
    id: int
    provider: str
    instance_type: str
    vcpus: int
    ram_gb: float
    gpu_count: int
    price_per_hour_usd: float
    similarity_score: float
    price_diff_pct: Optional[float] = None
    savings_per_hour: Optional[float] = None
    cluster_id: Optional[int] = None
    cluster_name: Optional[str] = None


class SimilarityResponse(BaseModel):
    requested_specs: dict
    alternatives: list[AlternativeInstance]
    total_candidates: int


class SimilarityByIdResponse(BaseModel):
    original: dict
    alternatives: list[AlternativeInstance]
    total_candidates: int


def init_similarity_engine(db):
    """Inicializa o motor de similaridade se ainda não foi feito."""
    if not similarity_engine.fitted:
        from sqlalchemy import select
        from src.database.models import CloudInstance

        stmt = select(CloudInstance)
        result = db.execute(stmt).scalars().all()

        instances_data = []
        for inst in result:
            instances_data.append(
                {
                    "id": inst.id,
                    "provider": inst.provider,
                    "instance_type": inst.instance_type,
                    "vcpus": inst.vcpus,
                    "ram_gb": inst.ram_gb,
                    "gpu_count": inst.gpu_count,
                    "price_per_hour_usd": inst.price_per_hour_usd,
                    "price_per_month_usd": inst.price_per_month_usd,
                    "category": inst.category or "general_purpose",
                    "cluster_id": inst.cluster_assignment.cluster_id if inst.cluster_assignment else None,
                }
            )

        import pandas as pd
        df = pd.DataFrame(instances_data)
        similarity_engine.fit(df)


@router.post("/find", response_model=SimilarityResponse)
def find_similar(request: SimilarityRequest, db=Depends(get_db)):
    """
    Encontra instâncias similares com base em especificações técnicas.
    """
    try:
        init_similarity_engine(db)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao inicializar motor: {str(e)}")

    exclude_ids = []

    alternatives = similarity_engine.find_similar(
        vcpus=request.vcpus,
        ram_gb=request.ram_gb,
        gpu_count=request.gpu_count,
        category=request.category,
        top_n=request.top_n,
    )

    for alt in alternatives:
        price_diff = ((alt["price_per_hour_usd"] - (request.vcpus * 0.01 + request.ram_gb * 0.005)) /
                     (request.vcpus * 0.01 + request.ram_gb * 0.005) * 100)
        alt["price_diff_pct"] = round(price_diff, 2)

    requested_specs = {
        "vcpus": request.vcpus,
        "ram_gb": request.ram_gb,
        "gpu_count": request.gpu_count,
        "category": request.category,
    }

    return SimilarityResponse(
        requested_specs=requested_specs,
        alternatives=[AlternativeInstance(**alt) for alt in alternatives],
        total_candidates=similarity_engine.get_total_candidates(),
    )


@router.get("/{instance_id}", response_model=SimilarityByIdResponse)
def find_similar_by_id(instance_id: int, top_n: int = 5, db=Depends(get_db)):
    """
    Encontra instâncias similares a uma instância específica do catálogo.
    """
    try:
        init_similarity_engine(db)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao inicializar motor: {str(e)}")

    try:
        original, alternatives = similarity_engine.find_similar_by_id(
            instance_id=instance_id,
            top_n=top_n,
            exclude_self=True,
        )

        return SimilarityByIdResponse(
            original=original,
            alternatives=[AlternativeInstance(**alt) for alt in alternatives],
            total_candidates=similarity_engine.get_total_candidates(),
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
