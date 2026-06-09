"""
Rotas de Ranking — API de Ranking de Oportunidades
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from src.database.connection import get_db
from src.database.models import CloudInstance, PricePrediction, Cluster

router = APIRouter(prefix="/api/ranking", tags=["ranking"])


class RankingItem(BaseModel):
    rank: int
    id: int
    provider: str
    instance_type: str
    vcpus: int
    ram_gb: float
    gpu_count: int
    price_per_hour_usd: float
    price_per_month_usd: float
    region: str
    os: str
    category: Optional[str]
    predicted_price: Optional[float]
    value_score: float
    savings_pct: Optional[float]
    savings_vs_median_pct: Optional[float]
    savings_per_hour: Optional[float]
    savings_per_month: Optional[float]
    cluster_id: Optional[int]
    cluster_name: Optional[str]

    class Config:
        from_attributes = True


class RankingResponse(BaseModel):
    ranking_type: str
    description: str
    total: int
    items: list[RankingItem]


@router.get("/economy", response_model=RankingResponse)
def get_ranking_economy(
    limit: int = Query(default=20, ge=1, le=100),
    provider: Optional[str] = None,
    db=Depends(get_db),
):
    """
    Retorna ranking das melhores oportunidades de economia (value_score < 0.80).
    """
    query = (
        db.query(PricePrediction, CloudInstance)
        .join(CloudInstance, PricePrediction.instance_id == CloudInstance.id)
        .filter(PricePrediction.value_score < 0.80)
        .order_by(PricePrediction.value_score.asc())
    )

    if provider:
        query = query.filter(CloudInstance.provider == provider.lower())

    results = query.limit(limit).all()

    items = []
    for rank, (pred, instance) in enumerate(results, 1):
        if pred.value_score > 0:
            savings_pct = ((pred.predicted_price - instance.price_per_hour_usd) / pred.predicted_price * 100)
            savings_per_hour = pred.predicted_price - instance.price_per_hour_usd
            savings_per_month = savings_per_hour * 730
        else:
            savings_pct = 0
            savings_per_hour = 0
            savings_per_month = 0

        cluster_name = None
        if instance.cluster_assignment:
            cluster = db.query(Cluster).filter(Cluster.id == instance.cluster_assignment.cluster_id).first()
            if cluster:
                cluster_name = cluster.name

        items.append(
            RankingItem(
                rank=rank,
                id=instance.id,
                provider=instance.provider,
                instance_type=instance.instance_type,
                vcpus=instance.vcpus,
                ram_gb=instance.ram_gb,
                gpu_count=instance.gpu_count,
                price_per_hour_usd=instance.price_per_hour_usd,
                price_per_month_usd=instance.price_per_month_usd,
                region=instance.region,
                os=instance.os,
                category=instance.category,
                predicted_price=pred.predicted_price,
                value_score=round(pred.value_score, 2),
                savings_pct=round(savings_pct, 1) if savings_pct else 0,
                savings_vs_median_pct=round(savings_pct, 1) if savings_pct else 0,
                savings_per_hour=round(savings_per_hour, 4) if savings_per_hour else 0,
                savings_per_month=round(savings_per_month, 2) if savings_per_month else 0,
                cluster_id=instance.cluster_assignment.cluster_id if instance.cluster_assignment else None,
                cluster_name=cluster_name,
            )
        )

    total_query = (
        db.query(PricePrediction)
        .filter(PricePrediction.value_score < 0.80)
    )
    if provider:
        total_query = total_query.join(CloudInstance, PricePrediction.instance_id == CloudInstance.id).filter(
            CloudInstance.provider == provider.lower()
        )
    total = total_query.count()

    return RankingResponse(
        ranking_type="below_market",
        description="Instâncias com preço abaixo do padrão de mercado — potenciais oportunidades",
        total=total,
        items=items,
    )


@router.get("/above-market", response_model=RankingResponse)
def get_ranking_above_market(
    limit: int = Query(default=20, ge=1, le=100),
    provider: Optional[str] = None,
    db=Depends(get_db),
):
    """
    Retorna ranking das instâncias acima do padrão de mercado (value_score > 1.20).
    """
    query = (
        db.query(PricePrediction, CloudInstance)
        .join(CloudInstance, PricePrediction.instance_id == CloudInstance.id)
        .filter(PricePrediction.value_score > 1.20)
        .order_by(PricePrediction.value_score.desc())
    )

    if provider:
        query = query.filter(CloudInstance.provider == provider.lower())

    results = query.limit(limit).all()

    items = []
    for rank, (pred, instance) in enumerate(results, 1):
        if pred.value_score > 0:
            overpay_pct = ((instance.price_per_hour_usd - pred.predicted_price) / pred.predicted_price * 100)
            overpay_per_hour = instance.price_per_hour_usd - pred.predicted_price
            overpay_per_month = overpay_per_hour * 730
        else:
            overpay_pct = 0
            overpay_per_hour = 0
            overpay_per_month = 0

        cluster_name = None
        if instance.cluster_assignment:
            cluster = db.query(Cluster).filter(Cluster.id == instance.cluster_assignment.cluster_id).first()
            if cluster:
                cluster_name = cluster.name

        items.append(
            RankingItem(
                rank=rank,
                id=instance.id,
                provider=instance.provider,
                instance_type=instance.instance_type,
                vcpus=instance.vcpus,
                ram_gb=instance.ram_gb,
                gpu_count=instance.gpu_count,
                price_per_hour_usd=instance.price_per_hour_usd,
                price_per_month_usd=instance.price_per_month_usd,
                region=instance.region,
                os=instance.os,
                category=instance.category,
                predicted_price=pred.predicted_price,
                value_score=round(pred.value_score, 2),
                savings_pct=round(overpay_pct, 1) if overpay_pct else 0,
                savings_vs_median_pct=round(overpay_pct, 1) if overpay_pct else 0,
                savings_per_hour=round(-overpay_per_hour, 4) if overpay_per_hour else 0,
                savings_per_month=round(-overpay_per_month, 2) if overpay_per_month else 0,
                cluster_id=instance.cluster_assignment.cluster_id if instance.cluster_assignment else None,
                cluster_name=cluster_name,
            )
        )

    total_query = (
        db.query(PricePrediction)
        .filter(PricePrediction.value_score > 1.20)
    )
    if provider:
        total_query = total_query.join(CloudInstance, PricePrediction.instance_id == CloudInstance.id).filter(
            CloudInstance.provider == provider.lower()
        )
    total = total_query.count()

    return RankingResponse(
        ranking_type="above_market",
        description="Instâncias com preço acima do padrão de mercado — verificar alternativas",
        total=total,
        items=items,
    )


@router.get("/aligned", response_model=RankingResponse)
def get_ranking_aligned(
    limit: int = Query(default=20, ge=1, le=100),
    provider: Optional[str] = None,
    db=Depends(get_db),
):
    """
    Retorna ranking das instâncias alinhadas ao padrão (0.80 <= value_score <= 1.20).
    """
    query = (
        db.query(PricePrediction, CloudInstance)
        .join(CloudInstance, PricePrediction.instance_id == CloudInstance.id)
        .filter(PricePrediction.value_score >= 0.80, PricePrediction.value_score <= 1.20)
        .order_by(PricePrediction.value_score.asc())
    )

    if provider:
        query = query.filter(CloudInstance.provider == provider.lower())

    results = query.limit(limit).all()

    items = []
    for rank, (pred, instance) in enumerate(results, 1):
        cluster_name = None
        if instance.cluster_assignment:
            cluster = db.query(Cluster).filter(Cluster.id == instance.cluster_assignment.cluster_id).first()
            if cluster:
                cluster_name = cluster.name

        items.append(
            RankingItem(
                rank=rank,
                id=instance.id,
                provider=instance.provider,
                instance_type=instance.instance_type,
                vcpus=instance.vcpus,
                ram_gb=instance.ram_gb,
                gpu_count=instance.gpu_count,
                price_per_hour_usd=instance.price_per_hour_usd,
                price_per_month_usd=instance.price_per_month_usd,
                region=instance.region,
                os=instance.os,
                category=instance.category,
                predicted_price=pred.predicted_price,
                value_score=round(pred.value_score, 2),
                savings_pct=None,
                savings_vs_median_pct=None,
                savings_per_hour=None,
                savings_per_month=None,
                cluster_id=instance.cluster_assignment.cluster_id if instance.cluster_assignment else None,
                cluster_name=cluster_name,
            )
        )

    total_query = (
        db.query(PricePrediction)
        .filter(PricePrediction.value_score >= 0.80, PricePrediction.value_score <= 1.20)
    )
    if provider:
        total_query = total_query.join(CloudInstance, PricePrediction.instance_id == CloudInstance.id).filter(
            CloudInstance.provider == provider.lower()
        )
    total = total_query.count()

    return RankingResponse(
        ranking_type="aligned",
        description="Instâncias com preço alinhado ao padrão de mercado",
        total=total,
        items=items,
    )
