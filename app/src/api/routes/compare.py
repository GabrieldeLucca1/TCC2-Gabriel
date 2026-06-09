"""
Rotas de Comparação — API para Comparar Instâncias Lado a Lado
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from src.database.connection import get_db
from src.database.models import CloudInstance, PricePrediction, Cluster

router = APIRouter(prefix="/api", tags=["comparison"])


class CompareInstance(BaseModel):
    id: int
    provider: str
    instance_type: str
    vcpus: int
    ram_gb: float
    gpu_count: int
    price_per_hour_usd: float
    price_per_month_usd: float
    cluster_id: Optional[int]
    cluster_name: Optional[str]
    value_score: Optional[float]
    classification: Optional[str]
    predicted_price: Optional[float]
    region: str
    os: str
    category: Optional[str]

    class Config:
        from_attributes = True


class ComparisonSummary(BaseModel):
    cheapest: Optional[dict]
    most_expensive: Optional[dict]
    price_difference_pct: Optional[float]
    annual_savings: Optional[float]
    best_value: Optional[dict]
    all_in_same_cluster: bool


class CompareResponse(BaseModel):
    instances: list[CompareInstance]
    comparison_summary: ComparisonSummary


def get_classification(value_score: float) -> str:
    """Retorna a classificação baseada no value_score."""
    if value_score > 1.20:
        return "above"
    elif value_score < 0.80:
        return "below"
    return "aligned"


def get_cluster_name(db, cluster_id: int) -> Optional[str]:
    """Retorna o nome do cluster."""
    if cluster_id is None:
        return None
    cluster = db.query(Cluster).filter(Cluster.id == cluster_id).first()
    return cluster.name if cluster else None


@router.post("/compare", response_model=CompareResponse)
def compare_instances(instance_ids: list[int], db=Depends(get_db)):
    """
    Compara múltiplas instâncias lado a lado.

    Args:
        instance_ids: Lista de IDs das instâncias a comparar (máximo 10)

    Returns:
        Dados das instâncias + resumo comparativo
    """
    if len(instance_ids) < 2:
        raise HTTPException(status_code=400, detail="Mínimo de 2 instâncias para comparar")

    if len(instance_ids) > 10:
        raise HTTPException(status_code=400, detail="Máximo de 10 instâncias para comparar")

    instances = (
        db.query(CloudInstance)
        .filter(CloudInstance.id.in_(instance_ids))
        .all()
    )

    if len(instances) != len(instance_ids):
        found_ids = {inst.id for inst in instances}
        missing_ids = set(instance_ids) - found_ids
        raise HTTPException(
            status_code=404,
            detail=f"Instâncias não encontradas: {missing_ids}"
        )

    result_instances = []
    cluster_ids = set()
    prices = []
    value_scores = []

    for instance in instances:
        cluster_id = None
        cluster_name = None
        predicted_price = None
        value_score = None
        classification = None

        if instance.cluster_assignment:
            cluster_id = instance.cluster_assignment.cluster_id
            cluster_name = get_cluster_name(db, cluster_id)
            cluster_ids.add(cluster_id)

        if instance.price_prediction:
            predicted_price = instance.price_prediction.predicted_price
            value_score = instance.price_prediction.value_score
            classification = get_classification(value_score)
            value_scores.append(value_score)

        prices.append(instance.price_per_hour_usd)

        result_instances.append(
            CompareInstance(
                id=instance.id,
                provider=instance.provider,
                instance_type=instance.instance_type,
                vcpus=instance.vcpus,
                ram_gb=instance.ram_gb,
                gpu_count=instance.gpu_count,
                price_per_hour_usd=instance.price_per_hour_usd,
                price_per_month_usd=instance.price_per_month_usd,
                cluster_id=cluster_id,
                cluster_name=cluster_name,
                value_score=round(value_score, 2) if value_score else None,
                classification=classification,
                predicted_price=round(predicted_price, 4) if predicted_price else None,
                region=instance.region,
                os=instance.os,
                category=instance.category,
            )
        )

    sorted_by_price = sorted(result_instances, key=lambda x: x.price_per_hour_usd)
    cheapest = sorted_by_price[0]
    most_expensive = sorted_by_price[-1]

    if len(prices) >= 2:
        min_price = min(prices)
        max_price = max(prices)
        if min_price > 0:
            price_diff_pct = ((max_price - min_price) / min_price) * 100
            annual_savings = (min_price - max_price) * 730 * 12
        else:
            price_diff_pct = 0
            annual_savings = 0
    else:
        price_diff_pct = None
        annual_savings = None

    all_in_same_cluster = len(cluster_ids) == 1

    if value_scores:
        best_value_idx = min(range(len(value_scores)), key=lambda i: abs(value_scores[i] - 1.0))
        best_value_instance = result_instances[best_value_idx]

        if best_value_instance.value_score and best_value_instance.value_score < 1.0:
            reason = "Menor preço com value_score abaixo do padrão — melhor custo-benefício"
        elif best_value_instance.value_score and best_value_instance.value_score > 1.0:
            reason = "Preço mais alinhado ao mercado"
        else:
            reason = "Melhor equilíbrio entre preço e alinhamento ao mercado"

        best_value = {
            "id": best_value_instance.id,
            "provider": best_value_instance.provider,
            "instance_type": best_value_instance.instance_type,
            "reason": reason,
        }
    else:
        best_value = None

    comparison_summary = ComparisonSummary(
        cheapest={
            "id": cheapest.id,
            "provider": cheapest.provider,
            "instance_type": cheapest.instance_type,
            "price": cheapest.price_per_hour_usd,
        },
        most_expensive={
            "id": most_expensive.id,
            "provider": most_expensive.provider,
            "instance_type": most_expensive.instance_type,
            "price": most_expensive.price_per_hour_usd,
        },
        price_difference_pct=round(price_diff_pct, 1) if price_diff_pct else None,
        annual_savings=round(annual_savings, 2) if annual_savings else None,
        best_value=best_value,
        all_in_same_cluster=all_in_same_cluster,
    )

    return CompareResponse(
        instances=result_instances,
        comparison_summary=comparison_summary,
    )
