"""
Rotas de Cluster — API de Análise de Clusters de Mercado
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from src.database.connection import get_db
from src.database.models import (
    Cluster,
    CloudInstance,
    InstanceClusterAssignment,
    PricePrediction,
)

router = APIRouter(prefix="/api/clusters", tags=["clusters"])


class ClusterSummary(BaseModel):
    id: int
    name: str
    description: Optional[str]
    instance_count: int
    count: int
    pct: float
    avg_vcpus: float
    avg_ram_gb: float
    avg_gpu_count: float
    avg_price_usd: float
    median_price_usd: float
    silhouette_score: Optional[float]
    top_provider: str
    top_category: str

    class Config:
        from_attributes = True


class InstanceSummary(BaseModel):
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
    pca_x: Optional[float] = None
    pca_y: Optional[float] = None

    class Config:
        from_attributes = True


class ClusterDetail(ClusterSummary):
    provider_distribution: dict
    category_distribution: dict
    instance_family_distribution: dict
    price_range: dict
    instances: list[InstanceSummary]
    sample_instances: list[InstanceSummary]


class ClustersListResponse(BaseModel):
    clusters: list[ClusterSummary]
    total_clusters: int
    silhouette_score: Optional[float]


class ClusterDistributionItem(BaseModel):
    cluster_id: int
    name: str
    count: int
    pct: float


class ClusterDistributionResponse(BaseModel):
    distribution: list[ClusterDistributionItem]


@router.get("", response_model=ClustersListResponse)
def list_clusters(db: Session = Depends(get_db)):
    """
    Lista todos os clusters com estatísticas resumidas.
    """
    clusters = db.query(Cluster).all()

    if not clusters:
        raise HTTPException(status_code=404, detail="Nenhum cluster encontrado")

    total_instances = db.query(CloudInstance).count()

    cluster_summaries = []
    for cluster in clusters:
        pct = (cluster.instance_count / total_instances * 100) if total_instances > 0 else 0

        provider_dist = {}
        category_dist = {}

        assignments = (
            db.query(InstanceClusterAssignment)
            .filter(InstanceClusterAssignment.cluster_id == cluster.id)
            .all()
        )

        instance_ids = [a.instance_id for a in assignments]
        if instance_ids:
            instances = db.query(CloudInstance).filter(CloudInstance.id.in_(instance_ids)).all()
            for inst in instances:
                provider_dist[inst.provider] = provider_dist.get(inst.provider, 0) + 1
                if inst.category:
                    category_dist[inst.category] = category_dist.get(inst.category, 0) + 1

        top_provider = max(provider_dist, key=provider_dist.get) if provider_dist else "N/A"
        top_category = max(category_dist, key=category_dist.get) if category_dist else "N/A"

        cluster_summaries.append(
            ClusterSummary(
                id=cluster.id,
                name=cluster.name,
                description=cluster.description,
                instance_count=cluster.instance_count,
                count=cluster.instance_count,
                pct=round(pct, 2),
                avg_vcpus=round(cluster.avg_vcpus, 1),
                avg_ram_gb=round(cluster.avg_ram_gb, 1),
                avg_gpu_count=round(cluster.avg_gpu_count, 2),
                avg_price_usd=round(cluster.avg_price_usd, 4),
                median_price_usd=round(cluster.median_price_usd, 4),
                silhouette_score=cluster.silhouette_score,
                top_provider=top_provider,
                top_category=top_category,
            )
        )

    avg_silhouette = sum(c.silhouette_score or 0 for c in clusters) / len(clusters) if clusters else None

    return ClustersListResponse(
        clusters=cluster_summaries,
        total_clusters=len(clusters),
        silhouette_score=round(avg_silhouette, 4) if avg_silhouette else None,
    )


@router.get("/distribution", response_model=ClusterDistributionResponse)
def get_cluster_distribution(db: Session = Depends(get_db)):
    """
    Retorna a distribuição de instâncias por cluster.
    """
    clusters = db.query(Cluster).all()
    total_instances = db.query(CloudInstance).count()

    distribution = []
    for cluster in clusters:
        pct = (cluster.instance_count / total_instances * 100) if total_instances > 0 else 0
        distribution.append(
            ClusterDistributionItem(
                cluster_id=cluster.id,
                name=cluster.name,
                count=cluster.instance_count,
                pct=round(pct, 2),
            )
        )

    distribution.sort(key=lambda x: x.count, reverse=True)
    return ClusterDistributionResponse(distribution=distribution)


@router.get("/{cluster_id}", response_model=ClusterDetail)
def get_cluster(cluster_id: int, db: Session = Depends(get_db)):
    """
    Retorna detalhes completos de um cluster específico.
    """
    cluster = db.query(Cluster).filter(Cluster.id == cluster_id).first()

    if not cluster:
        raise HTTPException(status_code=404, detail="Cluster não encontrado")

    total_instances = db.query(CloudInstance).count()
    pct = (cluster.instance_count / total_instances * 100) if total_instances > 0 else 0

    assignments = (
        db.query(InstanceClusterAssignment)
        .filter(InstanceClusterAssignment.cluster_id == cluster.id)
        .all()
    )

    instance_ids = [a.instance_id for a in assignments]
    provider_dist = {}
    category_dist = {}
    family_dist = {}
    sample_instances = []
    price_range = {"min": 0.0, "max": 0.0}

    if instance_ids:
        instances = (
            db.query(CloudInstance)
            .filter(CloudInstance.id.in_(instance_ids))
            .limit(10)
            .all()
        )

        for inst in instances:
            provider_dist[inst.provider] = provider_dist.get(inst.provider, 0) + 1
            if inst.category:
                category_dist[inst.category] = category_dist.get(inst.category, 0) + 1
            if inst.instance_family:
                family_dist[inst.instance_family] = family_dist.get(inst.instance_family, 0) + 1

        all_instances = db.query(CloudInstance).filter(CloudInstance.id.in_(instance_ids)).all()
        if all_instances:
            prices = [inst.price_per_hour_usd for inst in all_instances]
            price_range = {"min": round(min(prices), 4), "max": round(max(prices), 4)}
        for inst in all_instances:
            provider_dist[inst.provider] = provider_dist.get(inst.provider, 0) + 1
            if inst.category:
                category_dist[inst.category] = category_dist.get(inst.category, 0) + 1
            if inst.instance_family:
                family_dist[inst.instance_family] = family_dist.get(inst.instance_family, 0) + 1

        sample_instances = [
            InstanceSummary(
                id=inst.id,
                provider=inst.provider,
                instance_type=inst.instance_type,
                vcpus=inst.vcpus,
                ram_gb=inst.ram_gb,
                gpu_count=inst.gpu_count,
                price_per_hour_usd=inst.price_per_hour_usd,
                price_per_month_usd=inst.price_per_month_usd,
                region=inst.region,
                os=inst.os,
                category=inst.category,
            )
            for inst in instances[:5]
        ]

    return ClusterDetail(
        id=cluster.id,
        name=cluster.name,
        description=cluster.description,
        instance_count=cluster.instance_count,
        count=cluster.instance_count,
        pct=round(pct, 2),
        avg_vcpus=round(cluster.avg_vcpus, 1),
        avg_ram_gb=round(cluster.avg_ram_gb, 1),
        avg_gpu_count=round(cluster.avg_gpu_count, 2),
        avg_price_usd=round(cluster.avg_price_usd, 4),
        median_price_usd=round(cluster.median_price_usd, 4),
        silhouette_score=cluster.silhouette_score,
        top_provider=max(provider_dist, key=provider_dist.get) if provider_dist else "N/A",
        top_category=max(category_dist, key=category_dist.get) if category_dist else "N/A",
        provider_distribution=provider_dist,
        category_distribution=category_dist,
        instance_family_distribution=dict(sorted(family_dist.items(), key=lambda x: x[1], reverse=True)[:10]),
        price_range=price_range,
        instances=sample_instances,
        sample_instances=sample_instances,
    )
