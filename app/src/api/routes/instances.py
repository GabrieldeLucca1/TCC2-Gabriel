"""Routes for instance data and stats."""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.schemas import StatsResponse
from src.database.connection import get_db
from src.database.models import CloudInstance
from src.database.repository import get_stats

router = APIRouter(prefix="/api", tags=["instances"])


@router.get("/stats", response_model=StatsResponse)
def stats(db: Session = Depends(get_db)):
    return get_stats(db)


@router.get("/instances")
def list_instances(
    provider: Optional[str] = None,
    region: Optional[str] = None,
    min_vcpus: Optional[int] = None,
    max_vcpus: Optional[int] = None,
    min_ram: Optional[float] = None,
    max_price: Optional[float] = None,
    limit: int = Query(default=100, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    query = select(CloudInstance)

    if provider:
        query = query.where(CloudInstance.provider == provider)
    if region:
        query = query.where(CloudInstance.region == region)
    if min_vcpus is not None:
        query = query.where(CloudInstance.vcpus >= min_vcpus)
    if max_vcpus is not None:
        query = query.where(CloudInstance.vcpus <= max_vcpus)
    if min_ram is not None:
        query = query.where(CloudInstance.ram_gb >= min_ram)
    if max_price is not None:
        query = query.where(CloudInstance.price_per_hour_usd <= max_price)

    query = query.order_by(CloudInstance.price_per_hour_usd).offset(offset).limit(limit)
    rows = db.execute(query).scalars().all()

    return [
        {c.name: getattr(r, c.name) for c in CloudInstance.__table__.columns}
        for r in rows
    ]


@router.get("/providers")
def list_providers(db: Session = Depends(get_db)):
    s = get_stats(db)
    return s.get("providers", {})
