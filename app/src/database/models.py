from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    ForeignKey,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.connection import Base


class Cluster(Base):
    __tablename__ = "clusters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(50), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    avg_vcpus: Mapped[float] = mapped_column(Float, nullable=False)
    avg_ram_gb: Mapped[float] = mapped_column(Float, nullable=False)
    avg_gpu_count: Mapped[float] = mapped_column(Float, nullable=False, default=0)
    avg_price_usd: Mapped[float] = mapped_column(Float, nullable=False)
    median_price_usd: Mapped[float] = mapped_column(Float, nullable=False)
    instance_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    silhouette_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    assignments: Mapped[list["InstanceClusterAssignment"]] = relationship(
        back_populates="cluster", cascade="all, delete-orphan"
    )


class InstanceClusterAssignment(Base):
    __tablename__ = "instance_cluster_assignments"

    instance_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("cloud_instances.id", ondelete="CASCADE"), primary_key=True
    )
    cluster_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("clusters.id", ondelete="CASCADE"), nullable=False
    )
    pca_x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pca_y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    assigned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    cluster: Mapped["Cluster"] = relationship(back_populates="assignments")
    instance: Mapped["CloudInstance"] = relationship(back_populates="cluster_assignment")


class PricePrediction(Base):
    __tablename__ = "price_predictions"

    instance_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("cloud_instances.id", ondelete="CASCADE"), primary_key=True
    )
    predicted_price: Mapped[float] = mapped_column(Float, nullable=False)
    residual: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    value_score: Mapped[float] = mapped_column(Float, nullable=False)
    classification: Mapped[str] = mapped_column(String(20), nullable=False)
    cluster_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("clusters.id", ondelete="SET NULL"), nullable=True
    )
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    instance: Mapped["CloudInstance"] = relationship(back_populates="price_prediction")
    cluster: Mapped[Optional["Cluster"]] = relationship()


class CloudInstance(Base):
    __tablename__ = "cloud_instances"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    provider: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    instance_type: Mapped[str] = mapped_column(String(100), nullable=False)
    vcpus: Mapped[int] = mapped_column(Integer, nullable=False)
    ram_gb: Mapped[float] = mapped_column(Float, nullable=False)
    region: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    os: Mapped[str] = mapped_column(String(20), nullable=False)

    price_per_hour_usd: Mapped[float] = mapped_column(Float, nullable=False)
    price_per_month_usd: Mapped[float] = mapped_column(Float, nullable=False)
    price_type: Mapped[str] = mapped_column(String(20), default="on_demand", index=True)

    upfront_cost_usd: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hourly_cost_after_upfront_usd: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    savings_vs_ondemand_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    contract_length_months: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    gpu_count: Mapped[int] = mapped_column(Integer, default=0)
    gpu_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    category: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    instance_family: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    architecture: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    network_performance: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    burstable: Mapped[bool] = mapped_column(Boolean, default=False)
    enhanced_networking: Mapped[bool] = mapped_column(Boolean, default=False)

    ram_per_vcpu: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    extraction_run_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    cluster_assignment: Mapped[Optional["InstanceClusterAssignment"]] = relationship(
        back_populates="instance", uselist=False
    )
    price_prediction: Mapped[Optional["PricePrediction"]] = relationship(
        back_populates="instance", uselist=False
    )


class FinalVersion(Base):
    __tablename__ = "final_version"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    provider: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    instance_type: Mapped[str] = mapped_column(String(100), nullable=False)
    vcpus: Mapped[int] = mapped_column(Integer, nullable=False)
    ram_gb: Mapped[float] = mapped_column(Float, nullable=False)
    region: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    os: Mapped[str] = mapped_column(String(20), nullable=False)

    price_per_hour_usd: Mapped[float] = mapped_column(Float, nullable=False)
    price_per_month_usd: Mapped[float] = mapped_column(Float, nullable=False)
    price_type: Mapped[str] = mapped_column(String(20), default="on_demand", index=True)

    upfront_cost_usd: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hourly_cost_after_upfront_usd: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    savings_vs_ondemand_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    contract_length_months: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    gpu_count: Mapped[int] = mapped_column(Integer, default=0)
    gpu_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    category: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    instance_family: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    architecture: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    network_performance: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    burstable: Mapped[bool] = mapped_column(Boolean, default=False)
    enhanced_networking: Mapped[bool] = mapped_column(Boolean, default=False)

    ram_per_vcpu: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    extraction_run_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ExtractionRun(Base):
    __tablename__ = "extraction_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(20), nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    finished_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    instance_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="running")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class MLModel(Base):
    __tablename__ = "ml_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_type: Mapped[str] = mapped_column(String(50), nullable=False)
    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    feature_importance: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    hyperparameters: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    model_binary: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class RecommendationLog(Base):
    __tablename__ = "recommendation_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_params: Mapped[dict] = mapped_column(JSON, nullable=False)
    results: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
