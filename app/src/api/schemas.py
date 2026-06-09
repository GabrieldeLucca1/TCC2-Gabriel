"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    min_vcpus: int = Field(default=1, ge=1)
    min_ram_gb: float = Field(default=1.0, ge=0.5)
    max_monthly_budget: float = Field(default=500.0, ge=1.0)
    usage_hours_per_day: int = Field(default=24, ge=1, le=24)
    workload_type: str = Field(default="general")
    os: str = Field(default="Linux")
    providers: Optional[List[str]] = None
    regions: Optional[List[str]] = None
    price_types: Optional[List[str]] = None
    top_n: int = Field(default=10, ge=1, le=50)


class InstanceResult(BaseModel):
    rank: int
    id: int
    provider: str
    instance_type: str
    vcpus: int
    ram_gb: float
    price_per_hour_usd: float
    price_per_month_usd: float
    region: str
    region_label: str
    os: str
    category: str
    instance_family: str
    price_type: str
    gpu_count: int
    score: float
    stars: int
    compute_score: float
    memory_score: float
    cost_score: float
    value_score: float
    value_ratio: float
    value_label: str
    is_deal: bool
    badges: List[str]
    savings_vs_max_pct: float
    explanation: str
    cluster_id: int
    pca_x: float
    pca_y: float


class RecommendResponse(BaseModel):
    recommendations: List[InstanceResult]
    total_candidates: int
    workload_type: str
    weights: Dict[str, float]


class PricePredictionRequest(BaseModel):
    vcpus: float
    ram_gb: float
    gpu_count: int = 0
    provider: str = "AWS"
    region: str = "us-east-1"
    os: str = "Linux"
    current_monthly_price: Optional[float] = None
    usage_hours_per_day: int = 24


class PricePredictionResponse(BaseModel):
    fair_price_per_hour: float
    fair_price_per_month: float
    current_price_per_month: Optional[float]
    value_ratio: Optional[float]
    value_label: Optional[str]
    monthly_savings: Optional[float]
    savings_pct: Optional[float]
    message: str
    cheaper_options_same_provider: int = 0
    cheaper_options_other_providers: int = 0


class StatsResponse(BaseModel):
    total_instances: int
    providers: Dict[str, int]
    regions: List[str]
    price_range: Optional[Dict[str, float]] = None
    vcpu_max: Optional[int] = None
    ram_max: Optional[float] = None


class ExchangeRateResponse(BaseModel):
    rate: float
    currency_from: str = "USD"
    currency_to: str = "BRL"


class ETLRunRequest(BaseModel):
    providers: Optional[List[str]] = None


class ETLRunResponse(BaseModel):
    results: Dict[str, int]
    total: int


class ClusterSummarySchema(BaseModel):
    id: int
    name: str
    description: Optional[str]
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


class ClustersListResponseSchema(BaseModel):
    clusters: List[ClusterSummarySchema]
    total_clusters: int
    silhouette_score: Optional[float]


class ClusterDetailSchema(ClusterSummarySchema):
    provider_distribution: Dict[str, int]
    category_distribution: Dict[str, int]
    instance_family_distribution: Dict[str, int]
    sample_instances: List[dict]


class SimilarityRequestSchema(BaseModel):
    vcpus: int
    ram_gb: float
    gpu_count: int = 0
    category: str = "general_purpose"
    top_n: int = 5
    exclude_providers: List[str] = []


class AlternativeInstanceSchema(BaseModel):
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


class SimilarityResponseSchema(BaseModel):
    requested_specs: dict
    alternatives: List[AlternativeInstanceSchema]
    total_candidates: int


class PredictionRequestSchema(BaseModel):
    vcpus: int
    ram_gb: float
    gpu_count: int = 0
    provider: str
    region: str = "us-east-1"
    os: str = "Linux"
    category: str = "general_purpose"


class PredictionResponseSchema(BaseModel):
    requested_specs: dict
    prediction: dict
    cluster: dict
    top_influential_features: List[dict]


class FeatureImportanceSchema(BaseModel):
    model: str
    features: List[dict]
    grouped_importance: Dict[str, float]


class RankingItemSchema(BaseModel):
    rank: int
    id: int
    provider: str
    instance_type: str
    vcpus: int
    ram_gb: float
    gpu_count: int
    price_per_hour_usd: float
    predicted_price: Optional[float]
    value_score: float
    savings_pct: Optional[float]
    savings_per_hour: Optional[float]
    savings_per_month: Optional[float]
    cluster_id: Optional[int]
    cluster_name: Optional[str]


class RankingResponseSchema(BaseModel):
    ranking_type: str
    description: str
    total: int
    items: List[RankingItemSchema]


class CompareInstanceSchema(BaseModel):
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


class ComparisonSummarySchema(BaseModel):
    cheapest: Optional[dict]
    most_expensive: Optional[dict]
    price_difference_pct: Optional[float]
    annual_savings: Optional[float]
    best_value: Optional[dict]
    all_in_same_cluster: bool


class CompareResponseSchema(BaseModel):
    instances: List[CompareInstanceSchema]
    comparison_summary: ComparisonSummarySchema
