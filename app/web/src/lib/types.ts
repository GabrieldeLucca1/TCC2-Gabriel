export interface InstanceResult {
  rank: number;
  id: number;
  provider: string;
  instance_type: string;
  vcpus: number;
  ram_gb: number;
  price_per_hour_usd: number;
  price_per_month_usd: number;
  region: string;
  region_label: string;
  os: string;
  category: string;
  instance_family: string;
  price_type: string;
  gpu_count: number;
  score: number;
  stars: number;
  compute_score: number;
  memory_score: number;
  cost_score: number;
  value_score: number;
  value_ratio: number;
  value_label: string;
  is_deal: boolean;
  badges: string[];
  savings_vs_max_pct: number;
  explanation: string;
  similarity?: number;
  cluster_id?: number;
  pca_x?: number;
  pca_y?: number;
  available_regions_count?: number;
}

export interface PricePredictionRequest {
  vcpus: number;
  ram_gb: number;
  gpu_count?: number;
  provider?: string;
  region?: string;
  os?: string;
  current_monthly_price?: number;
  usage_hours_per_day?: number;
}

export interface PricePredictionResponse {
  fair_price_per_hour: number;
  fair_price_per_month: number;
  current_price_per_month: number | null;
  value_ratio: number | null;
  value_label: string | null;
  monthly_savings: number | null;
  savings_pct: number | null;
  message: string;
  cheaper_options_same_provider: number;
  cheaper_options_other_providers: number;
}

export interface RecommendRequest {
  min_vcpus: number;
  min_ram_gb: number;
  max_monthly_budget: number;
  usage_hours_per_day: number;
  workload_type: string;
  os: string;
  providers?: string[];
  regions?: string[];
  price_types?: string[];
  top_n: number;
}

export interface RecommendResponse {
  recommendations: InstanceResult[];
  total_candidates: number;
  workload_type: string;
  weights: Record<string, number>;
}

export interface StatsResponse {
  total_instances: number;
  providers: Record<string, number>;
  regions: string[];
  price_range?: { min: number; max: number };
  vcpu_max?: number;
  ram_max?: number;
}

export interface ExchangeRateResponse {
  rate: number;
  currency_from: string;
  currency_to: string;
}

export interface ScenarioPreset {
  label: string;
  min_vcpus: number;
  min_ram_gb: number;
  workload_type: string;
  description: string;
}

export interface ScenariosResponse {
  scenarios: Record<string, ScenarioPreset>;
  workload_profiles: string[];
}

export interface AlternativeResult {
  id: number;
  provider: string;
  instance_type: string;
  vcpus: number;
  ram_gb: number;
  price_per_hour_usd: number;
  price_per_month_usd: number;
  region: string;
  os: string;
  category: string;
  value_label?: string;
  is_deal?: boolean;
  similarity: number;
}

export interface ModelInfo {
  model_type: string;
  trained_at: string | null;
  metrics: Record<string, number> | null;
  feature_importance: Record<string, number> | null;
  hyperparameters: Record<string, number> | null;
}

export interface ValueDistribution {
  distribution: Record<string, { count: number; percentage: number }>;
  total: number;
}

export interface ClusterSummary {
  id: number;
  name: string;
  description?: string;
  instance_count: number;
  avg_vcpus: number;
  avg_ram_gb: number;
  avg_gpu_count: number;
  avg_price_usd: number;
  median_price_usd: number;
  silhouette_score: number;
  pct: number;
}

export interface ClusterInstance {
  id: number;
  provider: string;
  instance_type: string;
  vcpus: number;
  ram_gb: number;
  gpu_count: number;
  price_per_hour_usd: number;
  price_per_month_usd: number;
  region: string;
  os: string;
  category: string;
  pca_x: number;
  pca_y: number;
}

export interface ClusterDetail {
  id: number;
  name: string;
  description?: string;
  instance_count: number;
  avg_vcpus: number;
  avg_ram_gb: number;
  avg_gpu_count: number;
  avg_price_usd: number;
  median_price_usd: number;
  silhouette_score: number;
  instances: ClusterInstance[];
  price_range: { min: number; max: number };
  provider_distribution: Record<string, number>;
  category_distribution: Record<string, number>;
}

export interface SimilarityRequest {
  vcpus: number;
  ram_gb: number;
  gpu_count?: number;
  category?: string;
  top_n?: number;
  exclude_providers?: string[];
}

export interface AlternativeInstance {
  id: number;
  provider: string;
  instance_type: string;
  vcpus: number;
  ram_gb: number;
  gpu_count: number;
  price_per_hour_usd: number;
  price_per_month_usd: number;
  region: string;
  os: string;
  category: string;
  similarity: number;
  price_alignment?: "above" | "below" | "aligned";
}

export interface SimilarityResponse {
  reference_instance?: {
    id: number;
    provider: string;
    instance_type: string;
    vcpus: number;
    ram_gb: number;
    gpu_count: number;
    price_per_hour_usd: number;
  };
  alternatives: AlternativeInstance[];
  total_candidates: number;
}

export interface PredictionRequest {
  vcpus: number;
  ram_gb: number;
  gpu_count?: number;
  provider?: string;
  region?: string;
  os?: string;
  category?: string;
}

export interface PredictionResponse {
  predicted_price: number;
  residual?: number;
  value_score?: number;
  classification?: "above" | "below" | "aligned";
  confidence?: string;
  cluster_id?: number;
  cluster_name?: string;
}

export interface RankingItem {
  rank: number;
  id: number;
  provider: string;
  instance_type: string;
  vcpus: number;
  ram_gb: number;
  gpu_count: number;
  price_per_hour_usd: number;
  price_per_month_usd: number;
  region: string;
  os: string;
  category: string;
  value_score?: number;
  savings_vs_median_pct?: number;
}

export interface RankingResponse {
  ranking_type: string;
  items: RankingItem[];
  total: number;
  filters_applied?: Record<string, string | string[]>;
}

export interface CompareInstance {
  instance_id: number;
  provider: string;
  instance_type: string;
  vcpus: number;
  ram_gb: number;
  gpu_count: number;
  price_per_hour_usd: number;
  price_per_month_usd: number;
  region: string;
  os: string;
  category: string;
  price_per_vcpu?: number;
  price_per_gb_ram?: number;
  value_score?: number;
  value_classification?: string;
}

export interface CompareRequest {
  instance_ids: number[];
}

export interface ComparisonMetrics {
  metric: string;
  values: Record<string, number>;
  best_provider: string;
  worst_provider: string;
  spread_pct: number;
}

export interface ComparisonSummary {
  providers: string[];
  metrics: ComparisonMetrics[];
  winner: string;
  recommendation: string;
}

export interface CompareResponse {
  instances: CompareInstance[];
  summary: ComparisonSummary;
  common_specs: {
    vcpus: number;
    ram_gb: number;
    gpu_count: number;
  };
}
