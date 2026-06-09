import type {
  AlternativeResult,
  ExchangeRateResponse,
  ModelInfo,
  PricePredictionRequest,
  PricePredictionResponse,
  RecommendRequest,
  RecommendResponse,
  ScenariosResponse,
  StatsResponse,
  ValueDistribution,
  ClusterSummary,
  ClusterDetail,
  SimilarityRequest,
  SimilarityResponse,
  PredictionRequest,
  PredictionResponse,
  RankingResponse,
  CompareRequest,
  CompareResponse,
} from "./types";

function getBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_API_URL) {
    return process.env.NEXT_PUBLIC_API_URL;
  }

  if (typeof window !== "undefined") {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }

  return "http://localhost:8000";
}

async function fetchJSON<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getBaseUrl()}${path}`, init);
  if (!res.ok) {
    throw new Error(`API error: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

export function getStats(): Promise<StatsResponse> {
  return fetchJSON("/api/stats");
}

export function getScenarios(): Promise<ScenariosResponse> {
  return fetchJSON("/api/scenarios");
}

export function getRecommendations(
  req: RecommendRequest
): Promise<RecommendResponse> {
  return fetchJSON("/api/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}

export function predictPrice(
  req: PricePredictionRequest
): Promise<PricePredictionResponse> {
  return fetchJSON("/api/predict-price", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}

export function getAlternatives(
  instanceId: number,
  topN: number = 5
): Promise<{ alternatives: AlternativeResult[] }> {
  return fetchJSON(`/api/alternatives/${instanceId}?top_n=${topN}`);
}

export function getIaC(instanceId: number): Promise<{ iac_type: string, provider: string, code: string }> {
  return fetchJSON(`/api/iac/${instanceId}`);
}

export function getExchangeRate(): Promise<ExchangeRateResponse> {
  return fetchJSON("/api/exchange-rate");
}

export function getFeatureImportance(): Promise<{
  features: Record<string, number>;
}> {
  return fetchJSON("/api/feature-importance");
}

export function getModelInfo(): Promise<{ models: ModelInfo[] }> {
  return fetchJSON("/api/model-info");
}

export function getValueDistribution(): Promise<ValueDistribution> {
  return fetchJSON("/api/value-distribution");
}

export function runETL(
  providers?: string[]
): Promise<{ results: Record<string, number>; total: number }> {
  return fetchJSON("/api/etl/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ providers }),
  });
}

export function getClusters(): Promise<{
  clusters: ClusterSummary[];
  total_clusters: number;
  silhouette_score: number;
}> {
  return fetchJSON("/api/clusters");
}

export function getCluster(clusterId: number): Promise<ClusterDetail> {
  return fetchJSON(`/api/clusters/${clusterId}`);
}

export function getClusterDistribution(): Promise<{
  distribution: Array<{ cluster_id: number; name: string; count: number; pct: number }>;
}> {
  return fetchJSON("/api/clusters/distribution");
}

export function findSimilar(req: SimilarityRequest): Promise<SimilarityResponse> {
  return fetchJSON("/api/similar/find", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}

export function findSimilarById(
  instanceId: number,
  topN: number = 5
): Promise<SimilarityResponse> {
  return fetchJSON(`/api/similar/${instanceId}?top_n=${topN}`);
}

export function predictPriceNew(req: PredictionRequest): Promise<PredictionResponse> {
  return fetchJSON("/api/prediction/price", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}

export function getPredictionFeatureImportance(): Promise<{
  model: string;
  features: Array<{ feature: string; importance: number; type: string }>;
  grouped_importance: Record<string, number>;
}> {
  return fetchJSON("/api/prediction/feature-importance");
}

export function getRankingEconomy(
  limit: number = 20,
  provider?: string
): Promise<RankingResponse> {
  const params = new URLSearchParams();
  params.set("limit", String(limit));
  if (provider) params.set("provider", provider);
  return fetchJSON(`/api/ranking/economy?${params.toString()}`);
}

export function getRankingAboveMarket(
  limit: number = 20,
  provider?: string
): Promise<RankingResponse> {
  const params = new URLSearchParams();
  params.set("limit", String(limit));
  if (provider) params.set("provider", provider);
  return fetchJSON(`/api/ranking/above-market?${params.toString()}`);
}

export function getRankingAligned(
  limit: number = 20,
  provider?: string
): Promise<RankingResponse> {
  const params = new URLSearchParams();
  params.set("limit", String(limit));
  if (provider) params.set("provider", provider);
  return fetchJSON(`/api/ranking/aligned?${params.toString()}`);
}

export function compareInstances(
  req: CompareRequest
): Promise<CompareResponse> {
  return fetchJSON("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}
