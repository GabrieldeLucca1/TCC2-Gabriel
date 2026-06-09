"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Layers,
  Server,
  Loader2,
  AlertTriangle,
  X,
} from "lucide-react";
import Navigation from "@/components/layout/Navigation";
import { getClusters, getCluster, getClusterDistribution } from "@/lib/api";
import type { ClusterSummary, ClusterDetail } from "@/lib/types";

const CLUSTER_COLORS = [
  "bg-blue-500",
  "bg-green-500",
  "bg-purple-500",
  "bg-orange-500",
  "bg-pink-500",
  "bg-cyan-500",
  "bg-yellow-500",
  "bg-indigo-500",
];

function ClusterCard({
  cluster,
  onClick,
  isSelected,
}: {
  cluster: ClusterSummary;
  onClick: () => void;
  isSelected: boolean;
}) {
  return (
    <button
      onClick={onClick}
      className={`w-full text-left rounded-xl border p-4 transition-all ${
        isSelected
          ? "border-blue-500 bg-blue-50 ring-2 ring-blue-200"
          : "border-slate-200 bg-white hover:border-slate-300 hover:shadow-sm"
      }`}
    >
      <div className="flex items-start justify-between mb-2">
        <div>
          <h3 className="font-bold text-slate-900">{cluster.name}</h3>
          <p className="text-xs text-slate-500 mt-0.5">
            {cluster.instance_count} instâncias · {cluster.pct.toFixed(1)}%
          </p>
        </div>
        <span className="text-xs font-bold text-slate-400">#{cluster.id}</span>
      </div>
      <div className="grid grid-cols-3 gap-2 mt-3 text-xs">
        <div className="bg-slate-50 rounded-lg p-2 text-center">
          <div className="font-bold text-slate-900">{cluster.avg_vcpus.toFixed(1)}</div>
          <div className="text-slate-400">vCPUs</div>
        </div>
        <div className="bg-slate-50 rounded-lg p-2 text-center">
          <div className="font-bold text-slate-900">{cluster.avg_ram_gb.toFixed(0)}GB</div>
          <div className="text-slate-400">RAM</div>
        </div>
        <div className="bg-slate-50 rounded-lg p-2 text-center">
          <div className="font-bold text-slate-900">${cluster.avg_price_usd.toFixed(2)}</div>
          <div className="text-slate-400">/h avg</div>
        </div>
      </div>
    </button>
  );
}

function ClusterDetailPanel({
  cluster,
  onClose,
  currency,
}: {
  cluster: ClusterDetail;
  onClose: () => void;
  currency: "USD" | "BRL";
}) {
  const rate = 5.5;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/50">
      <div className="bg-white rounded-2xl shadow-xl max-w-2xl w-full max-h-[85vh] overflow-hidden flex flex-col">
        <div className="flex items-center justify-between p-6 border-b border-slate-200">
          <div>
            <h2 className="text-xl font-bold text-slate-900">{cluster.name}</h2>
            <p className="text-sm text-slate-500 mt-1">{cluster.description}</p>
          </div>
          <button
            onClick={onClose}
            className="p-2 rounded-lg hover:bg-slate-100 transition-colors"
          >
            <X className="w-5 h-5 text-slate-500" />
          </button>
        </div>

        <div className="overflow-y-auto flex-1 p-6 space-y-6">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-slate-50 rounded-xl p-4 text-center">
              <div className="text-2xl font-bold text-slate-900">{cluster.instance_count}</div>
              <div className="text-xs text-slate-500 mt-1">Instâncias</div>
            </div>
            <div className="bg-slate-50 rounded-xl p-4 text-center">
              <div className="text-2xl font-bold text-slate-900">{cluster.avg_vcpus.toFixed(1)}</div>
              <div className="text-xs text-slate-500 mt-1">vCPUs médio</div>
            </div>
            <div className="bg-slate-50 rounded-xl p-4 text-center">
              <div className="text-2xl font-bold text-slate-900">{cluster.avg_ram_gb.toFixed(0)}GB</div>
              <div className="text-xs text-slate-500 mt-1">RAM médio</div>
            </div>
            <div className="bg-slate-50 rounded-xl p-4 text-center">
              <div className="text-2xl font-bold text-slate-900">${cluster.avg_price_usd.toFixed(2)}</div>
              <div className="text-xs text-slate-500 mt-1">/h médio</div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div>
              <h3 className="text-sm font-bold text-slate-700 mb-2">Por Provedor</h3>
              <div className="space-y-2">
                {Object.entries(cluster.provider_distribution).map(([provider, count]) => (
                  <div key={provider} className="flex items-center justify-between text-sm">
                    <span className="text-slate-600">{provider}</span>
                    <span className="font-medium text-slate-900">{count}</span>
                  </div>
                ))}
              </div>
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-700 mb-2">Por Categoria</h3>
              <div className="space-y-2">
                {Object.entries(cluster.category_distribution).map(([category, count]) => (
                  <div key={category} className="flex items-center justify-between text-sm">
                    <span className="text-slate-600">{category}</span>
                    <span className="font-medium text-slate-900">{count}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div>
            <h3 className="text-sm font-bold text-slate-700 mb-2">Faixa de Preço</h3>
            <div className="bg-slate-50 rounded-xl p-4">
              <div className="flex justify-between text-sm mb-2">
                <span className="text-slate-500">Mínimo</span>
                <span className="font-bold text-slate-900">${cluster.price_range.min.toFixed(4)}/h</span>
              </div>
              <div className="h-2 bg-slate-200 rounded-full overflow-hidden">
                <div className="h-full bg-gradient-to-r from-green-400 to-red-400 rounded-full" />
              </div>
              <div className="flex justify-between text-sm mt-2">
                <span className="text-slate-500">Mediana</span>
                <span className="font-bold text-slate-900">${cluster.median_price_usd.toFixed(4)}/h</span>
              </div>
              <div className="flex justify-end text-sm mt-1">
                <span className="font-bold text-slate-900">${cluster.price_range.max.toFixed(2)}/h</span>
              </div>
            </div>
          </div>

          <div>
            <h3 className="text-sm font-bold text-slate-700 mb-2">Instâncias no Cluster</h3>
            <div className="space-y-2 max-h-64 overflow-y-auto">
              {cluster.instances.slice(0, 20).map((instance) => (
                <div
                  key={instance.id}
                  className="flex items-center justify-between py-2 px-3 bg-slate-50 rounded-lg text-sm"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="text-xs text-slate-400">{instance.provider}</span>
                    <span className="font-medium text-slate-900 truncate">{instance.instance_type}</span>
                  </div>
                  <div className="flex items-center gap-3 text-xs text-slate-500">
                    <span>{instance.vcpus}vCPU</span>
                    <span>{instance.ram_gb}GB</span>
                    <span className="font-medium text-slate-700">
                      ${currency === "BRL" ? (instance.price_per_hour_usd * rate).toFixed(4) : instance.price_per_hour_usd.toFixed(4)}
                    </span>
                  </div>
                </div>
              ))}
              {cluster.instances.length > 20 && (
                <p className="text-xs text-slate-400 text-center py-2">
                  +{cluster.instances.length - 20} mais instâncias...
                </p>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function ClustersPage() {
  const [currency, setCurrency] = useState<"USD" | "BRL">("USD");
  const [clusters, setClusters] = useState<ClusterSummary[]>([]);
  const [distribution, setDistribution] = useState<{ cluster_id: number; name: string; count: number; pct: number }[]>([]);
  const [selectedCluster, setSelectedCluster] = useState<ClusterDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [silhouetteScore, setSilhouetteScore] = useState<number>(0);

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [c, d] = await Promise.all([getClusters(), getClusterDistribution()]);
      setClusters(c.clusters);
      setSilhouetteScore(c.silhouette_score);
      setDistribution(d.distribution);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao carregar clusters");
    }
    setLoading(false);
  }, []);

  const fetchClusterDetail = useCallback(async (clusterId: number) => {
    setLoadingDetail(true);
    try {
      const detail = await getCluster(clusterId);
      setSelectedCluster(detail);
    } catch (e) {
      console.error("Erro ao carregar detalhes do cluster:", e);
    }
    setLoadingDetail(false);
  }, []);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  if (loading) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center">
        <div className="flex flex-col items-center gap-4">
          <Loader2 className="w-10 h-10 animate-spin text-blue-600" />
          <p className="text-slate-500 font-medium">Carregando clusters...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center">
        <div className="rounded-xl border border-red-200 bg-red-50 p-6 max-w-md">
          <div className="flex items-center gap-3 text-red-700">
            <AlertTriangle className="w-5 h-5" />
            <span className="font-semibold">Erro</span>
          </div>
          <p className="mt-2 text-sm text-red-600">{error}</p>
          <button
            onClick={fetchData}
            className="mt-4 px-4 py-2 bg-red-600 text-white text-sm font-bold rounded-lg hover:bg-red-700"
          >
            Tentar novamente
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-50 pb-20">
      <Navigation currency={currency} onCurrencyChange={setCurrency} />

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-8 space-y-8">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Análise de Clusters</h1>
          <p className="text-sm text-slate-500 mt-1">
            Agrupamentos K-Means (K=8) · Silhouette Score: {silhouetteScore.toFixed(4)}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-slate-900 mb-4">Distribuição Global</h2>
          <div className="flex items-end gap-1 h-32">
            {distribution.map((d, idx) => (
              <div key={d.cluster_id} className="flex-1 flex flex-col items-center gap-1">
                <div className="w-full flex flex-col items-center">
                  <span className="text-[10px] text-slate-500 mb-1">{d.count}</span>
                  <div
                    className={`w-full ${CLUSTER_COLORS[idx % CLUSTER_COLORS.length]} rounded-t-md transition-all hover:opacity-80`}
                    style={{ height: `${(d.pct / 100) * 128}px` }}
                    title={`${d.name}: ${d.count} instâncias (${d.pct.toFixed(1)}%)`}
                  />
                </div>
                <span className="text-[9px] text-slate-400 truncate max-w-full">#{d.cluster_id}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {clusters
            .sort((a, b) => b.instance_count - a.instance_count)
            .map((cluster, idx) => (
              <ClusterCard
                key={cluster.id}
                cluster={cluster}
                onClick={() => fetchClusterDetail(cluster.id)}
                isSelected={selectedCluster?.id === cluster.id}
              />
            ))}
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-slate-900 mb-4">Sobre a Clusterização</h2>
          <div className="prose prose-sm max-w-none text-slate-600">
            <p>
              Os clusters foram identificados usando <strong>K-Means</strong> com K=8 grupos,
              utilizando características técnicas das instâncias (vCPUs, RAM, GPU, categoria).
              O <strong>Silhouette Score</strong> de {silhouetteScore.toFixed(4)} indica uma{" "}
              {silhouetteScore >= 0.5
                ? "boa separação entre os grupos"
                : silhouetteScore >= 0.3
                ? "separação moderada entre os grupos"
                : "separação fraca entre os grupos"}
              .
            </p>
            <p className="mt-2">
              Cada cluster representa um perfil de infraestrutura distinto, permitindo identificar
              instâncias com especificações similares e comparar preços entre provedores.
            </p>
          </div>
        </div>
      </main>

      {selectedCluster && (
        <ClusterDetailPanel
          cluster={selectedCluster}
          onClose={() => setSelectedCluster(null)}
          currency={currency}
        />
      )}

      {loadingDetail && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/30">
          <Loader2 className="w-8 h-8 animate-spin text-white" />
        </div>
      )}
    </div>
  );
}
