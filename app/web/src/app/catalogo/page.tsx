"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Server,
  Loader2,
  AlertTriangle,
  Search,
  Filter,
} from "lucide-react";
import Navigation from "@/components/layout/Navigation";
import { getStats, getRankingAligned } from "@/lib/api";
import type { StatsResponse, RankingItem } from "@/lib/types";

const PROVIDER_COLORS: Record<string, string> = {
  AWS: "bg-orange-500",
  Azure: "bg-blue-500",
  GCP: "bg-green-500",
};

function InstanceCard({
  item,
  currency,
  rate,
}: {
  item: RankingItem;
  currency: "USD" | "BRL";
  rate: number;
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 hover:shadow-md transition-shadow">
      <div className="flex items-start justify-between mb-2">
        <div>
          <div className="flex items-center gap-2">
            <span
              className={`px-2 py-0.5 rounded text-white text-[10px] font-bold ${
                PROVIDER_COLORS[item.provider] || "bg-slate-500"
              }`}
            >
              {item.provider}
            </span>
            <span className="font-bold text-slate-900">{item.instance_type}</span>
          </div>
          <p className="text-xs text-slate-400 mt-0.5">
            {item.region} · {item.os} · {item.category}
          </p>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-2 mt-3 text-xs">
        <div className="bg-slate-50 rounded-lg p-2 text-center">
          <div className="font-bold text-slate-900">{item.vcpus}</div>
          <div className="text-slate-400">vCPUs</div>
        </div>
        <div className="bg-slate-50 rounded-lg p-2 text-center">
          <div className="font-bold text-slate-900">{item.ram_gb}GB</div>
          <div className="text-slate-400">RAM</div>
        </div>
        <div className="bg-slate-50 rounded-lg p-2 text-center">
          <div className="font-bold text-slate-900">
            {currency === "BRL" ? `R$${(item.price_per_hour_usd * rate).toFixed(2)}` : `$${item.price_per_hour_usd.toFixed(4)}`}
          </div>
          <div className="text-slate-400">/h</div>
        </div>
      </div>

      {item.value_score !== undefined && (
        <div className="mt-3 pt-3 border-t border-slate-100">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-500">Value Score</span>
            <span
              className={`px-2 py-0.5 rounded font-bold ${
                item.value_score >= 1.2
                  ? "bg-green-100 text-green-700"
                  : item.value_score <= 0.8
                  ? "bg-red-100 text-red-700"
                  : "bg-blue-100 text-blue-700"
              }`}
            >
              {item.value_score.toFixed(2)}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

export default function CatalogoPage() {
  const [currency, setCurrency] = useState<"USD" | "BRL">("USD");
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [instances, setInstances] = useState<RankingItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingInstances, setLoadingInstances] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [selectedProvider, setSelectedProvider] = useState<string>("");
  const [selectedRegion, setSelectedRegion] = useState<string>("");

  const rate = 5.5;

  const fetchStats = useCallback(async () => {
    try {
      const s = await getStats();
      setStats(s);
    } catch (e) {
      console.error("Erro ao carregar estatísticas:", e);
    }
  }, []);

  const fetchInstances = useCallback(async () => {
    setLoadingInstances(true);
    try {
      const res = await getRankingAligned(100);
      setInstances(res.items);
    } catch (e) {
      console.error("Erro ao carregar instâncias:", e);
    }
    setLoadingInstances(false);
  }, []);

  useEffect(() => {
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        await fetchStats();
        await fetchInstances();
      } catch (e) {
        setError(e instanceof Error ? e.message : "Erro ao carregar dados");
      }
      setLoading(false);
    };
    load();
  }, [fetchStats, fetchInstances]);

  const filteredInstances = instances.filter((item) => {
    if (searchQuery) {
      const q = searchQuery.toLowerCase();
      if (
        !item.instance_type.toLowerCase().includes(q) &&
        !item.provider.toLowerCase().includes(q)
      ) {
        return false;
      }
    }
    if (selectedProvider && item.provider !== selectedProvider) {
      return false;
    }
    if (selectedRegion && item.region !== selectedRegion) {
      return false;
    }
    return true;
  });

  const regions = [...new Set(instances.map((i) => i.region))].sort();
  const providers = stats ? Object.keys(stats.providers) : [];

  if (loading) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center">
        <div className="flex flex-col items-center gap-4">
          <Loader2 className="w-10 h-10 animate-spin text-blue-600" />
          <p className="text-slate-500 font-medium">Carregando catálogo...</p>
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
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-50 pb-20">
      <Navigation currency={currency} onCurrencyChange={setCurrency} />

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-8 space-y-8">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Catálogo Multi-Cloud</h1>
          <p className="text-sm text-slate-500 mt-1">
            {stats?.total_instances?.toLocaleString("pt-BR") ?? "—"} instâncias ·{" "}
            {providers.length} provedores ·{" "}
            {stats?.regions?.length ?? 0} regiões
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex flex-col lg:flex-row gap-4">
            <div className="relative flex-1">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Buscar instância (ex: t3.medium, n2-standard)"
                className="w-full pl-10 pr-4 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>

            <div className="flex gap-2 items-center">
              <Filter className="w-4 h-4 text-slate-400" />
              <select
                value={selectedProvider}
                onChange={(e) => setSelectedProvider(e.target.value)}
                className="px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value="">Todos provedores</option>
                {providers.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>

              <select
                value={selectedRegion}
                onChange={(e) => setSelectedRegion(e.target.value)}
                className="px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value="">Todas regiões</option>
                {regions.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {loadingInstances ? (
          <div className="flex items-center justify-center py-24">
            <Loader2 className="w-10 h-10 animate-spin text-blue-600" />
          </div>
        ) : filteredInstances.length > 0 ? (
          <>
            <div className="text-sm text-slate-500">
              Mostrando {filteredInstances.length} de {instances.length} instâncias
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
              {filteredInstances.map((item) => (
                <InstanceCard
                  key={item.id}
                  item={item}
                  currency={currency}
                  rate={rate}
                />
              ))}
            </div>
          </>
        ) : (
          <div className="rounded-xl border border-slate-200 bg-white p-12 text-center">
            <Server className="w-12 h-12 text-slate-300 mx-auto mb-3" />
            <p className="text-slate-500">Nenhuma instância encontrada</p>
            <p className="text-sm text-slate-400 mt-1">
              Tente ajustar os filtros de busca
            </p>
          </div>
        )}
      </main>
    </div>
  );
}
