"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Server,
  Globe,
  DollarSign,
  Layers,
  TrendingDown,
  TrendingUp,
  AlertTriangle,
  CheckCircle,
  Loader2,
} from "lucide-react";
import Link from "next/link";
import Navigation from "@/components/layout/Navigation";
import { getStats, getClusters, getRankingEconomy, getRankingAboveMarket } from "@/lib/api";
import type { StatsResponse, ClusterSummary, RankingItem } from "@/lib/types";

function StatCard({
  icon,
  value,
  label,
  trend,
}: {
  icon: React.ReactNode;
  value: string | number;
  label: string;
  trend?: "up" | "down" | "neutral";
}) {
  return (
    <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
      <div className="rounded-lg bg-slate-100 p-2 text-slate-500 shrink-0">{icon}</div>
      <div>
        <div className="text-lg font-bold text-slate-900 tabular-nums leading-tight">{value}</div>
        <div className="text-xs text-slate-500">{label}</div>
      </div>
      {trend && (
        <div className="ml-auto">
          {trend === "up" && <TrendingUp className="w-4 h-4 text-green-500" />}
          {trend === "down" && <TrendingDown className="w-4 h-4 text-red-500" />}
          {trend === "neutral" && <CheckCircle className="w-4 h-4 text-blue-500" />}
        </div>
      )}
    </div>
  );
}

function ClusterBar({ cluster }: { cluster: ClusterSummary }) {
  const pct = cluster.pct;
  const color =
    cluster.name.toLowerCase().includes("gpu")
      ? "bg-purple-500"
      : cluster.name.toLowerCase().includes("memory")
      ? "bg-blue-500"
      : cluster.name.toLowerCase().includes("compute")
      ? "bg-green-500"
      : "bg-slate-400";

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-slate-700 truncate max-w-[140px]">{cluster.name}</span>
        <span className="text-slate-500">{cluster.instance_count} instâncias</span>
      </div>
      <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
        <div className={`h-full ${color} rounded-full transition-all`} style={{ width: `${pct}%` }} />
      </div>
      <div className="flex justify-between text-[10px] text-slate-400">
        <span>{cluster.avg_vcpus.toFixed(1)} vCPUs avg</span>
        <span>${cluster.avg_price_usd.toFixed(2)}/h avg</span>
      </div>
    </div>
  );
}

function InstanceRow({ item, rank, currency, rate }: { item: RankingItem; rank: number; currency: "USD" | "BRL"; rate: number }) {
  const price = currency === "BRL" ? item.price_per_month_usd * rate : item.price_per_month_usd;
  const priceLabel = currency === "BRL" ? `R$ ${price.toFixed(2)}` : `$${price.toFixed(2)}`;

  const badgeClass =
    item.value_score !== undefined
      ? item.value_score >= 1.2
        ? "bg-green-100 text-green-700"
        : item.value_score <= 0.8
        ? "bg-red-100 text-red-700"
        : "bg-slate-100 text-slate-700"
      : "bg-slate-100 text-slate-700";

  return (
    <div className="flex items-center gap-3 py-2 border-b border-slate-100 last:border-0">
      <span className="w-6 text-center text-xs font-bold text-slate-400">#{rank}</span>
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium text-slate-500">{item.provider}</span>
          <span className="text-sm font-semibold text-slate-900 truncate">{item.instance_type}</span>
        </div>
        <span className="text-xs text-slate-400">
          {item.vcpus}vCPU · {item.ram_gb}GB RAM
        </span>
      </div>
      <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${badgeClass}`}>
        {item.value_score !== undefined ? item.value_score.toFixed(2) : "—"}
      </span>
      <span className="text-sm font-bold text-slate-900 tabular-nums w-20 text-right">
        {priceLabel}
      </span>
    </div>
  );
}

export default function DashboardPage() {
  const [currency, setCurrency] = useState<"USD" | "BRL">("USD");
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [clusters, setClusters] = useState<{ clusters: ClusterSummary[]; total_clusters: number } | null>(null);
  const [rankingEconomy, setRankingEconomy] = useState<RankingItem[]>([]);
  const [rankingAbove, setRankingAbove] = useState<RankingItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const rate = 5.5;

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [s, c, econ, above] = await Promise.all([
        getStats(),
        getClusters(),
        getRankingEconomy(5),
        getRankingAboveMarket(5),
      ]);
      setStats(s);
      setClusters(c);
      setRankingEconomy(econ.items);
      setRankingAbove(above.items);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao carregar dados");
    }
    setLoading(false);
  }, []);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  if (loading) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center">
        <div className="flex flex-col items-center gap-4">
          <Loader2 className="w-10 h-10 animate-spin text-blue-600" />
          <p className="text-slate-500 font-medium">Carregando dashboard...</p>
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
          <h1 className="text-2xl font-bold text-slate-900">Dashboard Executivo</h1>
          <p className="text-sm text-slate-500 mt-1">
            Visão geral do catálogo multi-cloud e métricas de valor
          </p>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <StatCard
            icon={<Server className="w-5 h-5" />}
            value={stats?.total_instances?.toLocaleString("pt-BR") ?? "—"}
            label="Instâncias catalogadas"
            trend="neutral"
          />
          <StatCard
            icon={<Globe className="w-5 h-5" />}
            value={stats ? Object.keys(stats.providers).length : "—"}
            label="Provedores cloud"
            trend="neutral"
          />
          <StatCard
            icon={<Layers className="w-5 h-5" />}
            value={clusters?.total_clusters ?? "—"}
            label="Clusters identificados"
            trend="up"
          />
          <StatCard
            icon={<DollarSign className="w-5 h-5" />}
            value={
              stats?.price_range
                ? `$${stats.price_range.min.toFixed(2)} – $${stats.price_range.max.toFixed(2)}`
                : "—"
            }
            label="Faixa de preço (USD/h)"
          />
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-base font-bold text-slate-900">Distribuição por Cluster</h2>
              <Link
                href="/clusters"
                className="text-xs font-medium text-blue-600 hover:text-blue-700 hover:underline"
              >
                Ver detalhes →
              </Link>
            </div>
            <div className="space-y-3">
              {clusters?.clusters
                .sort((a, b) => b.instance_count - a.instance_count)
                .slice(0, 6)
                .map((cluster) => (
                  <ClusterBar key={cluster.id} cluster={cluster} />
                ))}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-base font-bold text-slate-900">Métricas dos Provedores</h2>
            </div>
            <div className="space-y-3">
              {stats &&
                Object.entries(stats.providers)
                  .sort(([, a], [, b]) => b - a)
                  .map(([provider, count]) => (
                    <div key={provider} className="flex items-center justify-between">
                      <span className="text-sm font-medium text-slate-700">{provider}</span>
                      <div className="flex items-center gap-2">
                        <div className="w-24 h-2 bg-slate-100 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-blue-500 rounded-full"
                            style={{ width: `${(count / stats.total_instances) * 100}%` }}
                          />
                        </div>
                        <span className="text-xs text-slate-500 tabular-nums w-12 text-right">
                          {count.toLocaleString("pt-BR")}
                        </span>
                      </div>
                    </div>
                  ))}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <CheckCircle className="w-5 h-5 text-green-600" />
              <h2 className="text-base font-bold text-slate-900">Melhores Oportunidades</h2>
            </div>
            <p className="text-xs text-slate-500 mb-3">Instâncias com melhor custo-benefício (value_score alto)</p>
            <div>
              {rankingEconomy.map((item, idx) => (
                <InstanceRow
                  key={item.id}
                  item={item}
                  rank={idx + 1}
                  currency={currency}
                  rate={rate}
                />
              ))}
            </div>
            <Link
              href="/ranking?type=economy"
              className="mt-4 block text-center text-xs font-medium text-green-600 hover:text-green-700 hover:underline"
            >
              Ver ranking completo →
            </Link>
          </div>

          <div className="rounded-2xl border border-red-200 bg-white p-6 shadow-sm">
            <div className="flex items-center gap-2 mb-4">
              <AlertTriangle className="w-5 h-5 text-red-600" />
              <h2 className="text-base font-bold text-slate-900">Acima do Padrão</h2>
            </div>
            <p className="text-xs text-slate-500 mb-3">Instâncias com preço acima do mercado (value_score baixo)</p>
            <div>
              {rankingAbove.map((item, idx) => (
                <InstanceRow
                  key={item.id}
                  item={item}
                  rank={idx + 1}
                  currency={currency}
                  rate={rate}
                />
              ))}
            </div>
            <Link
              href="/ranking?type=above-market"
              className="mt-4 block text-center text-xs font-medium text-red-600 hover:text-red-700 hover:underline"
            >
              Ver ranking completo →
            </Link>
          </div>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <Link
            href="/predicao"
            className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm hover:border-blue-300 hover:shadow-md transition-all"
          >
            <div className="rounded-lg bg-blue-100 p-2 text-blue-600">
              <TrendingDown className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900">Predição</div>
              <div className="text-xs text-slate-500">Estimar preço justo</div>
            </div>
          </Link>
          <Link
            href="/recomendacoes"
            className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm hover:border-blue-300 hover:shadow-md transition-all"
          >
            <div className="rounded-lg bg-purple-100 p-2 text-purple-600">
              <Server className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900">Similaridade</div>
              <div className="text-xs text-slate-500">Encontrar instâncias similares</div>
            </div>
          </Link>
          <Link
            href="/comparar"
            className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm hover:border-blue-300 hover:shadow-md transition-all"
          >
            <div className="rounded-lg bg-green-100 p-2 text-green-600">
              <Globe className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900">Comparar</div>
              <div className="text-xs text-slate-500">AWS vs Azure vs GCP</div>
            </div>
          </Link>
          <Link
            href="/catalogo"
            className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm hover:border-blue-300 hover:shadow-md transition-all"
          >
            <div className="rounded-lg bg-slate-100 p-2 text-slate-600">
              <Layers className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900">Catálogo</div>
              <div className="text-xs text-slate-500">Navegar todas instâncias</div>
            </div>
          </Link>
        </div>
      </main>
    </div>
  );
}
