"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Trophy,
  TrendingDown,
  TrendingUp,
  Loader2,
  AlertTriangle,
} from "lucide-react";
import { useSearchParams } from "next/navigation";
import Navigation from "@/components/layout/Navigation";
import { getRankingEconomy, getRankingAboveMarket, getRankingAligned } from "@/lib/api";
import type { RankingItem } from "@/lib/types";

type RankingType = "economy" | "above-market" | "aligned";

const RANKING_CONFIG = {
  economy: {
    label: "Melhores Oportunidades",
    description: "Instâncias com melhor custo-benefício (value_score alto)",
    icon: Trophy,
    color: "green",
  },
  "above-market": {
    label: "Acima do Padrão",
    description: "Instâncias com preço acima do mercado (evitar)",
    icon: TrendingDown,
    color: "red",
  },
  aligned: {
    label: "Preço Alinhado",
    description: "Instâncias com preços dentro da faixa esperada",
    icon: TrendingUp,
    color: "blue",
  },
};

function RankingTable({
  items,
  rankingType,
  currency,
  rate,
}: {
  items: RankingItem[];
  rankingType: RankingType;
  currency: "USD" | "BRL";
  rate: number;
}) {
  const getColorClass = (rankingType: RankingType, rank: number) => {
    if (rankingType === "economy") {
      return rank <= 3 ? "text-green-600 bg-green-50" : "text-slate-600 bg-slate-50";
    }
    if (rankingType === "above-market") {
      return rank <= 3 ? "text-red-600 bg-red-50" : "text-slate-600 bg-slate-50";
    }
    return "text-blue-600 bg-blue-50";
  };

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-slate-200">
            <th className="text-left py-3 px-4 text-xs font-bold text-slate-500 uppercase">#</th>
            <th className="text-left py-3 px-4 text-xs font-bold text-slate-500 uppercase">Instância</th>
            <th className="text-left py-3 px-4 text-xs font-bold text-slate-500 uppercase">Specs</th>
            <th className="text-right py-3 px-4 text-xs font-bold text-slate-500 uppercase">Preço/h</th>
            <th className="text-right py-3 px-4 text-xs font-bold text-slate-500 uppercase">Preço/mês</th>
            {rankingType !== "aligned" && (
              <th className="text-right py-3 px-4 text-xs font-bold text-slate-500 uppercase">Value Score</th>
            )}
            {rankingType === "economy" && (
              <th className="text-right py-3 px-4 text-xs font-bold text-slate-500 uppercase">Economia vs Mediana</th>
            )}
          </tr>
        </thead>
        <tbody>
          {items.map((item, idx) => (
            <tr
              key={item.id}
              className="border-b border-slate-100 hover:bg-slate-50 transition-colors"
            >
              <td className="py-3 px-4">
                <span
                  className={`inline-flex items-center justify-center w-6 h-6 rounded-full text-xs font-bold ${getColorClass(
                    rankingType,
                    idx + 1
                  )}`}
                >
                  {idx + 1}
                </span>
              </td>
              <td className="py-3 px-4">
                <div>
                  <div className="font-medium text-slate-900">{item.instance_type}</div>
                  <div className="text-xs text-slate-400">{item.provider}</div>
                </div>
              </td>
              <td className="py-3 px-4">
                <div className="text-xs text-slate-600">
                  {item.vcpus}vCPU · {item.ram_gb}GB
                  {item.gpu_count > 0 && ` · ${item.gpu_count}GPU`}
                </div>
                <div className="text-xs text-slate-400">
                  {item.region} · {item.os} · {item.category}
                </div>
              </td>
              <td className="py-3 px-4 text-right font-medium text-slate-900 tabular-nums">
                ${currency === "BRL" ? (item.price_per_hour_usd * rate).toFixed(4) : item.price_per_hour_usd.toFixed(4)}
              </td>
              <td className="py-3 px-4 text-right font-medium text-slate-900 tabular-nums">
                ${currency === "BRL" ? (item.price_per_month_usd * rate).toFixed(2) : item.price_per_month_usd.toFixed(2)}
              </td>
              {rankingType !== "aligned" && (
                <td className="py-3 px-4 text-right">
                  {item.value_score !== undefined && (
                    <span
                      className={`px-2 py-0.5 rounded text-xs font-bold ${
                        item.value_score >= 1.2
                          ? "bg-green-100 text-green-700"
                          : item.value_score <= 0.8
                          ? "bg-red-100 text-red-700"
                          : "bg-slate-100 text-slate-600"
                      }`}
                    >
                      {item.value_score.toFixed(2)}
                    </span>
                  )}
                </td>
              )}
              {rankingType === "economy" && (
                <td className="py-3 px-4 text-right">
                  {item.savings_vs_median_pct !== undefined && (
                    <span className="text-green-600 font-medium text-xs">
                      -{item.savings_vs_median_pct.toFixed(1)}%
                    </span>
                  )}
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function RankingPage() {
  const searchParams = useSearchParams();
  const initialType = (searchParams.get("type") as RankingType) || "economy";

  const [currency, setCurrency] = useState<"USD" | "BRL">("USD");
  const [rankingType, setRankingType] = useState<RankingType>(initialType);
  const [items, setItems] = useState<RankingItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const rate = 5.5;

  const fetchRanking = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      let res;
      switch (rankingType) {
        case "economy":
          res = await getRankingEconomy(50);
          break;
        case "above-market":
          res = await getRankingAboveMarket(50);
          break;
        case "aligned":
          res = await getRankingAligned(50);
          break;
      }
      setItems(res.items);
      setTotal(res.total);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao carregar ranking");
    }
    setLoading(false);
  }, [rankingType]);

  useEffect(() => {
    fetchRanking();
  }, [fetchRanking]);

  const config = RANKING_CONFIG[rankingType];
  const Icon = config.icon;

  return (
    <div className="min-h-screen bg-slate-50 pb-20">
      <Navigation currency={currency} onCurrencyChange={setCurrency} />

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-8 space-y-8">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Ranking de Oportunidades</h1>
          <p className="text-sm text-slate-500 mt-1">
            Classificação de instâncias por custo-benefício
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {(Object.keys(RANKING_CONFIG) as RankingType[]).map((type) => {
            const cfg = RANKING_CONFIG[type];
            const C = cfg.icon;
            const isActive = rankingType === type;
            return (
              <button
                key={type}
                onClick={() => setRankingType(type)}
                className={`flex items-center gap-2 px-4 py-2 rounded-xl font-medium text-sm transition-all ${
                  isActive
                    ? `bg-${cfg.color}-600 text-white shadow-sm`
                    : "bg-white text-slate-600 border border-slate-200 hover:border-slate-300"
                }`}
              >
                <C className="w-4 h-4" aria-hidden />
                {cfg.label}
              </button>
            );
          })}
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
          <div className="p-6 border-b border-slate-200">
            <div className="flex items-center gap-3">
              <div className={`rounded-lg p-2 text-${config.color}-600 bg-${config.color}-50`}>
                <Icon className="w-5 h-5" />
              </div>
              <div>
                <h2 className="text-base font-bold text-slate-900">{config.label}</h2>
                <p className="text-sm text-slate-500">{config.description}</p>
              </div>
              <div className="ml-auto text-sm text-slate-500">
                {total} instâncias
              </div>
            </div>
          </div>

          {loading ? (
            <div className="flex items-center justify-center py-24">
              <Loader2 className="w-10 h-10 animate-spin text-blue-600" />
            </div>
          ) : error ? (
            <div className="p-6">
              <div className="rounded-xl border border-red-200 bg-red-50 p-4 flex gap-3">
                <AlertTriangle className="w-5 h-5 text-red-500 shrink-0" />
                <div>
                  <p className="text-sm font-semibold text-red-900">Erro</p>
                  <p className="text-xs text-red-700 mt-1">{error}</p>
                </div>
              </div>
            </div>
          ) : items.length > 0 ? (
            <RankingTable items={items} rankingType={rankingType} currency={currency} rate={rate} />
          ) : (
            <div className="p-12 text-center">
              <Trophy className="w-12 h-12 text-slate-300 mx-auto mb-3" />
              <p className="text-slate-500">Nenhuma instância encontrada neste ranking</p>
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-slate-900 mb-2">Sobre o Value Score</h2>
          <div className="prose prose-sm max-w-none text-slate-600">
            <p>
              O <strong>Value Score</strong> é calculado como a razão entre o preço real e o preço
              previsto pelo modelo XGBoost. Quanto maior o score, melhor o custo-benefício.
            </p>
            <ul className="mt-2 space-y-1">
              <li>
                <strong>Score {'< 0.8'}</strong>: Preço acima do esperado —可能有更好的选择
              </li>
              <li>
                <strong>Score 0.8 – 1.2</strong>: Preço alinhado ao mercado
              </li>
              <li>
                <strong>Score {'> 1.2'}</strong>: Excelente custo-benefício — boa oportunidade
              </li>
            </ul>
          </div>
        </div>
      </main>
    </div>
  );
}
