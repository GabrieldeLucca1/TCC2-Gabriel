"use client";

import { X, Scale } from "lucide-react";
import type { InstanceResult } from "@/lib/types";
import { formatPrice, PROVIDER_BG_LIGHT, PROVIDER_COLORS } from "@/lib/format";

interface Props {
  items: InstanceResult[];
  currency: "USD" | "BRL";
  rate: number;
  onClose: () => void;
  onRemove: (id: number) => void;
  onClear: () => void;
}

const SPEC_ROWS: { label: string; render: (item: InstanceResult, currency: "USD" | "BRL", rate: number) => string | number }[] = [
  { label: "Provedor", render: (i) => i.provider },
  { label: "Tipo", render: (i) => i.instance_type },
  { label: "Família", render: (i) => i.instance_family || "—" },
  { label: "Região", render: (i) => i.region_label },
  { label: "vCPUs", render: (i) => i.vcpus },
  { label: "RAM", render: (i) => `${i.ram_gb} GB` },
  { label: "SO", render: (i) => i.os },
  { label: "Preço/hora", render: (i, c, r) => formatPrice(i.price_per_hour_usd, c, r) },
  { label: "Preço/mês", render: (i, c, r) => formatPrice(i.price_per_month_usd, c, r) },
  { label: "Score", render: (i) => `${(i.score * 100).toFixed(0)}%` },
  { label: "Estrelas", render: (i) => `${"★".repeat(i.stars)}${"☆".repeat(5 - i.stars)}` },
  { label: "Custo-benefício", render: (i) => i.value_label },
  { label: "Value ratio", render: (i) => i.value_ratio.toFixed(2) },
  { label: "CPU score", render: (i) => `${(i.compute_score * 100).toFixed(0)}%` },
  { label: "Memória score", render: (i) => `${(i.memory_score * 100).toFixed(0)}%` },
  { label: "Custo score", render: (i) => `${(i.cost_score * 100).toFixed(0)}%` },
  { label: "Valor ML score", render: (i) => `${(i.value_score * 100).toFixed(0)}%` },
];

function bestIndex(items: InstanceResult[], fn: (item: InstanceResult) => number, mode: "min" | "max"): number {
  if (items.length === 0) return -1;
  let best = 0;
  for (let i = 1; i < items.length; i++) {
    if (mode === "min" ? fn(items[i]) < fn(items[best]) : fn(items[i]) > fn(items[best])) {
      best = i;
    }
  }
  return best;
}

export default function CompareModal({ items, currency, rate, onClose, onRemove, onClear }: Props) {
  if (items.length === 0) return null;

  const cheapestIdx = bestIndex(items, (i) => i.price_per_month_usd, "min");
  const bestScoreIdx = bestIndex(items, (i) => i.score, "max");

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 backdrop-blur-sm p-4 animate-fade-in">
      <div className="bg-white rounded-2xl shadow-2xl w-full max-w-6xl max-h-[90vh] flex flex-col overflow-hidden animate-slide-up">
        {/* Header */}
        <div className="p-5 border-b border-slate-100 flex items-center justify-between bg-slate-50/50">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-blue-100 text-blue-600 rounded-lg">
              <Scale className="w-5 h-5" aria-hidden />
            </div>
            <div>
              <h2 className="text-lg font-bold text-slate-900">Comparação Detalhada de Instâncias</h2>
              <p className="text-sm text-slate-500">
                {items.length} {items.length === 1 ? "instância selecionada" : "instâncias selecionadas"} (máx. 3)
              </p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={onClear}
              className="text-sm font-medium text-slate-500 hover:text-red-600 transition-colors"
            >
              Limpar tudo
            </button>
            <button
              onClick={onClose}
              className="p-2 text-slate-400 hover:text-slate-700 hover:bg-slate-100 rounded-full transition-colors"
            >
              <X className="w-6 h-6" />
            </button>
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-auto scrollbar-thin scrollbar-thumb-slate-300">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-100">
                <th className="px-6 py-4 text-left text-xs font-bold text-slate-500 uppercase tracking-wider w-48 shrink-0 bg-slate-50/90 sticky left-0 z-10 backdrop-blur-sm">
                  Especificação
                </th>
                {items.map((item, idx) => {
                  const providerBadge = PROVIDER_BG_LIGHT[item.provider] || "";
                  const isCheapest = idx === cheapestIdx && items.length > 1;
                  const isBestScore = idx === bestScoreIdx && items.length > 1;
                  return (
                    <th
                      key={item.id}
                      className="px-6 py-4 text-center min-w-[220px]"
                      style={{ borderTop: `4px solid ${PROVIDER_COLORS[item.provider] || "#94a3b8"}` }}
                    >
                      <div className="flex flex-col items-center justify-center gap-2 mb-2">
                        <div className="flex items-center gap-2">
                          <span className={`px-2 py-1 rounded-full text-xs font-bold border ${providerBadge}`}>
                            {item.provider}
                          </span>
                          <button
                            type="button"
                            onClick={() => onRemove(item.id)}
                            className="p-1 rounded-full hover:bg-red-100 text-slate-400 hover:text-red-600 transition-colors"
                            title="Remover"
                          >
                            <X className="w-4 h-4" />
                          </button>
                        </div>
                        <div className="font-bold text-slate-900 text-base">{item.instance_type}</div>
                      </div>
                      <div className="flex justify-center gap-2 mt-2 h-6">
                        {isCheapest && (
                          <span className="text-xs px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 font-bold shadow-sm">
                            Mais barato
                          </span>
                        )}
                        {isBestScore && (
                          <span className="text-xs px-2 py-0.5 rounded-full bg-blue-50 text-blue-700 border border-blue-200 font-bold shadow-sm">
                            Melhor ML Score
                          </span>
                        )}
                      </div>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {SPEC_ROWS.map((spec, rowIdx) => {
                const values = items.map((item) => spec.render(item, currency, rate));
                const allSame = items.length > 1 && values.every((v) => v === values[0]);

                return (
                  <tr
                    key={spec.label}
                    className={`${rowIdx % 2 === 0 ? "bg-white" : "bg-slate-50/30"} hover:bg-blue-50/50 transition-colors`}
                  >
                    <td className="px-6 py-3.5 text-sm font-bold text-slate-700 bg-slate-50/90 sticky left-0 z-10 border-r border-slate-100 backdrop-blur-sm">
                      {spec.label}
                    </td>
                    {items.map((item, colIdx) => {
                      const value = values[colIdx];
                      const isPrice = spec.label.startsWith("Preço");
                      const isBestPrice = isPrice && colIdx === cheapestIdx && items.length > 1;
                      return (
                        <td
                          key={item.id}
                          className={`px-6 py-3.5 text-center text-sm tabular-nums ${
                            allSame ? "text-slate-400" : "text-slate-900"
                          } ${isBestPrice ? "font-black text-emerald-700 bg-emerald-50/30" : "font-medium"}`}
                        >
                          {value}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}

              {/* Price difference row */}
              {items.length > 1 && (
                <tr className="border-t-4 border-slate-200 bg-slate-100/50">
                  <td className="px-6 py-4 text-sm font-black text-slate-800 sticky left-0 z-10 border-r border-slate-200 bg-slate-100/90 backdrop-blur-sm">
                    Diferença vs. mais barato
                  </td>
                  {items.map((item, idx) => {
                    const cheapest = items[cheapestIdx].price_per_month_usd;
                    const diff = item.price_per_month_usd - cheapest;
                    const pct = cheapest > 0 ? (diff / cheapest) * 100 : 0;
                    return (
                      <td key={item.id} className="px-6 py-4 text-center">
                        {idx === cheapestIdx ? (
                          <span className="text-sm font-black text-emerald-600 flex items-center justify-center gap-1">
                            ✨ Referência
                          </span>
                        ) : (
                          <span className="text-sm font-bold text-red-600">
                            +{formatPrice(diff, currency, rate)} (+{pct.toFixed(1)}%)
                          </span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
