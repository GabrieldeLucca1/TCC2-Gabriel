"use client";

import type { InstanceResult } from "@/lib/types";
import { formatPrice, starsText, PROVIDER_BG_LIGHT } from "@/lib/format";
import { Scale } from "lucide-react";

interface Props {
  data: InstanceResult[];
  currency: "USD" | "BRL";
  rate: number;
  maxLinhas?: number;
  compareIds?: number[];
  onToggleCompare?: (id: number) => void;
  canAddCompare?: boolean;
}

const VALUE_COLORS: Record<string, string> = {
  "Excelente valor": "bg-emerald-50 text-emerald-800 border-emerald-200",
  "Bom valor": "bg-blue-50 text-blue-800 border-blue-200",
  "Preco justo": "bg-slate-50 text-slate-700 border-slate-200",
  "Caro": "bg-red-50 text-red-800 border-red-200",
};

export default function ComparisonTable({ data, currency, rate, maxLinhas, compareIds = [], onToggleCompare, canAddCompare }: Props) {
  const linhas = maxLinhas != null ? data.slice(0, maxLinhas) : data;
  if (linhas.length === 0) return null;

  return (
    <div className="bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm">
      <div className="p-4 border-b border-slate-100">
        <h3 className="font-bold text-slate-900">Tabela comparativa entre provedores</h3>
        <p className="text-xs text-slate-500 mt-1">
          Mesma ordenação selecionada acima. Preço mensal estimado conforme horas/dia definidas nos filtros.
        </p>
      </div>
      <div className="overflow-x-auto scrollbar-thin">
        <table className="w-full text-sm min-w-[640px]">
          <thead className="bg-slate-50/80">
            <tr>
              {onToggleCompare && (
                <th className="px-2 py-3 text-center text-xs font-semibold text-slate-500 uppercase tracking-wider w-10">⚖</th>
              )}
              <th className="px-3 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">#</th>
              <th className="px-3 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wider">Provedor / Instância</th>
              <th className="px-3 py-3 text-center text-xs font-semibold text-slate-500 uppercase tracking-wider">vCPU</th>
              <th className="px-3 py-3 text-center text-xs font-semibold text-slate-500 uppercase tracking-wider">RAM</th>
              <th className="px-3 py-3 text-right text-xs font-semibold text-slate-500 uppercase tracking-wider">Preço/mês</th>
              <th className="px-3 py-3 text-center text-xs font-semibold text-slate-500 uppercase tracking-wider">Score</th>
              <th className="px-3 py-3 text-center text-xs font-semibold text-slate-500 uppercase tracking-wider">Valor</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {linhas.map((item, idx) => {
              const badge = PROVIDER_BG_LIGHT[item.provider] || "";
              return (
                <tr
                  key={item.id}
                  className={`hover:bg-slate-50/80 transition-colors ${idx === 0 ? "bg-blue-50/30" : ""}`}
                >
                  {onToggleCompare && (
                    <td className="px-2 py-3 text-center">
                      <button
                        type="button"
                        onClick={() => onToggleCompare(item.id)}
                        disabled={!compareIds.includes(item.id) && !canAddCompare}
                        className={`p-1.5 rounded-lg transition-all mx-auto block ${
                          compareIds.includes(item.id)
                            ? "bg-blue-100 text-blue-700 hover:bg-blue-200"
                            : canAddCompare
                              ? "bg-slate-100 text-slate-400 hover:bg-blue-50 hover:text-blue-600"
                              : "bg-slate-50 text-slate-200 cursor-not-allowed"
                        }`}
                        title={compareIds.includes(item.id) ? "Remover da comparação" : "Adicionar à comparação"}
                      >
                        <Scale className="w-4 h-4" />
                      </button>
                    </td>
                  )}
                  <td className="px-3 py-3 font-semibold text-slate-300 tabular-nums">{item.rank}</td>
                  <td className="px-3 py-3">
                    <div className="flex items-center gap-2">
                      <span className={`inline-block px-1.5 py-0.5 rounded text-xs font-semibold border ${badge}`}>
                        {item.provider}
                      </span>
                      <div>
                        <span className="font-medium text-slate-900">{item.instance_type}</span>
                        <div className="text-xs text-slate-400 mt-0.5">
                          {item.region_label}
                          {item.instance_family && (
                            <span className="ml-1 text-slate-300">· {item.instance_family}</span>
                          )}
                        </div>
                      </div>
                    </div>
                  </td>
                  <td className="px-3 py-3 text-center tabular-nums font-medium">{item.vcpus}</td>
                  <td className="px-3 py-3 text-center tabular-nums">{item.ram_gb} GB</td>
                  <td className="px-3 py-3 text-right font-semibold tabular-nums text-slate-900">
                    {formatPrice(item.price_per_month_usd, currency, rate)}
                  </td>
                  <td className="px-3 py-3 text-center text-amber-500 text-sm leading-none">
                    {starsText(item.stars)}
                  </td>
                  <td className="px-3 py-3 text-center">
                    <span
                      className={`text-xs px-2 py-1 rounded-full font-medium border ${
                        VALUE_COLORS[item.value_label] || "bg-slate-50 text-slate-700 border-slate-200"
                      }`}
                    >
                      {item.value_label}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
