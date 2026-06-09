"use client";

import { useState, useCallback } from "react";
import { ChevronDown, ChevronUp, Zap, Star, ArrowRightLeft, Scale, Code, Cpu, Database } from "lucide-react";
import type { AlternativeResult, InstanceResult } from "@/lib/types";
import { formatPrice, starsText, PROVIDER_BORDER, PROVIDER_BG_LIGHT } from "@/lib/format";
import { getAlternatives, getIaC } from "@/lib/api";

interface Props {
  item: InstanceResult;
  currency: "USD" | "BRL";
  rate: number;
  isComparing?: boolean;
  onToggleCompare?: (id: number) => void;
  canAddCompare?: boolean;
}

export default function RecommendationCard({ item, currency, rate, isComparing, onToggleCompare, canAddCompare }: Props) {
  const [expanded, setExpanded] = useState(false);
  const [alternatives, setAlternatives] = useState<AlternativeResult[]>([]);
  const [loadingAlts, setLoadingAlts] = useState(false);
  
  const [showIaC, setShowIaC] = useState(false);
  const [iacCode, setIacCode] = useState<string | null>(null);
  const [loadingIaC, setLoadingIaC] = useState(false);

  const toggleExpanded = useCallback(async () => {
    if (!expanded && alternatives.length === 0) {
      setLoadingAlts(true);
      try {
        const res = await getAlternatives(item.id);
        setAlternatives(res.alternatives);
      } catch {
        /* silently handle */
      }
      setLoadingAlts(false);
    }
    setExpanded((prev) => !prev);
  }, [expanded, alternatives.length, item.id]);

  const handleGenerateIaC = useCallback(async () => {
    setShowIaC(true);
    if (!iacCode) {
      setLoadingIaC(true);
      try {
        const res = await getIaC(item.id);
        setIacCode(res.code);
      } catch {
        setIacCode("# Erro ao gerar o código IaC.\n# Por favor, tente novamente mais tarde.");
      }
      setLoadingIaC(false);
    }
  }, [item.id, iacCode]);

  const handleCopyIaC = useCallback(() => {
    if (iacCode) {
      navigator.clipboard.writeText(iacCode);
      alert("Código Terraform copiado para a área de transferência!");
    }
  }, [iacCode]);

  const borderClass = PROVIDER_BORDER[item.provider] || "border-l-slate-400";
  const providerBadge = PROVIDER_BG_LIGHT[item.provider] || "bg-slate-50 text-slate-700";

  const scores = [
    { label: "CPU", value: item.compute_score, color: "bg-blue-500" },
    { label: "Memória", value: item.memory_score, color: "bg-purple-500" },
    { label: "Custo", value: item.cost_score, color: "bg-emerald-500" },
    { label: "Valor ML", value: item.value_score, color: "bg-amber-500" },
  ];

  return (
    <article
      className={`bg-white rounded-xl border ${isComparing ? "border-blue-400 ring-2 ring-blue-100" : "border-slate-200"} border-l-4 ${borderClass} shadow-sm hover:shadow-md transition-all`}
    >
      <div className="p-5 space-y-3">
        {/* Header */}
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <span className="text-xl font-bold text-slate-300 shrink-0 tabular-nums select-none">
              #{item.rank}
            </span>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span className={`px-2 py-0.5 rounded-full text-xs font-semibold border ${providerBadge}`}>
                  {item.provider}
                </span>
                <h3 className="font-semibold text-slate-900 truncate text-sm">{item.instance_type}</h3>
              </div>
              <p className="text-xs text-slate-500 mt-0.5">
                {item.region_label}
                {item.available_regions_count && item.available_regions_count > 1 && (
                  <span className="ml-1.5 text-blue-500 font-medium">· e mais {item.available_regions_count - 1} {item.available_regions_count - 1 === 1 ? "região" : "regiões"}</span>
                )}
                {item.instance_family && (
                  <span className="ml-1.5 text-slate-400">· {item.instance_family}</span>
                )}
              </p>
            </div>
          </div>
          <div className="flex items-start gap-2 shrink-0">
            {onToggleCompare && (
              <button
                type="button"
                onClick={() => onToggleCompare(item.id)}
                disabled={!isComparing && !canAddCompare}
                className={`mt-1 p-1.5 rounded-lg transition-all ${
                  isComparing
                    ? "bg-blue-100 text-blue-700 hover:bg-blue-200"
                    : canAddCompare
                      ? "bg-slate-100 text-slate-400 hover:bg-blue-50 hover:text-blue-600"
                      : "bg-slate-50 text-slate-200 cursor-not-allowed"
                }`}
                title={isComparing ? "Remover da comparação" : "Adicionar à comparação"}
              >
                <Scale className="w-4 h-4" />
              </button>
            )}
            <div className="text-right">
              <div className="text-lg font-bold text-slate-900 tabular-nums">
                {formatPrice(item.price_per_month_usd, currency, rate)}
                <span className="text-xs font-normal text-slate-400"> /mês</span>
              </div>
              <div className="text-xs text-slate-400 tabular-nums">
                {formatPrice(item.price_per_hour_usd, currency, rate)} /h
              </div>
            </div>
          </div>
        </div>

        {/* Specs grid */}
        <div className="flex flex-wrap gap-4 pt-1">
          <div className="flex items-center gap-1.5 text-sm text-slate-700">
            <Cpu className="w-4 h-4 text-slate-400" />
            <span className="font-semibold">{item.vcpus}</span>
            <span className="text-xs text-slate-500">vCPUs</span>
          </div>
          <div className="flex items-center gap-1.5 text-sm text-slate-700">
            <Database className="w-4 h-4 text-slate-400" />
            <span className="font-semibold">{item.ram_gb}</span>
            <span className="text-xs text-slate-500">GB RAM</span>
          </div>
          <div className="flex items-center gap-1.5 text-sm text-slate-700">
            <span className="text-amber-500 font-bold">{starsText(item.stars)}</span>
          </div>
        </div>

        {/* Badges */}
        <div className="flex flex-wrap gap-1.5 pt-1 border-b border-slate-100 pb-3">
          {item.badges.map((b) => (
            <span
              key={b}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-semibold bg-blue-50 text-blue-700 border border-blue-100"
            >
              {b === "Oferta" ? <Zap className="w-3 h-3 text-amber-500" /> : <Star className="w-3 h-3 text-amber-500" />}
              {b}
            </span>
          ))}
          <span
            className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold border ${
              item.price_type === "spot" 
                ? "bg-purple-50 text-purple-700 border-purple-200" 
                : "bg-emerald-50 text-emerald-700 border-emerald-200"
            }`}
          >
            {item.price_type === "spot" ? "Spot" : "On Demand"}
          </span>
        </div>

        {/* Action Buttons */}
        <div className="flex flex-wrap items-center gap-3 pt-2">
          <button
            type="button"
            onClick={toggleExpanded}
            className="flex items-center gap-1.5 text-xs font-medium text-blue-600 hover:text-blue-800 transition-colors"
          >
            {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            <ArrowRightLeft className="w-3 h-3" />
            {expanded ? "Ocultar alternativas" : "Ver similares em outras nuvens"}
          </button>
          
          <button
            type="button"
            onClick={handleGenerateIaC}
            className="flex items-center gap-1.5 text-xs font-medium text-purple-600 hover:text-purple-800 transition-colors ml-auto"
          >
            <Code className="w-3.5 h-3.5" />
            Gerar Terraform
          </button>
        </div>

        {/* IaC Panel */}
        {showIaC && (
          <div className="mt-3 p-3 bg-slate-900 rounded-lg border border-slate-800 shadow-inner relative">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-semibold text-slate-300">Terraform (IaC)</span>
              <div className="flex gap-2">
                <button
                  onClick={handleCopyIaC}
                  disabled={loadingIaC || !iacCode}
                  className="text-[10px] bg-slate-800 hover:bg-slate-700 text-slate-300 px-2 py-1 rounded transition-colors"
                >
                  Copiar Código
                </button>
                <button
                  onClick={() => setShowIaC(false)}
                  className="text-[10px] bg-slate-800 hover:bg-slate-700 text-slate-300 px-2 py-1 rounded transition-colors"
                >
                  Fechar
                </button>
              </div>
            </div>
            
            {loadingIaC ? (
              <div className="flex items-center justify-center py-4">
                <p className="text-xs text-slate-500 animate-pulse">Gerando código IaC otimizado...</p>
              </div>
            ) : (
              <pre className="text-[10px] text-emerald-400 font-mono overflow-x-auto whitespace-pre-wrap max-h-48 scrollbar-thin scrollbar-thumb-slate-700 scrollbar-track-slate-900">
                <code>{iacCode}</code>
              </pre>
            )}
          </div>
        )}

        {/* Alternatives list */}
        {expanded && (
          <div className="border-t border-slate-100 pt-3">
            {loadingAlts ? (
              <p className="text-xs text-slate-400 animate-pulse">Carregando alternativas…</p>
            ) : alternatives.length === 0 ? (
              <p className="text-xs text-slate-400">Nenhuma alternativa encontrada neste cluster.</p>
            ) : (
              <ul className="space-y-2">
                {alternatives.map((alt) => (
                  <li
                    key={alt.id}
                    className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 p-2.5 bg-slate-50 rounded-lg text-sm border border-slate-100"
                  >
                    <div>
                      <span className="font-semibold text-slate-800">{alt.provider}</span>{" "}
                      <span className="text-slate-700">{alt.instance_type}</span>
                      <span className="text-xs text-slate-500 ml-2">
                        {alt.vcpus} vCPU · {alt.ram_gb} GB
                      </span>
                    </div>
                    <div className="text-right">
                      <div className="font-semibold tabular-nums text-slate-800">
                        {formatPrice(alt.price_per_month_usd, currency, rate)}/mês
                      </div>
                      <div className="text-xs text-slate-400">
                        Similaridade: {((alt.similarity || 0) * 100).toFixed(0)}%
                      </div>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </article>
  );
}
