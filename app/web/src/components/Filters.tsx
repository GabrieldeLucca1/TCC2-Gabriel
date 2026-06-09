"use client";

import { Cloud, MapPin, Settings2, Monitor } from "lucide-react";

const PERFIL_LABELS: Record<string, string> = {
  general: "Uso geral (balanceado)",
  compute: "Mais processamento (CPU)",
  memory: "Mais memória (RAM)",
  balanced: "Balanceado custo/desempenho",
  cost_optimized: "Priorizar menor custo",
};

const REGIAO_LABEL: Record<string, string> = {
  "us-east-1": "AWS EUA Leste (N. Virginia)",
  "us-west-2": "AWS EUA Oeste (Oregon)",
  "eu-west-1": "AWS Europa (Irlanda)",
  "sa-east-1": "AWS São Paulo",
  eastus: "Azure EUA Leste",
  westus2: "Azure EUA Oeste",
  westeurope: "Azure Europa Oeste",
  brazilsouth: "Azure Brasil Sul",
  "us-east1": "GCP EUA Leste",
  "us-central1": "GCP EUA Central",
  "europe-west1": "GCP Bélgica",
  "southamerica-east1": "GCP São Paulo",
};

function rotuloRegiao(codigo: string): string {
  return REGIAO_LABEL[codigo] ?? codigo;
}

interface Props {
  minVcpus: number;
  setMinVcpus: (v: number) => void;
  minRam: number;
  setMinRam: (v: number) => void;
  maxBudget: number;
  setMaxBudget: (v: number) => void;
  usageHours: number;
  setUsageHours: (v: number) => void;
  workloadType: string;
  setWorkloadType: (v: string) => void;
  os: string;
  setOs: (v: string) => void;
  providers: string[];
  setProviders: (v: string[]) => void;
  priceTypes: string[];
  setPriceTypes: (v: string[]) => void;
  availableProviders: string[];
  regions: string[];
  setRegions: (v: string[]) => void;
  availableRegions: string[];
  topN: number;
  setTopN: (v: number) => void;
  isCustom: boolean;
  currency: "USD" | "BRL";
  rate: number;
}

const PROVIDER_STYLE: Record<string, { active: string; inactive: string }> = {
  AWS: {
    active: "bg-orange-500 text-white border-orange-500 shadow-sm shadow-orange-200",
    inactive: "bg-white text-orange-600 border-orange-200 hover:border-orange-400",
  },
  Azure: {
    active: "bg-blue-600 text-white border-blue-600 shadow-sm shadow-blue-200",
    inactive: "bg-white text-blue-600 border-blue-200 hover:border-blue-400",
  },
  GCP: {
    active: "bg-green-600 text-white border-green-600 shadow-sm shadow-green-200",
    inactive: "bg-white text-green-600 border-green-200 hover:border-green-400",
  },
};

export default function Filters({
  minVcpus,
  setMinVcpus,
  minRam,
  setMinRam,
  maxBudget,
  setMaxBudget,
  usageHours,
  setUsageHours,
  workloadType,
  setWorkloadType,
  os,
  setOs,
  providers,
  setProviders,
  priceTypes,
  setPriceTypes,
  availableProviders,
  regions,
  setRegions,
  availableRegions,
  topN,
  setTopN,
  isCustom,
  currency,
  rate,
}: Props) {
  const toggleProvider = (p: string) => {
    setProviders(providers.includes(p) ? providers.filter((x) => x !== p) : [...providers, p]);
  };

  const toggleRegion = (r: string) => {
    setRegions(regions.includes(r) ? regions.filter((x) => x !== r) : [...regions, r]);
  };

  const togglePriceType = (pt: string) => {
    setPriceTypes(priceTypes.includes(pt) ? priceTypes.filter((x) => x !== pt) : [...priceTypes, pt]);
  };

  return (
    <div className="space-y-6">
      {/* Providers & Regions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div>
          <div className="flex items-center gap-2 mb-2">
            <Cloud className="w-4 h-4 text-slate-500" aria-hidden />
            <label className="text-sm font-semibold text-slate-800">Provedores</label>
            {providers.length > 0 && (
              <button
                type="button"
                onClick={() => setProviders([])}
                className="ml-auto text-xs text-blue-600 hover:underline"
              >
                Incluir todos
              </button>
            )}
          </div>
          <div className="flex flex-wrap gap-2">
            {availableProviders.map((p) => {
              const isActive = providers.length === 0 || providers.includes(p);
              const style = PROVIDER_STYLE[p] || {
                active: "bg-slate-700 text-white border-slate-700",
                inactive: "bg-white text-slate-600 border-slate-200",
              };
              return (
                <button
                  key={p}
                  type="button"
                  onClick={() => toggleProvider(p)}
                  className={`px-4 py-2 rounded-lg text-sm font-semibold border transition-all ${
                    isActive ? style.active : style.inactive
                  }`}
                >
                  {p}
                </button>
              );
            })}
          </div>
          {providers.length === 0 && (
            <p className="text-xs text-slate-400 mt-1.5">Todos os provedores incluídos na comparação</p>
          )}
        </div>

        <div>
          <div className="flex items-center gap-2 mb-2">
            <MapPin className="w-4 h-4 text-slate-500" aria-hidden />
            <label className="text-sm font-semibold text-slate-800">Regiões</label>
            {regions.length > 0 && (
              <button
                type="button"
                onClick={() => setRegions([])}
                className="ml-auto text-xs text-blue-600 hover:underline"
              >
                Todas as regiões
              </button>
            )}
          </div>
          <div className="max-h-32 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50/80 p-2 flex flex-wrap gap-1.5 scrollbar-thin">
            {availableRegions.length === 0 ? (
              <span className="text-xs text-slate-400 p-1">Nenhuma região listada</span>
            ) : (
              availableRegions.map((r) => {
                const isActive = regions.length === 0 || regions.includes(r);
                return (
                  <button
                    key={r}
                    type="button"
                    onClick={() => toggleRegion(r)}
                    className={`px-2 py-1 rounded-md text-xs font-medium border transition ${
                      isActive
                        ? "bg-emerald-600 text-white border-emerald-600"
                        : "bg-white text-slate-400 border-slate-200 hover:border-slate-300"
                    }`}
                    title={rotuloRegiao(r)}
                  >
                    {r}
                  </button>
                );
              })
            )}
          </div>
        </div>
      </div>

      {/* Requirements */}
      <div>
        <div className="flex items-center gap-2 mb-3">
          <Settings2 className="w-4 h-4 text-slate-500" aria-hidden />
          <h3 className="text-sm font-semibold text-slate-800">Requisitos e orçamento</h3>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1.5">
              Orçamento mensal ({currency})
            </label>
            <input
              type="range"
              min={10}
              max={5000}
              step={10}
              value={maxBudget}
              onChange={(e) => setMaxBudget(Number(e.target.value))}
              className="w-full accent-blue-600"
            />
            <div className="flex justify-between text-xs mt-1">
              <span className="text-slate-400">{currency === "BRL" ? "R$" : "$"}{Math.round(10 * (currency === "BRL" ? rate : 1))}</span>
              <span className="font-semibold text-slate-700">{currency === "BRL" ? "R$" : "US$"} {Math.round(maxBudget * (currency === "BRL" ? rate : 1)).toLocaleString("pt-BR")}/mês</span>
              <span className="text-slate-400">{currency === "BRL" ? "R$" : "$"}{Math.round(5000 * (currency === "BRL" ? rate : 1)).toLocaleString("pt-BR")}</span>
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1.5">Horas de uso / dia</label>
            <input
              type="range"
              min={1}
              max={24}
              value={usageHours}
              onChange={(e) => setUsageHours(Number(e.target.value))}
              className="w-full accent-blue-600"
            />
            <div className="flex justify-between text-xs mt-1">
              <span className="text-slate-400">1h</span>
              <span className="font-semibold text-slate-700">{usageHours}h/dia</span>
              <span className="text-slate-400">24h</span>
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1.5">Mínimo de vCPUs</label>
            <input
              type="number"
              min={1}
              max={256}
              value={minVcpus}
              onChange={(e) => setMinVcpus(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500 transition"
              disabled={!isCustom}
            />
            {!isCustom && (
              <p className="text-xs text-amber-600 mt-1">Definido pelo cenário selecionado</p>
            )}
          </div>

          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1.5">Mínimo de RAM (GB)</label>
            <input
              type="number"
              min={0.5}
              step={0.5}
              max={1024}
              value={minRam}
              onChange={(e) => setMinRam(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500 transition"
              disabled={!isCustom}
            />
          </div>
        </div>
      </div>

      {/* Profile & OS */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 items-end">
        {isCustom && (
          <div>
            <div className="flex items-center gap-2 mb-1.5">
              <Monitor className="w-4 h-4 text-slate-500" aria-hidden />
              <label className="text-sm font-medium text-slate-700">Perfil de prioridade</label>
            </div>
            <select
              value={workloadType}
              onChange={(e) => setWorkloadType(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-blue-500 focus:ring-1 focus:ring-blue-500 transition"
            >
              {Object.entries(PERFIL_LABELS).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </div>
        )}
        <div>
          <label className="block text-sm font-medium text-slate-700 mb-1.5">Sistema operacional</label>
          <select
            value={os}
            onChange={(e) => setOs(e.target.value)}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-blue-500 focus:ring-1 focus:ring-blue-500 transition"
          >
            <option value="Linux">Linux</option>
            <option value="Windows">Windows</option>
          </select>
        </div>

        <div>
          <label className="block text-sm font-medium text-slate-700 mb-1.5">Modelo de Cobrança</label>
          <div className="flex gap-2">
            {[
              { id: "on_demand", label: "On Demand" },
              { id: "spot", label: "Spot" },
            ].map((pt) => {
              const isActive = priceTypes.length === 0 || priceTypes.includes(pt.id);
              return (
                <button
                  key={pt.id}
                  type="button"
                  onClick={() => togglePriceType(pt.id)}
                  className={`flex-1 px-3 py-2 rounded-lg text-sm font-medium border transition-all ${
                    isActive
                      ? "bg-slate-800 text-white border-slate-800"
                      : "bg-white text-slate-600 border-slate-200 hover:border-slate-300"
                  }`}
                >
                  {pt.label}
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <label className="block text-sm font-medium text-slate-700 mb-1.5">Nº de resultados</label>
          <select
            value={topN}
            onChange={(e) => setTopN(Number(e.target.value))}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-blue-500 focus:ring-1 focus:ring-blue-500 transition"
          >
            {[5, 10, 15, 20, 30, 50].map((n) => (
              <option key={n} value={n}>
                {n} sugestões
              </option>
            ))}
          </select>
        </div>
      </div>
    </div>
  );
}
