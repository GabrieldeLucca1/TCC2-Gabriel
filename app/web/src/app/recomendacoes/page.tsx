"use client";

import { useCallback, useState } from "react";
import {
  Search,
  Loader2,
  AlertTriangle,
  Server,
  X,
} from "lucide-react";
import Navigation from "@/components/layout/Navigation";
import { findSimilar, findSimilarById } from "@/lib/api";
import type { AlternativeInstance, SimilarityResponse } from "@/lib/types";

function SimilarityBar({ similarity }: { similarity: number }) {
  const pct = similarity * 100;
  const color =
    pct >= 90 ? "bg-green-500" : pct >= 75 ? "bg-blue-500" : pct >= 60 ? "bg-yellow-500" : "bg-slate-400";

  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
        <div className={`h-full ${color} rounded-full`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs font-medium text-slate-600 w-12 text-right">
        {(pct).toFixed(0)}%
      </span>
    </div>
  );
}

function InstanceCard({
  instance,
  currency,
  rate,
  isReference = false,
}: {
  instance: AlternativeInstance | SimilarityResponse["reference_instance"];
  currency: "USD" | "BRL";
  rate: number;
  isReference?: boolean;
}) {
  const price = isReference
    ? (instance as SimilarityResponse["reference_instance"]).price_per_hour_usd
    : (instance as AlternativeInstance).price_per_hour_usd;

  const sim = !isReference ? (instance as AlternativeInstance).similarity : undefined;

  return (
    <div className={`rounded-xl border p-4 ${isReference ? "border-blue-300 bg-blue-50" : "border-slate-200 bg-white"}`}>
      <div className="flex items-start justify-between mb-2">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-slate-500">{instance.provider}</span>
            {isReference && (
              <span className="px-2 py-0.5 bg-blue-500 text-white text-[10px] font-bold rounded">
                REFERÊNCIA
              </span>
            )}
          </div>
          <h3 className="font-bold text-slate-900">{instance.instance_type}</h3>
        </div>
        <div className="text-right">
          <div className="text-lg font-bold text-slate-900">
            ${currency === "BRL" ? (price * rate).toFixed(2) : price.toFixed(4)}
          </div>
          <div className="text-[10px] text-slate-400">/h</div>
        </div>
      </div>

      <div className="flex gap-4 text-xs text-slate-500 mb-3">
        <span>{instance.vcpus} vCPUs</span>
        <span>{instance.ram_gb} GB RAM</span>
        {instance.gpu_count > 0 && <span>{instance.gpu_count} GPUs</span>}
      </div>

      <div className="text-xs text-slate-400 mb-1">
        {instance.region} · {instance.os} · {instance.category}
      </div>

      {!isReference && sim !== undefined && (
        <div className="mt-3 pt-3 border-t border-slate-100">
          <div className="text-[10px] text-slate-400 mb-1">Similaridade técnica</div>
          <SimilarityBar similarity={sim} />
        </div>
      )}

      {!isReference && (instance as AlternativeInstance).price_alignment && (
        <div className="mt-2">
          <span
            className={`px-2 py-0.5 rounded text-[10px] font-bold ${
              (instance as AlternativeInstance).price_alignment === "above"
                ? "bg-red-100 text-red-700"
                : (instance as AlternativeInstance).price_alignment === "below"
                ? "bg-green-100 text-green-700"
                : "bg-blue-100 text-blue-700"
            }`}
          >
            {(instance as AlternativeInstance).price_alignment === "above"
              ? "Acima do padrão"
              : (instance as AlternativeInstance).price_alignment === "below"
              ? "Abaixo do padrão"
              : "Alinhado"}
          </span>
        </div>
      )}
    </div>
  );
}

export default function RecomendacoesPage() {
  const [currency, setCurrency] = useState<"USD" | "BRL">("USD");
  const [mode, setMode] = useState<"specs" | "id">("specs");

  const [vcpus, setVcpus] = useState(4);
  const [ramGb, setRamGb] = useState(16);
  const [gpuCount, setGpuCount] = useState(0);
  const [category, setCategory] = useState("");
  const [instanceId, setInstanceId] = useState("");
  const [topN, setTopN] = useState(5);
  const [excludeProviders, setExcludeProviders] = useState<string[]>([]);

  const [result, setResult] = useState<SimilarityResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const rate = 5.5;

  const handleSearch = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      let res: SimilarityResponse;
      if (mode === "id") {
        const id = parseInt(instanceId, 10);
        if (isNaN(id)) {
          throw new Error("ID da instância inválido");
        }
        res = await findSimilarById(id, topN);
      } else {
        res = await findSimilar({
          vcpus,
          ram_gb: ramGb,
          gpu_count: gpuCount > 0 ? gpuCount : undefined,
          category: category || undefined,
          top_n: topN,
          exclude_providers: excludeProviders.length > 0 ? excludeProviders : undefined,
        });
      }
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao buscar similaridades");
    }
    setLoading(false);
  }, [mode, vcpus, ramGb, gpuCount, category, instanceId, topN, excludeProviders]);

  const toggleExcludeProvider = (p: string) => {
    setExcludeProviders((prev) => (prev.includes(p) ? prev.filter((x) => x !== p) : [...prev, p]));
  };

  return (
    <div className="min-h-screen bg-slate-50 pb-20">
      <Navigation currency={currency} onCurrencyChange={setCurrency} />

      <main className="max-w-5xl mx-auto px-4 sm:px-6 py-8 space-y-8">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Motor de Similaridade</h1>
          <p className="text-sm text-slate-500 mt-1">
            Encontre instâncias similares usando KNN com distância euclidiana
          </p>
        </div>

        <div className="flex gap-2 p-1 bg-slate-200/50 rounded-xl max-w-md">
          <button
            onClick={() => setMode("specs")}
            className={`flex-1 py-2 px-4 rounded-lg font-bold text-sm transition-all ${
              mode === "specs"
                ? "bg-white text-blue-600 shadow-sm ring-1 ring-slate-200/50"
                : "text-slate-500 hover:text-slate-700"
            }`}
          >
            Por Especificações
          </button>
          <button
            onClick={() => setMode("id")}
            className={`flex-1 py-2 px-4 rounded-lg font-bold text-sm transition-all ${
              mode === "id"
                ? "bg-white text-blue-600 shadow-sm ring-1 ring-slate-200/50"
                : "text-slate-500 hover:text-slate-700"
            }`}
          >
            Por ID
          </button>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          {mode === "specs" ? (
            <>
              <h2 className="text-base font-bold text-slate-900">Especificações da Instância</h2>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">vCPUs</label>
                  <input
                    type="number"
                    value={vcpus}
                    onChange={(e) => setVcpus(Number(e.target.value))}
                    min={1}
                    max={256}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">RAM (GB)</label>
                  <input
                    type="number"
                    value={ramGb}
                    onChange={(e) => setRamGb(Number(e.target.value))}
                    min={1}
                    max={4096}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">GPUs</label>
                  <input
                    type="number"
                    value={gpuCount}
                    onChange={(e) => setGpuCount(Number(e.target.value))}
                    min={0}
                    max={8}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">Categoria</label>
                  <input
                    type="text"
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                    placeholder="ex: standard, compute"
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
              </div>

              <div className="flex gap-2">
                {["AWS", "Azure", "GCP"].map((p) => (
                  <button
                    key={p}
                    onClick={() => toggleExcludeProvider(p)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                      excludeProviders.includes(p)
                        ? "bg-red-100 text-red-700 ring-1 ring-red-200"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                    }`}
                  >
                    Excluir {p}
                  </button>
                ))}
              </div>
            </>
          ) : (
            <>
              <h2 className="text-base font-bold text-slate-900">Buscar por ID da Instância</h2>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">ID da Instância</label>
                <input
                  type="number"
                  value={instanceId}
                  onChange={(e) => setInstanceId(e.target.value)}
                  placeholder="Digite o ID"
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>
            </>
          )}

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Número de resultados</label>
              <input
                type="number"
                value={topN}
                onChange={(e) => setTopN(Number(e.target.value))}
                min={1}
                max={20}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>
          </div>

          <button
            onClick={handleSearch}
            disabled={loading}
            className="w-full py-3 bg-blue-600 text-white font-bold rounded-xl hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
          >
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Buscando...
              </>
            ) : (
              <>
                <Search className="w-4 h-4" />
                Encontrar Similar
              </>
            )}
          </button>
        </div>

        {error && (
          <div className="rounded-xl border border-red-200 bg-red-50 p-4 flex gap-3">
            <AlertTriangle className="w-5 h-5 text-red-500 shrink-0" />
            <div>
              <p className="text-sm font-semibold text-red-900">Erro</p>
              <p className="text-xs text-red-700 mt-1">{error}</p>
            </div>
          </div>
        )}

        {result && (
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-bold text-slate-900">Resultados</h2>
              <span className="text-xs text-slate-500">
                {result.total_candidates} candidatas analisadas
              </span>
            </div>

            {result.reference_instance && (
              <div>
                <h3 className="text-sm font-bold text-slate-700 mb-2">Instância de Referência</h3>
                <InstanceCard
                  instance={result.reference_instance}
                  currency={currency}
                  rate={rate}
                  isReference
                />
              </div>
            )}

            {result.alternatives.length > 0 ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {result.alternatives.map((alt) => (
                  <InstanceCard key={alt.id} instance={alt} currency={currency} rate={rate} />
                ))}
              </div>
            ) : (
              <div className="rounded-xl border border-slate-200 bg-white p-6 text-center">
                <Server className="w-12 h-12 text-slate-300 mx-auto mb-3" />
                <p className="text-slate-500">Nenhuma instância similar encontrada</p>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
