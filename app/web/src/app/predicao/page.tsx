"use client";

import { useCallback, useEffect, useState } from "react";
import {
  TrendingDown,
  Loader2,
  AlertTriangle,
  Info,
  CheckCircle,
  XCircle,
} from "lucide-react";
import Navigation from "@/components/layout/Navigation";
import { predictPriceNew, getPredictionFeatureImportance } from "@/lib/api";
import type { PredictionResponse } from "@/lib/types";

interface FeatureImportance {
  feature: string;
  importance: number;
  type: string;
}

function FeatureImportanceChart({ features }: { features: FeatureImportance[] }) {
  const maxImportance = Math.max(...features.map((f) => f.importance));

  return (
    <div className="space-y-2">
      {features.map((f) => (
        <div key={f.feature} className="flex items-center gap-3">
          <span className="text-xs text-slate-500 w-20 text-right">{f.feature}</span>
          <div className="flex-1 h-4 bg-slate-100 rounded-full overflow-hidden">
            <div
              className={`h-full rounded-full transition-all ${
                f.type === "numeric" ? "bg-blue-500" : "bg-purple-500"
              }`}
              style={{ width: `${(f.importance / maxImportance) * 100}%` }}
            />
          </div>
          <span className="text-xs font-medium text-slate-600 w-12">
            {(f.importance * 100).toFixed(1)}%
          </span>
        </div>
      ))}
    </div>
  );
}

export default function PredicaoPage() {
  const [currency, setCurrency] = useState<"USD" | "BRL">("USD");
  const [vcpus, setVcpus] = useState(4);
  const [ramGb, setRamGb] = useState(16);
  const [gpuCount, setGpuCount] = useState(0);
  const [provider, setProvider] = useState<string>("");
  const [region, setRegion] = useState<string>("");
  const [os, setOs] = useState<string>("Linux");
  const [category, setCategory] = useState<string>("");

  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [featureImportance, setFeatureImportance] = useState<{
    features: FeatureImportance[];
    grouped_importance: Record<string, number>;
  } | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingFeatures, setLoadingFeatures] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const rate = 5.5;

  useEffect(() => {
    getPredictionFeatureImportance()
      .then((data) => setFeatureImportance(data))
      .catch((e) => console.error("Erro ao carregar feature importance:", e))
      .finally(() => setLoadingFeatures(false));
  }, []);

  const handlePredict = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await predictPriceNew({
        vcpus,
        ram_gb: ramGb,
        gpu_count: gpuCount > 0 ? gpuCount : undefined,
        provider: provider || undefined,
        region: region || undefined,
        os: os || undefined,
        category: category || undefined,
      });
      setPrediction(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao fazer predição");
    }
    setLoading(false);
  }, [vcpus, ramGb, gpuCount, provider, region, os, category]);

  const getClassificationIcon = (classification?: string) => {
    if (classification === "above") return <XCircle className="w-5 h-5 text-red-500" />;
    if (classification === "below") return <CheckCircle className="w-5 h-5 text-green-500" />;
    if (classification === "aligned") return <Info className="w-5 h-5 text-blue-500" />;
    return null;
  };

  const getClassificationLabel = (classification?: string) => {
    if (classification === "above") return "Acima do padrão";
    if (classification === "below") return "Abaixo do padrão";
    if (classification === "aligned") return "Alinhado ao mercado";
    return "—";
  };

  const getClassificationColor = (classification?: string) => {
    if (classification === "above") return "bg-red-50 border-red-200";
    if (classification === "below") return "bg-green-50 border-green-200";
    if (classification === "aligned") return "bg-blue-50 border-blue-200";
    return "bg-slate-50 border-slate-200";
  };

  return (
    <div className="min-h-screen bg-slate-50 pb-20">
      <Navigation currency={currency} onCurrencyChange={setCurrency} />

      <main className="max-w-5xl mx-auto px-4 sm:px-6 py-8 space-y-8">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Predição de Preço</h1>
          <p className="text-sm text-slate-500 mt-1">
            Estime o preço justo de uma instância com base no modelo treinado com o catálogo real
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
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
                  step={1}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">GPUs (opcional)</label>
              <input
                type="number"
                value={gpuCount}
                onChange={(e) => setGpuCount(Number(e.target.value))}
                min={0}
                max={8}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">Provedor</label>
                <select
                  value={provider}
                  onChange={(e) => setProvider(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  <option value="">Qualquer</option>
                  <option value="AWS">AWS</option>
                  <option value="Azure">Azure</option>
                  <option value="GCP">GCP</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">OS</label>
                <select
                  value={os}
                  onChange={(e) => setOs(e.target.value)}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  <option value="Linux">Linux</option>
                  <option value="Windows">Windows</option>
                </select>
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Região (opcional)</label>
              <input
                type="text"
                value={region}
                onChange={(e) => setRegion(e.target.value)}
                placeholder="ex: us-east-1"
                className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Categoria (opcional)</label>
              <input
                type="text"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                placeholder="ex: standard, compute, memory"
                className="w-full px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
            </div>

            <button
              onClick={handlePredict}
              disabled={loading}
              className="w-full py-3 bg-blue-600 text-white font-bold rounded-xl hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
            >
              {loading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Predizendo...
                </>
              ) : (
                <>
                  <TrendingDown className="w-4 h-4" />
                  Estimar Preço Justo
                </>
              )}
            </button>
          </div>

          <div className="space-y-6">
            {error && (
              <div className="rounded-xl border border-red-200 bg-red-50 p-4 flex gap-3">
                <AlertTriangle className="w-5 h-5 text-red-500 shrink-0" />
                <div>
                  <p className="text-sm font-semibold text-red-900">Erro na predição</p>
                  <p className="text-xs text-red-700 mt-1">{error}</p>
                </div>
              </div>
            )}

            {prediction && (
              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
                <h2 className="text-base font-bold text-slate-900">Resultado da Predição</h2>

                <div className={`rounded-xl border p-4 ${getClassificationColor(prediction.classification)}`}>
                  <div className="flex items-center gap-3">
                    {getClassificationIcon(prediction.classification)}
                    <div>
                      <div className="text-sm font-bold text-slate-900">
                        {getClassificationLabel(prediction.classification)}
                      </div>
                      {prediction.confidence && (
                        <div className="text-xs text-slate-500 mt-0.5">
                          Confiança: {prediction.confidence}
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div className="bg-slate-50 rounded-xl p-4 text-center">
                    <div className="text-xs text-slate-500 mb-1">Preço Previsto</div>
                    <div className="text-2xl font-bold text-slate-900">
                      ${prediction.predicted_price.toFixed(4)}
                      <span className="text-xs font-normal text-slate-400">/h</span>
                    </div>
                    <div className="text-xs text-slate-400 mt-1">
                      ${currency === "BRL" ? (prediction.predicted_price * rate * 730).toFixed(2) : (prediction.predicted_price * 730).toFixed(2)}/mês
                    </div>
                  </div>

                  {prediction.value_score !== undefined && (
                    <div className="bg-slate-50 rounded-xl p-4 text-center">
                      <div className="text-xs text-slate-500 mb-1">Value Score</div>
                      <div className="text-2xl font-bold text-slate-900">
                        {prediction.value_score.toFixed(2)}
                      </div>
                      <div className="text-xs text-slate-400 mt-1">
                        {prediction.value_score >= 1.2
                          ? "Boa oferta"
                          : prediction.value_score <= 0.8
                          ? "Preço alto"
                          : "Preço justo"}
                      </div>
                    </div>
                  )}
                </div>

                {prediction.residual !== undefined && (
                  <div className="bg-slate-50 rounded-xl p-4">
                    <div className="flex justify-between text-sm">
                      <span className="text-slate-500">Residual (diferença)</span>
                      <span className={`font-bold ${prediction.residual > 0 ? "text-red-600" : "text-green-600"}`}>
                        {prediction.residual > 0 ? "+" : ""}{prediction.residual.toFixed(4)}
                      </span>
                    </div>
                  </div>
                )}

                {prediction.cluster_name && (
                  <div className="bg-slate-50 rounded-xl p-4">
                    <div className="flex justify-between text-sm">
                      <span className="text-slate-500">Cluster Associado</span>
                      <span className="font-bold text-slate-900">{prediction.cluster_name}</span>
                    </div>
                  </div>
                )}
              </div>
            )}

            {!prediction && !loading && (
              <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm text-center">
                <TrendingDown className="w-12 h-12 text-slate-300 mx-auto mb-3" />
                <p className="text-slate-500">
                  Preencha as especificações e clique em "Estimar Preço Justo"
                </p>
              </div>
            )}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-slate-900 mb-4">Importância das Features do Modelo</h2>
          <p className="text-xs text-slate-500 mb-4">
            Features mais influentes na predição de preço
          </p>
          {loadingFeatures ? (
            <div className="flex items-center justify-center py-8">
              <Loader2 className="w-6 h-6 animate-spin text-blue-600" />
            </div>
          ) : featureImportance ? (
            <FeatureImportanceChart features={featureImportance.features} />
          ) : (
            <p className="text-sm text-slate-500">Não foi possível carregar</p>
          )}

          {featureImportance && (
            <div className="mt-4 pt-4 border-t border-slate-200">
              <h3 className="text-xs font-bold text-slate-700 mb-2">Importância Agrupada</h3>
              <div className="flex flex-wrap gap-2">
                {Object.entries(featureImportance.grouped_importance).map(([group, value]) => (
                  <span
                    key={group}
                    className="px-2 py-1 bg-slate-100 rounded-lg text-xs font-medium text-slate-600"
                  >
                    {group}: {(value * 100).toFixed(1)}%
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
