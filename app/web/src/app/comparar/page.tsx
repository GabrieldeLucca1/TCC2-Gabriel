"use client";

import { useCallback, useState } from "react";
import {
  Scale,
  Loader2,
  AlertTriangle,
  Plus,
  X,
  CheckCircle,
  TrendingDown,
} from "lucide-react";
import Navigation from "@/components/layout/Navigation";
import { compareInstances } from "@/lib/api";
import type { CompareInstance, ComparisonSummary, CompareResponse } from "@/lib/types";

const PROVIDER_COLORS: Record<string, string> = {
  AWS: "bg-orange-500",
  Azure: "bg-blue-500",
  GCP: "bg-green-500",
};

function MetricRow({
  metric,
  values,
  best,
  worst,
  currency,
  rate,
  format = "number",
}: {
  metric: string;
  values: Record<string, number>;
  best: string;
  worst: string;
  currency: "USD" | "BRL";
  rate: number;
  format?: "number" | "currency" | "percent";
}) {
  const providers = Object.keys(values);

  return (
    <tr className="border-b border-slate-100">
      <td className="py-3 px-4 text-sm font-medium text-slate-700">{metric}</td>
      {providers.map((p) => {
        const val = values[p];
        const isBest = p === best;
        const isWorst = p === worst;
        const displayVal =
          format === "currency"
            ? `$${currency === "BRL" ? (val * rate).toFixed(2) : val.toFixed(4)}`
            : format === "percent"
            ? `${val.toFixed(1)}%`
            : val.toFixed(2);

        return (
          <td
            key={p}
            className={`py-3 px-4 text-center ${
              isBest ? "bg-green-50" : isWorst ? "bg-red-50" : ""
            }`}
          >
            <div className="flex flex-col items-center gap-1">
              <span className="text-sm font-bold text-slate-900">{displayVal}</span>
              {isBest && <CheckCircle className="w-4 h-4 text-green-500" />}
              {isWorst && <TrendingDown className="w-4 h-4 text-red-400" />}
            </div>
          </td>
        );
      })}
    </tr>
  );
}

export default function CompararPage() {
  const [currency, setCurrency] = useState<"USD" | "BRL">("USD");
  const [instanceIds, setInstanceIds] = useState<string[]>([]);
  const [currentId, setCurrentId] = useState("");
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const rate = 5.5;

  const addInstanceId = () => {
    const id = currentId.trim();
    if (id && !instanceIds.includes(id) && instanceIds.length < 3) {
      setInstanceIds([...instanceIds, id]);
      setCurrentId("");
    }
  };

  const removeInstanceId = (id: string) => {
    setInstanceIds(instanceIds.filter((x) => x !== id));
    if (result) setResult(null);
  };

  const handleCompare = useCallback(async () => {
    if (instanceIds.length < 2) {
      setError("Selecione pelo menos 2 instâncias para comparar");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await compareInstances({
        instance_ids: instanceIds.map((id) => parseInt(id, 10)),
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erro ao comparar instâncias");
    }
    setLoading(false);
  }, [instanceIds]);

  return (
    <div className="min-h-screen bg-slate-50 pb-20">
      <Navigation currency={currency} onCurrencyChange={setCurrency} />

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-8 space-y-8">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Comparar Instâncias</h1>
          <p className="text-sm text-slate-500 mt-1">
            Compare preços e especificações entre AWS, Azure e GCP
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-base font-bold text-slate-900">Selecione as Instâncias</h2>
          <p className="text-xs text-slate-500">
            Digite os IDs das instâncias que deseja comparar (máximo 3)
          </p>

          <div className="flex gap-2">
            <input
              type="number"
              value={currentId}
              onChange={(e) => setCurrentId(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && addInstanceId()}
              placeholder="Digite o ID da instância"
              className="flex-1 px-3 py-2 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <button
              onClick={addInstanceId}
              disabled={instanceIds.length >= 3 || !currentId.trim()}
              className="px-4 py-2 bg-blue-600 text-white font-bold rounded-lg hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors flex items-center gap-2"
            >
              <Plus className="w-4 h-4" />
              Adicionar
            </button>
          </div>

          {instanceIds.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {instanceIds.map((id) => (
                <span
                  key={id}
                  className="inline-flex items-center gap-1 px-3 py-1.5 bg-blue-50 text-blue-700 rounded-lg text-sm font-medium"
                >
                  ID: {id}
                  <button
                    onClick={() => removeInstanceId(id)}
                    className="ml-1 hover:text-blue-900"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </span>
              ))}
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-red-200 bg-red-50 p-3 flex gap-2">
              <AlertTriangle className="w-4 h-4 text-red-500 shrink-0" />
              <span className="text-sm text-red-700">{error}</span>
            </div>
          )}

          <button
            onClick={handleCompare}
            disabled={loading || instanceIds.length < 2}
            className="w-full py-3 bg-blue-600 text-white font-bold rounded-xl hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
          >
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Comparando...
              </>
            ) : (
              <>
                <Scale className="w-4 h-4" />
                Comparar Instâncias
              </>
            )}
          </button>
        </div>

        {result && (
          <div className="space-y-6">
            <div className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
              <div className="p-6 border-b border-slate-200">
                <h2 className="text-lg font-bold text-slate-900">Comparação</h2>
                <p className="text-sm text-slate-500 mt-1">
                  Especificações comuns: {result.common_specs.vcpus}vCPU ·{" "}
                  {result.common_specs.ram_gb}GB RAM · {result.common_specs.gpu_count}GPU
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200">
                      <th className="text-left py-3 px-4 text-xs font-bold text-slate-500 uppercase">
                        Métrica
                      </th>
                      {result.instances.map((inst) => (
                        <th
                          key={inst.instance_id}
                          className="py-3 px-4 text-center text-xs font-bold uppercase"
                        >
                          <div className="flex flex-col items-center gap-1">
                            <span
                              className={`px-2 py-0.5 rounded text-white text-[10px] font-bold ${
                                PROVIDER_COLORS[inst.provider] || "bg-slate-500"
                              }`}
                            >
                              {inst.provider}
                            </span>
                            <span className="text-slate-900">{inst.instance_type}</span>
                          </div>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    <MetricRow
                      metric="Preço/hora"
                      values={Object.fromEntries(
                        result.instances.map((i) => [i.provider, i.price_per_hour_usd])
                      )}
                      best={result.summary.winner}
                      worst={
                        result.summary.providers.find(
                          (p) =>
                            p !== result.summary.winner &&
                            result.summary.metrics.find((m) => m.metric === "Preço/hora")?.best_provider !== p
                        ) || ""
                      }
                      currency={currency}
                      rate={rate}
                      format="currency"
                    />
                    <MetricRow
                      metric="Preço/mês"
                      values={Object.fromEntries(
                        result.instances.map((i) => [i.provider, i.price_per_month_usd])
                      )}
                      best={result.summary.winner}
                      worst={
                        result.summary.providers.find(
                          (p) =>
                            p !== result.summary.winner &&
                            result.summary.metrics.find((m) => m.metric === "Preço/mês")?.best_provider !== p
                        ) || ""
                      }
                      currency={currency}
                      rate={rate}
                      format="currency"
                    />
                    {result.instances.some((i) => i.price_per_vcpu !== undefined) && (
                      <MetricRow
                        metric="Preço/vCPU"
                        values={Object.fromEntries(
                          result.instances
                            .filter((i) => i.price_per_vcpu !== undefined)
                            .map((i) => [i.provider, i.price_per_vcpu!])
                        )}
                        best={result.summary.winner}
                        worst={
                          result.summary.providers.find(
                            (p) =>
                              p !== result.summary.winner &&
                              result.summary.metrics.find((m) => m.metric === "Preço/vCPU")?.best_provider !== p
                          ) || ""
                        }
                        currency={currency}
                        rate={rate}
                        format="currency"
                      />
                    )}
                    {result.instances.some((i) => i.price_per_gb_ram !== undefined) && (
                      <MetricRow
                        metric="Preço/GB RAM"
                        values={Object.fromEntries(
                          result.instances
                            .filter((i) => i.price_per_gb_ram !== undefined)
                            .map((i) => [i.provider, i.price_per_gb_ram!])
                        )}
                        best={result.summary.winner}
                        worst={
                          result.summary.providers.find(
                            (p) =>
                              p !== result.summary.winner &&
                              result.summary.metrics.find((m) => m.metric === "Preço/GB RAM")?.best_provider !== p
                          ) || ""
                        }
                        currency={currency}
                        rate={rate}
                        format="currency"
                      />
                    )}
                    {result.instances.some((i) => i.value_score !== undefined) && (
                      <MetricRow
                        metric="Value Score"
                        values={Object.fromEntries(
                          result.instances
                            .filter((i) => i.value_score !== undefined)
                            .map((i) => [i.provider, i.value_score!])
                        )}
                        best={result.summary.winner}
                        worst={
                          result.summary.providers.find(
                            (p) =>
                              p !== result.summary.winner &&
                              result.summary.metrics.find((m) => m.metric === "Value Score")?.best_provider !== p
                          ) || ""
                        }
                        currency={currency}
                        rate={rate}
                        format="number"
                      />
                    )}
                  </tbody>
                </table>
              </div>

              <div className="p-6 bg-slate-50 border-t border-slate-200">
                <div className="flex items-start gap-3">
                  <CheckCircle className="w-5 h-5 text-green-500 shrink-0 mt-0.5" />
                  <div>
                    <div className="text-sm font-bold text-slate-900">
                      Recomendação: {result.summary.winner}
                    </div>
                    <p className="text-sm text-slate-600 mt-1">{result.summary.recommendation}</p>
                  </div>
                </div>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <h3 className="text-base font-bold text-slate-900 mb-4">Detalhes das Instâncias</h3>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {result.instances.map((inst) => (
                  <div key={inst.instance_id} className="bg-slate-50 rounded-xl p-4">
                    <div className="flex items-center gap-2 mb-3">
                      <span
                        className={`px-2 py-0.5 rounded text-white text-[10px] font-bold ${
                          PROVIDER_COLORS[inst.provider] || "bg-slate-500"
                        }`}
                      >
                        {inst.provider}
                      </span>
                      <span className="font-bold text-slate-900">{inst.instance_type}</span>
                    </div>
                    <div className="space-y-2 text-xs">
                      <div className="flex justify-between">
                        <span className="text-slate-500">Região</span>
                        <span className="text-slate-700">{inst.region}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">OS</span>
                        <span className="text-slate-700">{inst.os}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">Categoria</span>
                        <span className="text-slate-700">{inst.category}</span>
                      </div>
                      {inst.value_classification && (
                        <div className="flex justify-between">
                          <span className="text-slate-500">Classificação</span>
                          <span
                            className={`font-medium ${
                              inst.value_classification === "below"
                                ? "text-green-600"
                                : inst.value_classification === "above"
                                ? "text-red-600"
                                : "text-blue-600"
                            }`}
                          >
                            {inst.value_classification === "above"
                              ? "Acima do padrão"
                              : inst.value_classification === "below"
                              ? "Abaixo do padrão"
                              : "Alinhado"}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
