"use client";

import { useState } from "react";
import { Calculator, ArrowRight, DollarSign, Server, Loader2, Info, Clock, AlertTriangle, CheckCircle2 } from "lucide-react";
import { predictPrice } from "@/lib/api";
import type { PricePredictionRequest, PricePredictionResponse } from "@/lib/types";

interface Props {
  currency: "USD" | "BRL";
  exchangeRate: number;
  onFindAlternatives: (vcpus: number, ram: number, currentPriceUsd: number, usageHours: number) => void;
}

export default function CurrentMachineForm({ currency, exchangeRate, onFindAlternatives }: Props) {
  const [vcpus, setVcpus] = useState(2);
  const [ramGb, setRamGb] = useState(4);
  const [provider, setProvider] = useState("AWS");
  const [usageHours, setUsageHours] = useState(24);
  const [currentPrice, setCurrentPrice] = useState<number | "">("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PricePredictionResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!currentPrice) return;
    
    setLoading(true);
    setResult(null);
    try {
      // If user inputs in BRL, convert to USD for the API
      const priceUsd = currency === "BRL" ? Number(currentPrice) / exchangeRate : Number(currentPrice);
      
      const req: PricePredictionRequest = {
        vcpus,
        ram_gb: ramGb,
        provider,
        current_monthly_price: priceUsd,
        usage_hours_per_day: usageHours,
      };
      const res = await predictPrice(req);
      setResult(res);
    } catch (err) {
      console.error(err);
      alert("Erro ao analisar a máquina.");
    } finally {
      setLoading(false);
    }
  };

  const handleSearchAlternatives = () => {
    if (!result) return;
    const priceUsd = currency === "BRL" ? Number(currentPrice) / exchangeRate : Number(currentPrice);
    onFindAlternatives(vcpus, ramGb, priceUsd, usageHours);
  };

  // Re-calculate dynamically based on usageHours slider
  const dynamicFairPriceMonth = result ? result.fair_price_per_hour * usageHours * 30 : 0;
  const currentPriceUsd = currency === "BRL" ? Number(currentPrice || 0) / exchangeRate : Number(currentPrice || 0);
  const dynamicValueRatio = currentPriceUsd > 0 ? dynamicFairPriceMonth / currentPriceUsd : 0;
  const dynamicSavingsPct = currentPriceUsd > 0 ? ((currentPriceUsd - dynamicFairPriceMonth) / currentPriceUsd) * 100 : 0;

  let dynamicLabel = result?.value_label;
  let dynamicMessage = result?.message;

  if (result) {
    if (dynamicValueRatio > 1.1) {
      dynamicLabel = "Excelente valor";
      dynamicMessage = "Você está pagando menos que o preço justo de mercado! Excelente negócio.";
    } else if (dynamicValueRatio >= 0.9) {
      dynamicLabel = "Preço justo";
      dynamicMessage = "O valor que você paga está dentro da média do mercado global.";
    } else {
      dynamicLabel = "Caro";
      dynamicMessage = `Você está pagando acima da média do mercado. Existem opções até ${Math.abs(dynamicSavingsPct).toFixed(1)}% mais baratas.`;
    }
  }

  return (
    <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
      <div className="p-6 md:p-8">
        <div className="mb-6 text-center">
          <div className="inline-flex items-center justify-center p-3 bg-blue-50 text-blue-600 rounded-full mb-4">
            <Calculator className="w-6 h-6" />
          </div>
          <h2 className="text-2xl font-bold text-slate-900">Analise sua Máquina Atual</h2>
          <p className="text-slate-500 mt-2">
            Insira o que você usa hoje. Nosso modelo de ML dirá se você está pagando o preço justo.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-6 max-w-xl mx-auto">
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">vCPUs</label>
              <input
                type="number"
                min="1"
                value={vcpus}
                onChange={(e) => setVcpus(Number(e.target.value))}
                className="w-full px-4 py-2 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">RAM (GB)</label>
              <input
                type="number"
                min="1"
                step="0.5"
                value={ramGb}
                onChange={(e) => setRamGb(Number(e.target.value))}
                className="w-full px-4 py-2 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">Provedor Atual</label>
              <select
                value={provider}
                onChange={(e) => setProvider(e.target.value)}
                className="w-full px-4 py-2 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all"
              >
                <option value="AWS">AWS</option>
                <option value="Azure">Azure</option>
                <option value="GCP">GCP</option>
                <option value="Outro">Outro (On-Premise, Locaweb, etc)</option>
              </select>
            </div>
            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5 flex items-center gap-1.5">
                <Clock className="w-3.5 h-3.5" />
                Uso diário (horas)
              </label>
              <input
                type="number"
                min="1"
                max="24"
                value={usageHours}
                onChange={(e) => setUsageHours(Number(e.target.value))}
                className="w-full px-4 py-2 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all"
              />
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1.5">
              Quanto paga por mês? ({currency})
            </label>
            <div className="relative">
              <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                <DollarSign className="w-4 h-4 text-slate-400" />
              </div>
              <input
                type="number"
                min="1"
                required
                value={currentPrice}
                onChange={(e) => setCurrentPrice(Number(e.target.value))}
                className="w-full pl-10 pr-4 py-2 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-blue-500 focus:border-blue-500 outline-none transition-all"
                placeholder="Ex: 150"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={loading || !currentPrice}
            className="w-full py-3 px-4 bg-blue-600 hover:bg-blue-700 text-white font-semibold rounded-xl transition-colors flex items-center justify-center gap-2 disabled:opacity-50"
          >
            {loading ? <Loader2 className="w-5 h-5 animate-spin" /> : "Analisar Custo-Benefício"}
          </button>
        </form>

        {result && (
          <div className="mt-10 max-w-xl mx-auto animate-in fade-in slide-in-from-bottom-4 duration-500">
            <div className={`p-6 rounded-2xl border ${
              dynamicLabel === "Excelente valor" ? "bg-emerald-50 border-emerald-200" :
              dynamicLabel === "Preço justo" ? "bg-blue-50 border-blue-200" :
              "bg-rose-50 border-rose-200"
            }`}>
              <div className="flex items-start gap-4">
                <div className={`p-3 rounded-full shrink-0 ${
                  dynamicLabel === "Excelente valor" ? "bg-emerald-100 text-emerald-600" :
                  dynamicLabel === "Preço justo" ? "bg-blue-100 text-blue-600" :
                  "bg-rose-100 text-rose-600"
                }`}>
                  <Info className="w-6 h-6" />
                </div>
                
                <div className="space-y-3 flex-1">
                  <div>
                    <h3 className="text-lg font-bold text-slate-900">
                      Diagnóstico: {dynamicLabel}
                    </h3>
                    <p className="text-slate-700 mt-1">
                      {dynamicMessage}
                      <span className="block mt-1.5 text-sm font-medium text-blue-700/80 bg-blue-50/50 p-1.5 rounded-lg border border-blue-100/50">
                        * Análise baseada exclusivamente na curva de preços da {provider}.
                      </span>
                    </p>
                  </div>
                  
                  <div className="grid grid-cols-2 gap-4 py-3 border-y border-black/5">
                    <div>
                      <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">Você Paga</p>
                      <p className="text-lg font-bold text-slate-900">
                        {currency === "BRL" ? "R$ " : "US$ "}
                        {(Number(currentPrice)).toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                      </p>
                    </div>
                    <div>
                      <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">Preço Justo (ML)</p>
                      <p className="text-lg font-bold text-slate-900">
                        {currency === "BRL" ? "R$ " : "US$ "}
                        {(dynamicFairPriceMonth * (currency === "BRL" ? exchangeRate : 1)).toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                      </p>
                    </div>
                  </div>

                  {result && (result.cheaper_options_same_provider > 0 || result.cheaper_options_other_providers > 0) && (
                    <div className="py-2 space-y-2">
                      <p className="text-sm font-semibold text-slate-800">Análise de Mercado Real:</p>
                      <div className="grid sm:grid-cols-2 gap-3">
                        <div className="flex items-start gap-2 bg-white/60 p-2.5 rounded-xl border border-slate-200">
                          {result.cheaper_options_same_provider > 0 ? (
                            <AlertTriangle className="w-4 h-4 text-amber-500 mt-0.5 shrink-0" />
                          ) : (
                            <CheckCircle2 className="w-4 h-4 text-emerald-500 mt-0.5 shrink-0" />
                          )}
                          <div className="text-sm text-slate-700">
                            Na <span className="font-bold">{provider}</span>: 
                            <span className="block text-xs text-slate-500 mt-0.5">
                              {result.cheaper_options_same_provider} opções mais baratas com essa spec.
                            </span>
                          </div>
                        </div>

                        <div className="flex items-start gap-2 bg-white/60 p-2.5 rounded-xl border border-slate-200">
                          {result.cheaper_options_other_providers > 0 ? (
                            <AlertTriangle className="w-4 h-4 text-amber-500 mt-0.5 shrink-0" />
                          ) : (
                            <CheckCircle2 className="w-4 h-4 text-emerald-500 mt-0.5 shrink-0" />
                          )}
                          <div className="text-sm text-slate-700">
                            Em <span className="font-bold">Outras Nuvens</span>: 
                            <span className="block text-xs text-slate-500 mt-0.5">
                              {result.cheaper_options_other_providers} opções mais baratas com essa spec.
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  {(dynamicLabel === "Caro" || result.cheaper_options_same_provider > 0 || result.cheaper_options_other_providers > 0) && (
                    <button
                      onClick={handleSearchAlternatives}
                      className="w-full mt-2 py-2.5 px-4 bg-white border border-slate-200 hover:border-slate-300 hover:bg-slate-50 text-slate-700 font-semibold rounded-xl transition-all flex items-center justify-center gap-2 shadow-sm"
                    >
                      <Server className="w-4 h-4" />
                      Encontrar alternativas mais baratas
                      <ArrowRight className="w-4 h-4" />
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}