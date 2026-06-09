"use client";

import { ArrowRight, Cloud, Search, Cpu, ArrowRightLeft } from "lucide-react";

export default function AppHero() {
  return (
    <section
      className="relative overflow-hidden rounded-2xl bg-gradient-to-br from-slate-900 via-blue-950 to-indigo-900 text-white p-6 sm:p-10 shadow-xl animate-fade-in"
      aria-labelledby="hero-titulo"
    >
      <div className="absolute inset-0 bg-[url('data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNjAiIGhlaWdodD0iNjAiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+PGRlZnM+PHBhdHRlcm4gaWQ9ImdyaWQiIHdpZHRoPSI2MCIgaGVpZ2h0PSI2MCIgcGF0dGVyblVuaXRzPSJ1c2VyU3BhY2VPblVzZSI+PHBhdGggZD0iTSA2MCAwIEwgMCAwIDAgNjAiIGZpbGw9Im5vbmUiIHN0cm9rZT0icmdiYSgyNTUsMjU1LDI1NSwwLjAzKSIgc3Ryb2tlLXdpZHRoPSIxIi8+PC9wYXR0ZXJuPjwvZGVmcz48cmVjdCB3aWR0aD0iMTAwJSIgaGVpZ2h0PSIxMDAlIiBmaWxsPSJ1cmwoI2dyaWQpIi8+PC9zdmc+')] opacity-50" />

      <div className="relative flex flex-col items-center text-center gap-8">
        <div className="space-y-5 max-w-3xl mx-auto flex flex-col items-center">
          <div className="inline-flex items-center justify-center gap-2 rounded-full bg-blue-500/20 backdrop-blur-sm px-4 py-1.5 text-xs font-medium text-blue-200 border border-blue-400/30 shadow-sm">
            <Cloud className="w-4 h-4" aria-hidden />
            Calculadora de Preços Multi-Cloud (TCC)
          </div>

          <h2 id="hero-titulo" className="text-3xl sm:text-5xl font-extrabold tracking-tight leading-tight">
            Inteligência Artificial para Otimizar Custos em
            <span className="text-blue-300 block sm:inline mt-1 sm:mt-0 sm:ml-2">AWS, Azure e GCP</span>
          </h2>

          <p className="text-slate-300 text-sm sm:text-base leading-relaxed max-w-2xl mx-auto">
            A ferramenta possui dois motores principais focados em economizar recursos e evitar o lock-in com provedores:
          </p>

          <div className="grid sm:grid-cols-2 gap-6 pt-4 w-full max-w-4xl mx-auto text-left">
            <div className="rounded-2xl bg-white/10 backdrop-blur-md border border-white/20 p-5 shadow-lg transition-transform hover:-translate-y-1">
              <div className="flex items-center gap-3 mb-3">
                <div className="p-2 bg-emerald-500/20 rounded-lg">
                  <Search className="w-5 h-5 text-emerald-400" />
                </div>
                <h3 className="font-bold text-white text-base">1. Recomendação Inteligente</h3>
              </div>
              <p className="text-sm text-slate-300 leading-relaxed">
                Insira vCPUs, RAM e orçamento. O modelo XGBoost analisa todo o catálogo global e recomenda instâncias com o maior custo-benefício (Value Ratio).
              </p>
            </div>

            <div className="rounded-2xl bg-white/10 backdrop-blur-md border border-white/20 p-5 shadow-lg transition-transform hover:-translate-y-1">
              <div className="flex items-center gap-3 mb-3">
                <div className="p-2 bg-amber-500/20 rounded-lg">
                  <ArrowRightLeft className="w-5 h-5 text-amber-400" />
                </div>
                <h3 className="font-bold text-white text-base">2. Busca por Alternativas</h3>
              </div>
              <p className="text-sm text-slate-300 leading-relaxed">
                Ao selecionar uma máquina recomendada, o modelo K-Means procura na AWS, Azure e GCP máquinas com hardware similar para facilitar a migração.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
