"use client";

import { useState } from "react";
import {
  BookOpen,
  ChevronDown,
  ChevronUp,
  Database,
  Brain,
  TrendingUp,
  Search,
  Layers,
  AlertTriangle,
} from "lucide-react";

const ML_PIPELINE = [
  {
    icon: TrendingUp,
    title: "Predição de Preço",
    model: "Gradient Boosting Regressor",
    task: "Estimar o preço esperado de cada instância com base em suas especificações (vCPU, RAM, provedor, região). O ratio entre preço previsto e preço real indica se a instância é uma boa oferta.",
    color: "text-blue-600 bg-blue-50 border-blue-200",
  },
  {
    icon: Layers,
    title: "Agrupamento de Instâncias",
    model: "K-Means + PCA",
    task: "Agrupar instâncias com especificações e preços semelhantes em clusters. Usado para encontrar alternativas similares em outros provedores e para a visualização 2D (PCA).",
    color: "text-purple-600 bg-purple-50 border-purple-200",
  },
  {
    icon: Search,
    title: "Detecção de Ofertas",
    model: "Isolation Forest",
    task: "Identificar instâncias com preços atipicamente baixos (anomalias positivas). Combinado com o ratio de valor, detecta ofertas incomuns que representam excelente custo-benefício.",
    color: "text-emerald-600 bg-emerald-50 border-emerald-200",
  },
];

export default function HelpPanel() {
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden animate-fade-in delay-200">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="flex w-full items-center justify-between gap-3 px-5 py-3.5 text-left hover:bg-slate-50/80 transition"
        aria-expanded={open}
      >
        <span className="flex items-center gap-2.5 text-sm font-semibold text-slate-800">
          <BookOpen className="w-4 h-4 text-blue-600 shrink-0" aria-hidden />
          Como funciona a calculadora e os modelos de ML
        </span>
        {open ? (
          <ChevronUp className="w-5 h-5 text-slate-400 shrink-0" aria-hidden />
        ) : (
          <ChevronDown className="w-5 h-5 text-slate-400 shrink-0" aria-hidden />
        )}
      </button>

      {open && (
        <div className="border-t border-slate-100 px-5 py-5 space-y-6 bg-slate-50/60">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <Database className="w-4 h-4 text-slate-600" aria-hidden />
                <h3 className="font-semibold text-slate-800 text-sm">Fonte dos dados</h3>
              </div>
              <p className="text-sm text-slate-600 leading-relaxed">
                Os preços são coletados das APIs e catálogos oficiais da AWS, Azure e GCP
                (instâncias sob demanda). O pipeline ETL normaliza os dados para comparação
                justa entre provedores, usando as mesmas unidades e colunas.
              </p>
            </div>

            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <Brain className="w-4 h-4 text-slate-600" aria-hidden />
                <h3 className="font-semibold text-slate-800 text-sm">Ranking inteligente</h3>
              </div>
              <p className="text-sm text-slate-600 leading-relaxed">
                O sistema combina filtragem por requisitos mínimos com scoring ponderado
                multi-critério. Os pesos mudam conforme o perfil de carga (uso geral,
                processamento, memória, menor custo). Três modelos de ML enriquecem o ranking.
              </p>
            </div>
          </div>

          <div>
            <h3 className="font-semibold text-slate-800 text-sm mb-3">
              Pipeline de Machine Learning — 3 tarefas
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {ML_PIPELINE.map((item) => (
                <div
                  key={item.title}
                  className={`rounded-lg border p-4 space-y-2 ${item.color}`}
                >
                  <div className="flex items-center gap-2">
                    <item.icon className="w-4 h-4 shrink-0" aria-hidden />
                    <span className="text-sm font-semibold">{item.title}</span>
                  </div>
                  <p className="text-xs font-medium opacity-75">{item.model}</p>
                  <p className="text-xs leading-relaxed opacity-90">{item.task}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="flex items-start gap-2 p-3 rounded-lg bg-amber-50 border border-amber-200">
            <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" aria-hidden />
            <p className="text-xs text-amber-800 leading-relaxed">
              <strong>Limitações:</strong> Não inclui impostos locais, descontos de reserva/spot
              nem custos de rede e disco. Trate como comparação de lista de preço de computação,
              útil para decisão inicial entre provedores.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
