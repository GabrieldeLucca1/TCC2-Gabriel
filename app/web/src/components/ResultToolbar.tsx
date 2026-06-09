"use client";

import { ArrowUpDown } from "lucide-react";
import type { CriterioOrdenacao } from "@/lib/ordenacao";
import { ROTULOS_ORDENACAO } from "@/lib/ordenacao";

interface Props {
  criterio: CriterioOrdenacao;
  setCriterio: (c: CriterioOrdenacao) => void;
  totalLista: number;
}

const CRITERIOS: CriterioOrdenacao[] = [
  "rank_modelo",
  "preco_mes_crescente",
  "preco_mes_decrescente",
  "preco_hora_crescente",
  "custo_beneficio",
  "pontuacao",
  "economia_vs_caro",
];

export default function ResultToolbar({ criterio, setCriterio, totalLista }: Props) {
  return (
    <div className="flex flex-col sm:flex-row sm:flex-wrap sm:items-center gap-3 sm:justify-between rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
      <div className="flex items-center gap-2">
        <ArrowUpDown className="w-4 h-4 text-slate-400 shrink-0" aria-hidden />
        <label htmlFor="ordenacao" className="text-sm font-medium text-slate-700 shrink-0">
          Ordenar por
        </label>
        <select
          id="ordenacao"
          value={criterio}
          onChange={(e) => setCriterio(e.target.value as CriterioOrdenacao)}
          className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-800 min-w-[200px] focus:border-blue-500 focus:ring-1 focus:ring-blue-500 transition"
        >
          {CRITERIOS.map((c) => (
            <option key={c} value={c}>
              {ROTULOS_ORDENACAO[c]}
            </option>
          ))}
        </select>
      </div>
      <p className="text-sm text-slate-500">
        <strong className="text-slate-800 font-semibold">{totalLista}</strong>{" "}
        {totalLista === 1 ? "opção encontrada" : "opções para comparar"}
      </p>
    </div>
  );
}
