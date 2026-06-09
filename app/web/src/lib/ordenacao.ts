import type { InstanceResult } from "@/lib/types";

/** Ordenação client-side das recomendações (a API já ranqueia; aqui o usuário reordena a visualização). */
export type CriterioOrdenacao =
  | "rank_modelo"
  | "preco_mes_crescente"
  | "preco_mes_decrescente"
  | "preco_hora_crescente"
  | "custo_beneficio"
  | "pontuacao"
  | "economia_vs_caro";

export const ROTULOS_ORDENACAO: Record<CriterioOrdenacao, string> = {
  rank_modelo: "Ordem sugerida pelo modelo (padrão)",
  preco_mes_crescente: "Menor preço mensal estimado",
  preco_mes_decrescente: "Maior preço mensal estimado",
  preco_hora_crescente: "Menor preço por hora (USD)",
  custo_beneficio: "Melhor custo-benefício (ML)",
  pontuacao: "Maior pontuação geral",
  economia_vs_caro: "Maior economia vs. opção mais cara (%)",
};

export function ordenarRecomendacoes(
  itens: InstanceResult[],
  criterio: CriterioOrdenacao
): InstanceResult[] {
  const copia = [...itens];
  switch (criterio) {
    case "rank_modelo":
      return copia.sort((a, b) => a.rank - b.rank);
    case "preco_mes_crescente":
      return copia.sort((a, b) => a.price_per_month_usd - b.price_per_month_usd);
    case "preco_mes_decrescente":
      return copia.sort((a, b) => b.price_per_month_usd - a.price_per_month_usd);
    case "preco_hora_crescente":
      return copia.sort((a, b) => a.price_per_hour_usd - b.price_per_hour_usd);
    case "custo_beneficio":
      return copia.sort((a, b) => b.value_ratio - a.value_ratio);
    case "pontuacao":
      return copia.sort((a, b) => b.score - a.score);
    case "economia_vs_caro":
      return copia.sort((a, b) => b.savings_vs_max_pct - a.savings_vs_max_pct);
    default:
      return copia.sort((a, b) => a.rank - b.rank);
  }
}
