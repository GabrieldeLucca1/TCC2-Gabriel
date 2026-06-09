import { describe, it, expect } from "vitest";
import { ordenarRecomendacoes, ROTULOS_ORDENACAO, type CriterioOrdenacao } from "./ordenacao";
import type { InstanceResult } from "./types";

function makeItem(overrides: Partial<InstanceResult>): InstanceResult {
  return {
    rank: 1,
    id: 1,
    provider: "AWS",
    instance_type: "m5.large",
    vcpus: 2,
    ram_gb: 8,
    price_per_hour_usd: 0.1,
    price_per_month_usd: 72,
    region: "us-east-1",
    region_label: "US East",
    os: "Linux",
    category: "general_purpose",
    gpu_count: 0,
    score: 0.5,
    stars: 3,
    compute_score: 0.5,
    memory_score: 0.5,
    cost_score: 0.5,
    value_score: 0.5,
    value_ratio: 1.0,
    value_label: "Preco justo",
    is_deal: false,
    badges: [],
    savings_vs_max_pct: 0,
    explanation: "Test",
    cluster_id: 0,
    pca_x: 0,
    pca_y: 0,
    ...overrides,
  };
}

describe("ordenarRecomendacoes", () => {
  const items: InstanceResult[] = [
    makeItem({ rank: 3, id: 1, price_per_month_usd: 300, price_per_hour_usd: 0.5, score: 0.3, value_ratio: 0.8, savings_vs_max_pct: 10 }),
    makeItem({ rank: 1, id: 2, price_per_month_usd: 100, price_per_hour_usd: 0.1, score: 0.9, value_ratio: 1.5, savings_vs_max_pct: 80 }),
    makeItem({ rank: 2, id: 3, price_per_month_usd: 200, price_per_hour_usd: 0.3, score: 0.6, value_ratio: 1.1, savings_vs_max_pct: 50 }),
  ];

  it("rank_modelo: sorts by rank ascending", () => {
    const sorted = ordenarRecomendacoes(items, "rank_modelo");
    expect(sorted.map((i) => i.rank)).toEqual([1, 2, 3]);
  });

  it("preco_mes_crescente: cheapest first", () => {
    const sorted = ordenarRecomendacoes(items, "preco_mes_crescente");
    expect(sorted.map((i) => i.price_per_month_usd)).toEqual([100, 200, 300]);
  });

  it("preco_mes_decrescente: most expensive first", () => {
    const sorted = ordenarRecomendacoes(items, "preco_mes_decrescente");
    expect(sorted.map((i) => i.price_per_month_usd)).toEqual([300, 200, 100]);
  });

  it("preco_hora_crescente: cheapest hourly first", () => {
    const sorted = ordenarRecomendacoes(items, "preco_hora_crescente");
    expect(sorted.map((i) => i.price_per_hour_usd)).toEqual([0.1, 0.3, 0.5]);
  });

  it("custo_beneficio: highest value_ratio first", () => {
    const sorted = ordenarRecomendacoes(items, "custo_beneficio");
    expect(sorted.map((i) => i.value_ratio)).toEqual([1.5, 1.1, 0.8]);
  });

  it("pontuacao: highest score first", () => {
    const sorted = ordenarRecomendacoes(items, "pontuacao");
    expect(sorted.map((i) => i.score)).toEqual([0.9, 0.6, 0.3]);
  });

  it("economia_vs_caro: highest savings first", () => {
    const sorted = ordenarRecomendacoes(items, "economia_vs_caro");
    expect(sorted.map((i) => i.savings_vs_max_pct)).toEqual([80, 50, 10]);
  });

  it("does not mutate the original array", () => {
    const original = [...items];
    ordenarRecomendacoes(items, "preco_mes_crescente");
    expect(items.map((i) => i.id)).toEqual(original.map((i) => i.id));
  });

  it("handles empty array", () => {
    expect(ordenarRecomendacoes([], "rank_modelo")).toEqual([]);
  });

  it("handles single item", () => {
    const single = [makeItem({ rank: 1 })];
    expect(ordenarRecomendacoes(single, "rank_modelo")).toHaveLength(1);
  });

  it("unknown criteria falls back to rank_modelo", () => {
    const sorted = ordenarRecomendacoes(items, "unknown_criteria" as CriterioOrdenacao);
    expect(sorted.map((i) => i.rank)).toEqual([1, 2, 3]);
  });
});

describe("ROTULOS_ORDENACAO", () => {
  const allCriteria: CriterioOrdenacao[] = [
    "rank_modelo", "preco_mes_crescente", "preco_mes_decrescente",
    "preco_hora_crescente", "custo_beneficio", "pontuacao", "economia_vs_caro",
  ];

  it("has a label for every criteria", () => {
    for (const c of allCriteria) {
      expect(ROTULOS_ORDENACAO[c]).toBeDefined();
      expect(ROTULOS_ORDENACAO[c].length).toBeGreaterThan(5);
    }
  });

  it("labels are unique", () => {
    const labels = Object.values(ROTULOS_ORDENACAO);
    expect(new Set(labels).size).toBe(labels.length);
  });
});
