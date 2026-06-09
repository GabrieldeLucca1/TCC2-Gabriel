# Guia de leitura — Experimentos ML do TCC

Documento para revisão dos experimentos, resultados e interpretações **após correção dos preços AWS** e adoção de **K = 11** na clusterização.

> **Como usar este guia:** leia na ordem. Cada seção responde a uma pergunta típica de banca ou de revisão do Capítulo 4.

---

## 1. O que foi feito, em uma frase?

Sobre **15.794 instâncias On-Demand** (AWS + Azure + GCP), o trabalho:

1. **Segmentou** configurações tecnicamente parecidas em 11 grupos (K-Means, K=11) **sem usar preço**.
2. **Estimou preço por hora** com três regressores (Ridge, Random Forest, XGBoost), comparados no mesmo protocolo.
3. Escolheu **XGBoost** como modelo final de predição (melhor R² e menor erro).

---

## 2. Dataset e protocolo experimental

### 2.1 Dados usados no ML

| Item | Valor |
|------|-------|
| Arquivo | `data/cloud_instances_training_data.csv` |
| Total no CSV | 32.994 linhas (On-Demand + Spot) |
| **Usado no ML** | **15.794 On-Demand** |
| AWS | 6.559 (41,5%) |
| Azure | 9.027 (57,1%) |
| GCP | 208 (1,3%) |
| Preço mínimo | US$ 0,004/h |
| Preço máximo | US$ 360,99/h (`u7in-32tb.224xlarge`) |
| Mediana | US$ 2,01/h |
| Média | US$ 5,11/h |
| Assimetria | 12,49 (cauda longa à direita) |

**Por que só On-Demand?** Spot tem lógica de precificação diferente (volatilidade, risco de preempção). Reservado não entra no treino.

**Por que a correção de preços importou?** ~4.605 preços AWS estavam inflados ou errados (ex.: licença Windows isolada em `p5.4xlarge`). Após correção, a regressão — especialmente em AWS — melhorou muito.

### 2.2 Regras fixas (reprodutibilidade)

| Parâmetro | Valor |
|-----------|-------|
| Seed | 42 |
| Split treino/teste | 80% / 20% |
| Target no treino | `log1p(price_per_hour_usd)` |
| Saída em USD | `expm1(predição)` |
| Validação cruzada | 5 folds (só no treino) |

### 2.3 Features por tarefa

**Regressão (prever preço):**
- Numéricas: `vcpus`, `ram_gb`, `ram_per_vcpu`, `gpu_count`
- Categóricas: `provider`, `region`, `os`, `category`
- **Excluídas** (data leakage): `cost_per_vcpu_hour`, `cost_per_gb_ram_hour`, `price_per_month_usd`, etc.

**Clusterização (agrupar por capacidade):**
- Numéricas: `vcpus`, `ram_gb`, `gpu_count`, `ram_per_vcpu`
- Categóricas: `category` (one-hot)
- **Preço não entra** — só aparece depois como estatística descritiva de cada cluster

---

## 3. Experimento 1 — Clusterização (K-Means vs GMM)

### 3.1 Objetivo

Criar uma **taxonomia única de capacidade** que funcione para AWS, Azure e GCP, independente do nome comercial da instância.

### 3.2 Algoritmos comparados

| Algoritmo | Tipo | Resultado |
|-----------|------|-----------|
| **K-Means** | Partição rígida (cada instância em 1 cluster) | **Melhor em todas as métricas** |
| GMM | Partição suave (probabilidade de pertencimento) | Pior Silhueta e Davies-Bouldin |

**Interpretação:** neste catálogo, fronteiras entre grupos de capacidade são difusas; o GMM não trouxe ganho. K-Means é mais simples de explicar e performa melhor numericamente.

Com **K = 11**:

| Métrica | K-Means | GMM |
|---------|---------|-----|
| Silhueta | **0,510** | 0,384 |
| Davies-Bouldin | **0,737** | 1,857 |

*(Quanto maior a Silhueta e menor o Davies-Bouldin, melhor.)*

### 3.3 Por que K = 11 (e não K = 19)?

Testamos **K de 5 a 20**. Três critérios de satisfação (definidos a priori na metodologia):

| Critério | Limiar | Motivo (resumo) |
|----------|--------|-----------------|
| Silhueta | ≥ 0,48 | Estrutura pelo menos fraca/razoável (Kaufman & Rousseeuw) |
| Davies-Bouldin | ≤ 0,75 | Separação aceitável, calibrado na curva do dataset |
| Maior cluster | ≤ 45% | Evitar um grupo dominando tudo |

**K = 11** é o **menor K** que passa nos três ao mesmo tempo.

| K | Silhueta | Davies-Bouldin | Maior cl. (%) | Passa? |
|---|----------|----------------|---------------|--------|
| 8 | 0,442 | 0,760 | 56,0% | Não (dominância) |
| 9 | 0,477 | 0,772 | 42,4% | Não (DB alto) |
| 10 | 0,498 | 0,777 | 39,6% | Não (DB alto) |
| **11** | **0,510** | **0,737** | **33,8%** | **Sim** |
| 19 | 0,606 | 0,641 | 36,4% | Sim (melhor Silhueta) |

**Por que não K = 19?** Silhueta máxima (0,606), mas quase o dobro de grupos, com ganho marginal decrescente e clusters menores/mais difíceis de interpretar. A regra adotada é **parsimônia**: menor K aceitável, não maximizar métrica isolada.

### 3.4 Perfis dos 11 clusters (K = 11)

Preço abaixo é **descritivo** (calculado depois do agrupamento), não usado no K-Means.

| Cl. | n | % | vCPUs méd. | RAM méd. (GB) | GPUs méd. | $/h mediano | Leitura intuitiva |
|-----|---|-----|------------|---------------|-----------|-------------|-------------------|
| **9** | 5.334 | **33,8%** | 16,5 | 58 | 0,03 | **0,64** | **Núcleo compacto** — instâncias pequenas/baratas |
| **7** | 2.696 | 17,1% | 17,9 | 152 | 0 | 1,31 | Generalistas com mais RAM |
| **0** | 2.055 | 13,0% | 23,4 | 198 | 0,05 | 1,50 | Médio porte, memória moderada |
| **10** | 1.848 | 11,7% | 28,4 | 114 | 0,02 | 1,91 | Médio porte, perfil intermediário |
| **2** | 1.826 | 11,6% | 110,2 | 483 | 0 | 7,51 | Computação intensiva (muitos vCPUs) |
| **6** | 1.439 | 9,1% | 94,8 | 892 | 0 | 9,71 | Memória ampliada |
| **8** | 148 | 0,9% | 40,5 | 1.274 | 0 | 6,67 | Memória alta, vCPUs moderados |
| **4** | 135 | 0,9% | 93,2 | 652 | **5,7** | 10,49 | **GPU** — aceleradas |
| **5** | 251 | 1,6% | 334,8 | 3.667 | 0 | 40,17 | Ultra memória |
| **3** | 18 | 0,1% | 113,8 | 571 | **15,1** | 14,40 | GPU extrema (pouquíssimas instâncias) |
| **1** | 44 | 0,3% | 672,0 | 18.618 | 0 | 181,89 | **Ultra grande porte** (bare metal / u-series) |

**O que isso significa na prática?**

- **~34% do catálogo** cai no cluster 9: máquinas “comuns”, baratas, pouca RAM — o perfil típico de workload generalista.
- Clusters **1, 3, 5** são nichos caros e raros (< 2% cada); interpretar preço médio deles exige cautela (poucas amostras).
- A **sobreposição** entre clusters 7, 9 e 10 na PCA reflete Silhueta moderada (0,51): grupos de capacidade parecida não têm fronteira nítida — esperado em catálogo multi-cloud.

### 3.5 Figuras de clusterização (onde olhar)

| Figura | O que mostra |
|--------|--------------|
| `clustering_silhouette.png` | K-Means vs GMM por K |
| `clustering_inertia.png` | Método do cotovelo (inércia) |
| `clustering_pca_k11.png` | 11 grupos projetados em 2D |
| `clustering_perfil_participacao.png` | Tamanho relativo de cada cluster |
| `clustering_categoria_k11.png` | Mix de `category` dentro de cada cluster |

---

## 4. Experimento 2 — Regressão de preços

### 4.1 Objetivo

Dado `(vcpus, ram, gpu, provider, region, os, category)`, estimar o **preço de referência** On-Demand. A diferença entre preço real e previsto alimenta o **Value Ratio** (VR < 1 = mais barato que o esperado).

### 4.2 Resultados no conjunto de teste (20% = 3.159 instâncias)

**Escala log** (principal — trata assimetria dos preços):

| Modelo | MAE log | RMSE log | R² teste | R² CV (média ± std) |
|--------|---------|----------|----------|---------------------|
| Ridge (Linear) | 0,360 | 0,466 | 0,751 | 0,757 ± 0,016 |
| Random Forest | 0,150 | 0,213 | 0,948 | 0,949 ± 0,003 |
| **XGBoost** | **0,091** | **0,136** | **0,979** | **0,978 ± 0,001** |

**Escala USD/h** (após `expm1`):

| Modelo | MAE (USD/h) | RMSE (USD/h) | R² USD |
|--------|-------------|--------------|--------|
| Ridge | 15,00 | 441,37 | −933 *(instável)* |
| Random Forest | 1,19 | 4,00 | 0,923 |
| **XGBoost** | **0,72** | **2,76** | **0,963** |

### 4.3 Como interpretar esses números?

**Ridge (baseline linear):**
- R² log = 0,75: captura tendência geral (“mais vCPU → mais caro”), mas erra variações finas entre provedores/regiões.
- R² USD negativo: erros na cauda alta (instâncias de US$ 100–360/h) explodem após `expm1`. **Não use Ridge para comparar em dólares brutos.**

**Random Forest:**
- Salto grande vs Ridge (R² log 0,95): relações não-lineares e interações (ex.: AWS vs Azure na mesma config) importam.
- MAE ≈ US$ 1,19/h na média — bom, mas ainda perde para XGBoost.

**XGBoost (modelo escolhido):**
- R² log **0,979**: explica ~98% da variância do log-preço no teste.
- MAE log **0,091** ≈ erro típico de ~9% em escala relativa (ordem de grandeza).
- MAE **US$ 0,72/h** — na mediana do catálogo (~US$ 2/h), isso é erro pequeno; em instâncias de US$ 200/h, erro absoluto naturalmente sobe.
- CV estável (std 0,001): **não há overfitting severo** no protocolo adotado.

### 4.4 XGBoost por provedor (teste)

| Provedor | R² log (teste) | Comentário |
|----------|----------------|------------|
| **AWS** | **0,983** | Maior ganho após correção de preços |
| Azure | 0,975 | Já estava consistente |
| GCP | 0,975 | Poucas amostras (208), mas desempenho alto |

**Interpretação:** o modelo generaliza bem nos três provedores; AWS era o que mais tinha ruído nos preços antigos.

### 4.5 Figuras de regressão

| Figura | O que mostra |
|--------|--------------|
| `regressao_comparacao.png` | Barras MAE / RMSE / R² dos 3 modelos |
| `regressao_cv.png` | Teste vs validação cruzada |
| `regressao_xgb_log.png` | Real vs predito (escala log) — pontos perto da diagonal = bom |
| `regressao_xgb_residuos.png` | Erros distribuídos; cauda = instâncias caras |
| `regressao_xgb_importancia.png` | O que mais explica preço (vcpus, provider, ram…) |

---

## 5. EDA — o que o dataset “conta” antes do ML

| Figura | Mensagem principal |
|--------|-------------------|
| `distribuicao_precos_linear.png` | Maioria abaixo de US$ 50/h; cauda longa |
| `distribuicao_precos_log.png` | `log1p` deixa distribuição mais simétrica → justifica target log |
| `boxplot_preco_provedor.png` | Azure e AWS dominam volume; perfis de preço distintos |
| `matriz_correlacao.png` | vCPUs/RAM correlacionam com preço; multicolinearidade moderada |

---

## 6. Linha do tempo — o que mudou com a correção de preços

Comparação aproximada (antes → depois da auditoria AWS):

| Métrica | XGBoost R² log | XGBoost R² AWS | Observação |
|---------|----------------|----------------|------------|
| Antes | 0,892 | 0,816 | Preços AWS inflados/errados |
| **Depois** | **0,979** | **0,983** | Dataset alinhado à Bulk Pricing API |

**Clusterização:** mudança pequena (preço não entra nas features). K passou de 10 → **11** porque, com dados corrigidos, K=10 falhou no Davies-Bouldin (0,777 > 0,75).

---

## 7. Respostas rápidas para banca

**P: Por que log no target?**  
R: Preços são assimétricos (skew 12,5). Log comprime a caixa e estabiliza variância; comparação principal em escala log.

**P: Por que XGBoost e não Random Forest?**  
R: Mesmo protocolo; XGBoost vence em MAE, RMSE e R² com margem clara (0,979 vs 0,948).

**P: Por que K=11 se K=19 tem Silhueta maior?**  
R: Critérios múltiplos + parsimônia. K=19 fragmenta sem ganho interpretativo proporcional.

**P: Preço entra no cluster?**  
R: **Não.** Entra só como média/mediana descritiva depois. Evita circularidade (“agrupar por preço”).

**P: Spot entra no treino?**  
R: **Não.** Modalidade diferente.

**P: GCP com 208 linhas — problema?**  
R: Sim, limitação. Modelo reflete sobretudo AWS+Azure; inferências sobre GCP exigem cautela.

**P: Value Ratio?**  
R: `preço_real / preço_previsto_XGBoost`. VR < 1 → mais barato que o esperado para aquela configuração.

---

## 8. Limitações honestas (não esconder)

1. **Snapshot estático** — preços de um momento; retreinar ETL periodicamente.
2. **GCP sub-representado** (1,3%).
3. **Clusters pequenos** (cl. 3: 18 inst.) — perfis instáveis.
4. **Silhueta ~0,51** — separação moderada, não perfeita.
5. **R² USD < R² log** — cauda de preços ainda penaliza métricas em dólares.
6. **Spot/reserved** fora do escopo de treino.

---

## 9. Onde estão os artefatos

```
experimentos_ml/
├── run_todos.py              # roda tudo
├── GUIA_LEITURA_EXPERIMENTOS.md   # este arquivo
├── 01_regressao_linear/      # Ridge + figuras
├── 02_random_forest/
├── 03_xgboost/                 # modelo final
├── 04_kmeans/                  # K=11, perfil_clusters_k11.csv
├── 05_gmm/
├── comparativo/                # tabelas e figuras side-by-side
└── escrita_tcc/figuras/        # PNGs para LaTeX
```

**Comando para reproduzir:**

```powershell
cd c:\Users\Pichau\TCC\workspace_amanha
python experimentos_ml/run_todos.py
python ml/escrita_tcc/gerar_figuras_eda.py
python ml/escrita_tcc/sync_figuras_tcc.py
python scripts/replicar_experimentos.py --skip-ml
```

---

## 10. Checklist — “entendi os experimentos?”

Marque mentalmente:

- [ ] Sei que só **On-Demand** entra no ML (15.794 linhas).
- [ ] Sei que **clusterização não usa preço**; regressão **prevê** preço.
- [ ] Sei **por que K=11** (menor K que passa nos 3 critérios).
- [ ] Sei **por que não K=19** (parsimônia, não maximizar Silhueta).
- [ ] Sei que **XGBoost vence** (R² log 0,979) e **por que log** no target.
- [ ] Sei que **correção AWS** explica o salto de R² em AWS (0,82 → 0,98).
- [ ] Sei ler **cluster 9** como núcleo generalista (~34% do catálogo).
- [ ] Sei as **limitações** (GCP, clusters raros, snapshot estático).

Se todos marcados, você domina a narrativa do Capítulo 4.

---

*Gerado com base em `experimentos_ml/*/resultados/` e dataset corrigido em maio/2026.*
