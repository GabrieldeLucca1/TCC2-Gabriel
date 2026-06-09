# Experimentos ML — TCC Multi-Cloud

Diretório **final** do pipeline: um experimento por algoritmo, com código, métricas (JSON/CSV) e figuras em português — **dados reais**, sem valores inventados.

## Executar

```powershell
Set-Location c:\Users\Pichau\TCC\workspace_amanha
python experimentos_ml/run_todos.py
```

Ou um algoritmo:

```powershell
python experimentos_ml/03_xgboost/run.py
python experimentos_ml/comparativo/run.py   # após os 5 anteriores
```

## Estrutura

```
experimentos_ml/
├── run_todos.py
├── _shared/              config, dados, métricas, runners
├── 01_regressao_linear/  baseline Ridge
├── 02_random_forest/
├── 03_xgboost/
├── 04_kmeans/
├── 05_gmm/
└── comparativo/          figuras e CSVs consolidados
```

Cada pasta de algoritmo contém:

- `run.py` — treina, avalia, plota
- `resultados/metricas.json` + CSVs
- `figuras/*.png`

## Protocolo (decisões fechadas)

| Item | Valor |
|------|--------|
| Dataset | `app/data/cloud_instances_training_data.csv` — On-Demand (15.794) |
| Split | 80/20, seed=42 |
| Target treino | `log1p(price_per_hour_usd)` |
| Saída USD | `expm1(pred)` |
| Features regressão | vcpus, ram_gb, ram_per_vcpu, gpu_count + provider, region, os, category |
| Features clustering | vcpus, ram_gb, gpu_count, ram_per_vcpu + category — **sem preço** |
| K clustering | 5–12 (K=11 adotado) |

## Resultados (última execução)

### Regressão — teste

| Modelo | R² log | MAE log | R² USD |
|--------|--------|---------|--------|
| Reg. Linear | 0,678 | 0,434 | *negativo* (escala USD inadequada para LR) |
| Random Forest | 0,879 | 0,245 | 0,716 |
| **XGBoost** | **0,892** | **0,205** | **0,677** |

### Clusterização — melhor Silhueta (K=5–12)

| Algoritmo | Melhor K (Sil.) | Sil. K=8 |
|-----------|-----------------|----------|
| K-Means | K=12 (0,513) | 0,481 |
| GMM | K=12 | 0,366 |

> Preço entra **só** como estatística descritiva nos perfis de cluster, não como feature.

## Mapa → monografia

| Pasta | Capítulo / artefato |
|-------|---------------------|
| `01`–`03` | Resultados regressão, `tab_comparacao_modelos` |
| `04`–`05` | Clusterização K-Means vs GMM |
| `comparativo/` | Figuras side-by-side |

## Figuras por algoritmo

**Regressão (01–03):** `01` real vs predito log · `02` USD · `03–04` resíduos · `05` CV · `06` importância (RF/XGB) · `07` R²/provedor (XGB)

**Clustering (04–05):** `01` seleção K · `02` PCA · `03` perfil · `04` distribuição · `05` cluster×category

**Comparativo:** `01` regressão · `02` CV · `03` clustering · `04` resumo textual
