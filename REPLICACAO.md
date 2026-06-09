# Replicação do TCC — Preços Multi-Cloud

Guia para reproduzir dataset, experimentos de ML, figuras e compilação da monografia.

## Pré-requisitos

- Python 3.11+
- ~2 GB de disco (dataset + dependências)
- Opcional: Docker (app web)
- Para regerar GCP via ETL: chave da [Cloud Billing Catalog API](https://console.cloud.google.com/apis/credentials)

## Estrutura do repositório

```
tcc-github/
├── data/                    # Dataset unificado (CSV)
├── etl/                     # Extração AWS, Azure, GCP
├── ml/                      # Experimentos ML + escrita_tcc/
├── docs/                    # Monografia + figuras LaTeX
│   ├── tcc_escrita.tex
│   ├── figuras/
│   └── scripts/             # Diagramas dos cenários
├── scripts/
│   └── replicar_experimentos.py   # ← ponto de entrada
├── app/                     # API + frontend (opcional)
├── notebooks/               # Scripts exploratórios
├── apendice/                # Extrator AWS didático
├── requirements.txt
└── .env.example
```

## Replicação rápida (recomendado)

Usa o dataset já incluído em `data/`:

```powershell
cd tcc-github
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/replicar_experimentos.py
```

Isso executa, em sequência:

1. `ml/run_todos.py` — Ridge, RF, XGBoost, K-Means, GMM, comparativos
2. `ml/escrita_tcc/gerar_figuras_eda.py` — EDA (preços, boxplots, correlação)
3. `ml/escrita_tcc/sync_figuras_tcc.py` — figuras ML → escrita
4. `docs/scripts/gerar_diagramas_cenarios.py` — fluxos cenário 1 e 2
5. `ml/escrita_tcc/sync_docs_figuras.py` — publica tudo em `docs/figuras/`

### Só regenerar figuras (sem rerodar ML)

```powershell
python scripts/replicar_experimentos.py --skip-ml
```

### Regerar dataset + ML + figuras

```powershell
copy .env.example .env
# Edite .env e preencha GCP_API_KEY
python scripts/replicar_experimentos.py --etl
```

## Protocolo experimental

| Parâmetro | Valor |
|-----------|-------|
| Dataset ML | On-Demand com preço (`price_type == on_demand`) |
| Seed | 42 |
| Split | 80% treino / 20% teste |
| Target | `log1p(price_per_hour_usd)` |
| CV | 5 folds (treino) |
| K-Means | K=10 (seleção por silhouette/DB no comparativo) |
| Regressor final | XGBoost |

Configuração central: `ml/_shared/config.py`

## Saídas esperadas

| Artefato | Caminho |
|----------|---------|
| Métricas regressão | `ml/comparativo/resultados/comparacao_regressao.csv` |
| Métricas clusterização | `ml/comparativo/resultados/comparacao_clustering.csv` |
| Perfis K=10 | `ml/04_kmeans/resultados/perfil_clusters_k10.csv` |
| Figuras ML | `ml/*/figuras/` |
| Figuras LaTeX | `docs/figuras/` |
| Monografia | `docs/tcc_escrita.tex` |

## Compilar a monografia

1. Copie `docs/figuras/manuais/` → veja lista de diagramas de arquitetura em `docs/figuras/manuais/README.md`
2. Compile `docs/tcc_escrita.tex` (pdfLaTeX + `\graphicspath{{figuras/}}`)

No Overleaf: faça upload de `tcc_escrita.tex` + pasta `figuras/`.

## App web (opcional)

Ver `app/MAPA.md`. Resumo:

```powershell
cd app
docker compose up -d db
python scripts/load_csv.py
python scripts/train.py
uvicorn src.api.app:app --reload --port 8000
```

## Leitura dos resultados

- `ml/GUIA_LEITURA_EXPERIMENTOS.md` — interpretação dos experimentos
- `ml/README.md` — visão por experimento

## Solução de problemas

| Problema | Ação |
|----------|------|
| `xgboost` não instala | O script usa `GradientBoostingRegressor` como fallback |
| Figuras ausentes em `docs/figuras/` | Rode `python scripts/replicar_experimentos.py` |
| Diagramas ETL/AWS/Azure ausentes | Copie manualmente — ver `docs/figuras/manuais/README.md` |
| GCP vazio no ETL | Configure `GCP_API_KEY` no `.env` |
