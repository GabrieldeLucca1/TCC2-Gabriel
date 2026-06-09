# TCC — Preços Multi-Cloud (AWS, Azure, GCP)

Repositório oficial para **replicação** do TCC (UFSCar): consolidação multi-cloud, clusterização de perfis técnicos e regressão de preços On-Demand.

## Início rápido

```powershell
cd tcc-github
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/replicar_experimentos.py
```

Guia completo: **[REPLICACAO.md](REPLICACAO.md)**

## O que contém

| Pasta | Conteúdo |
|-------|----------|
| `data/` | Dataset CSV unificado (~34k instâncias On-Demand + Spot) |
| `etl/` | Pipeline de extração AWS, Azure, GCP |
| `ml/` | Ridge, RF, XGBoost, K-Means, GMM + figuras para LaTeX |
| `docs/` | `tcc_escrita.tex` + `figuras/` |
| `scripts/` | `replicar_experimentos.py` (orquestrador) |
| `app/` | API FastAPI + frontend Next.js *(opcional)* |
| `notebooks/` | Scripts exploratórios e validação |
| `apendice/` | Extrator AWS didático |

## Comandos úteis

```powershell
# Só experimentos ML
python ml/run_todos.py

# Só figuras (sem rerodar ML)
python scripts/replicar_experimentos.py --skip-ml

# Regerar dataset + ML + figuras
python scripts/replicar_experimentos.py --etl

# ETL isolado
python etl/scripts/run_etl.py
```

## Protocolo

- **Seed:** 42 | **Split:** 80/20 | **K-Means:** K=10 | **Regressor:** XGBoost
- Config: `ml/_shared/config.py`
- Dataset ML: instâncias On-Demand em `data/cloud_instances_training_data.csv`

## Monografia

- Texto: `docs/tcc_escrita.tex`
- Figuras: `docs/figuras/` (geradas por `scripts/replicar_experimentos.py`)
- Diagramas de arquitetura (ETL/AWS/Azure): ver `docs/figuras/manuais/README.md`

## App web (opcional)

Ver `app/MAPA.md`.
