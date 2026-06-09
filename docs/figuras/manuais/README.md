# Figuras manuais (diagramas de arquitetura)

Estes arquivos são referenciados em `docs/tcc_escrita.tex` e **não são gerados automaticamente** pelos scripts de ML/EDA. Eles costumam ser produzidos em ferramentas de diagramação (draw.io, Figma, PowerPoint) ou mantidos no Overleaf.

## Arquivos necessários

Coloque os PNG abaixo em `docs/figuras/`:

| Arquivo | Seção do TCC |
|---------|----------------|
| `ETL_E_ML.png` | Pipeline ETL + ML |
| `AWS.png` | Logo/ícone AWS |
| `Diagrama AWS.png` | Fluxo extrator AWS |
| `Azure.png` | Logo/ícone Azure |
| `diagrama_azure.png` | Fluxo extrator Azure |
| `GCP.png` | Logo/ícone GCP |
| `diagrama_gcp.png` | Fluxo extrator GCP |

> `diagrama_gcp.png` já pode estar presente se foi copiado anteriormente.

## Figuras geradas automaticamente

Rode `python scripts/replicar_experimentos.py` para regenerar:

- Distribuições de preço (On-Demand e Spot)
- Boxplots comparativos
- Matriz de correlação
- Regressão XGBoost (real vs. predito, importância)
- Clusterização K-Means
- Fluxos dos cenários 1 e 2 (`diagrama c1.png`, `cenario2.png`)
