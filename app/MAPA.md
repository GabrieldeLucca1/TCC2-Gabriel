# MAPA DO PROJETO — TCC_versão_final

> **Predição e Análise de Preços de Máquinas Virtuais em Ambientes Multi-Cloud**
> Autor: Gabriel De Lucca — UFSCar, Engenharia de Computação, 2026

Este documento descreve a finalidade de cada arquivo presente neste diretório.
Somente os arquivos que fazem parte do sistema funcionando foram incluídos aqui.

---

## Estrutura de alto nível

```
TCC_versão_final/
├── src/                  ← Backend Python (API + ML + ETL + DB)
├── scripts/              ← Scripts de execução (ETL, treino, carga)
├── tests/                ← Testes automatizados
├── web/                  ← Frontend Next.js
├── alembic/              ← Migrações do banco de dados
├── data/                 ← Dataset de treino (CSV)
├── docker-compose.yml    ← Orquestração dos containers
├── requirements.txt      ← Dependências Python
├── alembic.ini           ← Config do Alembic
├── run.sh                ← Script de inicialização rápida
└── .env.example          ← Variáveis de ambiente (modelo)
```

---

## Arquivos raiz

| Arquivo | Descrição |
|---|---|
| `docker-compose.yml` | Define e orquestra os containers: PostgreSQL (porta 5432) e a API FastAPI (porta 8000). É o ponto de entrada para subir o ambiente completo com `docker compose up`. |
| `requirements.txt` | Lista todas as dependências Python do backend: FastAPI, SQLAlchemy, scikit-learn, XGBoost, pandas, etc. Usado com `pip install -r requirements.txt`. |
| `alembic.ini` | Arquivo de configuração do Alembic. Define o caminho para os scripts de migração e a URL do banco. |
| `run.sh` | Shell script de conveniência para inicializar a aplicação completa (banco + backend) em sequência. |
| `.env.example` | Modelo de variáveis de ambiente necessárias para rodar o projeto. Copiar para `.env` e preencher com os valores reais (DATABASE_URL, etc.). |

---

## `src/` — Backend

### `src/` (raiz)

| Arquivo | Descrição |
|---|---|
| `src/__init__.py` | Marca `src` como pacote Python. |
| `src/config.py` | Centraliza todas as configurações da aplicação lidas do `.env`: URL do banco, configurações de ML (número de folds, hiperparâmetros do XGBoost), lista de regiões coletadas por provedor. |
| `src/currency.py` | Módulo auxiliar para conversão de moeda (USD ↔ BRL). Usado pelo frontend via API para exibir preços em reais. |

---

### `src/extractors/` — Coleta de dados das APIs cloud

Cada arquivo implementa o extrator para um provedor específico. Todos herdam de `base.py`.

| Arquivo | Descrição |
|---|---|
| `base.py` | Classe abstrata `BaseExtractor` com interface comum: método `extract()` que retorna uma lista de dicionários padronizados. Define o contrato que todos os extratores devem seguir. |
| `aws.py` | Extrator da **AWS Bulk Pricing API**. Consome `https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/{region}/index.json` para cada região configurada. Sem autenticação. Faz parsing dos campos `memory` (string `"X GiB"` → float) e normaliza famílias de instância. |
| `azure.py` | Extrator da **Azure Retail Prices API** (`https://prices.azure.com/api/retail/prices`). Filtra por `serviceName = "Virtual Machines"` e pagina os resultados automaticamente. Cobre as regiões `eastus`, `westus2`, `westeurope`, `brazilsouth` e demais. |
| `gcp.py` | Extrator da **GCP Cloud Billing Catalog API**. Filtra SKUs correspondentes a Compute Engine (instâncias `N1`, `N2`, `C2`, `M1`, `M2`, `A2`). Requer a variável `GCP_API_KEY` no `.env`. |
| `__init__.py` | Expõe `AWSExtractor`, `AzureExtractor`, `GCPExtractor` diretamente via `from src.extractors import ...`. |

---

### `src/etl/` — Pipeline de transformação

| Arquivo | Descrição |
|---|---|
| `pipeline.py` | Orquestra o pipeline ETL completo: (1) instancia os três extratores, (2) chama `extract()` em cada um, (3) passa os dados brutos pelo `transform.py`, (4) insere no PostgreSQL via `repository.py`. Também calcula e persiste `value_ratio` e `anomaly_score` após treino dos modelos. |
| `transform.py` | Funções de limpeza e padronização: normaliza memória para GB, preço para USD/hora, converte vCPUs para inteiro, preenche valores ausentes, aplica one-hot encoding nas categóricas, calcula `ram_per_vcpu`. **Importante**: garante que `cost_per_vcpu_hour` e `cost_per_gb_ram_hour` sejam calculadas mas **não** incluídas como features dos modelos (prevenção de data leakage). |
| `__init__.py` | Expõe `ETLPipeline` para importação direta. |

---

### `src/database/` — Camada de banco de dados

| Arquivo | Descrição |
|---|---|
| `connection.py` | Cria a engine SQLAlchemy e a `SessionLocal`. Fornece o context manager `get_db()` usado como dependência injetável no FastAPI (`Depends(get_db)`). |
| `models.py` | Define todos os modelos ORM (SQLAlchemy) mapeados para tabelas PostgreSQL. Tabelas principais: `cloud_instances` (32.994 registros, 36 colunas), `clusters`, `instance_cluster_assignments`, `price_predictions`, `ml_models`, `extraction_runs`. |
| `repository.py` | Camada de acesso a dados (DAO). Contém funções para: inserir/atualizar instâncias em bulk, buscar instâncias com filtros, salvar/carregar artefatos de modelos ML, gravar resultados de clustering e predições. Isola a lógica SQL do restante da aplicação. |
| `__init__.py` | Expõe `Base`, `SessionLocal`, `engine` e `get_db`. |

---

### `src/ml/` — Módulos de Machine Learning

| Arquivo | Descrição |
|---|---|
| `features.py` | Define explicitamente as features usadas nos modelos: numéricas (`vcpus`, `ram_gb`, `gpu_count`, `ram_per_vcpu`) e categóricas (`provider`, `region`, `os`, `category`). É a fonte da verdade para a lista de features sem data leakage. |
| `price_model.py` | Encapsula os três modelos de regressão (Regressão Linear, Random Forest, XGBoost) em uma interface unificada. Aplica `log1p` ao target antes do treino e `expm1` na saída da predição. Persiste o pipeline completo (scaler + encoder + modelo) em pickle. |
| `trainer.py` | Executa o experimento completo: divisão treino/teste (80/20, seed=42), validação cruzada 5-fold para os três modelos, seleção do melhor modelo (XGBoost por CV R²), geração de métricas e feature importance. Salva tudo via `repository.py`. |
| `clustering.py` | Implementa K-Means com K=8. Avalia K de 3 a 8 (inércia, Silhouette Score, Davies-Bouldin Index), escolhe K=8, aplica PCA 2D para visualização e persiste os clusters e as atribuições no banco. |
| `similarity_engine.py` | Constrói um índice Ball Tree sobre as features numéricas normalizadas. Expõe o método `find_similar(instance_id, k=5)` que retorna as k instâncias mais próximas por distância Euclidiana. Distância Euclidiana (não cosseno) para respeitar magnitude das especificações. |
| `recommender.py` | Camada de negócio sobre `similarity_engine.py`. Recebe especificações do usuário ou uma instância de referência, normaliza a entrada, consulta o Ball Tree e formata os resultados (incluindo diferença de preço e Value Score). |
| `anomaly.py` | Detecta instâncias com preço anômalo usando Isolation Forest sobre as features de especificação. Gera o campo `anomaly_score` persistido em `cloud_instances`. Usado pelo endpoint `/api/ranking` para filtrar/sinalizar anomalias. |
| `__init__.py` | Expõe as classes principais do módulo ML. |

---

### `src/api/` — API REST (FastAPI)

| Arquivo | Descrição |
|---|---|
| `app.py` | Instância principal do FastAPI. Registra todos os routers, configura CORS (permite requisições do frontend Next.js na porta 3000) e define os middleware de logging. Ponto de entrada do servidor: `uvicorn src.api.app:app`. |
| `schemas.py` | Define todos os schemas Pydantic v2 para validação de entrada e serialização de saída das rotas: `InstanceOut`, `RecommendationRequest`, `PredictionRequest`, `ClusterOut`, etc. |
| `__init__.py` | Expõe a instância `app` do FastAPI. |

#### `src/api/routes/` — Endpoints

| Arquivo | Rota | Descrição |
|---|---|---|
| `instances.py` | `GET /api/instances` | Lista instâncias com filtros (provedor, categoria, OS, região, faixa de preço). Suporta paginação. |
| `recommendations.py` | `POST /api/recommendations` | Recebe especificações ou `instance_id` e retorna as 5 alternativas mais similares por distância Euclidiana. |
| `prediction.py` | `POST /api/prediction` | Recebe `vcpus`, `ram_gb`, `gpu_count`, `os`, `region`, `provider` e retorna o preço previsto pelo modelo XGBoost. |
| `clusters.py` | `GET /api/clusters` | Lista os 8 perfis K-Means com estatísticas (média de vCPUs, RAM, preço, instâncias no cluster). |
| `similar.py` | `GET /api/similar/{instance_id}` | Retorna instâncias similares para uma instância específica do catálogo. |
| `ranking.py` | `GET /api/ranking` | Lista instâncias ordenadas por Value Score (preço_previsto / preço_real). Score < 0.8 indica oferta abaixo do padrão. |
| `compare.py` | `POST /api/compare` | Compara lado a lado múltiplas instâncias (especificações + preço + Value Score). |
| `ml.py` | `POST /api/ml/train` | Endpoint interno para disparar o treino completo dos modelos. Retorna métricas finais. |
| `etl.py` | `POST /api/etl/run` | Endpoint interno para disparar o pipeline ETL (extração + transformação + carga no banco). |
| `__init__.py` | — | Agrega e expõe todos os routers. |

---

## `scripts/` — Scripts de execução

Apenas os 3 scripts que fazem parte do fluxo operacional do sistema:

| Arquivo | Como usar | Descrição |
|---|---|---|
| `run_etl.py` | `python scripts/run_etl.py` | Executa o pipeline ETL completo: coleta dados das APIs da AWS, Azure e GCP, transforma e carrega no PostgreSQL. Deve ser rodado antes do treino. |
| `train.py` | `python scripts/train.py` | Treina os três modelos (Regressão Linear, Random Forest, XGBoost) com validação cruzada 5-fold. Seleciona e persiste o XGBoost como modelo final. Imprime métricas ao final. |
| `load_csv.py` | `python scripts/load_csv.py` | Carrega o arquivo `data/cloud_instances_training_data.csv` diretamente no banco PostgreSQL. Alternativa ao ETL completo quando os dados já foram coletados. |

> **Nota**: os demais 15 scripts que existem na pasta `scripts/` do projeto original
> (generate_figures, price_audit, provider_investigation, etc.) são scripts de análise
> exploratória e geração de figuras para a monografia. Não fazem parte do sistema e
> foram excluídos propositalmente deste diretório.

---

## `tests/` — Testes automatizados

Executar com: `pytest tests/`

| Arquivo | Descrição |
|---|---|
| `conftest.py` | Fixtures compartilhadas: cria banco de dados SQLite em memória para testes, popula com instâncias de exemplo, cria cliente HTTP de teste (FastAPI `TestClient`). |
| `test_api_integration.py` | Testes end-to-end da API REST: verifica respostas dos endpoints `/api/instances`, `/api/recommendations`, `/api/prediction`, `/api/clusters` e `/api/ranking` com dados reais do banco de teste. |
| `test_ml_models.py` | Testes unitários dos modelos de ML: verifica que o pipeline de treino roda sem erros, que as métricas de CV são calculadas corretamente e que a predição retorna valores no intervalo esperado. |
| `test_recommender.py` | Testes do sistema de recomendação: verifica que `find_similar()` retorna exatamente K vizinhos, que não retorna a própria instância de referência e que a ordenação por distância está correta. |
| `test_display_values.py` | Testes de formatação e exibição: verifica conversão USD/BRL, formatação de preços com casas decimais corretas e cálculo do Value Score. |
| `__init__.py` | Marca `tests` como pacote Python. |

---

## `alembic/` — Migrações do banco

| Arquivo | Descrição |
|---|---|
| `env.py` | Configuração do ambiente Alembic. Conecta ao banco usando a `DATABASE_URL` do `.env` e importa os modelos ORM para detecção automática de mudanças de schema. |
| `script.py.mako` | Template Mako usado para gerar novos arquivos de migração com `alembic revision`. |
| `versions/` | Pasta onde ficam os arquivos de migração gerados. Vazia neste diretório por ser a versão final já migrada. |

---

## `data/`

| Arquivo | Descrição |
|---|---|
| `cloud_instances_training_data.csv` | Dataset completo com 32.994 instâncias (15.794 On-Demand + 17.200 Spot) coletadas de AWS, Azure e GCP em maio de 2026. 36 colunas. Usado pelo `load_csv.py` para popular o banco sem precisar rodar o ETL completo. |

---

## `web/` — Frontend Next.js

### Arquivos de configuração (raiz de `web/`)

| Arquivo | Descrição |
|---|---|
| `package.json` | Dependências Node.js e scripts npm: `dev`, `build`, `start`, `test`. Inclui Next.js 14, TypeScript, TailwindCSS. |
| `tsconfig.json` | Configuração do TypeScript: paths aliases (`@/` → `src/`), strict mode habilitado. |
| `next.config.ts` | Configuração do Next.js: define `BACKEND_URL` via variável de ambiente para o proxy da API. |
| `postcss.config.mjs` | Configuração do PostCSS para o TailwindCSS. |
| `eslint.config.mjs` | Regras de linting para o código TypeScript/React. |
| `next-env.d.ts` | Tipos globais gerados automaticamente pelo Next.js. Não editar manualmente. |

### `web/src/app/` — Páginas (App Router)

| Arquivo | Rota | Descrição |
|---|---|---|
| `layout.tsx` | `/` (global) | Layout raiz: importa o header de navegação, configura fonte e metadados globais. |
| `globals.css` | — | Estilos globais: variáveis CSS do TailwindCSS, reset de box-sizing. |
| `page.tsx` | `/` | Página inicial (redirect para `/dashboard`). |
| `dashboard/page.tsx` | `/dashboard` | Dashboard com métricas agregadas: total de instâncias por provedor, distribuição de categorias, resumo dos 8 clusters, preço médio/mediano. |
| `catalogo/page.tsx` | `/catalogo` | Catálogo completo com busca, filtros (provedor, categoria, OS, região, faixa de preço) e ordenação. Exibe cards de instância com vCPUs, RAM, preço e Value Score. |
| `clusters/page.tsx` | `/clusters` | Visualiza os 8 perfis K-Means: nome do perfil, vCPUs/RAM médios, preço médio, lista de instâncias representativas. |
| `predicao/page.tsx` | `/predicao` | Formulário para entrada de especificações (vCPUs, RAM, GPU, OS, região, provedor). Retorna o preço previsto pelo XGBoost com intervalo de confiança. |
| `recomendacoes/page.tsx` | `/recomendacoes` | Formulário de recomendação: usuário informa requisitos ou seleciona uma instância de referência. Retorna as 5 alternativas mais similares de qualquer provedor. |
| `ranking/page.tsx` | `/ranking` | Lista instâncias ordenadas por Value Score. Destaca instâncias abaixo do preço de mercado (boas ofertas). |
| `comparar/page.tsx` | `/comparar` | Seleção de 2-4 instâncias para comparação lado a lado (especificações + preços + Value Score). |
| `api/[...path]/route.ts` | `/api/*` | Proxy transparente para o backend FastAPI. Repassa todas as requisições de `/api/...` para `BACKEND_URL`, evitando exposição direta do backend ao navegador e resolvendo CORS. |

### `web/src/components/` — Componentes reutilizáveis

| Arquivo | Descrição |
|---|---|
| `Filters.tsx` | Painel de filtros lateral: dropdowns para provedor, categoria, OS e região + slider de faixa de preço. Emite eventos para a página pai atualizar a query. |
| `RecommendationCard.tsx` | Card de resultado de recomendação: exibe nome da instância, provedor, vCPUs, RAM, preço e diferença percentual em relação à instância de referência. |
| `CompareModal.tsx` | Modal de seleção de instâncias para a página `/comparar`. Permite buscar e adicionar instâncias à lista de comparação. |
| `ComparisonTable.tsx` | Tabela de comparação lado a lado: linhas são atributos (vCPUs, RAM, preço, etc.), colunas são as instâncias selecionadas. Destaca o melhor valor em cada linha. |
| `CurrencyToggle.tsx` | Toggle USD/BRL no header. Altera a moeda de exibição de preços em toda a aplicação via Context API. |
| `CurrentMachineForm.tsx` | Formulário de entrada da instância atual do usuário na página de recomendações. |
| `ScenarioSelector.tsx` | Seletor de cenário de uso (On-Demand, Reserved 1yr, Reserved 3yr) que ajusta os preços exibidos. |
| `ResultToolbar.tsx` | Barra de ações acima das listas de resultados: botões de ordenação, exportação CSV e quantidade de resultados por página. |
| `TestCheckbox.tsx` | Checkbox utilitário com estado controlado. Usado em listas de seleção múltipla. |

### `web/src/components/layout/` — Layout global

| Arquivo | Descrição |
|---|---|
| `SiteHeader.tsx` | Header principal da aplicação: logo, navegação principal, toggle de moeda. Fixo no topo. |
| `Navigation.tsx` | Menu de navegação com links para todas as páginas. Destaca a rota ativa. |
| `AppHero.tsx` | Componente de banner/hero exibido no topo das páginas principais com título e subtítulo. |
| `HelpPanel.tsx` | Painel lateral de ajuda contextual (deslizante). Exibe dicas sobre a página atual. |

### `web/src/lib/` — Utilitários TypeScript

| Arquivo | Descrição |
|---|---|
| `api.ts` | Client HTTP para o backend. Encapsula todas as chamadas à API REST: `getInstances()`, `getRecommendations()`, `predictPrice()`, `getClusters()`, `getRanking()`, `compareInstances()`. Usa `fetch` nativo com tipagem TypeScript. |
| `types.ts` | Definição de tipos TypeScript compartilhados: `Instance`, `Cluster`, `Recommendation`, `PredictionResult`, `Filters`. Fonte da verdade para tipagem no frontend. |
| `format.ts` | Funções utilitárias de formatação: `formatPrice(usd, currency)`, `formatVCPUs(n)`, `formatRAM(gb)`, `formatValueScore(vs)`. |
| `ordenacao.ts` | Funções de ordenação de listas de instâncias: por preço, vCPUs, RAM, Value Score. Suporta direção ascendente/descendente. |
| `format.test.ts` | Testes unitários para `format.ts`. Executados com `npm test`. |
| `ordenacao.test.ts` | Testes unitários para `ordenacao.ts`. |

---

## O que foi excluído (e por quê)

Os arquivos abaixo existem no projeto original mas **não estão neste diretório** por não fazerem parte do sistema em funcionamento:

| Pasta/Arquivo original | Motivo da exclusão |
|---|---|
| `src/iac/` | Módulo experimental de Infrastructure as Code (Terraform via Python). Não integrado ao sistema. |
| `src/recommender/` | Versão anterior do recomendador. Substituído por `src/ml/recommender.py` + `src/ml/similarity_engine.py`. |
| `src/transform/` | Versão anterior do transformador. Substituído por `src/etl/transform.py`. |
| `src/models/instance.py` | Modelo Pydantic antigo. Substituído pelos modelos ORM em `src/database/models.py`. |
| `scripts/generate_*.py` | Scripts de geração de figuras para a monografia. Não fazem parte do sistema. |
| `scripts/plot_*.py` | Scripts de visualização exploratória. |
| `scripts/price_*.py` | Scripts de análise e auditoria de preços. |
| `scripts/provider_investigation.py` | Script de investigação exploratória. |
| `scripts/train_narrative.py` | Versão narrativa do treino para geração de relatório. Substituído por `train.py`. |
| `scripts/verify_ml_ablation.py` | Script de verificação de ablation study (experimento). |
| `scripts/build_tcc_final.py` | Script de construção dos artefatos da monografia. |
| `scripts/populate_app_visual_data.py` | Script auxiliar de população de dados visuais. |
| `notebooks/` | Jupyter notebooks e scripts de análise exploratória. Material de pesquisa, não produção. |
| `docs/` | Documentação, figuras e rascunhos da monografia. |
| `monografia/` e `monografia_final/` | Projeto LaTeX da monografia. |
| `referencias_bibliograficas/` | Material bibliográfico. |
| `tcc_final/` | Diretório anterior de organização (este diretório o substitui). |
| `data/teste.tgt`, `data/v1.tex` | Arquivos temporários sem uso. |

---

## Como rodar o projeto completo

```bash
# 1. Configurar variáveis de ambiente
cp .env.example .env
# editar .env com DATABASE_URL e GCP_API_KEY

# 2. Subir banco PostgreSQL
docker compose up -d db

# 3. Instalar dependências Python
pip install -r requirements.txt

# 4. Rodar migrações do banco
alembic upgrade head

# 5. Popular banco com os dados (opção A: CSV direto)
python scripts/load_csv.py

# 5. Popular banco com os dados (opção B: ETL completo das APIs)
python scripts/run_etl.py

# 6. Treinar modelos
python scripts/train.py

# 7. Subir a API
uvicorn src.api.app:app --reload --port 8000

# 8. Subir o frontend (em outro terminal)
cd web
npm install
npm run dev
# Acesse http://localhost:3000
```
