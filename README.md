<p align="center">
  <img src="docs/logo.png" alt="" width="180">
</p>
<h1 align="center">Logbook ML</h1>

Treino dos modelos de Machine Learning do [Logbook](https://github.com/Logbook-Team/Logbook): dados, treino dos dois modelos preditivos que o app baixa, avaliação dos modelos, MLflow, Airflow, API de inferência e dashboard das métricas. Este repositório não depende do código do app; tudo o que o app executa fica em Go no Logbook (inferência, download, empacotamento e avaliações do RAG/chat/desempenho local, que escrevem os resultados em `data/` daqui).

Os dois modelos publicados no Hugging Face (o app baixa direto de lá; pesos não entram no git):

- **Modelo ENEM** (`julsales/logbook-enem-model`, tag `v1`): classificador `questao_valida` + banco de questões de texto do ENEM.
- **Modelo socrático** (`julsales/logbook-socratic-qwen3-1.7b:Q4_K_M`): Qwen3-1.7B ajustado com QLoRA em conversas socráticas bilíngues ancoradas no ENEM.

## Projeto

**Solução:** Logbook, ambiente pessoal de aprendizagem local-first com inteligência artificial local.

**Site do projeto (Google Sites):** <https://sites.google.com/cesar.school/p6-logbook/home>

**Integrantes:**

| Nome completo | Usuário do GitHub |
| --- | --- |
| Júlia Sales Novais | [@julsales](https://github.com/julsales) |
| João Henrique de Oliveira | [@jhrvo0](https://github.com/jhrvo0) |
| Luiz Felipe Andreto Nogueira | [@luizfnogueira](https://github.com/luizfnogueira) |
| Thiago Costa Queiroz | [@tempzz7](https://github.com/tempzz7) |
| Vinícius Ventura | [@vinivent](https://github.com/vinivent) |

**Métricas do Projeto 6:** as do Quadro 2 da [proposta revisada](docs/Logbook_Revisao_SR1.pdf) (Grupo 5, Projeto 6). O dashboard mostra, na aba de cada componente, as que já têm resultado; o levantamento completo está em [`docs/requisitos.md`](docs/requisitos.md#métricas-do-projeto-6).

**Banco de dados:** SQLite (sem serviço separado de Postgres no Docker Compose; [ADR 0028](docs/decisions/0028-sqlite-is-the-database-no-postgres.md)). **Sem sistema embarcado e sem MQTT** ([ADR 0005](docs/decisions/0005-course-specification-for-the-ml-project.md)): dados novos entram pela API (`POST /predict`) e pela pasta `data/inference/inbox/` lida pela DAG `inferencia_enem`.

## O que fica em cada repositório

O Logbook se divide em dois repositórios ([ADR 0026 do Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/decisions/0026-ml-training-lives-in-logbook-ml-the-app-runs-the-models.md)):

| | **Logbook-ML** (este repositório) | **[Logbook](https://github.com/Logbook-Team/Logbook)** |
| --- | --- | --- |
| Papel | Dados, treino e avaliação dos modelos, MLOps, notebooks e relatório | O app desktop e o que precisa do código do app |
| Linguagem | Python | Go e TypeScript |
| Conteúdo | `src/pipeline/` (pipeline único), `src/enem/` (classificador + juízes), `src/geracao/` (dataset, prompts, rotulagem e plano B), `src/socratic/` (QLoRA e avaliação RF10), `src/rag/` (relatório e correção das planilhas RF08), `src/mlflow/`, `api/`, `app/`, `dags/`, `notebooks/`, `reports/`, `tools/rotulagem/` | App desktop, inferência (`internal/ml/validity`), juiz pareado (`internal/ml/judge`), estudo ENEM, modo socrático, telas (`frontend/src/ml/`) e `cmd/logbook-ml` (`enem-import`, `classify-features`, `enem-model-pack`, `rag-index`, `rag-queries`, `rag-eval`, `bench`) |

Os dois repositórios se encontram só por arquivos em `data/` (`LOGBOOK_ML_DATA`, padrão `../Logbook-ML/data`). Mapa completo com exemplos: [`docs/ml.md` no Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/ml.md).

## Rodar com Docker (um comando)

```bash
git clone https://github.com/Logbook-Team/Logbook-ML.git
cd Logbook-ML
docker compose up --build
```

Sobe os serviços e executa o **pipeline principal** (`src/pipeline/run.py`):

```text
data/input/ -> dados -> atributos -> treino -> filtro -> mlflow -> registro -> publicar -> inferencia
```

O pipeline trabalha em `data/.work/` e só `publicar` troca os resultados de `data/`; se algum passo falhar, o dashboard avisa o erro e mantém a última execução completa.

| Serviço | Endereço | O que faz |
| --- | --- | --- |
| Dashboard | <http://127.0.0.1:8501> | Abas **Dados**, **Treino**, **Ganho** e **Produção** (e, quando há dados, **Juízes**, **Modelo socrático**, **RAG**, **Desempenho local** e **Planilhas**); detalhes em [`app/README.md`](app/README.md) |
| MLflow | <http://127.0.0.1:5000> | Experimentos (`baseline`, `comparacao`, `hiperparametros`, modelo) e Model Registry (banco em `mlruns/`) |
| API de inferência | <http://127.0.0.1:8000/docs> | `/predict`, `/best-of-n`, `/predictions`, `/health`, `/metrics`; detalhes em [`api/README.md`](api/README.md) |
| Airflow | <http://127.0.0.1:8080> | DAGs `treino_enem` e `inferencia_enem`; detalhes em [`dags/README.md`](dags/README.md) |

**Atalhos úteis do Compose:**

```bash
docker compose up --build no-training   # sobe dashboard, MLflow, API e Airflow SEM retreinar (ou TREINAR=0 docker compose up --build)
docker compose run --rm pipeline        # roda só o pipeline, sem subir os serviços
docker compose run --rm testes          # testes Python e execução dos notebooks
```

**Windows (PowerShell/cmd):** antes do primeiro `docker compose`, fixe o caminho do contêiner em `.env` (no Linux, macOS e WSL não defina esta variável):

```powershell
Add-Content .env "LOGBOOK_ML_CONTAINER_DIR=/work"
```

**Trocar os dados e embeddings:** o padrão lê [`data/input/`](data/input/README.md) (rótulos *silver* para teste do pipeline, ADR 0015). Para os rótulos revisados humanos e juiz pareado (ADR 0029), use `INPUT_DIR=data/input-humano` e `ATRIBUTOS_JUIZ=qwen3-14b` (veja [`data/input-humano/README.md`](data/input-humano/README.md)). Os lotes versionados já trazem os 8 atributos de embedding em `features.jsonl`, então o Ollama **não sobe por padrão** (ADR 0021); para um lote novo sem cache de embeddings:

```bash
docker compose --profile embeddings run --rm ollama-modelo
docker compose run --rm pipeline
```

Os contêineres rodam com uid/gid `1000`; se o seu id for outro, prefixe com `UID=$(id -u) GID=$(id -g)`.

## Sem Docker

Precisa de Python 3.11+:

```bash
pip install -r requirements.txt   # ou src/mlflow/setup.sh para criar .venv
python3 src/pipeline/run.py       # pipeline completo (--passo <nome> roda um passo)
src/testes.sh                     # testes Python e notebooks
```

Os `requirements.txt` (`src/mlflow/`, `api/`, `app/`, `dags/`) são travados em `==` a partir dos `requirements.in` ao lado; para atualizar versões, edite o `.in` e rode `tools/travar-requisitos.sh` (usa [uv](https://docs.astral.sh/uv/)).

Para os passos que rodam no Logbook (`enem-import`, `rag-eval`, `bench`), deixe `ollama serve` no ar com `qwen3:1.7b` e `nomic-embed-text` (e `qwen3:4b`/`qwen3:14b` se for gerar localmente).

## Treino, avaliação e publicação

### Classificador ENEM (`src/enem/`)

Compara baselines (classe majoritária, regra de similaridade e prior por área/lote) contra 6 famílias (**Regressão Logística, KNN, Árvore de Decisão, Random Forest, LightGBM e XGBoost**), com busca em grade em k-fold agrupado (5 folds por questão-base), leave-one-group-out no escolhido e teste único em 2024. Exporta `data/validity-model.json`, `data/validity-report.json` e `data/enem-eval.json` (paridade Go ↔ Python conferida por `src/enem/paridade.py`).

```bash
INPUT_DIR=data/input-humano ATRIBUTOS_JUIZ=qwen3-14b python3 src/pipeline/run.py
python3 src/enem/compara_juizes.py data/input-humano/lote-py --saida data/juizes-report.json
src/enem/avaliar_filtro.sh data    # avaliação com e sem o modelo congelada em data/evals/enem-filtro/
```

### Modelo socrático (`src/socratic/`)

> [!WARNING]
> **Treinamento pesado:** `./src/socratic/reproduzir.sh` exige **GPU NVIDIA** (≥ 6 GB de VRAM; ~3,9 GB de pico em QLoRA 4-bit), leva **~1h45 numa RTX 5060 Ti** e usa **~10–12 GB de disco** (pede confirmação; `--yes` pula). Para apenas usar o modelo pronto, não precisa treinar: `ollama pull hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M`.

```bash
./src/socratic/reproduzir.sh           # gera diálogos se faltarem -> QLoRA -> GGUF Q4_K_M -> Ollama (--docker usa GPU via Compose)
src/socratic/avaliar.sh                # avaliação com e sem em 60 cenários de 2024 (aceita --busca, --idioma en, --nota outro)
python3 src/socratic/nota_cega.py --rodada <pasta> --planilha a.csv b.csv --nomes A B   # desembaralha a nota cega (ADR 0030)
```

O passo a passo detalhado (receita para GPU de 6 GB no Windows, tradução ENEM para inglês, geração de diálogos e rotulagem cega com `tools/rotulagem/index.html`) está em [`docs/README.md`](docs/README.md#rf09--rf10--rf11--the-socratic-model-training-evaluation-and-blind-rating). As rodadas congeladas ficam em `data/evals/socratic/` e a síntese em `reports/relatorio-sbc/`.

### MLflow, Model Registry e release (Hugging Face)

O pipeline e o treino socrático registram automaticamente no MLflow; avaliações extras entram via `python3 src/mlflow/log_run.py <tipo>` (`derive`, `labels`, `enem-train`, `enem-eval`, `socratic-train`, `socratic-eval`, `rag`, `bench`).

Regras de promoção do Model Registry (`src/mlflow/registry.py`):

| Modelo | Staging | Production |
| --- | --- | --- |
| ENEM | supera baselines no teste 2024 e atende à regra de limiar/recall (rótulos *silver* são bloqueados, ADR 0015) | além disso, reduz inválidas no quiz com o modelo vs. sem (promoção sempre manual, ADR 0022) |
| Socrático | nota cega de duas pessoas: média ≥ 3,5 e ambas preferem o modelo (ADR 0030) | além disso, teste do sinal p < 0,05 e McNemar p < 0,05 |

**Publicar novas versões no Hugging Face (`v2+`):**

- **ENEM via GitHub Actions (recomendado):** configure os secrets `HF_TOKEN` (Write em `julsales/logbook-enem-model`) e `GH_PAT` (Read em `julsales/Logbook`, ou Contents/PR Write se usar `open_logbook_pr=true`) e dispare **Actions → Publish ENEM Model (Hugging Face)** (ou dê push numa tag `enem-v2`). O workflow treina, empacota com `enem-model-pack`, publica com a tag e calcula o `SHA-256`.
- **ENEM manual:** `python3 src/mlflow/registry.py release enem`, empacote no Logbook com `go run ./cmd/logbook-ml enem-model-pack ...`, suba via `hf upload` + `hf repos tag create` e atualize `HFRevision` e `SHA256` em `internal/ml/enemmodel/enemmodel.go` no Logbook.
- **Socrático (GPU local):** `./src/socratic/reproduzir.sh --publish --tag v2` (mantendo `socratic.Published = true` em `internal/ml/socratic/socratic.go`).

## Estrutura e documentação

```text
Logbook-ML/
├── data/          # input/ (silver), input-humano/, enem/, labeling/, evals/, plan-b/ e relatórios
├── notebooks/     # eda.ipynb (9 gráficos), treino-enem.ipynb (6 famílias), registro-de-modelos.ipynb (rodam no CI)
├── src/           # pipeline/, enem/, geracao/, rag/, socratic/, mlflow/, Dockerfile, testes.sh
├── dags/          # DAGs do Apache Airflow: treino_enem e inferencia_enem
├── api/           # API FastAPI de inferência (/predict, /best-of-n, /predictions, /health, /metrics)
├── app/           # dashboard Streamlit
├── reports/       # relatório final em PDF/LaTeX no template SBC (reports/relatorio-sbc/)
├── tools/         # app de rotulagem offline (tools/rotulagem/) e travamento de dependências
├── docs/          # guia operacional, requisitos, contrato, plano, proposta SR1 e ADRs
└── docker-compose.yml
```

- [`docs/README.md`](docs/README.md) — guia operacional completo de cada RF (RF01 a RF12, benchmark e plano B).
- [`docs/requisitos.md`](docs/requisitos.md) — requisitos do grupo e da disciplina + matriz de atendimento.
- [`docs/specs/ml-track.md`](docs/specs/ml-track.md) — contrato de métricas, metas e critérios de aceite.
- [`docs/decisions/README.md`](docs/decisions/README.md) — índice de ADRs (`python3 src/check_decisions.py`).
- [`docs/plan.md`](docs/plan.md) e [`docs/sr2-rehearsal.md`](docs/sr2-rehearsal.md) — planejamento e roteiro da demo.
