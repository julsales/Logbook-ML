# Logbook ML

Treino dos modelos de Machine Learning do [Logbook](https://github.com/Logbook-Team/Logbook): os dados, o treino dos dois modelos preditivos que o app baixa, o MLflow e o dashboard das métricas. Este repositório não depende do código do app. Tudo o que o app roda fica no Logbook, em Go: a inferência dos modelos, o empacotamento do modelo para download e as avaliações do próprio app (RAG, chat, modo socrático), que escrevem os resultados em `data/` daqui.

Os dois modelos são o **modelo ENEM** (classificador `questao_valida`, que tira do quiz as questões derivadas inválidas) e o **modelo socrático** (Qwen3-1.7B ajustado com QLoRA). Os arquivos treinados não entram no git: são publicados no Hugging Face e o app baixa de lá.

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

**Métricas do Projeto 6:** as do Quadro 2 da [proposta revisada](docs/Logbook_Revisao_SR1.pdf) (Grupo 5, Projeto 6). O dashboard mostra, na aba de cada componente, as que já têm resultado; o que falta está em [`docs/requisitos.md`](docs/requisitos.md#métricas-do-projeto-6).

**Banco de dados.** O banco é SQLite, um arquivo, e não há serviço de banco separado no Docker Compose. O volume de dados da solução é pequeno (da ordem de centenas de inferências), e um serviço a mais só deixaria o `docker compose up --build` mais pesado. A decisão está no [ADR 0028](docs/decisions/0028-sqlite-is-the-database-no-postgres.md); trocar por Postgres depois muda só a URL de conexão e o serviço.

**Sem sistema embarcado e sem MQTT.** A solução não tem sistema embarcado nem MQTT ([ADR 0005](docs/decisions/0005-course-specification-for-the-ml-project.md)). Os dados novos entram pela API de inferência (`POST /predict`) e pela pasta de entrada que a DAG `inferencia_enem` do Airflow lê.

## O que fica em cada repositório

O Logbook se divide em dois repositórios da organização Logbook-Team ([ADR 0026 do Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/decisions/0026-ml-training-lives-in-logbook-ml-the-app-runs-the-models.md)).

| | **Logbook-ML** (este repositório) | **[Logbook](https://github.com/Logbook-Team/Logbook)** |
| --- | --- | --- |
| O que é | O treino dos dois modelos que o app baixa | O app e tudo o que o app roda |
| Linguagem | Python | Go e TypeScript |
| Fica aqui | Dados e rotulagem, com o app de rotulagem. A geração em lote do dataset de treino, que é a fonte dos prompts de questões. Os comandos que só leem arquivos de resultado: o relatório de recuperação do RAG (`src/rag/relatorio.py`), a correção das planilhas do RAG (`src/rag/pontuar.py`) e o pacote do plano B da demonstração (`geracao.py planb`). O treino do classificador ENEM e do modelo socrático. A avaliação dos próprios modelos. O MLflow e o Model Registry. O dashboard. As DAGs do Airflow e a API de inferência que a disciplina exige. Notebooks e relatório. O Docker Compose. | O app desktop. As funções de ML dentro dele: download dos modelos, inferência do classificador (`internal/ml/validity`), questões do ENEM, modo socrático e as telas. O gerador de questões do próprio app (`internal/ml/derived`). O `cmd/logbook-ml`, os passos offline que precisam do código do app (`classify-features`, `enem-model-pack`, `rag-queries`, `rag-eval`, `bench`). |
| Nunca tem | Código do Logbook: este repositório não importa nem depende dele | Código de treino, dados de treino, MLflow, dependências de ML em Python |

Regra prática: se treina um modelo, mede um modelo sozinho ou só lê arquivos de resultado, é daqui. Se roda dentro do app, ou precisa do código do app para rodar, é do Logbook.

Os dois repositórios se encontram por arquivos, não por código. Aqui o classificador é treinado e exportado (`data/validity-model.json`). No Logbook, o `enem-model-pack` o junta às questões do ENEM, o modelo vai para o Hugging Face e o app baixa de lá. Os comandos do `cmd/logbook-ml` gravam os resultados em `data/` daqui. O [`docs/ml.md` do Logbook](https://github.com/Logbook-Team/Logbook/blob/main/docs/ml.md) tem uma tabela de exemplos e o caminho de um modelo até o app.

## Rodar com Docker (um comando)

```bash
git clone https://github.com/Logbook-Team/Logbook-ML.git
cd Logbook-ML
docker compose up --build
```

Esse comando sobe os serviços e roda, ao lado deles, o **pipeline principal** (`src/pipeline/run.py`). O dashboard abre logo e **mostra o treino andando** (passo atual, barra de progresso e log). É seguro: o pipeline trabalha em `data/.work/` e só o último passo, `publicar`, troca os resultados de `data/`; se algum passo falhar, o dashboard avisa o erro e continua mostrando a última execução completa.

```
data/input/ -> atributos -> treino e busca -> avaliação -> MLflow -> Registry -> API -> dashboard
```

| Passo | O que faz |
| --- | --- |
| `dados` | lê e confere os lotes de `data/input/` |
| `atributos` | 8 atributos de embedding (já guardados no `features.jsonl` de cada lote; o Ollama só é usado para itens que não os têm) e 34 lexicais, em `data/features.jsonl` |
| `treino` | baselines e 6 famílias, grade, k-fold agrupado, leave-one-group-out e teste 2024; grava `validity-report.json`, `validity-model.json` e `enem-eval.json` |
| `filtro` | avaliação com e sem o modelo e Best-of-N, em `filtro-eval.json` |
| `mlflow` | rodadas nos experimentos `baseline`, `comparacao`, `hiperparametros` e do modelo |
| `registro` | registra a versão no Model Registry e tenta Staging (Production é decisão de uma pessoa; ADR 0022); o mesmo modelo (mesmo SHA-256) reusa a versão que já existe, com o estágio dela |
| `publicar` | só se todos os passos deram certo: troca os resultados de `data/` pelos desta execução |
| `inferencia` | recarrega o modelo na API e manda os itens de teste para ela (só com `LOGBOOK_API_URL`, que o Compose define). A API serve a versão em Production: se ela lê outros atributos que os desta execução, o passo é pulado, não falha, até a promoção (ADR 0022) |

- MLflow em http://127.0.0.1:5000 (banco e artefatos em `mlruns/`)
- API de inferência em http://127.0.0.1:8000/docs
- Airflow em http://127.0.0.1:8080 (a DAG `treino_enem` roda os mesmos passos, uma tarefa por passo)
- Dashboard em http://127.0.0.1:8501, com quatro abas: **Dados** (os lotes de `data/input/` e o que o juiz rejeitou), **Treino** (baselines, busca de hiperparâmetros e o modelo escolhido), **Ganho** (com e sem o modelo e Best-of-N contra sorteio) e **Produção** (o treino ao vivo, a última execução completa, os serviços, o funcionamento da API (requisições, erros e latência) e as inferências que ela gravou). Modelo socrático, RAG, desempenho local e planilhas só aparecem quando há dados deles, e os cartões de metas ficam no fim da página. Tudo vem dos relatórios publicados em `data/`. Num clone novo a aba Produção mostra "nenhuma execução ainda" até o pipeline começar (assim que a API fica no ar).

**Subir sem treinar.** O treino é o que mais demora. Para subir o dashboard, o MLflow, a API e o Airflow com os resultados e o modelo da **última execução**, sem treinar de novo:

```bash
docker compose up --build            # o padrão: treina e sobe tudo
docker compose up --build no-training     # sobe dashboard, MLflow, API e Airflow SEM treinar, com a última execução
```

São só comandos do Docker Compose, no macOS, no Linux e no Windows. No Windows há um passo antes, uma vez só (veja abaixo). O `no-training` não puxa o pipeline. A variável também funciona: `TREINAR=0 docker compose up --build` sobe tudo e o pipeline só avisa que pulou o treino (ou ponha `TREINAR=0` no `.env`). O padrão continua sendo treinar (`TREINAR=1`). Com `TREINAR=0` nada em `data/` é trocado. Se ainda não houve nenhuma execução completa, os serviços sobem vazios. A DAG do Airflow e `python3 src/pipeline/run.py --passo X` não leem essa variável.

**Windows (PowerShell ou cmd).** O repositório é montado nos contêineres no mesmo caminho que tem na sua máquina, e um caminho `C:\...` não existe dentro de um contêiner Linux. Antes do primeiro `docker compose`, crie o arquivo `.env` na raiz do repositório com um caminho fixo:

```powershell
Add-Content .env "LOGBOOK_ML_CONTAINER_DIR=/work"
```

No Linux, no macOS e no WSL não defina essa variável. Um `mlruns/` criado com um caminho não serve com o outro, porque o MLflow grava o caminho dos artefatos no banco.

**Trocar os dados.** Troque o que está em [`data/input/`](data/input/README.md) (uma pasta por lote, com `labelled.jsonl` e `base-questions.jsonl`) ou aponte outra pasta com `INPUT_DIR=data/meus-lotes docker compose up --build`, e rode o mesmo comando. Os atributos de embedding são calculados uma vez, quando o lote é criado, e ficam no `features.jsonl` do lote; o treino só os lê, então um lote que já os tem nunca chama o Ollama. Só itens sem eles precisam dele (veja abaixo). O pipeline para com uma mensagem se os rótulos misturarem silver e humanos.

Só o pipeline, sem subir os serviços, e os testes:

```bash
docker compose run --rm pipeline    # o mesmo que python3 src/pipeline/run.py
docker compose run --rm testes      # testes Python e os notebooks
./src/socratic/reproduzir.sh        # reproduz o modelo socrático do zero (QLoRA -> GGUF Q4_K_M -> Ollama)
./src/socratic/reproduzir.sh --docker  # mesma reprodução usando o contêiner GPU (NVIDIA Container Toolkit)
```

> [!WARNING]
> **Treinamento pesado (modelo socrático):** `./src/socratic/reproduzir.sh` exige **GPU NVIDIA** (≥ 6 GB de VRAM; ~3,9 GB de pico em QLoRA 4-bit), leva **~1h45 numa RTX 5060 Ti** e usa **~10–12 GB de disco** (o script avisa e pede confirmação antes de começar; use `--yes` para pular a confirmação ou `--publish` para enviar ao Hugging Face com `hf`). Se você só quer usar o modelo pronto, não precisa treinar: `ollama pull hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M`.

**Sem Ollama por padrão.** `docker compose up --build` não sobe nem baixa o Ollama nem o `nomic-embed-text`: os dois lotes de `data/input/` já trazem os atributos de embedding, e uma máquina fraca treina sem calcular embedding nenhum. O Ollama só é preciso para um lote novo cujos itens ainda não têm `features.jsonl`. Se for o caso, o pipeline para cedo e diz quantos itens faltam; suba o Ollama uma vez (a imagem e o modelo, cerca de 270 MB, ficam em `data/model/ollama`) e rode de novo:

```bash
docker compose --profile embeddings run --rm ollama-modelo   # sobe o Ollama e baixa o nomic-embed-text
docker compose run --rm pipeline                             # calcula os que faltam e grava no features.jsonl do lote
```

Os contêineres rodam com o usuário 1000; se o seu id for outro, use `UID=$(id -u) GID=$(id -g) docker compose ...`.

## Como o código está dividido

**Aqui fica só o treino.** O app (Logbook) roda os modelos em Go; este repositório treina, registra e mostra os resultados.

| Parte | Linguagem | Onde | Por quê |
| --- | --- | --- | --- |
| Treino do classificador `questao_valida` do modelo ENEM: baselines, Regressão Logística, KNN, Árvore de Decisão, Random Forest, LightGBM e XGBoost, holdout 2024, k-fold agrupado e leave-one-group-out | Python (scikit-learn) | `src/enem/` | `treino.py` lê `data/features.jsonl` e exporta `data/validity-model.json` no formato que o app lê (`exportar.py`). |
| Treino do modelo socrático | Python | `src/socratic/` | É um ajuste fino (QLoRA) de um modelo de linguagem, e as ferramentas para isso (PyTorch, Transformers, PEFT) só existem em Python. |
| Registro, versões e deploy dos modelos (MLflow) | Python | `src/mlflow/`, `notebooks/` | O MLflow lê os relatórios JSON do treino e os resultados que o Logbook exporta. |
| Dashboard das métricas | Python | `app/` | Gráficos e planilhas com Streamlit e Plotly. |
| Avaliação do modelo socrático com e sem (RF10): o modelo ajustado contra o `qwen3:1.7b`, os dois chamados direto no Ollama | Python | `src/socratic/avaliacao.py` | Mede o modelo, não o app, então entra no MLflow e no relatório junto com o treino. Usa a mesma mensagem que o modo socrático do app manda. |
| Geração em lote do dataset de questões irmãs (amostra, gerador em estágios, verificador externo) | Python | `src/geracao/` | É geração de dados de treino, então roda aqui, sem o Logbook. Este repositório é a fonte dos prompts ([ADR 0013](docs/decisions/0013-dataset-generation-lives-here-prompts-are-sourced-here.md)); o gerador do app, em Go, copia uma versão que deu certo por PR próprio. |
| Inferência dos modelos, download, telas do app, o gerador de questões do app, atributos do classificador, empacotamento do modelo ENEM e avaliação do RAG e do chat do app | Go + TypeScript | no Logbook (`internal/ml/`, `cmd/logbook-ml/`) | É o app. A linha de comando `cmd/logbook-ml` usa o código do app e grava os resultados em `data/` daqui. |

**Do treino para o app.** O treino exporta o classificador como JSON (`data/validity-model.json`). No Logbook, `go run ./cmd/logbook-ml enem-model-pack` junta esse arquivo às questões do ENEM no modelo que o aluno baixa (`enem-model.json.gz`), e o app roda a inferência em Go. O Logbook testa que o Go dá o mesmo P(inválida) que o scikit-learn, com um arquivo gerado por `src/enem/paridade.py`.

**Dados que vêm do Logbook.** Os passos que usam o código do app rodam no Logbook e escrevem aqui em `data/` (variável `LOGBOOK_ML_DATA`, por padrão `../Logbook-ML/data`): questões derivadas dos lotes antigos (`derive-*`; os novos saem de `src/geracao/`), planilhas e kappa da rotulagem (`label-*`), atributos (`classify-features` → `data/features.jsonl`) e as avaliações do app (`rag-queries`, `rag-eval`, `bench`). Este repositório só importa esses arquivos para o treino, o MLflow, o dashboard e o relatório. O guia de cada passo está em [`docs/README.md`](docs/README.md).

A estrutura segue a sugerida pela disciplina ([`docs/requisitos.md`](docs/requisitos.md)):

```
Logbook-ML/
├── data/          # input/ (os dados que o pipeline lê) e resultados: dataset do ENEM, planilhas de rotulagem, dataset rotulado, relatórios, rodadas congeladas
├── notebooks/     # EDA, treino do classificador e Model Registry (rodam no CI)
├── src/           # pipeline/ (o comando único), enem/ (treino do classificador), geracao/ (geração do dataset), socratic/, mlflow/, Dockerfile
├── dags/          # DAGs do Apache Airflow: treino_enem (um passo por tarefa) e inferencia_enem
├── api/           # API de inferência (FastAPI): /predict, /best-of-n, /predictions
├── app/           # dashboard Streamlit, com Dockerfile
├── mlruns/        # banco e artefatos do MLflow (fora do git)
├── reports/       # relatório em PDF no template SBC
├── docs/          # documentação da trilha, proposta da SR1 e requisitos
├── docker-compose.yml
├── requirements.txt
└── README.md
```

- [`docs/requisitos.md`](docs/requisitos.md): os requisitos do grupo e os da disciplina, as decisões sobre as diferenças e o que já atende e o que falta.
- [`docs/`](docs/README.md): a proposta revisada da SR1 ([`Logbook_Revisao_SR1.pdf`](docs/Logbook_Revisao_SR1.pdf)), o guia de cada passo ([`docs/README.md`](docs/README.md)), o plano ([`docs/plan.md`](docs/plan.md)), o ensaio da SR2 e as decisões.
- [`app/`](app/README.md): o dashboard das métricas. [`data/`](data/README.md): os dados e resultados.

O contrato das métricas (metas, divisões, critérios de aceite), que o app e este repositório seguem: [`docs/specs/ml-track.md`](docs/specs/ml-track.md).

## Sem Docker

Precisa de Python 3.11+.

```bash
pip install -r requirements.txt   # ou src/mlflow/setup.sh para usar uma .venv
python3 src/pipeline/run.py       # o pipeline principal (o Ollama só é preciso para itens sem atributos de embedding)
src/testes.sh                     # testes Python e notebooks
```

**Versões travadas.** Os `requirements.txt` (`src/mlflow/`, `api/`, `app/`, `dags/`) têm tudo fixado em `==`, para a imagem de hoje ser igual à de amanhã. Para mudar uma versão, edite o `requirements.in` ao lado e rode `tools/travar-requisitos.sh` (precisa do [uv](https://docs.astral.sh/uv/)); commite os dois arquivos. A imagem do Airflow (`dags/requirements.txt`) fixa só o que é nosso, porque numpy, pandas e SQLAlchemy vêm do Airflow.

**Vindo da pasta `ml/` do Logbook?** Até 2026-11-16 esta trilha ficava em `ml/` no Logbook. O que estava no git já está aqui. Para trazer o que ficou só na sua máquina (workspace, downloads, modelos, pacotes do RAG e o banco do MLflow): `python3 src/mlflow/migrar_do_logbook.py --logbook ~/Github/Logbook`. O script copia (não apaga nada do Logbook), não sobrescreve arquivos daqui e corrige no banco do MLflow os caminhos dos artefatos. O `ml/.env` (chave da OpenRouter, que a geração de questões do Logbook lê daqui) copie à mão para `.env` aqui.

## Ollama para os passos do Logbook

Só para gerar dados com o Logbook (questões derivadas, atributos, avaliações), que usa o Ollama local; o treino não precisa disso. Instale o Ollama pelo [site oficial](https://ollama.com/download), deixe `ollama serve` rodando e baixe os modelos de que o passo precisa (`ollama pull qwen3:4b`, `ollama pull qwen3:1.7b`, `ollama pull nomic-embed-text`). Os comandos usam o Ollama em `127.0.0.1:11434` (ou o de `OLLAMA_HOST`). O dataset mesclado já vem versionado em `data/enem`; a importação do RF01 é `go run ./cmd/logbook-ml enem-import -dir ../Logbook-ML/data/enem`, na raiz do Logbook.

## Treinar

### Modelo ENEM (Python)

Com os lotes de `data/input/` (veja [`data/input/README.md`](data/input/README.md)):

```bash
docker compose run --rm pipeline   # ou python3 src/pipeline/run.py; só o treino: --passo treino
```

O pipeline calcula os atributos sozinho (`src/enem/embeddings.py` para os 8 de embedding, no mesmo cálculo do Go do app; `atributos_lexicais.py` para os 34 lexicais). O `classify-features` do Logbook continua valendo para conferir a conta (`python3 src/enem/embeddings.py verificar data/input/<lote>`).

Compara os baselines (classe majoritária e regra de similaridade) com Regressão Logística, KNN, Árvore de Decisão, Random Forest, LightGBM e XGBoost, e mostra se o modelo passa de um baseline que só conhece a taxa de inválidas de cada área em cada lote (`priorBaseline` no relatório). A busca em grade usa k-fold agrupado (5 folds; as questões da mesma questão-base ficam no mesmo fold) no desenvolvimento, a escolha é só pela validação cruzada, o modelo escolhido ganha também uma estimativa leave-one-group-out, e 2024 é o teste único. Grava `data/validity-report.json`, `data/validity-model.json` (o classificador no formato do app) e `data/enem-eval.json` (com e sem o modelo), congela os resultados em `data/evals/enem/<data>-pipeline/`, registra no MLflow (rodada do modelo e os experimentos de baseline, comparação e hiperparâmetros) e no Model Registry. Para publicar, siga "Publishing the predictive models" em `docs/README.md`.

### Modelo socrático (Python)

Precisa de GPU NVIDIA: `pip install -r src/socratic/requirements.txt`. Da raiz do repositório:

```bash
python3 src/socratic/prepare.py        # baixa o facat/Socratic, inverte os papéis, filtra, split 90/5/5
# preencha a coluna "plausivel" (1/0) de data/labeling/socratic-plausibility.csv
python3 src/socratic/plausibility.py   # meta ≥ 60%; o treino não roda sem isso
python3 src/socratic/train.py          # QLoRA no Qwen3-1.7B
src/socratic/export.sh                 # GGUF Q4_K_M + registra no Ollama
src/socratic/export.sh --publish       # envia para hf.co/julsales/logbook-socratic-qwen3-1.7b
```

O treino usa a mesma instrução do modo socrático do app como system prompt e calcula a perda só nas perguntas do tutor. Os hiperparâmetros padrão estão em `train.py` e vão para `data/socratic-train.json`. Depois de publicar, rode a comparação com e sem (abaixo) e mude `socratic.Published` para `true` (`internal/ml/socratic`). A proposta fala em 4.214 conversas "após os filtros" sem dizer quais; os filtros usados estão em `socratic_data.py` e a contagem real sai em `data/socratic-data-stats.json`.

**Avaliação com e sem (RF10).** Com o Ollama rodando e os dois modelos baixados (`ollama pull hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M` e `ollama pull qwen3:1.7b`):

```bash
python3 src/socratic/avaliacao.py                                    # 60 cenários do ENEM 2024, estratificados por área
python3 src/mlflow/log_run.py socratic-eval --artifact data/socratic-blind.csv
# ou as duas coisas: docker compose run --rm avaliacao-socratica
```

Só usa a biblioteca padrão do Python. Escreve `data/socratic-eval.json` (taxas de turno válido, pergunta, vazamento e português de cada lado, pares discordantes e McNemar exato), a planilha cega `data/socratic-blind.csv` para a nota pedagógica de 1 a 5 e a chave `data/socratic-blind-key.csv`.

Testes: `cd src/socratic && python3 -m unittest`.

## Dashboard

```bash
docker compose up --build dashboard    # http://127.0.0.1:8501
```

Mostra em gráficos e planilhas as métricas offline prometidas em `docs/specs/ml-track.md` (dados e rotulagem, treino, ganho do modelo, produção e, quando houver dados, modelo socrático, RAG e desempenho), com a meta e a situação. As métricas de uso real do aluno (FSRS, retenção e acerto no quiz por área, RF12) saem do próprio app e não aparecem aqui. Enquanto não houver resultados, dá para ver o formato com dados fictícios, sempre marcados como EXEMPLO. Detalhes em [`app/README.md`](app/README.md).

## MLflow: registro, versões e deploy dos modelos

Segue o formato da atividade 05 da disciplina (versionamento e deploy de modelos): MLflow local com banco SQLite, Model Registry com regra de promoção e estágios Staging e Production, e um notebook com o roteiro.

```bash
docker compose up mlflow                             # interface em http://127.0.0.1:5000
# ou, sem Docker:
src/mlflow/setup.sh && source .venv/bin/activate    # MLflow + Jupyter em .venv
src/mlflow/ui.sh
```

O banco fica em `mlruns/mlflow.db` e os artefatos em `mlruns/artifacts`, os dois fora do git.

**Registro.** Os treinos registram sozinhos quando o MLflow está instalado:

- O pipeline (`src/pipeline/run.py`) registra os relatórios, o classificador e o modelo, e as rodadas por baseline, por família e por configuração da grade (`src/mlflow/log_experimentos.py`).
- O `train.py` do socrático registra as curvas de perda, o adaptador e o modelo.

As avaliações são registradas com `python3 src/mlflow/log_run.py <tipo>`. Os tipos são `derive`, `labels`, `enem-train`, `enem-eval`, `socratic-train`, `socratic-eval`, `rag` e `bench`. `enem-train` e `enem-eval` saem do treino do modelo ENEM, `socratic-train` do treino socrático e `socratic-eval` de `src/socratic/avaliacao.py`; os outros são os resultados que o Logbook grava em `data/`. Em cada rodada, números viram métricas, textos viram parâmetros e o JSON vai como artefato. A rodada leva também o commit deste repositório e a marca de dado real ou sintético.

**Avaliação do modelo ENEM com e sem.** `src/enem/avaliar_filtro.sh <pasta>` (ou `docker compose run --rm avaliacao-filtro <pasta>`) compara servir tudo o que o gerador produz só com o prompt com servir só o que o classificador aprova, por área e no total, com IC de 95% por bootstrap sobre as questões-base (semente fixa). A pasta tem `features.jsonl` e `validity-model.json`; a rodada fica congelada em `data/evals/enem-filtro/<data>-<nome>/` e vai para o MLflow. Rótulos silver saem marcados como não finais. Para o modelo final: `NOME=final src/enem/avaliar_filtro.sh <pasta-final>`.

**Modelos.** Os dois modelos são registrados como pyfunc (`src/mlflow/models.py`):

- O ENEM refaz em Python a mesma conta que o app faz em Go. `test_models.py` confere essa conta contra previsões geradas pelo código Go.
- O socrático responde pelo Ollama local com o modelo publicado.

**Registry.** O `registry.py` tem os comandos `melhor`, `registrar`, `promover`, `versoes` e `prever`. A promoção só acontece se a versão passar na regra, que vem das metas da spec:

| Modelo | Staging | Production |
| --- | --- | --- |
| ENEM | supera os baselines no teste 2024 e recall da classe inválida ≥ 0,80 | além disso, o quiz recebe menos questões inválidas com o modelo do que sem |
| Socrático | plausibilidade ≥ 0,60 | além disso, McNemar p < 0,05 a favor do modelo na avaliação com e sem |

```bash
python3 src/mlflow/registry.py registrar enem
python3 src/mlflow/registry.py promover enem 1 Production
mlflow models serve -m "models:/logbook-enem-validade/Production" -p 5001 --env-manager local
```

**Notebooks.** [`notebooks/eda.ipynb`](notebooks/eda.ipynb) é a análise exploratória do dataset do ENEM (10 visualizações). [`notebooks/treino-enem.ipynb`](notebooks/treino-enem.ipynb) roda e explica `src/enem/treino.py`: baselines, quatro famílias com busca de hiperparâmetros, holdout em 2024, k-fold e leave-one-group-out agrupados, com e sem o modelo e exportação. Sem `data/features.jsonl` ele usa atributos aleatórios (só exemplo, sem valor de resultado). [`notebooks/registro-de-modelos.ipynb`](notebooks/registro-de-modelos.ipynb) segue as questões Q1 a Q8 da atividade. Enquanto não há treino real, ele roda em modo EXEMPLO, com um banco separado e dados fictícios. O CI (`.github/workflows/ci.yml`) executa o notebook e os testes Python.

**Do Registry para a release (Hugging Face).** O app baixa os modelos diretamente de repositórios públicos do Hugging Face, sempre fixados em tag (`v1`, `v2`, ...) e checksum:

- **Promoção no MLflow:** o pipeline registra novas versões em `Staging` automaticamente (reutilizando a versão existente quando o SHA-256 não muda, ADR 0022). Promover para `Production` é sempre uma decisão humana (`python3 src/mlflow/registry.py promover enem <versao> Production`, exigindo rótulos humanos revisados — rótulos silver são bloqueados pela ADR 0015). Enquanto nenhuma versão estiver em `Production`, a API FastAPI usa automaticamente o `data/validity-model.json` do último treino como fallback.
- **Publicação automática do modelo ENEM pelo GitHub Actions (recomendado para `v2+`):**
  1. Em *Settings → Secrets and variables → Actions* deste repositório, configure:
     - `HF_TOKEN`: token *Fine-grained* do Hugging Face com permissão **Write** em `julsales/logbook-enem-model`.
     - `GH_PAT`: PAT *Fine-grained* do GitHub com permissão de leitura em `julsales/Logbook` (e *Contents: Write* + *Pull requests: Write* se quiser abrir o PR automático no app).
  2. Em **Actions → Publish ENEM Model (Hugging Face) → Run workflow** (ou dando push numa tag `enem-v2`), informe a tag (`v2`), os juízes (`gemma4-e4b,qwen3-14b`) e, se quiser, marque `open_logbook_pr=true`. O workflow treina, empacota com `enem-model-pack`, sobe `enem-model.json.gz` com a tag no Hugging Face via `hf` e gera o novo `SHA-256`.
- **Publicação manual na máquina (CLI `hf`, já autenticada via `hf auth login`):**
  - **ENEM:** rode `python3 src/mlflow/registry.py release enem` (grava `data/releases/enem-<tag>/release.json` e imprime os comandos), empacote no `Logbook` com `go run ./cmd/logbook-ml enem-model-pack ...`, publique com `hf repos create julsales/logbook-enem-model --public --exist-ok`, `hf upload julsales/logbook-enem-model <arquivo> enem-model.json.gz` e `hf repos tag create julsales/logbook-enem-model <tag>`, e atualize `HFRevision` e o `SHA256` em `internal/ml/enemmodel/enemmodel.go` no `Logbook`.
  - **Socrático (precisa de GPU local):** rode `./src/socratic/reproduzir.sh --publish --tag v2` (ou `src/socratic/export.sh --publish` + `hf repos tag create julsales/logbook-socratic-qwen3-1.7b <tag>`) e mantenha `socratic.Published = true` em `internal/ml/socratic/socratic.go` no `Logbook`.

Uma tag já preparada não é refeita. O MLflow guarda o histórico e as versões, e o dashboard continua mostrando as métricas offline contra a meta da proposta e as planilhas de rotulagem.

Testes: `cd src/mlflow && python3 -m unittest`.
