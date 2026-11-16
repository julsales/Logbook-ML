# Logbook ML

Trilha de Machine Learning do [Logbook](https://github.com/Logbook-Team/Logbook): o treino dos dois modelos preditivos que o app baixa, os dados, as avaliações com e sem cada modelo, o MLflow e o dashboard das métricas. O app e o código que roda dentro dele ficam no Logbook; tudo o que serve para treinar, avaliar e mostrar resultados fica aqui.

Os dois modelos são o **modelo ENEM** (classificador `questao_valida`, que tira do quiz as questões derivadas inválidas) e o **modelo socrático** (Qwen3-1.7B ajustado com QLoRA). Os arquivos treinados não entram no git: são publicados no Hugging Face e o app baixa de lá.

## Rodar com Docker (um comando)

```bash
git clone --recurse-submodules https://github.com/Logbook-Team/logbook-ml.git
cd logbook-ml
docker compose up --build
```

- MLflow em http://127.0.0.1:5000 (banco e artefatos em `mlruns/`)
- Dashboard em http://127.0.0.1:8501 (lê `data/`)

Treino e testes, também em Docker:

```bash
docker compose run --rm treino      # treina o modelo ENEM: sobe o Ollama, baixa o nomic-embed-text,
                                    # gera os atributos, treina, avalia e registra no MLflow
docker compose run --rm testes      # testes Python e o notebook do Model Registry
docker compose --profile gpu run --rm treino-socratico   # modelo socrático (GPU NVIDIA + NVIDIA Container Toolkit)
```

O treino do ENEM precisa de `data/labelled.jsonl` (a rotulagem dos dois anotadores) e `data/base-questions.jsonl`; sem eles ele para com uma mensagem dizendo o que falta. Os testes do código Go rodam no build da imagem. O Ollama do compose guarda os modelos em `data/model/ollama` (os mesmos do `install.sh`) e não publica a porta, então não briga com um Ollama que já rode na máquina. Os contêineres rodam com o usuário 1000; se o seu id for outro, use `UID=$(id -u) GID=$(id -g) docker compose ...`.

## Como o código está dividido

A regra é: **Go em tudo, Python só onde Go não dá.**

| Parte | Linguagem | Onde | Por quê |
| --- | --- | --- | --- |
| Código de ML que o app também usa: questões derivadas, base do ENEM com busca por embeddings, classificador `questao_valida` e seus atributos, empacotamento do modelo ENEM, rotulagem e kappa, modo socrático, avaliação do RAG | Go | `src/ml/` (módulo `github.com/Logbook-Team/logbook-ml`) | O app importa estes pacotes, e o treino usa os mesmos. Assim os atributos do classificador são calculados pelo mesmo código no treino e no app. |
| Linha de comando dos passos offline (gerar, rotular, treinar, avaliar com e sem cada modelo, RAG, benchmark) | Go | `src/logbook-ml/` | Usa `src/ml/` e, para avaliar o próprio app (RAG, chat, workspace), alguns pacotes do Logbook. |
| Treino do modelo socrático | Python | `src/socratic/` | É um ajuste fino (QLoRA) de um modelo de linguagem, e as ferramentas para isso (PyTorch, Transformers, PEFT) só existem em Python. |
| Registro, versões e deploy dos modelos (MLflow) | Python | `src/mlflow/`, `notebooks/` | O MLflow é em Python; ele lê os relatórios JSON que os comandos já escrevem. |
| Dashboard das métricas | Python | `app/` | Gráficos e planilhas com Streamlit e Plotly. |
| Telas e serviços do app que usam os modelos (modo ENEM, estatísticas, download dos modelos) | Go + TypeScript | no Logbook | É o app: ele importa `src/ml/` daqui. |

**O módulo Go.** `src/ml/` não depende do Logbook: o banco do workspace entra como uma função que devolve o `*sql.DB` (as tabelas estão em `src/ml/enem/schema.sql`, iguais às da migração do app) e a instrução do modo socrático entra como texto. `go test ./...` na raiz testa tudo.

**Por que o Logbook ainda é um submódulo.** Só a linha de comando precisa dele: ela avalia partes do próprio app (o RAG das notas, o chat, o workspace), que ficam em pacotes `internal/` do Logbook, e o Go só deixa importar `internal/` de dentro do módulo do app. O build monta uma pasta com o `go.mod` e o `internal/` do app (submódulo `logbook/`, fixado num commit), `src/logbook-ml/` em `cmd/logbook-ml/` e um `replace` apontando o módulo de ML para a cópia local. O `src/Dockerfile` e o `src/logbook-ml/build.sh` fazem a mesma montagem. Para usar uma versão nova do app: `git -C logbook fetch && git -C logbook checkout <commit>` e commit do submódulo.

A estrutura segue a sugerida pela disciplina ([`docs/requisitos.md`](docs/requisitos.md)):

```
logbook-ml/
├── data/          # dados e resultados: dataset do ENEM, planilhas de rotulagem, dataset rotulado, relatórios, rodadas congeladas
├── notebooks/     # EDA e o notebook do Model Registry
├── src/           # ml/ (módulo Go que o app importa), logbook-ml/ (CLI), enem/, socratic/, mlflow/, Dockerfile
├── dags/          # DAGs do Apache Airflow (a criar)
├── api/           # API de inferência (a criar)
├── app/           # dashboard Streamlit, com Dockerfile
├── mlruns/        # banco e artefatos do MLflow (fora do git)
├── reports/       # relatório em PDF no template SBC
├── docs/          # documentação da trilha, proposta da SR1 e requisitos
├── logbook/       # submódulo: o app (Logbook), fixado num commit
├── go.mod         # módulo Go github.com/Logbook-Team/logbook-ml (pacotes em src/ml/)
├── docker-compose.yml
├── requirements.txt
├── install.sh e serve.sh   # preparam a máquina sem Docker
└── README.md
```

- [`docs/requisitos.md`](docs/requisitos.md): os requisitos do grupo e os da disciplina, as decisões sobre as diferenças e o que já atende e o que falta.
- [`docs/`](docs/README.md): a proposta revisada da SR1 ([`Logbook_Revisao_SR1.pdf`](docs/Logbook_Revisao_SR1.pdf)), o guia de cada passo ([`docs/README.md`](docs/README.md)), o plano ([`docs/plan.md`](docs/plan.md)), o RAG ([`docs/rag/`](docs/rag/README.md)), o ensaio da SR2 e as decisões.
- [`app/`](app/README.md): o dashboard das métricas. [`data/`](data/README.md): os dados e resultados.

O contrato das métricas, que o código do app segue, fica no Logbook: [`specs/features/ml-track.md`](https://github.com/Logbook-Team/Logbook/blob/main/specs/features/ml-track.md).

## Sem Docker

Precisa de Go (versão do `logbook/go.mod`) e Python 3.11+.

```bash
go test ./...                  # testes do módulo de ML (src/ml/)
src/logbook-ml/build.sh        # compila bin/logbook-ml (bin/logbook-ml sem argumentos lista os comandos)
src/logbook-ml/build.sh test   # testes da linha de comando
src/testes.sh                  # testes Python e notebook (com src/mlflow/setup.sh antes)
```

**Vindo da pasta `ml/` do Logbook?** Até 2026-11-16 esta trilha ficava em `ml/` no Logbook. O que estava no git já está aqui. Para trazer o que ficou só na sua máquina (workspace, downloads, modelos, pacotes do RAG e o banco do MLflow): `python3 src/mlflow/migrar_do_logbook.py --logbook ~/Github/Logbook`. O script copia (não apaga nada do Logbook), não sobrescreve arquivos daqui e corrige no banco do MLflow os caminhos dos artefatos. O `ml/.env` (chave da OpenRouter) copie à mão para `.env` aqui.

## Preparar a máquina

```bash
install.sh     # instala o Ollama, baixa os modelos para data/model/ e o dataset do ENEM para data/enem
serve.sh       # sobe o Ollama na porta padrão usando data/model/ollama (deixe rodando)
```

O `install.sh` pode rodar de novo: o que já foi baixado é pulado. Ele baixa `qwen3:4b`, `qwen3:1.7b` e `nomic-embed-text` (troque com `MODELS="..." install.sh`) e, quando publicados, os modelos ENEM e socrático. Se a máquina já tiver os modelos na pasta padrão do Ollama, copia em vez de baixar de novo. Os comandos sempre usam o Ollama em `127.0.0.1:11434`: use o `serve.sh` ou o Ollama do sistema, não os dois (para usar o `serve.sh`, pare antes o serviço com `sudo systemctl stop ollama`). Com o dataset em `data/enem` (o caminho padrão), a importação do RF01 é só `bin/logbook-ml enem-import`.

## Treinar

### Modelo ENEM (Go)

Com `labelled.jsonl` e `base-questions.jsonl` em `data/` (o dataset `data/enem/` já vem no git):

```bash
docker compose run --rm treino   # ou, com o Ollama rodando (serve.sh): src/enem/train.sh
```

Gera os atributos, treina (CV agrupada no desenvolvimento, teste único em 2024), empacota `data/enem-model.json.gz`, roda a avaliação com e sem o modelo e congela os resultados em `data/evals/enem/<data>-train/`. Para publicar, siga "Publishing the predictive models" em `docs/README.md`.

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

O treino usa a mesma instrução do modo socrático do app como system prompt e calcula a perda só nas perguntas do tutor. Os hiperparâmetros padrão estão em `train.py` e vão para `data/socratic-train.json`. Depois de publicar, rode `bin/logbook-ml socratic-eval` para a comparação com e sem, e mude `socratic.Published` para `true`. A proposta fala em 4.214 conversas "após os filtros" sem dizer quais; os filtros usados estão em `socratic_data.py` e a contagem real sai em `data/socratic-data-stats.json`.

Testes: `cd src/socratic && python3 -m unittest`.

## Dashboard

```bash
docker compose up --build dashboard    # http://127.0.0.1:8501
```

Mostra em gráficos e planilhas as métricas offline prometidas em `specs/features/ml-track.md` (geração, rotulagem, classificador, modelos ENEM e socrático, RAG e desempenho), com a meta e a situação. As métricas de uso real do aluno (FSRS, retenção e acerto no quiz por área, RF12) saem do próprio app e não aparecem aqui. Enquanto não houver resultados, dá para ver o formato com dados fictícios, sempre marcados como EXEMPLO. Detalhes em [`app/README.md`](app/README.md).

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

- `src/enem/train.sh` registra os relatórios e o modelo.
- O `train.py` do socrático registra as curvas de perda, o adaptador e o modelo.

As avaliações são registradas com `python3 src/mlflow/log_run.py <tipo>`. Os tipos são `derive`, `labels`, `enem-eval`, `socratic-eval`, `rag` e `bench`. Em cada rodada, números viram métricas, textos viram parâmetros e o JSON vai como artefato. A rodada leva também o commit deste repositório, o do Logbook (submódulo) e a marca de dado real ou sintético.

**Modelos.** Os dois modelos são registrados como pyfunc (`src/mlflow/models.py`):

- O ENEM refaz em Python a mesma conta do classificador do app. `test_models.py` confere essa conta contra previsões geradas pelo código Go.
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

**Notebook.** [`notebooks/registro-de-modelos.ipynb`](notebooks/registro-de-modelos.ipynb) segue as questões Q1 a Q8 da atividade. Enquanto não há treino real, ele roda em modo EXEMPLO, com um banco separado e dados fictícios. O CI (`.github/workflows/ci.yml`) executa o notebook e os testes Python.

**Do Registry para a release.** O app baixa os modelos do Hugging Face, sempre fixado numa tag (`v1`, `v2`, ...). O que vira release é sempre a versão em Production:

```bash
python3 src/mlflow/registry.py release enem
```

O comando pega o modelo da versão em Production e grava `data/releases/enem-<tag>/release.json`, que é versionado no git. O arquivo junta a tag, o sha256, a versão do Registry, a rodada do MLflow e o commit do Logbook. O comando também marca a versão no Registry com a tag. Ele **não envia nada**: só imprime os comandos `huggingface-cli upload` e `huggingface-cli tag`, para você rodar com a sua conta, e a linha a mudar em `src/ml/enemmodel/enemmodel.go`, onde ficam `HFRevision` e o sha256. Uma tag já preparada não é refeita. Para o socrático, o mesmo comando registra a versão e indica o `export.sh --publish`. O MLflow guarda o histórico e as versões. O dashboard continua mostrando as métricas offline contra a meta da proposta e as planilhas de rotulagem.

Testes: `cd src/mlflow && python3 -m unittest`.
