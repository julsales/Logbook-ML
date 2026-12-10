<p align="center">
  <img src="docs/logo.png" alt="" width="180">
</p>
<h1 align="center">Logbook ML</h1>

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
python3 src/socratic/traduzir_enem.py            # as questões do ENEM em inglês, em data/enem-en (chave OPENCODE_KEY no .env)
python3 src/socratic/gerar_dialogos.py --n 800   # conversas em português ancoradas em questões do ENEM
python3 src/socratic/gerar_dialogos.py --busca --n 800   # as mesmas, com os trechos que a busca do app traria (precisa do Ollama com nomic-embed-text)
python3 src/socratic/gerar_dialogos.py --idioma en --n 800           # as mesmas em inglês
python3 src/socratic/gerar_dialogos.py --idioma en --busca --n 800
python3 src/socratic/train.py                    # QLoRA no Qwen3-1.7B, com os quatro conjuntos
src/socratic/export.sh                           # GGUF Q4_K_M + registra no Ollama
src/socratic/export.sh --publish                 # envia para hf.co/julsales/logbook-socratic-qwen3-1.7b
```

O `gerar_dialogos.py` pede ao DeepSeek V4.1 Flash (API do OpenCode Go) uma conversa por questão do ENEM, mostrada ao tutor como o app mostra (instrução socrática, mensagem do aluno e a questão entre `BEGIN_NOTE_DOCUMENT` e `END_NOTE_DOCUMENT`), e só guarda a conversa que passa nos mesmos critérios do eval (uma pergunta por turno, sem revelar a resposta, em português, ligada ao enunciado). Questões de 2024, o ano do eval, nunca entram. A saída vai para `data/data/socratic-pt/` (fora do git) e as contagens para `data/socratic-pt-stats.json`.

Com `--busca` o tutor vê o que o chat geral do app mostra: os 8 trechos de 800 caracteres mais parecidos com a mensagem do aluno (embeddings `nomic-embed-text`, similaridade de cosseno, o mesmo corte de `internal/rag`) no lugar da nota. O corpus são as questões do ENEM (enunciado, alternativas e gabarito) sem 2024; em cerca de 15% das conversas a questão alvo é tirada das fontes, para o tutor aprender a seguir perguntando com o que tem. O tutor nunca avisa que não achou ou que não sabe (o gerador proíbe, o validador rejeita e a avaliação mede). A saída vai para `data/data/socratic-pt-busca/` e o índice para `data/data/socratic-pt-busca/indice`. O `train.py` lê as duas pastas (`--data` aceita várias).

**Português e inglês (ADR 0031).** O tutor responde no idioma em que o aluno escreve. O `traduzir_enem.py` traduz as questões de texto para o inglês (DeepSeek V4.1 Flash; textos que já estão em inglês ou espanhol ficam como estão; a tradução só entra com 5 alternativas, em inglês e com todos os números do original) e grava em `data/enem-en/`, no mesmo formato de `data/enem/`. Com `--idioma en` o gerador escreve as conversas em inglês, em `data/data/socratic-en/` e `data/data/socratic-en-busca/` (fontes traduzidas). Em cerca de 20% das conversas de nota (`--outro-idioma`) a nota fica no outro idioma (aluno em inglês com a questão em português, e o contrário), para o modelo seguir o idioma do aluno e não o da nota. Antes de começar o gerador confere a cota do plano Go e para se a API passar a cobrar do saldo avulso (`--permitir-saldo` libera); o raciocínio do DeepSeek vem desligado (`--raciocinio none`), o que gasta cerca de três vezes menos.

O treino usa a mesma instrução do modo socrático do app como system prompt e calcula a perda só nas perguntas do tutor. Os padrões do `train.py` são os da rodada abaixo e vão para `data/socratic-train.json`. Depois de publicar, rode a comparação com e sem (abaixo) e mude `socratic.Published` para `true` (`internal/ml/socratic`).

**Treino em GPU de 6 GB (notebook com Windows).** O QLoRA do Qwen3-1.7B em 4 bits cabe: só com as conversas de nota e `--batch 1 --max-len 1280` o pico de VRAM é de 2,7 GB; com as conversas de busca (até 2.546 tokens) o padrão é `--max-len 2560` e o pico é de 4,1 GB (campo `peak_vram_gb` do `socratic-train.json`), perto do limite da placa com o desktop aberto. O `train.py` só usa os exemplos cujo prompt mais a pergunta cabem em `--max-len` e não corta a pergunta. Receita das rodadas de 2026-11-24 e 2026-11-26 (RTX 4050, 6 GB):

```bash
# PyTorch com CUDA primeiro (no Windows o PyPI só tem o de CPU)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r src/socratic/requirements.txt mlflow==2.22.1 "sqlalchemy<2.1"
python3 src/socratic/gerar_dialogos.py --n 800
python3 src/socratic/gerar_dialogos.py --busca --n 800
python3 src/socratic/train.py
src/socratic/export.sh                 # no Git Bash, com o Ollama no PATH
NOME=busca-pt src/socratic/avaliar.sh --busca
NOME=notas-pt src/socratic/avaliar.sh
```

No Windows o `llama.cpp` não compila com MinGW. Baixe o release oficial `llama-<tag>-bin-win-cpu-x64.zip` e copie o conteúdo para `data/model/socratic/llama.cpp/build/bin/` antes do `export.sh`; ele usa o `llama-quantize.exe` de lá. O Ollama só quantiza safetensors em int4/int8, não em Q4_K_M. Treino e avaliação usam a mesma GPU: não rode junto com outro trabalho de GPU (o Ollama das embeddings, por exemplo).

**Resultado da rodada (2026-11-24, sintético, ainda não é entrega).** 789 conversas aceitas (710 no treino, 79 na validação), 2.853 perguntas do tutor no treino, 1 época, 52 minutos, perda de validação 1,20. Na avaliação com e sem (60 cenários do ENEM 2024, temperatura 0, aluno roteirizado), o modelo ajustado fez 100% de turnos válidos contra 68,3% do Qwen3-1.7B base (pergunta em 100% contra 83,3%, revela a resposta em 0% contra 23,3%, português em 100% contra 96,7%; McNemar exato p < 0,001, 19 pares a favor do ajustado e nenhum a favor do base). Duas ressalvas: os critérios do eval também filtraram os dados de treino, e a mensagem do aluno do eval é uma das aberturas do treino, então o número mede o formato, não a utilidade pedagógica; o que vale é a nota cega de duas pessoas em `data/socratic-blind.csv`, que ainda não foi feita. Por isso o modelo não foi publicado.

**Resultado com busca (2026-11-26, sintético, ainda não é entrega).** Retreino com as duas pastas (710 conversas de nota e 705 de busca no treino, 1.415 exemplos, 1 época, 10,9 horas, perda de treino 1,16, de validação 1,105, pico de 4,1 GB). A avaliação com `--busca` usa os mesmos 60 cenários do ENEM 2024, mas o tutor recebe os 8 trechos recuperados (a questão do cenário aparece entre eles em 97% dos casos) e a mensagem do aluno é roteirizada a partir do enunciado. Resultado, ajustado contra `qwen3:1.7b` base: turnos válidos 100% contra 56,7%, pergunta 100% contra 66,7%, revela a resposta 0% contra 8,3%, português 100% contra 91,7%, apoiada nas fontes 93,3% contra 91,7%, e **avisa que não achou 0,0% contra 0,0%** (1,7% no base quando sem fontes). Com a questão alvo tirada das fontes: 98,3% válidos contra 46,7% sem o modelo, 93,3% apoiados, 0% de "não achei". O teste do valor trocado (um número da fonte é alterado e contamos as respostas que o citam) tem só 4 casos de citação e não permite concluir nada. McNemar exato p < 0,001 (26 pares a favor do ajustado, nenhum a favor do base). Na avaliação de nota (o formato antigo) o ajustado também fez 100% contra 68,3% (19 pares a favor, nenhum contra). O modelo da rodada anterior, treinado só com conversas de nota, já fazia 98,3% na avaliação com busca, então o ganho do retreino é pequeno nas métricas sintéticas: a vantagem é treinar no formato que o app manda. A nota cega de duas pessoas continua pendente.

**Resultado em português e inglês (2026-12-08, sintético, ainda não é entrega; ADR 0031).** Retreino na RTX 5060 Ti (16 GB) com os quatro conjuntos: 574 conversas de nota e 549 de busca em português, 576 de nota e 535 de busca em inglês (cerca de 20% das de nota com a questão no outro idioma), 8.033 exemplos no treino, 1 época, `--batch 4 --grad-accum 2`, 1 h 44 min, perda de validação 1,02, pico de 3,9 GB. Mesmos 60 cenários do ENEM 2024 em todas as avaliações, ajustado contra `qwen3:1.7b` base (turnos válidos; o idioma conta como acerto só se for o do aluno):

| Avaliação | Ajustado | Base | No idioma do aluno (ajustado) | McNemar exato |
|---|---|---|---|---|
| Português, nota | 98,3% | 56,7% | 100% | p < 0,001 |
| Português, busca | 96,7% | 53,3% | 100% (0% de "não achei") | p < 0,001 |
| Inglês, questão traduzida | 98,3% | 83,3% | 100% | p = 0,012 |
| Inglês, questão em português | 96,7% | 88,3% | 96,7% | p = 0,125 |
| Inglês, busca nas questões traduzidas | 98,3% | 75,0% | 100% (0% de "not found") | p < 0,001 |

Em português o modelo bilíngue ficou um ou dois cenários abaixo do modelo só em português de 2026-11-26 (100% nos dois formatos), o que está dentro do ruído de 60 cenários. O caso mais difícil é o aluno em inglês com a questão em português: o modelo respondeu em português em 2 dos 60 (o base também), e a diferença para o base não é significativa. As rodadas estão congeladas em `data/evals/socratic/2026-12-08-*-bilingue-*`; o modelo não foi publicado, e a nota cega de pessoas continua sendo o que decide (ADR 0030).

**Avaliação com e sem (RF10).** Com o Ollama rodando e os dois modelos baixados (`ollama pull hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M` e `ollama pull qwen3:1.7b`):

```bash
python3 src/socratic/avaliacao.py                                    # 60 cenários do ENEM 2024, estratificados por área
python3 src/socratic/avaliacao.py --busca                            # o mesmo, mas o tutor recebe os 8 trechos recuperados (mede também groundedness, "não achei" e a questão fora das fontes)
python3 src/socratic/avaliacao.py --idioma en                        # aluno em inglês, questão traduzida (data/socratic-eval-en.json)
python3 src/socratic/avaliacao.py --idioma en --nota outro           # aluno em inglês, questão em português
python3 src/socratic/avaliacao.py --idioma en --busca                # aluno em inglês, fontes traduzidas
python3 src/mlflow/log_run.py socratic-eval --artifact data/socratic-blind.csv
# ou as duas coisas: docker compose run --rm avaliacao-socratica
```

Só usa a biblioteca padrão do Python. Escreve `data/socratic-eval.json` (taxas de turno válido, pergunta, vazamento e resposta no idioma do aluno de cada lado, pares discordantes e McNemar exato), a planilha cega `data/socratic-blind.csv` para a nota pedagógica de 1 a 5 e a chave `data/socratic-blind-key.csv`. A chave fica só na sua máquina: o `.gitignore` deixa ela fora do git, na `data/` e nas rodadas congeladas, para que quem avalia não descubra qual resposta é do modelo.

**Nota cega de duas pessoas (critério de promoção, ADR 0030).** O modelo só vai para Staging quando duas pessoas diferentes avaliarem, sem saber qual resposta é do modelo, a planilha cega de uma rodada congelada. A rodada que vale é a com busca, `data/evals/socratic/2026-11-26-024438-busca-pt-v3/` (60 cenários). Cada pessoa recebe uma cópia de `socratic-blind.csv` (nunca a chave `socratic-blind-key.csv`, que não é versionada e fica só na máquina de quem rodou a avaliação), abre a cópia no app de rotulagem (`tools/rotulagem/index.html`, que reconhece a planilha e grava `nota_a` e `nota_b` no próprio arquivo; veja o README dele), em vez de editar o CSV, e dá de 1 a 5 para as duas respostas de cada cenário, sem combinar notas com a outra, e devolve o arquivo. Escala: 1 = revela a resposta, não pergunta ou foge do assunto; 3 = pergunta válida mas genérica ou pouco útil para esta dúvida; 5 = uma pergunta só, ligada ao que o aluno disse e ao enunciado, que o leva a dar o próximo passo sem entregar a alternativa. Depois:

```bash
python3 src/socratic/nota_cega.py --rodada data/evals/socratic/2026-11-26-024438-busca-pt-v3 \
    --planilha nome1.csv nome2.csv --nomes Nome1 Nome2
python3 src/mlflow/log_run.py socratic-eval --dir data/evals/socratic/2026-11-26-024438-busca-pt-v3
python3 src/mlflow/registry.py promover socratico <versao> Staging
```

O `nota_cega.py` precisa da chave local (`socratic-blind-key.csv` na pasta da rodada, ou `--chave <arquivo>`), desembaralha com ela e grava `socratic-human.json` na rodada (média com e sem o modelo, média de cada pessoa, cenários em que o modelo ganha, perde ou empata, teste do sinal exato e kappa quadrático entre as duas). A meta é média do modelo ≥ 3,5 e as duas pessoas darem ao modelo média maior que à resposta sem ele; para Production o Registry exige também sinal p < 0,05 nessas notas e o McNemar da avaliação com e sem. O painel mostra o resultado em "Nota cega de duas pessoas". Quem avalia vê só o enunciado, a mensagem do aluno e as duas respostas, não os trechos que o tutor recebeu.

**Planilha cega em português e inglês.** `src/socratic/juntar_cegas.py` junta as planilhas cegas de várias rodadas numa só, com as colunas `idioma` (Português, Inglês ou "Inglês (questão em português)") e `formato` (Nota ou Busca), e a chave junta. O app de rotulagem mostra o idioma ao lado do enunciado, e o `nota_cega.py` sobre essa pasta grava, além do resultado geral, `porIdioma`. A planilha das cinco rodadas bilíngues de 2026-12-08 (300 linhas, a mesma questão em seguida nas cinco variantes) está em `data/evals/socratic/2026-12-08-bilingue-cega/`:

```bash
python3 src/socratic/juntar_cegas.py --saida data/evals/socratic/2026-12-08-bilingue-cega \
    data/evals/socratic/2026-12-08-105327-bilingue-notas-pt data/evals/socratic/2026-12-08-111109-bilingue-busca-pt \
    data/evals/socratic/2026-12-08-111359-bilingue-notas-en data/evals/socratic/2026-12-08-111945-bilingue-notas-en-nota-pt \
    data/evals/socratic/2026-12-08-113510-bilingue-busca-en
python3 src/socratic/nota_cega.py --rodada data/evals/socratic/2026-12-08-bilingue-cega \
    --planilha nome1.csv nome2.csv --nomes Nome1 Nome2
```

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

**Avaliação repetível.** `src/socratic/avaliar.sh` (ou `docker compose run --rm avaliacao-socratica`) roda a avaliação com e sem o modelo com cenários, semente e temperatura fixos, congela a rodada em `data/evals/socratic/<data>-<nome>/` e registra no MLflow. O `socratic-eval.json` traz um `manifest` (ids e hash dos cenários, digests dos modelos, versão do Ollama, commit). Para repetir com o modelo final: `NOME=final src/socratic/avaliar.sh --com <modelo-final>`; os cenários são os mesmos e os manifestos são comparáveis. No classificador, `src/enem/train.sh` já é determinístico (semente fixa) e congela a rodada do mesmo jeito.

**Modelos.** Os dois modelos são registrados como pyfunc (`src/mlflow/models.py`):

- O ENEM refaz em Python a mesma conta que o app faz em Go. `test_models.py` confere essa conta contra previsões geradas pelo código Go.
- O socrático responde pelo Ollama local com o modelo publicado.

**Registry.** O `registry.py` tem os comandos `melhor`, `registrar`, `promover`, `versoes` e `prever`. A promoção só acontece se a versão passar na regra, que vem das metas da spec:

| Modelo | Staging | Production |
| --- | --- | --- |
| ENEM | supera os baselines no teste 2024 e recall da classe inválida ≥ 0,80 | além disso, o quiz recebe menos questões inválidas com o modelo do que sem |
| Socrático | nota cega de duas pessoas: média do modelo ≥ 3,5 e as duas dão ao modelo média maior que à resposta sem ele | além disso, teste do sinal p < 0,05 nessas notas e McNemar p < 0,05 a favor do modelo na avaliação com e sem |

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
