# Logbook ML: treino, dados e avaliações

Repositório da trilha de ML do [Logbook](https://github.com/julsales/Logbook). Daqui se treinam os dois modelos preditivos (o modelo ENEM e o modelo socrático), e aqui ficam os dados, as planilhas de rotulagem, os resultados das avaliações e o dashboard com as métricas prometidas.

## Por que está organizado assim

- **O app e o que roda dentro dele ficam no Logbook (Go).** O classificador ENEM é usado pelo app para filtrar questões, e o app calcula os atributos de cada questão com o mesmo código Go que o treino usa. Se o treino fosse reescrito em Python, existiriam duas versões desse cálculo, e qualquer diferença faria o modelo errar no app. Por isso o treino do ENEM continua sendo o comando `logbook-ml` do Logbook, e este repositório só o chama (`training/enem/train.sh`).
- **O modelo socrático é treinado aqui (Python).** Ele é um ajuste fino (QLoRA) de um modelo de linguagem, e as ferramentas para isso só existem em Python. O app só baixa o modelo pronto pelo Ollama, então o treino não compartilha nada com o código do app (`training/socratic/`).
- **Dados, resultados e dashboard ficam aqui.** São arquivos grandes ou gerados que não fazem parte do app e precisam de versão própria para a entrega ser reproduzível.
- **Os modelos prontos são publicados fora do git:** o modelo ENEM como release do Logbook e o socrático no Hugging Face, de onde o app baixa.

Em uma frase: o que o app executa fica no Logbook; o que só serve para treinar, avaliar e mostrar resultados fica aqui.

| Etapa | Linguagem | Onde está o código | Como rodar daqui |
| --- | --- | --- | --- |
| Questões derivadas, rotulagem, kappa | Go | Logbook, `cmd/logbook-ml` | `go run ./cmd/logbook-ml ...` no Logbook |
| Treino do classificador ENEM e avaliação com e sem | Go | Logbook, `cmd/logbook-ml` | `training/enem/train.sh` |
| Treino do modelo socrático | Python | aqui, `training/socratic/` | `training/socratic/*.py` e `export.sh` |
| Avaliação socrática com e sem | Go | Logbook, `cmd/logbook-ml socratic-eval` | `go run ./cmd/logbook-ml socratic-eval` |
| Dashboard das métricas | Python | aqui, `dashboard/` | `docker compose up` em `dashboard/` |

O contrato das métricas (`specs/features/ml-track.md`) e a proposta (`docs/proposal/`) continuam no Logbook, porque o app é implementado contra eles. A documentação técnica da trilha de ML fica aqui em `docs/`: o guia de cada comando (`docs/README.md`), o plano (`docs/plan.md`), o RAG (`docs/rag/`), o ensaio da SR2 e as decisões (`docs/memory.md`).

## Como usar

Clone este repositório **dentro do Logbook, na pasta `ml-experiments/`**. Essa pasta já está no `.gitignore` do Logbook e é o caminho padrão de todos os comandos do `logbook-ml`, então nada precisa de flag extra:

```bash
cd Logbook
git clone https://github.com/julsales/logbook-ml.git ml-experiments
go run ./cmd/logbook-ml            # lista os comandos
```

### Instalação

```bash
cd ml-experiments
./install.sh     # instala o Ollama, baixa os modelos para model/ e o dataset do ENEM para data/
./serve.sh       # sobe o Ollama na porta padrão usando model/ollama (deixe rodando)
```

O `install.sh` pode rodar de novo sem problema: o que já foi baixado é pulado. Ele instala o Ollama se faltar, baixa `qwen3:4b`, `qwen3:1.7b` e `nomic-embed-text` para `model/ollama` (e não para a pasta padrão do Ollama), e baixa os modelos preditivos ENEM e socrático para `model/` quando estiverem publicados. Se a máquina já tiver esses modelos na pasta padrão do Ollama, ele copia em vez de baixar de novo. Para trocar a lista de modelos: `MODELS="qwen3:1.7b nomic-embed-text" ./install.sh`.

Os comandos do `logbook-ml` sempre usam o Ollama em `127.0.0.1:11434`. O `serve.sh` sobe esse Ollama com os modelos de `model/ollama`; se o serviço do Ollama do sistema já estiver nessa porta, pare-o antes (`sudo systemctl stop ollama`) ou simplesmente use o do sistema com os modelos baixados lá.

O dataset fica em `data/enem`, então a importação do RF01 é `go run ./cmd/logbook-ml enem-import -dir ml-experiments/data/enem`.

### Depois de cada passo

Depois de rodar um passo, faça commit do que ele gerou aqui dentro (`cd ml-experiments && git add ... && git commit`). Anote no commit o hash do Logbook usado, para que o resultado seja reproduzível.

## Estrutura

Os arquivos da raiz têm os nomes que os comandos já escrevem por padrão.

| Caminho | Gerado por | O que é |
| --- | --- | --- |
| `base-questions.jsonl` | `derive-sample` | Questões base do ENEM sorteadas (100 de 2022–2023, 48 de 2024) |
| `derived.jsonl` | `derive-generate` | Três questões derivadas por questão base e por modelo (sintéticas) |
| `labeling/items.jsonl` | `label-export` | Chave das planilhas cegas (liga cada linha ao item original) |
| `labeling/sheet-<anotador>.csv` | `label-export`, preenchidas à mão | Planilhas dos anotadores, com os quatro critérios 0/1 |
| `labeling/disagreements.csv` | `label-merge` | Discordâncias para adjudicar |
| `labelled.jsonl` | `label-merge` | Dataset final rotulado (`questao_valida`) |
| `features.jsonl` | `classify-features` | Oito atributos por questão rotulada |
| `validity-report.json`, `validity-model.json` | `classify-train` | Relatório do classificador e modelo exportado |
| `enem-eval.json` | `enem-eval` | Avaliação com e sem o modelo ENEM |
| `socratic-eval.json`, `socratic-blind*.csv` | `socratic-eval` | Avaliação com e sem o modelo socrático |
| `rag-report*.json` | `rag-score` | Relatório agregado do RAG (RF08) |
| `bench.json` | `bench` | Benchmark na máquina mínima |
| `plan-b/` | `planb-pack` | Notas do plano B da demo |
| `evals/` | à mão | Resultados congelados de cada rodada, lidos pelo dashboard |
| `data/`, `model/` | `install.sh` | Dataset do ENEM e modelos baixados (fora do git) |
| `dashboard/` | — | Dashboard das métricas (Python, Docker) |
| `training/enem/` | — | Treino do classificador e do modelo ENEM (chama o Logbook) |
| `training/socratic/` | — | Treino do modelo socrático (Python, QLoRA) |
| `docs/` | — | Documentação técnica da trilha de ML (movida do Logbook) |
| `rag/*.template.jsonl` | à mão | Consultas candidatas do RAG, padrão do `rag-eval` |
| `labeling/socratic-plausibility.csv` | `prepare.py`, preenchida à mão | Checagem de plausibilidade de 100 perguntas do SocraticChat |
| `socratic-plausibility.json` | `plausibility.py` | Resultado da plausibilidade (meta ≥ 60%) |
| `socratic-data-stats.json`, `socratic-train.json` | `prepare.py`, `train.py` | Contagens do dataset e métricas do treino socrático |
| `derive-report.json`, `label-agreement.json` | `derive-report -json`, `label-agreement -json` | Relatórios de geração e de concordância salvos para o dashboard |

### `evals/`

Os comandos sobrescrevem os relatórios da raiz a cada execução. Quando uma rodada vale para a entrega, copie os relatórios para `evals/<modelo>/<AAAA-MM-DD>-<nome>/` com um `NOTES.md` curto dizendo o hash do Logbook, os modelos e as flags usadas. Subpastas: `enem/`, `socratic/`, `rag/`, `bench/`.

Toda avaliação compara **com e sem** o modelo auxiliar correspondente (modelo ENEM e modelo socrático).

## Dashboard

```bash
cd dashboard
docker compose up --build        # abre em http://localhost:8501
```

Mostra, em gráficos por área e em planilhas, cada métrica prometida em `specs/features/ml-track.md`, com a meta e a situação (atingiu, não atingiu, informativo ou sem dados). Enquanto não houver resultados, dá para ver o formato com os dados fictícios de `dashboard/sample/`, sempre marcados como EXEMPLO. Ele lê os relatórios da raiz (última execução) ou de uma rodada congelada em `evals/`. Métrica sem relatório aparece como "sem dados". Dois comandos só imprimem o resultado, então salve com `-json`:

```bash
go run ./cmd/logbook-ml derive-report -json > ml-experiments/derive-report.json
go run ./cmd/logbook-ml label-agreement -json -a ... -b ... > ml-experiments/label-agreement.json
```

Testes: `cd dashboard && python3 -m unittest`.

## Treino

### Modelo ENEM

Com o Ollama rodando e `labelled.jsonl`, `base-questions.jsonl` e `data/enem` prontos:

```bash
training/enem/train.sh     # LOGBOOK_DIR=... se o Logbook não for a pasta acima deste repo
```

Gera atributos, treina (CV agrupada em 2022–2023, teste único em 2024), empacota `model/enem-model.json.gz`, roda a avaliação com e sem o modelo e congela os resultados em `evals/enem/<data>-train/`. Para publicar, siga "Publishing the predictive models" em `docs/README.md`.

### Modelo socrático

Precisa de GPU NVIDIA. Instale as dependências com `pip install -r training/socratic/requirements.txt`.

```bash
python3 training/socratic/prepare.py        # baixa o facat/Socratic, inverte papéis, filtra, split 90/5/5
# preencha a coluna "plausivel" (1/0) de labeling/socratic-plausibility.csv
python3 training/socratic/plausibility.py   # meta ≥ 60%; o treino não roda sem isso
python3 training/socratic/train.py          # QLoRA no Qwen3-1.7B → model/socratic/adapter
training/socratic/export.sh                 # GGUF Q4_K_M + registra no Ollama
training/socratic/export.sh --publish       # envia para hf.co/julsales/logbook-socratic-qwen3-1.7b
```

O treino usa a mesma instrução do modo socrático do app como system prompt e calcula a perda só nas perguntas do tutor. Os hiperparâmetros têm valores padrão em `train.py` e vão para `socratic-train.json`. Depois de publicar, rode `socratic-eval` no Logbook para a comparação com e sem, e mude `socratic.Published` para `true` no Logbook. Testes do preparo: `cd training/socratic && python3 -m unittest`.

## O que não entra no git

Veja o `.gitignore`. Em resumo:

- `workspace.sqlite3` e `files/`: workspace de experimento, local e recriável.
- `data/` e `model/`: downloads do `install.sh` (dataset do ENEM, modelos do Ollama e modelos preditivos). Os modelos são publicados como release; aqui só ficam baixados.
- `rag-eval/`, `rag-annotation/`, `rag-run-*/`: os pacotes de evidência do RAG carregam trechos de notas reais e, pela spec do RAG, ficam só na máquina local. Só o relatório agregado entra.

## Avisos

- Todo conteúdo gerado por LLM aqui é **sintético**, mesmo quando os rótulos são humanos.
- Os anotadores não devem abrir `labeling/items.jsonl` nem `socratic-blind-key.csv` antes de terminar as planilhas, porque eles desfazem o cegamento.
