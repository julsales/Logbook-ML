# Logbook ML — dados, rotulagem e avaliações

Repositório de dados da trilha de ML do [Logbook](https://github.com/julsales/Logbook). Aqui ficam as questões derivadas, as planilhas de rotulagem dos anotadores, o dataset rotulado, os relatórios de avaliação e o dashboard com os resultados.

O código que conversa com o app não fica aqui. As ferramentas (`cmd/logbook-ml`, `internal/ml/`), incluindo o treino do classificador ENEM e os comandos de avaliação, usam os mesmos pacotes do app e continuam no Logbook, para que o treino e o app calculem os atributos do mesmo jeito. Aqui fica só o código que não depende do app, como o treinamento do modelo socrático (`training/socratic/`). O contrato (`specs/features/ml-track.md`) e o guia de execução (`docs/ml/README.md`) continuam no Logbook. Os modelos treinados (modelo ENEM e modelo socrático) são publicados como arquivo de release do Logbook, não como arquivo neste repositório.

## Como usar

Clone este repositório **dentro do Logbook, na pasta `ml-experiments/`**. Essa pasta já está no `.gitignore` do Logbook e é o caminho padrão de todos os comandos do `logbook-ml`, então nada precisa de flag extra:

```bash
cd Logbook
git clone https://github.com/julsales/logbook-ml.git ml-experiments
go run ./cmd/logbook-ml            # lista os comandos
```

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
| `dashboard/` | — | Dashboard dos resultados (em definição) |
| `training/socratic/` | — | Pipeline de treino do modelo socrático (RF09) |

### `evals/`

Os comandos sobrescrevem os relatórios da raiz a cada execução. Quando uma rodada vale para a entrega, copie os relatórios para `evals/<modelo>/<AAAA-MM-DD>-<nome>/` com um `NOTES.md` curto dizendo o hash do Logbook, os modelos e as flags usadas. Subpastas: `enem/`, `socratic/`, `rag/`, `bench/`.

Toda avaliação compara **com e sem** o modelo auxiliar correspondente (modelo ENEM e modelo socrático).

## O que não entra no git

Veja o `.gitignore`. Em resumo:

- `workspace.sqlite3` e `files/`: workspace de experimento, local e recriável.
- `enem/`: dataset bruto do ENEM, baixado de novo com `scripts/fetch-enem-dataset.py`.
- `enem-model.json.gz` e pesos do modelo socrático: vão como release.
- `rag-eval/`, `rag-annotation/`, `rag-run-*/`: os pacotes de evidência do RAG carregam trechos de notas reais e, pela spec do RAG, ficam só na máquina local. Só o relatório agregado entra.

## Avisos

- Todo conteúdo gerado por LLM aqui é **sintético**, mesmo quando os rótulos são humanos.
- Os anotadores não devem abrir `labeling/items.jsonl` nem `socratic-blind-key.csv` antes de terminar as planilhas, porque eles desfazem o cegamento.
