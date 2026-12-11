Traz para este repositório o **treino** da trilha de ML do Logbook. O código que o app roda continua no Logbook, em Go: ver Logbook-Team/Logbook#163, que deve ser mergeado depois deste.

## O que entra

- Os dados e o treino de `ml/` do Logbook na estrutura sugerida pela disciplina (`data/`, `notebooks/`, `src/`, `dags/`, `api/`, `app/`, `mlruns/`, `reports/`, `docs/`), incluindo o que estava em PRs abertos no Logbook:
  - #157 (requisitos da disciplina) e #158 (estrutura de pastas);
  - #161 (dataset do ENEM mesclado 2009–2025, com área; 2024 continua o teste);
  - #162 (primeiro lote de questões irmãs: `data/labeling/lote-14b`, `lote-4b` e `data/evals/derived/2026-11-11-irmas`).
- O contrato (`docs/specs/ml-track.md`), as entradas de changelog da trilha e as decisões de ML do `CONTEXT.md` do Logbook (`docs/decisoes.md`).
- O conteúdo antigo deste repositório sai: ele já tinha sido superado pela pasta `ml/` do Logbook.

## Treino do classificador em Python

`src/enem/treino.py` (scikit-learn) substitui o treino em Go:

- Compara dois baselines (classe majoritária e regra de similaridade) com Regressão Logística, KNN, Árvore de Decisão e **Random Forest** (novo).
- Validação:
  - holdout: 2024 como teste único;
  - k-fold agrupado (5 folds) com busca em grade no desenvolvimento;
  - leave-one-group-out do modelo escolhido.
- Lê só `data/features.jsonl` e não precisa do Logbook nem do Ollama.
- Grava `validity-report.json`, `enem-eval.json` (com e sem o modelo) e o modelo escolhido em `validity-model.json`, no formato JSON que o app lê (`src/enem/exportar.py`).
- `src/enem/paridade.py` gera o arquivo com que o Logbook confere que a inferência em Go dá o mesmo P(inválida) que o scikit-learn.

## Docker

```bash
git clone https://github.com/Logbook-Team/Logbook-ML.git
docker compose up --build                  # MLflow em :5000 e dashboard em :8501
docker compose run --rm treino             # treino do modelo ENEM a partir de data/features.jsonl
docker compose run --rm testes             # testes Python e notebook do Model Registry
docker compose --profile gpu run --rm treino-socratico   # modelo socrático, GPU NVIDIA
```

O repositório é montado no mesmo caminho absoluto dentro dos contêineres, para que os caminhos de artefato gravados no banco do MLflow valham dentro e fora do Docker. Os contêineres rodam com o usuário 1000, para os arquivos em `data/` e `mlruns/` não ficarem do root.

## O que vem do Logbook

Os passos que usam o código do app rodam no Logbook (`go run ./cmd/logbook-ml ...`) e gravam em `data/` daqui:

- a geração de questões, as planilhas de rotulagem e os atributos;
- as avaliações do RAG, do chat e do modo socrático;
- o desempenho local.

Este repositório só importa esses arquivos para o treino, o MLflow, o dashboard e o relatório. O modelo que o aluno baixa é montado no Logbook (`enem-model-pack`) a partir do `validity-model.json`. O `registry.py release enem` copia o classificador da versão em Production e imprime os comandos para empacotar e publicar.

## Outras mudanças

- `src/mlflow/migrar_do_logbook.py`: copia os dados locais que ficaram em `ml/` do Logbook (workspace, downloads, modelos, pacotes do RAG e o banco do MLflow) e corrige os caminhos no banco. Não apaga nada do Logbook e não sobrescreve arquivos daqui.
- `install.sh` não baixa de novo o dataset do ENEM quando ele já está versionado.
- O modelo pyfunc do MLflow também roda a Random Forest.
- O notebook do Model Registry roda de novo quando as rodadas de exemplo já existem.
- CI: testes Python e notebook, e build das imagens do Compose. Nenhum segredo é necessário.

## Como verificar

- `docker compose build` e `docker compose run --rm testes`
- `docker compose up --build` e abrir http://127.0.0.1:5000 e http://127.0.0.1:8501

Na minha máquina, `docker compose build` e `docker compose run --rm testes` passaram. O fluxo inteiro também rodou com dados sintéticos: `treino.py` exporta o classificador, e o `enem-model-pack` do Logbook monta o modelo a partir dele.
