#!/usr/bin/env python3
"""git filter-branch --msg-filter: replace each commit message by its English version."""
import sys

M = {
 "Move a trilha de ML do Logbook para este repositório":
  "feat: move the ML track from Logbook into this repository\n\nBring Logbook's ml/ folder here in the course's suggested layout:\ndata/, notebooks/, src/, dags/, api/, app/, mlruns/, reports/ and docs/.",
 "Leva o código de ML do app para um módulo Go neste repositório":
  "feat: move the app's ML code into a Go module in this repository",
 "Traz o contrato, as decisões e o histórico de specs da trilha de ML":
  "docs: bring the ML track contract, decisions and spec history",
 "Mantém as dependências do módulo de ML nas versões que o app já usa":
  "build: pin the ML module dependencies to the versions the app uses",
 "Usa o novo nome do repositório, Logbook-ML, no caminho do módulo Go e nos links":
  "refactor: use the Logbook-ML repository name in the Go module path and links",
 "Deixa só o treino neste repositório, em Python":
  "refactor: keep only model training in this repository, in Python\n\nThe app code, model inference and the evaluation CLI go back to Logbook.\nClassifier training moves to scikit-learn (src/enem/treino.py) with\nbaselines, logistic regression, KNN, decision tree and random forest,\nexporting the JSON the app reads. Docker Compose runs it without Ollama.",
 "Faz o notebook do Model Registry rodar de novo quando as rodadas de exemplo já existem":
  "fix(notebooks): rerun the Model Registry notebook when sample runs already exist",
 "Traz a avaliação do modelo socrático (RF10) do Logbook, em Python":
  "feat(socratic): add the Socratic model evaluation (RF10) in Python\n\nsrc/socratic/avaliacao.py compares the fine-tuned model with qwen3:1.7b\non 60 ENEM 2024 scenarios, calling Ollama directly with the same message\nthe app's Socratic mode sends. Turn scoring, exact McNemar, the report and\nthe blind sheet match the former Logbook command. Standard library only;\n`docker compose run --rm avaliacao-socratica` evaluates and logs to MLflow.",
 "Aponta o RF10 do plano para a issue e o script deste repositório":
  "docs(plan): point RF10 to its issue and script in this repository",
 "Tira a trilha de ML do repositório; o app importa o módulo de ML":
  "refactor(ml): move the ML track out; the app imports the ML module",
 "Exige o módulo de ML do logbook-ml no go.mod":
  "build: require the logbook-ml ML module in go.mod",
 "Usa o novo nome do repositório de ML, Logbook-ML, no go.mod e nos links":
  "refactor: use the Logbook-ML repository name in go.mod and links",
 "Mantém no app o código de ML que ele roda e a linha de comando de avaliação":
  "refactor(ml): keep the ML code the app runs and the evaluation CLI here\n\nTraining moves to Logbook-ML. internal/ml stays plain app code, the\nclassifier runs the JSON exported by scikit-learn (now with random\nforest), and a parity test checks Go against scikit-learn. The offline\nCLI moves to cmd/logbook-ml and writes results into Logbook-ML data/.",
 "Leva a avaliação do modelo socrático para o Logbook-ML e documenta a divisão":
  "refactor(ml): move the Socratic evaluation to Logbook-ML and document the split\n\nThe Socratic model evaluation (RF10) measures the model, not the app, so\nit now lives in Logbook-ML. docs/ml.md explains what stays here and what\ngoes to Logbook-ML, with examples, how a trained model reaches the app,\nand where each evaluation runs.",
}

msg = sys.stdin.read()
subject = msg.split("\n", 1)[0].strip()
if subject in M:
    sys.stdout.write(M[subject] + "\n")
else:
    sys.stdout.write(msg)
    sys.stderr.write("UNMAPPED: " + subject + "\n")
