#!/usr/bin/env bash
# Testes da parte Python (treino do classificador, MLflow, modelo
# socrático, RAG, API, DAGs e dashboard) e execução dos notebooks, como no CI.
# Uso: src/testes.sh   ou   docker compose run --rm testes
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "$REPO/src/check_decisions.py"
(cd "$REPO/src/enem" && python3 -m unittest -v)
(cd "$REPO/src/geracao" && python3 -m unittest -v)
(cd "$REPO/src/rag" && python3 -m unittest -v)
(cd "$REPO/src/pipeline" && python3 -m unittest -v)
(cd "$REPO/src/mlflow" && python3 -m unittest -v)
(cd "$REPO/src/socratic" && python3 -m unittest -v)
(cd "$REPO/app" && python3 -m unittest -v)
(cd "$REPO/api" && python3 -m unittest -v)
(cd "$REPO/dags" && python3 -m unittest -v)
out="$(mktemp -d)"
jupyter nbconvert --to notebook --execute "$REPO"/notebooks/*.ipynb --output-dir "$out"
echo "==> Testes e notebook ok"
