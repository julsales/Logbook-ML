#!/usr/bin/env bash
# Testes da parte Python (MLflow, preparo do socrático, métricas do dashboard) e
# execução do notebook do Model Registry com dados de EXEMPLO, como no CI.
# Os testes Go do logbook-ml rodam no build da imagem (src/Dockerfile) ou com
# src/logbook-ml/build.sh test.
# Uso: src/testes.sh   ou   docker compose run --rm testes
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
(cd "$REPO/src/mlflow" && python3 -m unittest -v)
(cd "$REPO/src/socratic" && python3 -m unittest -v)
(cd "$REPO/app" && python3 -m unittest -v)
out="$(mktemp -d)"
jupyter nbconvert --to notebook --execute "$REPO"/notebooks/*.ipynb --output-dir "$out"
echo "==> Testes e notebook ok"
