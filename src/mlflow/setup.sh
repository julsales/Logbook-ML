#!/usr/bin/env bash
# Cria .venv com o MLflow e o Jupyter (como o setup.sh da atividade da disciplina).
set -euo pipefail
ML="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python3 -m venv "$ML/.venv"
"$ML/.venv/bin/pip" install -q -r "$ML/src/mlflow/requirements.txt"
echo "pronto: source .venv/bin/activate"
