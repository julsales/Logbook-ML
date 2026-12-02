#!/usr/bin/env bash
# Gera os requirements.txt travados (tudo em ==, com as dependências indiretas)
# a partir dos requirements.in. Mira o Python 3.12 do Linux, o das imagens do
# Docker e do CI. Precisa do uv (https://docs.astral.sh/uv/).
# Uso: tools/travar-requisitos.sh            # refaz todos
#      tools/travar-requisitos.sh --upgrade  # também sobe as versões livres
# Os três arquivos saem consistentes entre si: o dashboard (Streamlit 1.39, cheio de
# limites superiores) é resolvido primeiro e os outros respeitam o resultado, e o MLflow
# respeita também as versões da API (ele já traz fastapi e uvicorn). Assim o root
# requirements.txt e as imagens que instalam mais de um arquivo não brigam.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
base=(--python-version 3.12 --python-platform linux --quiet --no-header --annotation-style line)
uv pip compile "${base[@]}" "$@" app/requirements.in -o app/requirements.txt
uv pip compile "${base[@]}" -c app/requirements.txt -c api/requirements.in src/mlflow/requirements.in -o src/mlflow/requirements.txt
uv pip compile "${base[@]}" -c src/mlflow/requirements.txt api/requirements.in -o api/requirements.txt
echo "==> requirements.txt travados"
