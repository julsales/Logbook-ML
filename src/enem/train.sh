#!/usr/bin/env bash
# Atalho para o pipeline principal (src/pipeline/run.py): dados de data/input/ -> atributos -> treino e busca ->
# avaliação -> MLflow -> Registry. Os argumentos vão para ele (por exemplo, --passo treino).
#
# Uso:
#   src/enem/train.sh                      # na máquina (pip install -r requirements.txt)
#   docker compose run --rm pipeline       # em Docker, sem subir os serviços
#   docker compose up --build              # o pipeline e depois MLflow, API, Airflow e dashboard
set -euo pipefail
exec python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/src/pipeline/run.py" "$@"
