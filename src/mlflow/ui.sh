#!/usr/bin/env bash
# Abre a interface do MLflow com o banco da trilha (http://127.0.0.1:5000).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
DB="$(cd ../.. && pwd)/mlruns/mlflow.db"
mkdir -p "$(dirname "$DB")"
exec mlflow ui --backend-store-uri "sqlite:///$DB" --host 127.0.0.1 --port "${PORT:-5000}"
