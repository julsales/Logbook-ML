#!/usr/bin/env bash
# Treina o classificador questao_valida (RF04) do modelo ENEM, avalia com e sem
# ele (RF06) e registra a rodada no MLflow. Só Python (src/enem/treino.py): lê
# os dados versionados em data/ e não depende do Logbook.
#
# Uso:
#   docker compose run --rm treino          # em Docker
#   src/enem/train.sh                       # na máquina (pip install -r requirements.txt)
#
# Entrada (em data/): features.jsonl, os atributos das questões rotuladas, que o
#   Logbook escreve com `go run ./cmd/logbook-ml classify-features`.
# Saídas  (em data/): validity-report.json, validity-model.json, enem-eval.json e
#   uma cópia congelada em evals/enem/<data>-train/.
# Depois, no Logbook: `go run ./cmd/logbook-ml enem-model-pack` junta o
# validity-model.json às questões do ENEM no modelo que o app baixa.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="$REPO/data"
[ -s "$ROOT/features.jsonl" ] || {
  echo "erro: falta data/features.jsonl (no Logbook: go run ./cmd/logbook-ml classify-features)" >&2
  exit 1
}

cd "$REPO"
echo "==> Treino: CV agrupada 5-fold no desenvolvimento (2009–2017, 2022, 2023, 2025), teste único em 2024"
python3 src/enem/treino.py --features "$ROOT/features.jsonl"

RUN="$ROOT/evals/enem/$(date +%Y-%m-%d-%H%M%S)-train"
mkdir -p "$ROOT/evals/enem"
mkdir "$RUN" || { echo "erro: $RUN já existe; não sobrescrevo resultados congelados" >&2; exit 1; }
cp "$ROOT/validity-report.json" "$ROOT/validity-model.json" "$ROOT/enem-eval.json" "$RUN/"
cat > "$RUN/NOTES.md" <<NOTES
# Treino do classificador do modelo ENEM, $(date +%Y-%m-%d)

- Logbook-ML: $(python3 "$REPO/src/git_head.py" "$REPO")
- SHA-256 do features.jsonl: $(sha256sum "$ROOT/features.jsonl" | cut -d' ' -f1)
- SHA-256 do validity-model.json: $(sha256sum "$ROOT/validity-model.json" | cut -d' ' -f1)
- Comando: src/enem/train.sh
NOTES
echo "==> Pronto. Resultados congelados em data/${RUN#$ROOT/}"

# Registro no MLflow (banco em mlruns; veja em http://127.0.0.1:5000 com docker compose up, ou src/mlflow/ui.sh).
if python3 -c "import mlflow" 2>/dev/null; then
  if python3 "$REPO/src/mlflow/log_run.py" enem-train --dir "$ROOT" --name "$(basename "$RUN")" \
       --artifact "$ROOT/validity-model.json" --artifact "$RUN/NOTES.md"; then
    echo "==> Para versionar: python3 src/mlflow/registry.py registrar enem"
  else
    echo "aviso: não consegui registrar no MLflow" >&2
  fi
else
  echo "dica: pip install -r requirements.txt instala o MLflow para registrar a rodada"
fi
