#!/usr/bin/env bash
# Treina o classificador questao_valida (RF04), empacota o modelo ENEM e roda a
# avaliação com e sem o modelo. O código de treino é o logbook-ml (src/logbook-ml),
# compilado com os pacotes do app, porque o app calcula os atributos com esse mesmo
# código; este script só encadeia os comandos e guarda os resultados em data/.
#
# Uso:
#   docker compose run --rm treino          # tudo em Docker (sobe o Ollama sozinho)
#   src/enem/train.sh                       # na máquina, com o Ollama rodando (serve.sh)
#
# Entradas (em data/): labelled.jsonl, base-questions.jsonl, enem/ (install.sh)
# Saídas   (em data/): features.jsonl, validity-model.json, validity-report.json,
#           enem-model.json.gz, enem-eval.json e uma cópia congelada em evals/enem/<data>-train/

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="$REPO/data"
for f in labelled.jsonl base-questions.jsonl; do
  [ -s "$ROOT/$f" ] || { echo "erro: falta $f (rotulagem RF03 e derive-sample RF02)" >&2; exit 1; }
done
ls "$ROOT"/enem/*.jsonl >/dev/null 2>&1 || { echo "erro: falta data/enem (versionado no git; rode install.sh se apagou)" >&2; exit 1; }

cd "$REPO"
# No Docker o binário já vem compilado na imagem; na máquina, compila se precisar.
LOGBOOK_ML="${LOGBOOK_ML:-$(command -v logbook-ml || true)}"
if [ -z "$LOGBOOK_ML" ]; then
  [ -x bin/logbook-ml ] || src/logbook-ml/build.sh
  LOGBOOK_ML="$REPO/bin/logbook-ml"
fi
ml() { "$LOGBOOK_ML" "$@"; }

echo "==> Atributos (precisa do Ollama com nomic-embed-text)"
ml classify-features -labelled "$ROOT/labelled.jsonl" -base "$ROOT/base-questions.jsonl" -out "$ROOT/features.jsonl"

echo "==> Treino: CV agrupada 5-fold no desenvolvimento (2009–2017, 2022, 2023, 2025), teste único em 2024"
ml classify-train -features "$ROOT/features.jsonl" -model "$ROOT/validity-model.json" -report "$ROOT/validity-report.json"

echo "==> Empacotando o modelo ENEM"
ml enem-model-pack -dir "$ROOT/enem" -classifier "$ROOT/validity-model.json" -out "$ROOT/enem-model.json.gz"

echo "==> Avaliação com e sem o modelo ENEM"
ml enem-eval -features "$ROOT/features.jsonl" -model "$ROOT/enem-model.json.gz" -out "$ROOT/enem-eval.json"

RUN="$ROOT/evals/enem/$(date +%Y-%m-%d-%H%M%S)-train"
mkdir -p "$ROOT/evals/enem"
mkdir "$RUN" || { echo "erro: $RUN já existe; não sobrescrevo resultados congelados" >&2; exit 1; }
cp "$ROOT/validity-report.json" "$ROOT/validity-model.json" "$ROOT/enem-eval.json" "$RUN/"
cat > "$RUN/NOTES.md" <<NOTES
# Treino do modelo ENEM, $(date +%Y-%m-%d)

- logbook-ml: $(python3 "$REPO/src/git_head.py" "$REPO")
- Logbook (submódulo logbook/): $(python3 "$REPO/src/git_head.py" "$REPO/logbook")
- SHA-256 do enem-model.json.gz: $(sha256sum "$ROOT/enem-model.json.gz" | cut -d' ' -f1)
- Comando: src/enem/train.sh
NOTES
echo "==> Pronto. Resultados congelados em data/${RUN#$ROOT/}"

# Registro no MLflow (banco em mlruns; veja em http://127.0.0.1:5000 com docker compose up, ou src/mlflow/ui.sh).
if python3 -c "import mlflow" 2>/dev/null; then
  if python3 "$REPO/src/mlflow/log_run.py" enem-train --dir "$ROOT" --name "$(basename "$RUN")" \
       --artifact "$ROOT/enem-model.json.gz" --artifact "$RUN/NOTES.md"; then
    echo "==> Para versionar: python3 src/mlflow/registry.py registrar enem"
  else
    echo "aviso: não consegui registrar no MLflow" >&2
  fi
else
  echo "dica: src/mlflow/setup.sh instala o MLflow para registrar a rodada"
fi
