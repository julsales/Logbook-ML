#!/usr/bin/env bash
# Treina o classificador questao_valida (RF04), empacota o modelo ENEM e roda a
# avaliação com e sem o modelo. O código de treino é o comando logbook-ml do
# Logbook, porque o app calcula os atributos com esse mesmo código; este script
# só chama o comando e guarda tudo neste repositório.
#
# Uso (da raiz do logbook-ml, com o Ollama rodando):
#   training/enem/train.sh
#   LOGBOOK_DIR=~/Github/Logbook training/enem/train.sh   # se o Logbook não for a pasta acima deste repo
#
# Entradas: labelled.jsonl, base-questions.jsonl, data/enem/ (install.sh)
# Saídas:   features.jsonl, validity-model.json, validity-report.json,
#           model/enem-model.json.gz, enem-eval.json e uma cópia congelada em evals/enem/<data>/

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOGBOOK_DIR="${LOGBOOK_DIR:-$(dirname "$ROOT")}"

[ -f "$LOGBOOK_DIR/go.mod" ] && [ -d "$LOGBOOK_DIR/cmd/logbook-ml" ] || {
  echo "erro: não achei o Logbook em $LOGBOOK_DIR; clone este repo como Logbook/ml-experiments ou defina LOGBOOK_DIR" >&2
  exit 1
}
for f in labelled.jsonl base-questions.jsonl; do
  [ -s "$ROOT/$f" ] || { echo "erro: falta $f (rotulagem RF03 e derive-sample RF02)" >&2; exit 1; }
done
ls "$ROOT"/data/enem/*.jsonl >/dev/null 2>&1 || { echo "erro: falta data/enem; rode ./install.sh" >&2; exit 1; }

cd "$LOGBOOK_DIR"
ml() { go run ./cmd/logbook-ml "$@"; }

commands="$(ml 2>&1 || true)"
if ! grep -q "enem-model-pack" <<<"$commands"; then
  echo "erro: este Logbook ainda não tem enem-model-pack/enem-eval (PRs de ML #150/#151 não mergeados?)" >&2
  exit 1
fi

echo "==> Atributos (precisa do Ollama com nomic-embed-text)"
ml classify-features -labelled "$ROOT/labelled.jsonl" -base "$ROOT/base-questions.jsonl" -out "$ROOT/features.jsonl"

echo "==> Treino: CV agrupada 5-fold em 2022–2023, teste único em 2024"
ml classify-train -features "$ROOT/features.jsonl" -model "$ROOT/validity-model.json" -report "$ROOT/validity-report.json"

echo "==> Empacotando o modelo ENEM"
mkdir -p "$ROOT/model"
ml enem-model-pack -dir "$ROOT/data/enem" -classifier "$ROOT/validity-model.json" -out "$ROOT/model/enem-model.json.gz"

echo "==> Avaliação com e sem o modelo ENEM"
ml enem-eval -features "$ROOT/features.jsonl" -model "$ROOT/model/enem-model.json.gz" -out "$ROOT/enem-eval.json"

RUN="$ROOT/evals/enem/$(date +%Y-%m-%d)-train"
mkdir -p "$RUN"
cp "$ROOT/validity-report.json" "$ROOT/validity-model.json" "$ROOT/enem-eval.json" "$RUN/"
cat > "$RUN/NOTES.md" <<NOTES
# Treino do modelo ENEM, $(date +%Y-%m-%d)

- Logbook: $(git -C "$LOGBOOK_DIR" rev-parse HEAD)
- SHA-256 do enem-model.json.gz: $(sha256sum "$ROOT/model/enem-model.json.gz" | cut -d' ' -f1)
- Comando: training/enem/train.sh
NOTES
echo "==> Pronto. Resultados congelados em ${RUN#$ROOT/}"
