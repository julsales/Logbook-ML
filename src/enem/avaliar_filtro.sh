#!/usr/bin/env bash
# Avaliação com e sem o modelo auxiliar ENEM, repetível: roda src/enem/avaliar_filtro.py sobre os
# atributos e o classificador de uma pasta, congela a rodada em data/evals/enem-filtro/<data>-<nome>/
# e registra no MLflow.
#
# Uso:
#   src/enem/avaliar_filtro.sh data/silver/lote-14b            # teste do pipeline (rótulos silver)
#   NOME=final src/enem/avaliar_filtro.sh data/<pasta-final>   # de novo, com o modelo final
#   docker compose run --rm avaliacao-filtro data/silver/lote-14b
#
# A pasta precisa ter features.jsonl (do `classify-features` do Logbook) e validity-model.json
# (do src/enem/treino.py). Semente, IC e métricas são fixos: com as mesmas entradas, o mesmo resultado.
# Argumentos extras vão para avaliar_filtro.py (--split, --n-boot, --semente).

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PASTA="${1:?uso: avaliar_filtro.sh <pasta com features.jsonl e validity-model.json> [opções]}"
shift
PASTA="$(cd "$PASTA" && pwd)"
NOME="${NOME:-filtro}"
ROOT="$REPO/data"

RUN="$ROOT/evals/enem-filtro/$(date +%Y-%m-%d-%H%M%S)-$NOME"
mkdir -p "$ROOT/evals/enem-filtro"
mkdir "$RUN" || { echo "erro: $RUN já existe; não sobrescrevo resultados congelados" >&2; exit 1; }

cd "$REPO"
python3 src/enem/avaliar_filtro.py --features "$PASTA/features.jsonl" --modelo "$PASTA/validity-model.json" \
  --saida "$RUN/filtro-eval.json" --commit "$(python3 src/git_head.py "$REPO")" "$@"
cat > "$RUN/NOTES.md" <<NOTES
# Avaliação com e sem o modelo auxiliar ENEM, $(date +%Y-%m-%d)

- Logbook-ML: $(python3 "$REPO/src/git_head.py" "$REPO")
- Comando: NOME=$NOME src/enem/avaliar_filtro.sh ${PASTA#$REPO/} $*
- SHA-256 do features.jsonl: $(sha256sum "$PASTA/features.jsonl" | cut -d' ' -f1)
- SHA-256 do validity-model.json: $(sha256sum "$PASTA/validity-model.json" | cut -d' ' -f1)
- Origem dos rótulos, métricas, IC e semente: veja filtro-eval.json (labelSource, finalResult, manifest).
NOTES
echo "==> Rodada congelada em data/${RUN#$ROOT/}"

if python3 -c "import mlflow" 2>/dev/null; then
  python3 "$REPO/src/mlflow/log_run.py" enem-filter --dir "$RUN" --name "$(basename "$RUN")" \
    --artifact "$RUN/NOTES.md" || echo "aviso: não consegui registrar no MLflow" >&2
else
  echo "dica: pip install -r requirements.txt instala o MLflow para registrar a rodada"
fi
