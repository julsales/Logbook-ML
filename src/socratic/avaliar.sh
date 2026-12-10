#!/usr/bin/env bash
# Avaliação do modelo socrático com e sem o modelo (RF10), repetível: roda
# src/socratic/avaliacao.py (semente, cenários e temperatura fixos), congela a
# rodada em data/evals/socratic/<data>-<nome>/ e registra no MLflow.
#
# Uso (com o Ollama rodando e os dois modelos baixados):
#   src/socratic/avaliar.sh                       # modelo socrático atual
#   src/socratic/avaliar.sh --com <modelo-final>  # mesmos cenários com outro modelo
#   NOME=final src/socratic/avaliar.sh --com <modelo-final>
#   docker compose run --rm avaliacao-socratica
#
# Os argumentos vão direto para avaliacao.py (--com, --sem, --n, --ano, --semente,
# --temperatura, --ollama, --busca, --idioma, --nota). Com a mesma semente e o mesmo ano, os cenários são os
# mesmos; o manifesto no socratic-eval.json guarda os ids deles, os digests dos
# modelos e o commit, para conferir que duas rodadas são comparáveis.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="$REPO/data"
NOME="${NOME:-socratic-eval}"

cd "$REPO"
# Caminhos fixos (o --idioma en mudaria os nomes padrao) para a copia abaixo pegar os desta rodada.
python3 src/socratic/avaliacao.py --saida "$ROOT/socratic-eval.json" --planilha "$ROOT/socratic-blind.csv" \
  --chave "$ROOT/socratic-blind-key.csv" "$@"

RUN="$ROOT/evals/socratic/$(date +%Y-%m-%d-%H%M%S)-$NOME"
mkdir -p "$ROOT/evals/socratic"
mkdir "$RUN" || { echo "erro: $RUN já existe; não sobrescrevo resultados congelados" >&2; exit 1; }
# A chave vai para a rodada, mas o .gitignore a deixa fora do git ate as duas pessoas avaliarem.
cp "$ROOT/socratic-eval.json" "$ROOT/socratic-blind.csv" "$ROOT/socratic-blind-key.csv" "$RUN/"
cat > "$RUN/NOTES.md" <<NOTES
# Avaliação do modelo socrático com e sem o modelo, $(date +%Y-%m-%d)

- Logbook-ML: $(python3 "$REPO/src/git_head.py" "$REPO")
- Comando: NOME=$NOME src/socratic/avaliar.sh $*
- SHA-256 do socratic-eval.json: $(sha256sum "$ROOT/socratic-eval.json" | cut -d' ' -f1)
- Modelos, cenários, semente e temperatura: veja "manifest" em socratic-eval.json.
- O aluno é roteirizado (uma mensagem fixa, ou tirada do enunciado com --busca), então o resultado é sintético.
NOTES
echo "==> Rodada congelada em data/${RUN#$ROOT/}"

if python3 -c "import mlflow" 2>/dev/null; then
  python3 "$REPO/src/mlflow/log_run.py" socratic-eval --dir "$ROOT" --name "$(basename "$RUN")" \
    --artifact "$ROOT/socratic-blind.csv" --artifact "$RUN/NOTES.md" \
    || echo "aviso: não consegui registrar no MLflow" >&2
else
  echo "dica: pip install -r requirements.txt instala o MLflow para registrar a rodada"
fi
