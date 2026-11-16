#!/usr/bin/env bash
# Compila a linha de comando logbook-ml em bin/logbook-ml (ou roda os testes dela).
#
# O logbook-ml usa os pacotes internal/ do Logbook, que é o mesmo código que o app
# roda (atributos do classificador, questões derivadas, rotulagem). O Go só deixa
# importar internal/ de dentro do próprio módulo, então o build acontece numa pasta
# .build/ montada assim: go.mod, go.sum, internal/ e migrations/ do Logbook (o
# submódulo logbook/, fixado num commit) mais os .go desta pasta em cmd/logbook-ml/.
# O Dockerfile em src/ faz exatamente a mesma montagem.
#
# Uso (da raiz do repositório):
#   src/logbook-ml/build.sh          # compila bin/logbook-ml
#   src/logbook-ml/build.sh test     # roda os testes do logbook-ml
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOGBOOK="$REPO/logbook"
BUILD="$REPO/.build"

command -v go >/dev/null 2>&1 || { echo "erro: preciso do Go (https://go.dev/dl); ou use o Docker: docker compose run --rm treino" >&2; exit 1; }
if [ ! -f "$LOGBOOK/go.mod" ]; then
  echo "==> Baixando o submódulo logbook/ (código do app)"
  git -C "$REPO" submodule update --init logbook
fi

rm -rf "$BUILD"
mkdir -p "$BUILD/cmd/logbook-ml" "$BUILD/docs"
cp "$LOGBOOK/go.mod" "$LOGBOOK/go.sum" "$BUILD/"
cp -R "$LOGBOOK/internal" "$LOGBOOK/migrations" "$BUILD/"
cp "$REPO"/src/logbook-ml/*.go "$BUILD/cmd/logbook-ml/"
# Os testes conferem os modelos de consulta do RAG versionados em docs/rag/.
cp -R "$REPO/docs/rag" "$BUILD/docs/rag"

cd "$BUILD"
case "${1:-build}" in
  build)
    mkdir -p "$REPO/bin"
    go build -o "$REPO/bin/logbook-ml" ./cmd/logbook-ml
    echo "pronto: bin/logbook-ml (Logbook $(git -C "$LOGBOOK" rev-parse --short HEAD))"
    ;;
  test)
    go test ./cmd/logbook-ml
    ;;
  *)
    echo "uso: $0 [build|test]" >&2
    exit 2
    ;;
esac
