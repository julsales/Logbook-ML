#!/usr/bin/env bash
# Compila a linha de comando logbook-ml em bin/logbook-ml (ou roda os testes dela).
#
# O código de ML é o módulo Go deste repositório (src/ml/, importado também pelo
# app). A linha de comando, porém, avalia partes do próprio app (RAG, chat,
# workspace) e por isso usa pacotes internal/ do Logbook, que o Go só deixa
# importar de dentro do módulo do app. O build acontece numa pasta .build/ montada
# assim: go.mod, go.sum, internal/ e migrations/ do Logbook (o submódulo logbook/,
# fixado num commit), os .go desta pasta em cmd/logbook-ml/ e um replace que
# aponta o módulo de ML para esta cópia local. O src/Dockerfile faz a mesma montagem.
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
(cd "$BUILD" && go mod edit -replace "github.com/Logbook-Team/logbook-ml=$REPO" \
  && { grep -q 'github.com/Logbook-Team/logbook-ml v[0-9]' go.mod || go mod edit -require github.com/Logbook-Team/logbook-ml@v0.0.0; })
# Os testes conferem os modelos de consulta do RAG versionados em docs/rag/.
cp -R "$REPO/docs/rag" "$BUILD/docs/rag"

cd "$BUILD"
# O go.mod do app não lista o módulo de ML local; -mod=mod deixa o Go completar.
export GOFLAGS=-mod=mod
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
