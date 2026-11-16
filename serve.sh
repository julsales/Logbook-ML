#!/usr/bin/env bash
# Sobe o Ollama na porta padrão (127.0.0.1:11434), que é onde os comandos de ML do Logbook (cmd/logbook-ml) procuram,
# usando os modelos baixados pelo install.sh em data/model/ollama.
# Deixe rodando num terminal e use outro para os comandos.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OLLAMA_DIR="$REPO/data/model/ollama"

command -v ollama >/dev/null 2>&1 || { echo "erro: Ollama não instalado; rode install.sh" >&2; exit 1; }

if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  cat >&2 <<'EOF'
erro: já tem um Ollama rodando na porta 11434 (provavelmente o serviço instalado pelo Ollama),
e ele usa a pasta padrão de modelos, não data/model/ollama.

Pare esse serviço e rode de novo:
  Linux:  sudo systemctl stop ollama
  macOS:  feche o app do Ollama na barra de menu

Ou, se preferir usar o Ollama do sistema, não rode este script: os comandos funcionam
com ele também, desde que os modelos estejam baixados lá (ollama pull <modelo>).
EOF
  exit 1
fi

echo "Ollama em 127.0.0.1:11434 com modelos em $OLLAMA_DIR (Ctrl-C para parar)"
OLLAMA_MODELS="$OLLAMA_DIR" OLLAMA_HOST=127.0.0.1:11434 exec ollama serve
