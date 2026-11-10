#!/usr/bin/env bash
# Prepara a máquina para rodar a trilha de ML do Logbook:
#   1. instala o Ollama, se ainda não estiver instalado;
#   2. baixa os modelos do Ollama para model/ollama (não para a pasta padrão do Ollama);
#   3. baixa os modelos preditivos publicados (ENEM e socrático) para model/;
#   4. baixa o dataset do ENEM para data/enem.
#
# Pode rodar de novo quantas vezes quiser: o que já foi baixado é pulado.
#
# Uso:
#   ./install.sh                    # tudo
#   ./install.sh --skip-ollama      # não instala o Ollama nem baixa modelos do Ollama
#   ./install.sh --skip-data        # não baixa o dataset do ENEM
#   MODELS="qwen3:1.7b nomic-embed-text" ./install.sh   # escolhe os modelos do Ollama
#
# Depois, para usar os modelos de model/ollama, suba o Ollama com ./serve.sh.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$ROOT/model"
OLLAMA_DIR="$MODEL_DIR/ollama"
DATA_DIR="$ROOT/data"

# Modelos que o logbook-ml usa: geração de questões derivadas (qwen3:4b, qwen3:1.7b)
# e embeddings do app (nomic-embed-text, ai.EmbedModel no Logbook).
MODELS="${MODELS:-qwen3:4b qwen3:1.7b nomic-embed-text}"

# Modelos preditivos. Enquanto não forem publicados, o download é pulado com aviso.
SOCRATIC_MODEL="hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M"
ENEM_MODEL_URL="https://github.com/julsales/Logbook/releases/download/enem-model-v1/enem-model.json.gz"

# Porta só para os downloads, para não brigar com um Ollama que já esteja rodando na 11434.
PULL_PORT="${PULL_PORT:-11435}"

skip_ollama=0
skip_data=0
for arg in "$@"; do
  case "$arg" in
    --skip-ollama) skip_ollama=1 ;;
    --skip-data) skip_data=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "opção desconhecida: $arg" >&2; exit 2 ;;
  esac
done

say() { printf '\n==> %s\n' "$*"; }
warn() { printf 'aviso: %s\n' "$*" >&2; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "erro: preciso de '$1' instalado" >&2; exit 1; }; }

need curl
mkdir -p "$OLLAMA_DIR" "$DATA_DIR"

install_ollama() {
  if command -v ollama >/dev/null 2>&1; then
    say "Ollama já instalado ($(ollama --version 2>/dev/null | tail -n1))"
    return
  fi
  case "$(uname -s)" in
    Linux)
      say "Instalando o Ollama (script oficial; pode pedir a senha do sudo)"
      curl -fsSL https://ollama.com/install.sh | sh
      ;;
    Darwin)
      if command -v brew >/dev/null 2>&1; then
        say "Instalando o Ollama com Homebrew"
        brew install ollama
      else
        echo "erro: instale o Ollama em https://ollama.com/download e rode este script de novo" >&2
        exit 1
      fi
      ;;
    *)
      echo "erro: sistema não suportado por este script; instale o Ollama em https://ollama.com/download" >&2
      exit 1
      ;;
  esac
}

# Se a máquina já tem modelos baixados na pasta padrão do Ollama, copia para
# model/ollama antes de puxar, para não baixar vários GB de novo.
reuse_existing_models() {
  [ -n "$(ls -A "$OLLAMA_DIR" 2>/dev/null)" ] && return
  local candidate
  for candidate in "${OLLAMA_MODELS:-}" "$HOME/.ollama/models" /usr/share/ollama/.ollama/models /var/lib/ollama/.ollama/models; do
    [ -n "$candidate" ] && [ -d "$candidate/blobs" ] && [ -r "$candidate/blobs" ] || continue
    [ "$(cd "$candidate" && pwd)" = "$(cd "$OLLAMA_DIR" && pwd)" ] && continue
    say "Copiando modelos que já existem em $candidate"
    if cp -R "$candidate/." "$OLLAMA_DIR/" 2>/dev/null; then
      return
    fi
    warn "não consegui copiar de $candidate (permissão?); os modelos serão baixados"
  done
}

PULL_PID=""
stop_pull_server() {
  if [ -n "$PULL_PID" ] && kill -0 "$PULL_PID" 2>/dev/null; then
    kill "$PULL_PID" 2>/dev/null || true
    wait "$PULL_PID" 2>/dev/null || true
  fi
}
trap stop_pull_server EXIT

pull_ollama_models() {
  reuse_existing_models
  say "Subindo um Ollama temporário na porta $PULL_PORT com os modelos em model/ollama"
  OLLAMA_MODELS="$OLLAMA_DIR" OLLAMA_HOST="127.0.0.1:$PULL_PORT" ollama serve >"$MODEL_DIR/pull-server.log" 2>&1 &
  PULL_PID=$!
  local tries=0
  until curl -fsS "http://127.0.0.1:$PULL_PORT/api/tags" >/dev/null 2>&1; do
    tries=$((tries + 1))
    if [ "$tries" -gt 60 ] || ! kill -0 "$PULL_PID" 2>/dev/null; then
      echo "erro: o Ollama temporário não subiu; veja model/pull-server.log" >&2
      exit 1
    fi
    sleep 1
  done

  local model
  for model in $MODELS; do
    say "Baixando $model"
    OLLAMA_HOST="127.0.0.1:$PULL_PORT" ollama pull "$model"
  done

  say "Baixando o modelo socrático ($SOCRATIC_MODEL)"
  if ! OLLAMA_HOST="127.0.0.1:$PULL_PORT" ollama pull "$SOCRATIC_MODEL"; then
    warn "o modelo socrático ainda não está publicado; pulei"
  fi

  stop_pull_server
  PULL_PID=""
}

download_enem_model() {
  local target="$MODEL_DIR/enem-model.json.gz"
  if [ -s "$target" ]; then
    say "Modelo ENEM já está em model/"
    return
  fi
  say "Baixando o modelo ENEM"
  if curl -fsSL -o "$target.part" "$ENEM_MODEL_URL" 2>/dev/null; then
    mv "$target.part" "$target"
  elif command -v gh >/dev/null 2>&1 &&
    gh release download enem-model-v1 -R julsales/Logbook -p enem-model.json.gz -D "$MODEL_DIR" 2>/dev/null; then
    # O Logbook é privado: sem login o curl recebe 404, então tenta com o gh.
    rm -f "$target.part"
  else
    rm -f "$target.part"
    warn "o modelo ENEM ainda não está publicado (release enem-model-v1); pulei"
  fi
}

download_data() {
  if ls "$DATA_DIR"/enem/*.jsonl >/dev/null 2>&1; then
    say "Dataset do ENEM já está em data/enem"
    return
  fi
  need python3
  say "Baixando o dataset do ENEM (maritaca-ai/enem) para data/enem"
  python3 "$ROOT/scripts/fetch-enem-dataset.py" --out "$DATA_DIR/enem"
}

if [ "$skip_ollama" -eq 0 ]; then
  install_ollama
  pull_ollama_models
fi
download_enem_model
if [ "$skip_data" -eq 0 ]; then
  download_data
fi

say "Pronto"
echo "Modelos do Ollama: $OLLAMA_DIR"
echo "Dataset do ENEM:   $DATA_DIR/enem"
echo "Para usar os modelos de model/ollama, rode ./serve.sh antes dos comandos do logbook-ml."
