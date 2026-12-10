#!/usr/bin/env bash
# Reproduz o treinamento completo do modelo Socrático (Qwen3-1.7B QLoRA -> GGUF Q4_K_M)
# com um único comando.
#
# Uso:
#   ./src/socratic/reproduzir.sh                 # treino local (pede confirmação após o aviso)
#   ./src/socratic/reproduzir.sh --yes           # pula a confirmação interativa
#   ./src/socratic/reproduzir.sh --docker        # roda o treino via Docker (profile gpu)
#   ./src/socratic/reproduzir.sh --publish       # ao final, envia o GGUF ao Hugging Face (hf)
#   ./src/socratic/reproduzir.sh --publish --tag v2
#
# ATENÇÃO: treinamento pesado — exige GPU NVIDIA (>= 6 GB VRAM), ~1h45 numa RTX 5060 Ti
# e ~10-12 GB livres em disco (modelo base Qwen3-1.7B, checkpoints, merge F16 e GGUF).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

YES=0
USE_DOCKER=0
PUBLISH=0
TAG=""

while [ $# -gt 0 ]; do
  case "$1" in
    -y|--yes) YES=1 ;;
    --docker) USE_DOCKER=1 ;;
    --publish) PUBLISH=1 ;;
    --tag)
      shift
      TAG="${1:-}"
      [ -n "$TAG" ] || { echo "erro: --tag exige um valor (ex.: v2)" >&2; exit 2; }
      ;;
    -h|--help)
      sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "opção desconhecida: $1 (use --help)" >&2
      exit 2
      ;;
  esac
  shift
done

if [ -n "$TAG" ] && [ "$PUBLISH" -ne 1 ]; then
  echo "erro: --tag exige --publish (ex.: ./src/socratic/reproduzir.sh --publish --tag $TAG)" >&2
  exit 2
fi

if [ "$PUBLISH" -eq 1 ]; then
  command -v hf >/dev/null 2>&1 || { echo "erro: --publish exige o CLI 'hf' instalado (pip install 'huggingface_hub>=2.0')." >&2; exit 1; }
  hf auth whoami >/dev/null 2>&1 || { echo "erro: autentique no Hugging Face antes com 'hf auth login'." >&2; exit 1; }
fi

cat <<'WARN'
========================================================================
  AVISO: TREINAMENTO PESADO (Modelo Socrático Qwen3-1.7B QLoRA)
========================================================================
  Este comando executa o pipeline completo de fine-tuning e exportação:
    - Hardware: exige GPU NVIDIA (>= 6 GB VRAM; pico ~3,9 GB em QLoRA 4-bit).
                NÃO recomendado em CPU (pode levar dezenas de horas).
    - Tempo:    ~1h45 numa RTX 5060 Ti (8.033 exemplos bilíngues, 1 época)
                + ~5-10 min para merge, conversão F16 e quantização Q4_K_M.
    - Disco:    ~10-12 GB livres (Qwen/Qwen3-1.7B, checkpoints, llama.cpp e GGUF).
    - Rede:     baixa Qwen/Qwen3-1.7B do Hugging Face (e llama.cpp se faltar).

  Se você só quer usar o modelo pronto no Logbook, NÃO precisa treinar:
    ollama pull hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M
========================================================================
WARN

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "AVISO: nvidia-smi não encontrado — sem GPU NVIDIA o treino será muito lento ou falhará." >&2
fi

if [ "$YES" -ne 1 ]; then
  if [ ! -t 0 ]; then
    echo "erro: sessão não interativa; rode com --yes para confirmar o treino pesado." >&2
    exit 1
  fi
  read -r -p "Tem certeza que deseja iniciar o treinamento pesado agora? [s/N] " RESP
  case "$RESP" in
    s|S|sim|SIM|y|Y|yes|YES) ;;
    *)
      echo "Treinamento cancelado."
      exit 0
      ;;
  esac
fi

echo "==> [1/3] Conferindo dados de treino"
if [ "$USE_DOCKER" -eq 1 ] && [ ! -f "src/socratic/gerar_dialogos.py" ]; then
  echo "  Modo --docker: preparação e plausibilidade rodarão dentro do contêiner treino-socratico."
elif [ -f "src/socratic/gerar_dialogos.py" ]; then
  FALTANDO=()
  for PASTA in data/data/socratic-pt data/data/socratic-pt-busca data/data/socratic-en data/data/socratic-en-busca; do
    [ -f "$PASTA/train.jsonl" ] || FALTANDO+=("$PASTA")
  done
  if [ "${#FALTANDO[@]}" -gt 0 ]; then
    echo "Faltam pastas de diálogos: ${FALTANDO[*]}"
    if [ -z "${OPENCODE_KEY:-}" ] && [ ! -f ".env" ]; then
      echo "erro: defina OPENCODE_KEY (no ambiente ou em .env) para gerar os diálogos socráticos antes do treino." >&2
      exit 1
    fi
    if [ ! -f "data/enem-en/2024.jsonl" ]; then
      echo "  Traduzindo questões do ENEM para inglês (src/socratic/traduzir_enem.py)..."
      python3 src/socratic/traduzir_enem.py
    fi
    echo "  Gerando diálogos bilíngues (notas e busca; 600 conversas-alvo por pasta)..."
    python3 src/socratic/gerar_dialogos.py --n 600
    python3 src/socratic/gerar_dialogos.py --n 600 --busca
    python3 src/socratic/gerar_dialogos.py --n 600 --idioma en
    python3 src/socratic/gerar_dialogos.py --n 600 --idioma en --busca
  else
    echo "  Todas as 4 pastas bilíngues já existem em data/data/socratic-*."
  fi
else
  python3 src/socratic/prepare.py
  python3 src/socratic/plausibility.py
fi

echo "==> [2/3] Treinando adaptador QLoRA (semente fixa 20261110)"
if [ "$USE_DOCKER" -eq 1 ]; then
  if [ -f "src/socratic/gerar_dialogos.py" ]; then
    docker compose --profile gpu run --rm treino-socratico \
      python3 src/socratic/train.py \
      --epochs 1 --lr 1e-4 --batch 4 --grad-accum 2 --max-len 2560 \
      --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --eval-steps 100 --seed 20261110
  else
    docker compose --profile gpu run --rm treino-socratico
  fi
else
  if [ -f "src/socratic/gerar_dialogos.py" ]; then
    python3 src/socratic/train.py \
      --epochs 1 --lr 1e-4 --batch 4 --grad-accum 2 --max-len 2560 \
      --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --eval-steps 100 --seed 20261110
  else
    python3 src/socratic/train.py --seed 20261110
  fi
fi

echo "==> [3/3] Mesclando adaptador, convertendo para GGUF Q4_K_M e registrando no Ollama"
if [ "$PUBLISH" -eq 1 ]; then
  ./src/socratic/export.sh --publish
  if [ -n "$TAG" ]; then
    echo "==> Criando tag $TAG em julsales/logbook-socratic-qwen3-1.7b"
    hf repos tag create julsales/logbook-socratic-qwen3-1.7b "$TAG"
  fi
else
  ./src/socratic/export.sh
fi

echo "==> Concluído! GGUF em data/model/socratic/logbook-socratic-qwen3-1.7b-Q4_K_M.gguf"
