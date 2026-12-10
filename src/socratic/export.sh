#!/usr/bin/env bash
# Junta o adaptador LoRA ao Qwen3-1.7B, converte para GGUF Q4_K_M, registra no
# Ollama e (com --publish) envia para o Hugging Face, de onde o app baixa.
#
# Uso:
#   src/socratic/export.sh              # gera data/model/socratic/*.gguf e registra no Ollama
#   src/socratic/export.sh --publish    # e envia para hf.co/julsales/logbook-socratic-qwen3-1.7b
#   OLLAMA_TAG=socratic-teste src/socratic/export.sh   # registra com outra tag no Ollama (o app nao a ve)
#
# Precisa de: Python com requirements.txt, git, cmake e um compilador C++ (para o llama.cpp).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/data"
OUT="$ROOT/model/socratic"
ADAPTER="$OUT/adapter"
MERGED="$OUT/merged"
LLAMA="$OUT/llama.cpp"
HF_REPO="julsales/logbook-socratic-qwen3-1.7b"
GGUF_F16="$OUT/logbook-socratic-qwen3-1.7b-f16.gguf"
GGUF="$OUT/logbook-socratic-qwen3-1.7b-Q4_K_M.gguf"
OLLAMA_TAG="${OLLAMA_TAG:-hf.co/$HF_REPO:Q4_K_M}"  # outra tag (OLLAMA_TAG=...) testa sem tomar o lugar do modelo publicado

[ -d "$ADAPTER" ] || { echo "erro: rode src/socratic/train.py antes ($ADAPTER não existe)" >&2; exit 1; }

echo "==> Juntando o adaptador ao modelo base"
python3 - "$ADAPTER" "$MERGED" <<'PY'
import sys, torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
adapter, merged = sys.argv[1], sys.argv[2]
model = AutoPeftModelForCausalLM.from_pretrained(adapter, dtype=torch.float16)
model.merge_and_unload().save_pretrained(merged, safe_serialization=True)
AutoTokenizer.from_pretrained(adapter).save_pretrained(merged)
PY

if [ ! -d "$LLAMA" ]; then
  echo "==> Baixando o llama.cpp"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA"
fi
# So o conversor Python do llama.cpp: nao reinstalamos o torch (o do treino, com CUDA, ja esta aqui).
python3 -m pip install -q gguf sentencepiece

# O llama-quantize compila no Linux e no macOS. No Windows com MinGW o llama.cpp nao
# compila (faltam tipos do Windows SDK): baixe o release oficial win-cpu-x64 em
# https://github.com/ggml-org/llama.cpp/releases e copie o conteudo para
# $LLAMA/build/bin (o Ollama so quantiza safetensors em int4/int8, nao em Q4_K_M).
QUANTIZE=""
for c in "$LLAMA/build/bin/llama-quantize" "$LLAMA/build/bin/llama-quantize.exe"; do
  [ -x "$c" ] && QUANTIZE="$c" && break
done
if [ -z "$QUANTIZE" ]; then
  echo "==> Compilando o llama-quantize"
  cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF >/dev/null
  cmake --build "$LLAMA/build" --target llama-quantize -j >/dev/null
  for c in "$LLAMA/build/bin/llama-quantize" "$LLAMA/build/bin/llama-quantize.exe"; do
    [ -x "$c" ] && QUANTIZE="$c" && break
  done
fi

echo "==> Convertendo para GGUF e quantizando em Q4_K_M"
python3 "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype f16 --outfile "$GGUF_F16"
"$QUANTIZE" "$GGUF_F16" "$GGUF" Q4_K_M
rm -f "$GGUF_F16"
sha256sum "$GGUF" | tee "$ROOT/socratic-gguf.sha256"

echo "==> Registrando no Ollama como $OLLAMA_TAG"
# O template e os parametros vem do Qwen3 base do Ollama, para o chat funcionar igual.
# No Git Bash do Windows o Ollama precisa do caminho no formato do Windows (cygpath).
GGUF_PATH="$(cygpath -w "$GGUF" 2>/dev/null || echo "$GGUF")"
if ollama show qwen3:1.7b --modelfile >/dev/null 2>&1; then
  ollama show qwen3:1.7b --modelfile | F="$GGUF_PATH" awk '/^FROM /{print "FROM " ENVIRON["F"]; next} 1' > "$OUT/Modelfile"
else
  printf 'FROM %s\n' "$GGUF_PATH" > "$OUT/Modelfile"
fi
ollama create "$OLLAMA_TAG" -f "$OUT/Modelfile"

if [ "${1:-}" = "--publish" ]; then
  echo "==> Enviando para o Hugging Face ($HF_REPO)"
  hf repos create "$HF_REPO" --public --exist-ok
  hf upload "$HF_REPO" "$GGUF" "$(basename "$GGUF")"
  echo "Publicado. No Logbook, mude socratic.Published para true em internal/ml/socratic/socratic.go."
fi
