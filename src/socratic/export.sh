#!/usr/bin/env bash
# Junta o adaptador LoRA ao Qwen3-1.7B, converte para GGUF Q4_K_M, registra no
# Ollama e (com --publish) envia para o Hugging Face, de onde o app baixa.
#
# Uso:
#   src/socratic/export.sh              # gera data/model/socratic/*.gguf e registra no Ollama
#   src/socratic/export.sh --publish    # e envia para hf.co/julsales/logbook-socratic-qwen3-1.7b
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
OLLAMA_TAG="hf.co/$HF_REPO:Q4_K_M"

[ -d "$ADAPTER" ] || { echo "erro: rode src/socratic/train.py antes ($ADAPTER não existe)" >&2; exit 1; }

echo "==> Juntando o adaptador ao modelo base"
python3 - "$ADAPTER" "$MERGED" <<'PY'
import sys, torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
adapter, merged = sys.argv[1], sys.argv[2]
model = AutoPeftModelForCausalLM.from_pretrained(adapter, torch_dtype=torch.float16)
model.merge_and_unload().save_pretrained(merged, safe_serialization=True)
AutoTokenizer.from_pretrained(adapter).save_pretrained(merged)
PY

if [ ! -d "$LLAMA" ]; then
  echo "==> Baixando e compilando o llama.cpp"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA"
  pip install -q -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt"
  cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_CUDA=OFF >/dev/null
  cmake --build "$LLAMA/build" --target llama-quantize -j >/dev/null
fi

echo "==> Convertendo para GGUF e quantizando em Q4_K_M"
python3 "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype f16 --outfile "$GGUF_F16"
"$LLAMA/build/bin/llama-quantize" "$GGUF_F16" "$GGUF" Q4_K_M
rm -f "$GGUF_F16"
sha256sum "$GGUF" | tee "$ROOT/socratic-gguf.sha256"

echo "==> Registrando no Ollama como $OLLAMA_TAG"
printf 'FROM %s\n' "$GGUF" > "$OUT/Modelfile"
ollama create "$OLLAMA_TAG" -f "$OUT/Modelfile"

if [ "${1:-}" = "--publish" ]; then
  echo "==> Enviando para o Hugging Face ($HF_REPO)"
  hf repos create "$HF_REPO" --public --exist-ok
  hf upload "$HF_REPO" "$GGUF" "$(basename "$GGUF")"
  echo "Publicado. No Logbook, mude socratic.Published para true em internal/ml/socratic/socratic.go."
fi
