"""Baixa modelos no Ollama em 127.0.0.1:11434, esperando ele subir.

Usado pelo serviço "treino" do docker-compose.yml antes do treino.
Uso: python3 src/ollama_pull.py nomic-embed-text [outro-modelo ...]
"""

import json
import sys
import time
import urllib.error
import urllib.request

OLLAMA = "http://127.0.0.1:11434"


def tags():
    with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=5) as r:
        return {m["name"] for m in json.load(r).get("models", [])}


def main(models):
    for i in range(60):
        try:
            have = tags()
            break
        except OSError:
            if i == 59:
                sys.exit(f"erro: o Ollama não respondeu em {OLLAMA}")
            time.sleep(1)
    for model in models:
        if model in have or f"{model}:latest" in have:
            print(f"==> {model} já está no Ollama")
            continue
        print(f"==> Baixando {model} no Ollama", flush=True)
        body = json.dumps({"model": model, "stream": False}).encode()
        req = urllib.request.Request(f"{OLLAMA}/api/pull", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                status = json.load(r).get("status")
        except urllib.error.HTTPError as e:
            sys.exit(f"erro: o Ollama não conseguiu baixar {model}: {e.read().decode(errors='replace')}")
        if status != "success":
            sys.exit(f"erro: não consegui baixar {model} ({status})")


if __name__ == "__main__":
    main(sys.argv[1:])
