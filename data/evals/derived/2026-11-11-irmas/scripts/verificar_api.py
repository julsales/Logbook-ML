#!/usr/bin/env python3
"""Verify generated ENEM sibling items with a larger model over OpenRouter.

For each item (kept or rejected), the verifier sees the support text, the
command and the five alternatives, and judges every alternative: does it
answer the command correctly? An item passes when exactly one alternative is
judged correct and it is the key. Results go to a JSONL keyed by model, base
id and item index; already verified items are skipped, so it resumes.

The API key is read from ml/.env (OPENROUTER_API_KEY) and never printed.

Usage (from the Logbook root):
  python3 ml/experiments/mc-generation/verificar_api.py \
      --items ml/experiments/mc-generation/irmas.jsonl \
      --out ml/experiments/mc-generation/irmas-verificacao.jsonl
"""

import argparse
import concurrent.futures
import json
import pathlib
import threading
import time
import urllib.request

URL = "https://openrouter.ai/api/v1/chat/completions"

INSTRUCTIONS = """Você é um revisor de itens do ENEM. Leia o texto-base, o comando e as cinco alternativas.
Para CADA alternativa, decida se ela responde corretamente ao comando, considerando o texto-base e o conhecimento escolar. Seja rigoroso: uma alternativa defensável também conta como correta.
Responda só com o JSON pedido, com exatamente 5 julgamentos, na ordem A, B, C, D, E."""

SCHEMA = {
    "type": "object",
    "properties": {
        "julgamentos": {
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "letra": {"type": "string", "enum": list("ABCDE")},
                    "correta": {"type": "boolean"},
                    "motivo": {"type": "string"},
                },
                "required": ["letra", "correta", "motivo"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["julgamentos"],
    "additionalProperties": False,
}


def read_key(env_path):
    for line in pathlib.Path(env_path).read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"OPENROUTER_API_KEY not found in {env_path}")


def ask(key, model, document):
    body = json.dumps({
        "model": model,
        "temperature": 0,
        "messages": [{"role": "user", "content": INSTRUCTIONS + "\n\n" + document}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "verificacao", "strict": True, "schema": SCHEMA}},
    }).encode()
    request = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                reply = json.load(response)
            content = reply["choices"][0]["message"]["content"]
            verdicts = json.loads(content)["julgamentos"]
            if len(verdicts) == 5:
                return verdicts, reply.get("usage", {})
        except Exception as error:  # network, rate limit, malformed reply
            last = error
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"verifier failed: {type(last).__name__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--env", default="ml/.env")
    parser.add_argument("--model", default="qwen/qwen3-14b")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    key = read_key(args.env)

    done = set()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done.add((r["model"], r["baseId"], r["index"]))
            except (ValueError, KeyError):
                pass

    jobs = []
    for line in pathlib.Path(args.items).read_text(encoding="utf-8").splitlines():
        try:
            g = json.loads(line)
        except ValueError:
            continue
        for i, item in enumerate(g.get("items") or []):
            if (g["model"], g["baseId"], i) not in done:
                jobs.append((g, i, item))

    lock = threading.Lock()
    tokens = {"prompt": 0, "completion": 0}

    def work(job):
        g, i, item = job
        document = "Texto-base:\n" + g.get("textoBase", "") + "\n\nComando: " + item["question"] + "\n" + "\n".join(
            f"{'ABCDE'[k]}) {a}" for k, a in enumerate(item["alternatives"]))
        verdicts, usage = ask(key, args.model, document)
        correct = [v["letra"] for v in verdicts if v["correta"]]
        record = {
            "model": g["model"], "baseId": g["baseId"], "index": i, "verifier": args.model,
            "key": item["key"], "correctLetters": correct,
            "passes": correct == [item["key"]], "keyJudgedCorrect": item["key"] in correct,
            "verdicts": verdicts, "generatorKept": item.get("kept", False),
        }
        with lock:
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            tokens["prompt"] += usage.get("prompt_tokens", 0)
            tokens["completion"] += usage.get("completion_tokens", 0)
        return record

    passed = total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in concurrent.futures.as_completed([pool.submit(work, j) for j in jobs]):
            try:
                r = future.result()
            except RuntimeError as error:
                print(error)
                continue
            total += 1
            passed += r["passes"]
    print(f"verified {total} items, {passed} pass; tokens in={tokens['prompt']} out={tokens['completion']}")


if __name__ == "__main__":
    main()
