#!/usr/bin/env python3
"""Baixa o facat/Socratic, inverte os papéis, filtra e divide 90/5/5 por conversa.

Uso (da raiz do logbook-ml):
  python3 training/socratic/prepare.py
Escreve train.jsonl, validation.jsonl e test.jsonl em data/socratic/ (fora do git,
reproduzível pela semente), as contagens em socratic-data-stats.json e a planilha
labeling/socratic-plausibility.csv (100 perguntas para a checagem humana, coluna
"plausivel" vazia). As duas últimas entram no git.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import socratic_data as sd  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="facat/Socratic")
    p.add_argument("--split", default="train", help="split do dataset no Hugging Face")
    p.add_argument("--out", default="data/socratic")
    p.add_argument("--seed", type=int, default=20261110)
    p.add_argument("--plausibility", type=int, default=100)
    p.add_argument("--sheet", default="labeling/socratic-plausibility.csv")
    p.add_argument("--stats", default="socratic-data-stats.json")
    args = p.parse_args()

    from datasets import load_dataset  # só aqui, para os testes não precisarem dele

    ds = load_dataset(args.dataset, split=args.split)
    splits, stats = sd.prepare(ds, args.seed)
    if stats["kept"] == 0:
        sample = json.dumps(ds[0], ensure_ascii=False)[:800]
        raise SystemExit(f"nenhuma conversa aproveitada; formato não reconhecido? primeiro registro:\n{sample}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats.update({"dataset": args.dataset, "seed": args.seed, "target_conversations": 4214})
    Path(args.stats).write_text(json.dumps(stats, indent=2), encoding="utf-8")

    rows = sd.plausibility_sample(splits["train"], args.plausibility, args.seed)
    sheet = Path(args.sheet)
    if sheet.exists():
        print(f"{sheet} já existe; não sobrescrevi (pode ter notas preenchidas)")
        print(json.dumps(stats, indent=2))
        return
    sheet.parent.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "contexto_aluno", "pergunta_tutor", "plausivel"])
        w.writeheader()
        w.writerows(rows)

    print(json.dumps(stats, indent=2))
    print(f"planilha de plausibilidade: {sheet} (preencha 'plausivel' com 1/0)")


if __name__ == "__main__":
    main()
