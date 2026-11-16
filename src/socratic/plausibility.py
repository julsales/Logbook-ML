#!/usr/bin/env python3
"""Conta a planilha de plausibilidade preenchida e grava socratic-plausibility.json
em data/ (o dashboard lê esse arquivo). Meta da spec: ≥ 60%.

Uso (da raiz do Logbook): python3 src/socratic/plausibility.py
"""

import argparse
import csv
import json
from pathlib import Path

TARGET = 0.60
YES = {"1", "sim", "s", "yes", "y", "true"}
NO = {"0", "não", "nao", "n", "no", "false"}


def score(rows):
    judged = [r["plausivel"].strip().lower() for r in rows if r.get("plausivel", "").strip()]
    bad = [v for v in judged if v not in YES | NO]
    if bad:
        raise SystemExit(f"valores inválidos em 'plausivel': {sorted(set(bad))}")
    plausible = sum(v in YES for v in judged)
    rate = plausible / len(judged) if judged else None
    return {"sampled": len(rows), "judged": len(judged), "plausible": plausible, "rate": rate,
            "target": TARGET, "meetsTarget": rate is not None and rate >= TARGET and len(judged) == len(rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sheet", default="data/labeling/socratic-plausibility.csv")
    p.add_argument("--out", default="data/socratic-plausibility.json")
    args = p.parse_args()
    with open(args.sheet, encoding="utf-8", newline="") as f:
        report = score(list(csv.DictReader(f)))
    # A aprovação vale só para os dados de treino em que a amostra foi sorteada.
    sha = Path(args.sheet + ".sha256")
    report["trainSha256"] = sha.read_text().strip() if sha.exists() else None
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["meetsTarget"]:
        print("plausibilidade abaixo da meta ou planilha incompleta: não treine ainda (portão da semana 10)")


if __name__ == "__main__":
    main()
