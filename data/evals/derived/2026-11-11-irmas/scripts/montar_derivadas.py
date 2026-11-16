#!/usr/bin/env python3
"""Turn generator + verifier output into derive-generate's JSONL (one
Generation per model and base) keeping only verified items, for label-export."""
import argparse, json

p = argparse.ArgumentParser()
p.add_argument("--items", required=True)
p.add_argument("--verification", required=True)
p.add_argument("--base", default="ml/experiments/base-questions.jsonl")
p.add_argument("--out", required=True)
a = p.parse_args()
bases = {}
for l in open(a.base, encoding="utf-8"):
    b = json.loads(l)
    bases[b["question"]["id"]] = b
ver = {}
for l in open(a.verification, encoding="utf-8"):
    r = json.loads(l)
    ver[(r["model"], r["baseId"], r["index"])] = r
n_items = n_kept = 0
with open(a.out, "w", encoding="utf-8") as out:
    for l in open(a.items, encoding="utf-8"):
        g = json.loads(l)
        b = bases[g["baseId"]]
        pairs = []
        for i, it in enumerate(g.get("items") or []):
            n_items += 1
            v = ver.get((g["model"], g["baseId"], i))
            if not v or not v["passes"]:
                continue
            pairs.append({
                "question": it["question"], "alternatives": it["alternatives"], "key": it["key"],
                "answer": it["alternatives"]["ABCDE".index(it["key"])], "context": g.get("textoBase", ""),
                "signals": {"skill": it.get("habilidade", ""), "quote": it.get("trecho", ""), "quoteFound": it.get("trechoOk", False),
                            "computed": it.get("computed", False), "maxSimilarity": it.get("maxSimKey", 0),
                            "solverPick": it.get("solverPick", ""), "verifier": v["verifier"], "verifierCorrect": v["correctLetters"]},
            })
        n_kept += len(pairs)
        out.write(json.dumps({"baseId": g["baseId"], "split": b["split"], "area": b["question"]["area"], "model": g["model"],
                              "pairs": pairs, "formatValid": bool(g.get("items")), "diverse": g.get("diverse", False),
                              "seconds": g.get("seconds", 0), "synthetic": True}, ensure_ascii=False) + "\n")
print(f"{n_items} items, {n_kept} verified kept")
