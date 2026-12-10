"""Compara os juízes guardados em <lote>/juizes/*.jsonl contra os rótulos humanos do lote (ADR 0029).

Para cada juiz: quanto o veredito dele sozinho aceita, quantas inválidas sobram entre as aceitas e quantas havia entre
as rejeitadas (dev e teste 2024), e o ROC-AUC de uma regressão logística com área + os 11 atributos do juiz (CV agrupada
por questão-base no dev; teste 2024 com IC bootstrap). Só relatório: não escolhe nem muda o modelo exportado.

    python3 src/enem/compara_juizes.py data/input-humano/lote-py --saida data/juizes-report.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atributos_juiz  # noqa: E402

AREAS = ("linguagens", "humanas", "natureza", "matematica")
SEMENTE = 0


def _auc(y, p):
    y = np.asarray(y, dtype=bool)
    return None if y.all() or not y.any() else float(roc_auc_score(y, p))


def _ic(y, p, n=1000):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.RandomState(SEMENTE)
    vals = [v for v in (_auc(y[k], p[k]) for k in (rng.randint(0, len(y), len(y)) for _ in range(n))) if v is not None]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def _x(item, veredito):
    return [float(item["area"] == a) for a in AREAS] + atributos_juiz.atributos(veredito, item["derivedKey"])


def _filtro(itens, vereditos):
    aceitas = [i for i in itens if (vereditos.get(i["itemId"]) or {}).get("passes")]
    rejeitadas = [i for i in itens if i not in aceitas]
    taxa = lambda xs: sum(not i["questaoValida"] for i in xs) / len(xs) if xs else None
    return {"itens": len(itens), "aceita": len(aceitas) / len(itens) if itens else None,
            "invalidasSemFiltro": taxa(itens), "invalidasServidas": taxa(aceitas),
            "invalidasEntreRejeitadas": taxa(rejeitadas)}


def comparar(lote, juizes=None):
    lote = Path(lote)
    itens = [json.loads(l) for l in open(lote / "labelled.jsonl", encoding="utf-8") if l.strip()]
    dev = [i for i in itens if i["split"] == "dev"]
    teste = [i for i in itens if i["split"] == "test"]
    nomes = juizes or sorted(p.stem for p in (lote / atributos_juiz.PASTA).glob("*.jsonl"))
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    bases = sorted({i["baseId"] for i in dev})
    np.random.RandomState(SEMENTE).shuffle(bases)
    fold = {b: k % 5 for k, b in enumerate(bases)}
    f = np.array([fold[i["baseId"]] for i in dev])
    y, yt = np.array([not i["questaoValida"] for i in dev]), np.array([not i["questaoValida"] for i in teste])
    saida = []
    for nome in nomes:
        v = atributos_juiz.ler(lote / atributos_juiz.PASTA / f"{nome}.jsonl")
        x = np.array([_x(i, v.get(i["itemId"])) for i in dev])
        xt = np.array([_x(i, v.get(i["itemId"])) for i in teste])
        oof = np.zeros(len(y))
        for k in range(5):
            oof[f == k] = mk().fit(x[f != k], y[f != k]).predict_proba(x[f == k])[:, 1]
        pt = mk().fit(x, y).predict_proba(xt)[:, 1]
        algum = next(iter(v.values()), {})
        saida.append({"juiz": nome, "local": nome in atributos_juiz.JUIZES_LOCAIS,
                      "ollama": atributos_juiz.JUIZES_LOCAIS.get(nome), "comRaciocinio": algum.get("pensar", True),
                      "vereditos": sum(1 for i in itens if i["itemId"] in v),
                      "cvRocAuc": _auc(y, oof), "testRocAuc": _auc(yt, pt), "testRocAucIc": _ic(yt, pt),
                      "dev": _filtro(dev, v), "teste": _filtro(teste, v)})
    xa = np.array([[float(i["area"] == a) for a in AREAS] for i in dev])
    xat = np.array([[float(i["area"] == a) for a in AREAS] for i in teste])
    oof = np.zeros(len(y))
    for k in range(5):
        oof[f == k] = mk().fit(xa[f != k], y[f != k]).predict_proba(xa[f == k])[:, 1]
    pt = mk().fit(xa, y).predict_proba(xat)[:, 1]
    return {"lote": lote.name, "devItems": len(dev), "testItems": len(teste), "prompt": atributos_juiz.versao_do_prompt(),
            "baseline": {"cvRocAuc": _auc(y, oof), "testRocAuc": _auc(yt, pt), "testRocAucIc": _ic(yt, pt)},
            "juizes": saida}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("lote", type=Path)
    ap.add_argument("--saida", type=Path, required=True)
    args = ap.parse_args(argv)
    r = comparar(args.lote)
    args.saida.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"área sozinha: teste {r['baseline']['testRocAuc']:.2f}")
    for j in r["juizes"]:
        print(f"{j['juiz']:28} CV {j['cvRocAuc']:.2f} teste {j['testRocAuc']:.2f} aceita(dev) {j['dev']['aceita']:.2f} "
              f"inválidas servidas(dev) {j['dev']['invalidasServidas'] or 0:.2f}")
    print(f"escreveu {args.saida}")


if __name__ == "__main__":
    main()
