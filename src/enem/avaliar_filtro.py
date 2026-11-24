#!/usr/bin/env python3
"""Avaliação com e sem o modelo auxiliar ENEM, repetível (RF06).

Compara, nas questões derivadas do conjunto de teste (2024), servir tudo o que o gerador
produz só com o prompt (sem o modelo) com servir só o que o classificador aprova (com o modelo).
A qualidade é o rótulo de cada item: veredito de pessoas (humano) ou do verificador (silver, só
para testar o pipeline). Por área e no total:

- válidas servidas: fração das questões servidas que são válidas (sem e com o modelo) e o ganho;
- rejeição: fração das questões que o modelo bloqueia;
- válidas mantidas e inválidas bloqueadas.

O IC de 95% sorteia questões-base inteiras (bootstrap com semente fixa). O manifesto guarda o
hash das entradas, a semente e o commit, para repetir a rodada com o modelo final trocando só os
arquivos de entrada.

Uso:
  python3 src/enem/avaliar_filtro.py --features F.jsonl --modelo validity-model.json --saida OUT.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exportar import proba_exportado  # noqa: E402

SEMENTE = 20261124
AREAS = ("linguagens", "humanas", "natureza", "matematica")


def sha256(caminho):
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def ler_jsonl(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def metricas_do_grupo(invalida, rejeitada):
    """Contas de um conjunto de itens: invalida e rejeitada são vetores booleanos."""
    n = len(invalida)
    servidas = ~rejeitada
    razao = lambda a, b: float(a / b) if b else float("nan")
    validas, invalidas = int((~invalida).sum()), int(invalida.sum())
    return {
        "generated": n,
        "invalidServedWithout": razao(invalidas, n),
        "validServedWithout": razao(validas, n),
        "served": int(servidas.sum()),
        "validServedWith": razao(int((servidas & ~invalida).sum()), int(servidas.sum())),
        "rejectionRate": razao(int(rejeitada.sum()), n),
        "validKept": razao(int((servidas & ~invalida).sum()), validas),
        "invalidBlocked": razao(int((rejeitada & invalida).sum()), invalidas),
    }


def sem_nan(valor):
    """JSON válido: NaN (grupo vazio, por exemplo nenhuma questão servida) vira null."""
    if isinstance(valor, float) and np.isnan(valor):
        return None
    if isinstance(valor, dict):
        return {k: sem_nan(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [sem_nan(v) for v in valor]
    return valor


def pct(v, sinal=False):
    return "–" if v is None or np.isnan(v) else (f"{v:+.1%}" if sinal else f"{v:.1%}")


def auc(invalida, proba):
    """ROC-AUC de invalida contra a probabilidade; NaN com uma classe só."""
    return float(roc_auc_score(invalida, proba)) if 0 < invalida.sum() < len(invalida) else float("nan")


def ic(valores, nivel=0.95):
    v = np.array([x for x in valores if not np.isnan(x)])
    if not len(v):
        return None
    cauda = (1 - nivel) / 2 * 100
    return [float(np.percentile(v, cauda)), float(np.percentile(v, 100 - cauda))]


def avaliar(exemplos, classificador, split="test", n_boot=1000, semente=SEMENTE):
    linhas = [e for e in exemplos if e["split"] == split]
    if not linhas:
        raise ValueError(f"nenhum exemplo com split={split!r}")
    limiar = classificador["threshold"]
    proba = np.array([proba_exportado(classificador, e["features"]) for e in linhas])
    invalida = np.array([bool(e["invalid"]) for e in linhas])
    rejeitada = proba >= limiar
    area = np.array([e.get("area", "") for e in linhas])
    base = np.array([e["baseId"] for e in linhas])
    rng = np.random.default_rng(semente)

    escopos = {"all": np.ones(len(linhas), dtype=bool)}
    for a in AREAS:
        if (area == a).any():
            escopos[a] = area == a
    saida = {}
    for nome, mascara in escopos.items():
        m = metricas_do_grupo(invalida[mascara], rejeitada[mascara])
        m["gain"] = m["validServedWith"] - m["validServedWithout"]
        m["rocAuc"] = auc(invalida[mascara], proba[mascara])
        bases = sorted(set(base[mascara]))
        idx = [np.where(mascara & (base == b))[0] for b in bases]
        amostras = {"validServedWith": [], "gain": [], "rejectionRate": [], "rocAuc": []}
        for _ in range(n_boot):
            ii = np.concatenate([idx[s] for s in rng.integers(0, len(bases), len(bases))])
            r = metricas_do_grupo(invalida[ii], rejeitada[ii])
            amostras["validServedWith"].append(r["validServedWith"])
            amostras["rejectionRate"].append(r["rejectionRate"])
            amostras["rocAuc"].append(auc(invalida[ii], proba[ii]))
            amostras["gain"].append(r["validServedWith"] - r["validServedWithout"])
        m["ci95"] = {k: ic(v) for k, v in amostras.items()}
        m["baseQuestions"] = len(bases)
        saida[nome] = m
    return {"split": split, "threshold": float(limiar), "family": classificador.get("family", ""),
            "bootstrap": {"resamples": n_boot, "seed": semente, "unit": "base question"}, "scopes": saida}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", type=Path, required=True, help="features.jsonl do lote (itemId, split, area, baseId, features, invalid)")
    ap.add_argument("--modelo", type=Path, required=True, help="validity-model.json do classificador")
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--semente", type=int, default=SEMENTE)
    ap.add_argument("--label-source", choices=("human", "silver"), default=None,
                    help="padrão: o labelSource do validity-report.json ao lado do modelo, ou human")
    ap.add_argument("--commit", default="", help="commit deste repositório (o avaliar_filtro.sh preenche)")
    a = ap.parse_args(argv)

    classificador = json.loads(a.modelo.read_text(encoding="utf-8"))
    relatorio = a.modelo.with_name("validity-report.json")
    origem = a.label_source or (json.loads(relatorio.read_text(encoding="utf-8")).get("labelSource")
                                if relatorio.is_file() else None) or "human"
    resultado = avaliar(ler_jsonl(a.features), classificador, a.split, a.n_boot, a.semente)
    resultado.update({
        "labelSource": origem, "finalResult": origem == "human",
        # Os rótulos podem ser humanos, mas as questões são geradas por LLM: o conjunto é sintético.
        "real": False,
        "manifest": {"featuresSha256": sha256(a.features), "modelSha256": sha256(a.modelo), "commit": a.commit,
                     "seed": a.semente},
    })
    a.saida.parent.mkdir(parents=True, exist_ok=True)
    a.saida.write_text(json.dumps(sem_nan(resultado), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")

    print(f"origem dos rótulos: {origem}" + ("" if origem == "human" else "  (teste do pipeline, não é resultado)"))
    print(f"{'escopo':12} {'geradas':>7} {'servidas':>8} {'sem modelo':>11} {'com modelo':>11} {'ganho':>8} {'rejeição':>9}   IC95% do ganho")
    for nome, m in resultado["scopes"].items():
        lo, hi = m["ci95"]["gain"] or (float("nan"), float("nan"))
        alo, ahi = m["ci95"]["rocAuc"] or (float("nan"), float("nan"))
        print(f"{nome:12} {m['generated']:7d} {m['served']:8d} {pct(m['validServedWithout']):>11} "
              f"{pct(m['validServedWith']):>11} {pct(m['gain'], True):>8} {pct(m['rejectionRate']):>9}   "
              f"[{pct(lo, True)}, {pct(hi, True)}]   ROC-AUC {m['rocAuc']:.2f} [{alo:.2f}, {ahi:.2f}]")
    print(f"escreveu {a.saida}")


if __name__ == "__main__":
    main()
