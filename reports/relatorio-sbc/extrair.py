"""Traz para resultados/ o que o relatório usa de execuções já feitas do pipeline. Não treina nada.

Lê a pasta de uma rodada (data/.work/<rodada>/ do pipeline: validity-report.json, validity-model.json,
features.jsonl e filtro-eval.json) e grava resultados/treino-<nome>.json com o relatório original e, para o modelo exportado (o que a
validação cruzada escolheu), o que se calcula só aplicando o modelo salvo:

- ROC-AUC no teste, com IC de 95% por bootstrap sobre as questões-base, e a diferença pareada para o prior por área;
- ROC-AUC no próprio desenvolvimento (o que o modelo faz nos dados em que treinou, para ver o sobreajuste);
- a curva precisão x recall no teste.

Uso (precisa de numpy):
  python3 reports/relatorio-sbc/extrair.py --enem <árvore>/src/enem nome=<pasta da rodada> [nome=<pasta> ...]
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

N_BOOT = 2000
ALISAMENTO = 5.0  # o mesmo de treino.PRIOR_ALISAMENTO


def auc(y, s):
    """ROC-AUC: chance de um inválido ter nota maior que um válido (empate vale meio)."""
    y, s = np.asarray(y, dtype=bool), np.asarray(s, dtype=float)
    pos, neg = s[y], s[~y]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def curva_pr(y, p):
    y, p = np.asarray(y, dtype=bool), np.asarray(p, dtype=float)
    ordem = np.argsort(-p, kind="stable")
    p, yy = p[ordem], y[ordem]
    ultimo = np.append(p[1:] != p[:-1], True)
    tp, fp = np.cumsum(yy)[ultimo], np.cumsum(~yy)[ultimo]
    return {"prevalence": float(y.mean()), "recall": [0.0, *(tp / y.sum()).tolist()],
            "precision": [1.0, *(tp / (tp + fp)).tolist()]}


def extrair(nome, pasta, proba_exportado):
    pasta = Path(pasta)
    relatorio = json.loads((pasta / "validity-report.json").read_text(encoding="utf-8"))
    modelo = json.loads((pasta / "validity-model.json").read_text(encoding="utf-8"))
    linhas = [json.loads(l) for l in (pasta / "features.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev = [e for e in linhas if e["split"] == "dev"]
    teste = [e for e in linhas if e["split"] == "test"]
    y_dev = np.array([bool(e["invalid"]) for e in dev])
    y = np.array([bool(e["invalid"]) for e in teste])
    p = np.array([proba_exportado(modelo, e["features"]) for e in teste])
    p_dev = np.array([proba_exportado(modelo, e["features"]) for e in dev])

    total, invalidas = {}, {}
    for e, v in zip(dev, y_dev):
        k = (e["area"], e.get("lote"))
        total[k], invalidas[k] = total.get(k, 0) + 1, invalidas.get(k, 0) + int(v)
    prior = np.array([(invalidas.get(k, 0) + ALISAMENTO * y_dev.mean()) / (total.get(k, 0) + ALISAMENTO)
                      for k in ((e["area"], e.get("lote")) for e in teste)])

    escolhido = next(r for r in relatorio["results"] if r["family"] == relatorio["selected"])
    # O modelo salvo tem de reproduzir o que a rodada gravou.
    assert abs(auc(y, p) - escolhido["test"]["rocAuc"]) < 1e-6, (auc(y, p), escolhido["test"]["rocAuc"])
    assert abs(auc(y, prior) - relatorio["priorBaseline"]["testRocAuc"]) < 1e-6

    grupos = np.array([e["baseId"] for e in teste])
    indices = [np.where(grupos == g)[0] for g in sorted(set(grupos))]
    rng = np.random.default_rng(relatorio["seed"])
    aucs, deltas = [], []
    for _ in range(N_BOOT):
        ii = np.concatenate([indices[s] for s in rng.integers(0, len(indices), len(indices))])
        if y[ii].all() or not y[ii].any():
            continue
        aucs.append(auc(y[ii], p[ii]))
        deltas.append(aucs[-1] - auc(y[ii], prior[ii]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    filtro = pasta / "filtro-eval.json"
    filtro_json = json.loads(filtro.read_text(encoding="utf-8")) if filtro.exists() else None
    quando = datetime.datetime.fromtimestamp((pasta / "validity-report.json").stat().st_mtime, datetime.timezone.utc)
    return {
        "nome": nome, "rodada": pasta.name, "gravadoEm": quando.strftime("%Y-%m-%dT%H:%MZ"),
        "nAtributos": len(linhas[0]["features"]), "relatorio": relatorio,
        "priorTeste": auc(y, prior),
        "filtro": filtro_json["scopes"]["all"] if filtro_json else None,
        "bestOfN": filtro_json.get("bestOfN") if filtro_json else None,
        "escolhido": {"rocAuc": auc(y, p), "ic95": q(aucs), "deltaPrior": auc(y, p) - auc(y, prior),
                      "deltaPriorIc95": q(deltas), "devRocAuc": auc(y_dev, p_dev), "prCurve": curva_pr(y, p)},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--enem", type=Path, required=True, help="pasta src/enem com o exportar.py")
    ap.add_argument("rodadas", nargs="+", metavar="nome=pasta")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(args.enem.resolve()))
    from exportar import proba_exportado

    destino = Path(__file__).resolve().parent / "resultados"
    for item in args.rodadas:
        nome, _, pasta = item.partition("=")
        saida = extrair(nome, pasta, proba_exportado)
        (destino / f"treino-{nome}.json").write_text(
            json.dumps(saida, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        e = saida["escolhido"]
        print(f"{nome}: {saida['relatorio']['selected']} teste {e['rocAuc']:.3f} {np.round(e['ic95'], 2)} "
              f"delta {e['deltaPrior']:+.3f} {np.round(e['deltaPriorIc95'], 2)} dev {e['devRocAuc']:.3f}")


if __name__ == "__main__":
    main()
