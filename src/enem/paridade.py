"""Gera o arquivo de paridade que o Logbook usa para testar a inferência em Go.

Treina uma configuração de cada família exportável em dados sintéticos,
exporta no formato do app e grava, para as mesmas linhas, o P(inválida) do
predict_proba do scikit-learn. O teste do Logbook
(internal/ml/validity, TestClassifiersScoreLikeScikitLearn) carrega esses
classificadores e confere que o Go dá o mesmo número.

    python3 src/enem/paridade.py --saida ../Logbook/internal/ml/validity/testdata/sklearn-paridade.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exportar import FEATURE_NAMES, exportar, proba_exportado  # noqa: E402
from treino import familias  # noqa: E402

EXPORTAVEIS = ("logistic_regression", "knn", "decision_tree", "random_forest")


def dados_sinteticos(n=240, semente=7):
    rng = np.random.default_rng(semente)
    x = rng.normal(size=(n, len(FEATURE_NAMES)))
    x[:, 6:] = np.abs(x[:, 6:]) * 2 + 1  # contagens de palavras em log
    logito = -1.5 * x[:, 1] + 0.8 * x[:, 2] - 0.6 * x[:, 3] + rng.normal(scale=0.7, size=n)
    return x, logito > 0.2


def gerar(semente=7):
    x, y = dados_sinteticos(semente=semente)
    treino, linhas = x[:200], x[200:]
    modelos = []
    for familia in familias():
        if familia["nome"] not in EXPORTAVEIS:
            continue
        params, fabrica = familia["configs"][1]
        modelo = fabrica().fit(treino, y[:200])
        classificador = exportar(modelo, familia["nome"], params, 0.5)
        sk = modelo.predict_proba(linhas)[:, 1]
        py = np.array([proba_exportado(classificador, r) for r in linhas])
        if np.max(np.abs(sk - py)) > 1e-9:
            raise AssertionError(f"{familia['nome']}: a conta exportada difere do scikit-learn ({np.max(np.abs(sk - py))})")
        modelos.append({"classifier": classificador, "proba": [float(p) for p in sk]})
    return {"rows": [[float(v) for v in r] for r in linhas], "models": modelos}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--saida", type=Path, required=True)
    args = ap.parse_args()
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    args.saida.write_text(json.dumps(gerar(), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"gravei {args.saida}")


if __name__ == "__main__":
    main()
