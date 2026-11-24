"""Exporta um classificador do scikit-learn no formato que o app lê.

O app (Logbook, internal/ml/validity) roda o classificador em Go a partir
deste JSON (validity.Classifier). Cada família guarda só o que a previsão
precisa:

- logistic: média e escala do StandardScaler, pesos e viés;
- knn: k, o scaler, os pontos de treino já escalados e os rótulos;
- tree: a árvore, com P(inválida) em cada folha;
- forest: as árvores; P(inválida) é a média delas.

proba_exportado faz a mesma conta do Go, em Python puro, e paridade.py
confere que ela bate com o predict_proba do scikit-learn.
"""

import math

import numpy as np

FEATURE_NAMES = [
    "cos_question_stem", "cos_answer_correct", "cos_answer_best_wrong", "margin_correct_minus_wrong",
    "cos_pair_base", "cos_question_answer", "log_question_words", "log_answer_words",
]


def _scaler(scaler):
    return {"mean": [float(v) for v in scaler.mean_], "scale": [float(v) for v in scaler.scale_]}


def _arvore(estimador):
    t = estimador.tree_
    invalida = list(estimador.classes_).index(True) if True in list(estimador.classes_) else None

    def no(i):
        valores = t.value[i][0]
        total = float(np.sum(valores))
        proba = float(valores[invalida] / total) if invalida is not None and total else 0.0
        if t.children_left[i] == -1:
            return {"feature": 0, "threshold": 0.0, "proba": proba}
        return {"feature": int(t.feature[i]), "threshold": float(t.threshold[i]), "proba": proba,
                "left": no(t.children_left[i]), "right": no(t.children_right[i])}

    return no(0)


def exportar(modelo, familia, params, limiar, nomes=None):
    """Converte o modelo treinado (Escalado, árvore ou floresta) em validity.Classifier."""
    c = {"family": familia, "params": params, "threshold": float(limiar), "featureNames": list(nomes or FEATURE_NAMES)}
    if familia == "logistic_regression":
        lr = modelo.modelo
        positivo = list(lr.classes_).index(True)
        sinal = 1.0 if positivo == 1 else -1.0
        c["logistic"] = {"scaler": _scaler(modelo.scaler),
                         "weights": [sinal * float(w) for w in lr.coef_[0]],
                         "bias": sinal * float(lr.intercept_[0])}
    elif familia == "knn":
        knn = modelo.modelo
        c["knn"] = {"k": int(knn.n_neighbors), "scaler": _scaler(modelo.scaler),
                    "points": [[float(v) for v in p] for p in knn._fit_X],
                    "labels": [bool(knn.classes_[i]) for i in knn._y]}
    elif familia == "decision_tree":
        c["tree"] = {"root": _arvore(modelo)}
    elif familia == "random_forest":
        c["forest"] = {"trees": [_arvore(e) for e in modelo.estimators_]}
    else:
        raise ValueError(f"a família {familia} não pode ser exportada para o app")
    return c


def _escala(s, x):
    return [(v - m) / e for v, m, e in zip(x, s["mean"], s["scale"])]


def _sigmoide(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def _folha(no, x):
    # Como o scikit-learn (e o Go), compara o atributo convertido para float32.
    while no.get("left") is not None:
        no = no["left"] if float(np.float32(x[no["feature"]])) <= no["threshold"] else no["right"]
    return no["proba"]


def proba_exportado(c, x):
    """P(inválida) de um vetor de atributos, com a mesma conta do app."""
    if c.get("logistic"):
        m = c["logistic"]
        z = _escala(m["scaler"], x)
        return _sigmoide(m["bias"] + sum(w * v for w, v in zip(m["weights"], z)))
    if c.get("knn"):
        m = c["knn"]
        z = _escala(m["scaler"], x)
        dist = sorted((sum((p - v) ** 2 for p, v in zip(ponto, z)), i, m["labels"][i])
                      for i, ponto in enumerate(m["points"]))
        k = min(m["k"], len(dist))
        return sum(1 for _, _, inv in dist[:k] if inv) / k
    if c.get("tree"):
        return _folha(c["tree"]["root"], x)
    if c.get("forest"):
        arvores = c["forest"]["trees"]
        return sum(_folha(a, x) for a in arvores) / len(arvores)
    raise ValueError("classificador sem logistic, knn, tree ou forest")
