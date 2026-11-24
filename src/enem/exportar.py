"""Exporta um classificador do scikit-learn no formato que o app lê.

O app (Logbook, internal/ml/validity) roda o classificador em Go a partir
deste JSON (validity.Classifier). Cada família guarda só o que a previsão
precisa:

- logistic: média e escala do StandardScaler, pesos e viés;
- knn: k, o scaler, os pontos de treino já escalados e os rótulos;
- tree: a árvore, com P(inválida) em cada folha;
- forest: as árvores; P(inválida) é a média delas.
- boosting: as árvores do LightGBM ou do XGBoost com o valor de cada folha; P(inválida) é a sigmoide da soma mais o viés.

proba_exportado faz a mesma conta do Go, em Python puro, e paridade.py
confere que ela bate com o predict_proba do scikit-learn.
"""

import json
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


def _no_lightgbm(no):
    if "leaf_value" in no:
        return {"value": float(no["leaf_value"])}
    return {"feature": int(no["split_feature"]), "threshold": float(no["threshold"]), "strict": False,
            "left": _no_lightgbm(no["left_child"]), "right": _no_lightgbm(no["right_child"])}


def _no_xgboost(no):
    if "leaf" in no:
        return {"value": float(no["leaf"])}
    filhos = {f["nodeid"]: f for f in no["children"]}
    return {"feature": int(no["split"].lstrip("f")), "threshold": float(no["split_condition"]), "strict": True,
            "left": _no_xgboost(filhos[no["yes"]]), "right": _no_xgboost(filhos[no["no"]])}


def _boosting(modelo, familia):
    """Soma das folhas (ja com a taxa de aprendizado) mais o vies; P(invalida) = sigmoide da soma."""
    if familia == "lightgbm":
        info = modelo.booster_.dump_model()["tree_info"]
        return {"trees": [_no_lightgbm(t["tree_structure"]) for t in info], "bias": 0.0}
    booster = modelo.get_booster()
    base = json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"]
    base = float(str(base).strip("[]"))
    return {"trees": [_no_xgboost(json.loads(t)) for t in booster.get_dump(dump_format="json")],
            "bias": math.log(base / (1 - base))}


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
    elif familia in ("lightgbm", "xgboost"):
        c["boosting"] = _boosting(modelo, familia)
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


def _valor(no, x):
    # LightGBM compara em double com <=; XGBoost em float32 com <.
    while no.get("left") is not None:
        v = float(np.float32(x[no["feature"]])) if no["strict"] else float(x[no["feature"]])
        # Os cortes do XGBoost sao valores float32 dos dados: compara float32 com float32, senao o empate erra.
        vai_esquerda = v < float(np.float32(no["threshold"])) if no["strict"] else v <= no["threshold"]
        no = no["left"] if vai_esquerda else no["right"]
    return no["value"]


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
    if c.get("boosting"):
        m = c["boosting"]
        return _sigmoide(m["bias"] + sum(_valor(a, x) for a in m["trees"]))
    raise ValueError("classificador sem logistic, knn, tree, forest ou boosting")
