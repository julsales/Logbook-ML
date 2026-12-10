"""Treino do classificador questao_valida (RF04) do modelo ENEM.

Lê só dados versionados neste repositório: data/features.jsonl, que o
Logbook escreve com `logbook-ml classify-features` (os atributos são
calculados pelo mesmo código Go que o app usa para filtrar as questões).
Não importa nada do Logbook.

Compara dois baselines (classe majoritária e regra de similaridade) com
Regressão Logística, KNN, Árvore de Decisão e Random Forest:

- holdout: desenvolvimento = 2009–2017, 2022, 2023 e 2025; teste = 2024,
  usado uma única vez, depois da escolha;
- k-fold agrupado (5 folds) no desenvolvimento, com as questões derivadas
  da mesma questão-base sempre no mesmo fold, para a busca em grade e o
  limiar de decisão;
- leave-one-group-out (deixa uma questão-base de fora por vez) no
  desenvolvimento, como estimativa extra da melhor configuração de cada família
  (`logo` no relatório; a grade inteira fica em `grid`).

O modelo escolhido pela validação cruzada sai em data/validity-model.json,
no formato que o app lê (validity.Classifier). O Logbook empacota esse
arquivo com as questões do ENEM (`logbook-ml enem-model-pack`) no modelo
que o aluno baixa, e roda a inferência em Go.

Saídas em data/: validity-report.json, validity-model.json e enem-eval.json.
"""

import argparse
import warnings
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exportar import FEATURE_NAMES, exportar  # noqa: E402

SPLIT_DEV, SPLIT_TEST = "dev", "test"
AUC_MINIMA = 0.55  # abaixo disso o ROC-AUC fora do fold nao se distingue do acaso (0,5)
REJEICAO_MAXIMA = 0.90  # filtro que rejeita mais que isso so esta descartando tudo
MARGEM_SOBRE_PRIOR = 0.03  # o modelo precisa passar do baseline area x lote por pelo menos isso (ROC-AUC de CV)
PRIOR_ALISAMENTO = 5.0  # pseudo-contagens da taxa global nas chaves com poucos itens
RECALL_ALVO = 0.80  # regra "recall": recall mínimo da classe inválida
# Regra do limiar (ADR 0029). "aceite" (padrão): o limiar deixa passar ACEITE_ALVO das questões do dev, fora do fold;
# com sinal fraco, a regra "recall" rejeitava ~90% e o app quase sempre servia a original do ENEM.
REGRA_LIMIAR = os.environ.get("REGRA_LIMIAR", "aceite").strip().lower() or "aceite"
ACEITE_ALVO = float(os.environ.get("ACEITE_ALVO") or 0.80)
SEMENTE = 20261020


# ---------------------------------------------------------------- modelos

class Majoritaria:
    """Baseline: sempre a proporção de inválidas do treino."""

    def fit(self, x, y):
        self.p = float(np.mean(y))
        return self

    def predict_proba(self, x):
        p = np.full(len(x), self.p)
        return np.column_stack([1 - p, p])


class RegraSimilaridade:
    """Baseline: inválida quando a resposta está longe da alternativa certa
    (cos_answer_correct ≤ corte); o corte é o valor do treino com melhor F1."""

    atributo = 1

    def __init__(self, atributo=1):
        self.atributo = atributo

    def fit(self, x, y):
        valores = np.sort(x[:, self.atributo])
        melhor = -1.0
        for corte in valores:
            f1 = metricas(y, (x[:, self.atributo] <= corte).astype(float), 0.5)["f1"]
            if f1 > melhor:
                melhor, self.corte = f1, corte
        return self

    def predict_proba(self, x):
        p = (x[:, self.atributo] <= self.corte).astype(float)
        return np.column_stack([1 - p, p])


class Escalado:
    """StandardScaler + modelo, guardando o scaler para a exportação."""

    def __init__(self, modelo):
        self.modelo = modelo

    def fit(self, x, y):
        self.scaler = StandardScaler().fit(x)
        self.modelo.fit(self.scaler.transform(x), y)
        return self

    def predict_proba(self, x):
        return self.modelo.predict_proba(self.scaler.transform(x))


def familias(semente=SEMENTE, nomes=None):
    """Os baselines e as grades de hiperparâmetros comparadas no RF04."""
    grade = lambda nome, itens: {"nome": nome, "baseline": False, "configs": itens}
    baselines = [{"nome": "majority", "baseline": True, "configs": [("prior", Majoritaria)]}]
    if nomes is None or FEATURE_NAMES[1] in nomes:
        col_sim = 1 if nomes is None else list(nomes).index(FEATURE_NAMES[1])
        baselines.append({"nome": "similarity_rule", "baseline": True,
                          "configs": [(f"{FEATURE_NAMES[1]} cut", lambda c=col_sim: RegraSimilaridade(c))]})
    return baselines + [
        grade("logistic_regression", [
            (f"C={c:g}", lambda c=c: Escalado(LogisticRegression(C=c, max_iter=5000)))
            for c in (0.01, 0.1, 1, 10)]),
        grade("knn", [
            (f"k={k}", lambda k=k: Escalado(KNeighborsClassifier(n_neighbors=k)))
            for k in (3, 5, 9, 15)]),
        grade("decision_tree", [
            (f"max_depth={d},min_leaf=5",
             lambda d=d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=5, random_state=semente))
            for d in (2, 3, 4, 6)]),
        grade("random_forest", [
            (f"n_estimators={n},max_depth={d},min_leaf=3",
             lambda n=n, d=d: RandomForestClassifier(n_estimators=n, max_depth=d, min_samples_leaf=3,
                                                      random_state=semente, n_jobs=1))
            for n in (50, 200) for d in (3, 6)]),
        grade("lightgbm", [
            (f"n_estimators={n},max_depth={d},learning_rate=0.05",
             lambda n=n, d=d: LGBMClassifier(n_estimators=n, max_depth=d, num_leaves=2 ** d, learning_rate=0.05,
                                             min_child_samples=10, random_state=semente, n_jobs=1, verbose=-1))
            for n in (100, 300) for d in (2, 3)]),
        grade("xgboost", [
            (f"n_estimators={n},max_depth={d},learning_rate=0.05",
             lambda n=n, d=d: XGBClassifier(n_estimators=n, max_depth=d, learning_rate=0.05, min_child_weight=2,
                                            tree_method="hist", random_state=semente, n_jobs=1))
            for n in (100, 300) for d in (2, 3)]),
    ]


# ---------------------------------------------------------------- métricas

def metricas(y, proba, limiar):
    """Métricas da classe inválida (positiva), como no contrato da trilha."""
    y = np.asarray(y, dtype=bool)
    proba = np.asarray(proba, dtype=float)
    pred = proba >= limiar
    tp = int(np.sum(pred & y)); fp = int(np.sum(pred & ~y)); fn = int(np.sum(~pred & y)); tn = int(np.sum(~pred & ~y))
    precisao = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precisao * recall / (precisao + recall) if precisao + recall else 0.0
    pr_auc = float(average_precision_score(y, proba)) if y.any() else 0.0
    brier = float(np.mean((proba - y) ** 2)) if len(y) else 0.0
    roc_auc = float(roc_auc_score(y, proba)) if y.any() and not y.all() else None
    return {"n": int(len(y)), "f1": f1, "precision": precisao, "recall": recall, "prAuc": pr_auc, "brier": brier,
            "rocAuc": roc_auc, "rejectionRate": float(np.mean(pred)) if len(y) else 0.0,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def curva_pr(y, proba, max_pontos=50):
    """Curva precisão × recall da classe inválida, com no máximo max_pontos pontos (cabe no relatório).

    Um ponto por limiar distinto, do mais alto ao mais baixo, começando em recall 0 e precisão 1 como o
    scikit-learn. Devolve {"n", "prevalence", "recall": [...], "precision": [...]}; sem inválidas, as listas vêm vazias."""
    y = np.asarray(y, dtype=bool)
    proba = np.asarray(proba, dtype=float)
    saida = {"n": int(len(y)), "prevalence": float(np.mean(y)) if len(y) else 0.0, "recall": [], "precision": []}
    if not y.any():
        return saida
    ordem = np.argsort(-proba, kind="stable")
    p, yy = proba[ordem], y[ordem]
    ultimo = np.append(p[1:] != p[:-1], True)  # o último exemplo de cada limiar distinto
    tp = np.cumsum(yy)[ultimo]
    fp = np.cumsum(~yy)[ultimo]
    recall = np.concatenate([[0.0], tp / y.sum()])
    precisao = np.concatenate([[1.0], tp / (tp + fp)])
    if len(recall) > max_pontos:
        escolhidos = np.unique(np.linspace(0, len(recall) - 1, max_pontos).round().astype(int))
        recall, precisao = recall[escolhidos], precisao[escolhidos]
    saida["recall"] = [round(float(v), 4) for v in recall]
    saida["precision"] = [round(float(v), 4) for v in precisao]
    return saida


def diagnosticar(selecionado, prior=None):
    """Diz se o classificador escolhido tem sinal, se so esta rejeitando tudo para chegar ao recall alvo
    e se ele ganha do baseline que so conhece a composicao do lote (area x lote), sem ler o texto."""
    auc_cv, auc_teste = selecionado["cv"]["rocAuc"], selecionado["test"]["rocAuc"]
    rejeicao = max(selecionado["cv"]["rejectionRate"], selecionado["test"]["rejectionRate"])
    saida = {"cvRocAuc": auc_cv, "testRocAuc": auc_teste,
             "cvRejectionRate": selecionado["cv"]["rejectionRate"],
             "testRejectionRate": selecionado["test"]["rejectionRate"],
             "noSignal": auc_cv is None or auc_cv < AUC_MINIMA,
             "rejectsAlmostAll": rejeicao >= REJEICAO_MAXIMA}
    if prior is not None and prior["cvRocAuc"] is not None and auc_cv is not None:
        saida["cvRocAucOverPrior"] = auc_cv - prior["cvRocAuc"]
        saida["noSignalBeyondPrior"] = saida["cvRocAucOverPrior"] < MARGEM_SOBRE_PRIOR
    return saida


def prior_por_grupo(dev, y_dev, teste, y_teste, folds, chaves=("area", "lote")):
    """Baseline que nao le o texto: a taxa de invalidas de cada (area, lote) do treino, suavizada pela taxa global.

    Um lote gerado por outra versao do gerador tem outra taxa de invalidas, entao o ROC-AUC de um modelo
    pode medir so a composicao do lote. Se o modelo nao ganha deste baseline, nao aprendeu nada do item."""
    chave = lambda e: tuple(e.get(c, "") for c in chaves)
    y_dev, y_teste = np.asarray(y_dev, dtype=bool), np.asarray(y_teste, dtype=bool)

    def taxas(linhas, y):
        total, invalidas = {}, {}
        for e, v in zip(linhas, y):
            k = chave(e)
            total[k], invalidas[k] = total.get(k, 0) + 1, invalidas.get(k, 0) + int(v)
        geral = float(np.mean(y)) if len(y) else 0.0
        return lambda e: (invalidas.get(chave(e), 0) + PRIOR_ALISAMENTO * geral) / (total.get(chave(e), 0) + PRIOR_ALISAMENTO)

    oof = np.zeros(len(dev))
    for f in sorted(set(folds)):
        dentro = [i for i in range(len(dev)) if folds[i] != f]
        fora = [i for i in range(len(dev)) if folds[i] == f]
        p = taxas([dev[i] for i in dentro], y_dev[dentro])
        for i in fora:
            oof[i] = p(dev[i])
    p = taxas(dev, y_dev)
    auc = lambda y, s: float(roc_auc_score(y, s)) if y.any() and not y.all() else None
    return {"keys": list(chaves), "cvRocAuc": auc(y_dev, oof),
            "testRocAuc": auc(y_teste, np.array([p(e) for e in teste]))}


def limiar_por_aceite(proba, aceite=None):
    """Limiar que aceita (P(inválida) < limiar) a fração `aceite` das questões."""
    alvo = ACEITE_ALVO if aceite is None else aceite
    proba = np.asarray(proba, dtype=float)
    if len(proba) == 0:
        return 0.5
    # Com empates (kNN e árvores dão poucas probabilidades distintas), o quantil sozinho pode aceitar bem menos que o
    # alvo: entre ele, o ponto médio e o próximo valor acima (sempre <= 1.0), fica o limiar mais perto do alvo.
    q = float(np.quantile(proba, min(max(alvo, 0.0), 1.0)))
    acima = proba[proba > q]
    if len(acima):
        prox = float(acima.min())
        candidatos = [q, (q + prox) / 2.0, prox]
    else:
        candidatos = [q, min(1.0, float(np.nextafter(q, np.inf)))]
    return min(candidatos, key=lambda t: abs(float(np.mean(proba < t)) - alvo))


def escolher_limiar(y, proba, recall_minimo=RECALL_ALVO, regra=None):
    """Regra "aceite": o limiar que aceita ACEITE_ALVO das questões. Regra "recall": melhor F1 entre os limiares
    que mantêm o recall mínimo; sem nenhum, o melhor F1."""
    if (regra or REGRA_LIMIAR) == "aceite":
        return limiar_por_aceite(proba)
    melhor, melhor_f1, restrito, restrito_f1 = 0.5, -1.0, None, -1.0
    for t in sorted({0.5, *map(float, proba)}):
        m = metricas(y, proba, t)
        if m["f1"] > melhor_f1:
            melhor, melhor_f1 = t, m["f1"]
        if m["recall"] >= recall_minimo and m["f1"] > restrito_f1:
            restrito, restrito_f1 = t, m["f1"]
    return restrito if restrito is not None else melhor


# ---------------------------------------------------------------- validação

def folds_agrupados(grupos, k, semente=SEMENTE, y=None):
    """Distribui as questões-base em k folds, embaralhadas com a semente.

    Com y, os folds ficam estratificados pela classe (StratifiedGroupKFold): cada fold recebe uma
    parte parecida das inválidas, que são poucas, e as questões da mesma base nunca se separam.
    """
    if y is not None:
        from sklearn.model_selection import StratifiedGroupKFold

        grupos_ = np.asarray(grupos)
        folds = np.zeros(len(grupos_), dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # classes raras: o scikit-learn avisa e segue
            divisor = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=semente)
            for i, (_, teste) in enumerate(divisor.split(np.zeros(len(grupos_)), np.asarray(y, dtype=int), grupos_)):
                folds[teste] = i
        return folds
    unicos = sorted(set(grupos))
    random.Random(semente).shuffle(unicos)
    fold_de = {g: i % k for i, g in enumerate(unicos)}
    return np.array([fold_de[g] for g in grupos])


def fora_do_fold(fabrica, x, y, folds, com_treino=False):
    """P(inválida) de cada exemplo, prevista por um modelo que não o viu.

    Com com_treino, devolve também {fold: P(inválida) dos exemplos de treino daquele fold, pelo mesmo modelo}, para
    comparar a nota no treino com a nota fora dele (sobreajuste). Folds sem as duas classes no treino não entram."""
    oof = np.zeros(len(y))
    no_treino = {}
    for f in sorted(set(folds)):
        treino, teste = folds != f, folds == f
        if not treino.any() or not teste.any() or len(set(y[treino])) < 2:
            oof[teste] = float(np.mean(y[treino])) if treino.any() else 0.0
            continue
        modelo = fabrica().fit(x[treino], y[treino])
        oof[teste] = modelo.predict_proba(x[teste])[:, 1]
        if com_treino:
            no_treino[f] = modelo.predict_proba(x[treino])[:, 1]
    return (oof, no_treino) if com_treino else oof


def _media(valores):
    """Média ignorando os None (ROC-AUC de fold com uma classe só); None quando não sobra nada."""
    validos = [v for v in valores if v is not None]
    return float(np.mean(validos)) if validos else None


def validar(fabrica, x, y, folds, ajustar_limiar):
    """Nota de uma configuração na CV agrupada: F1 fora do fold (`cvF1Mean`) e, ao lado, a nota dos mesmos modelos
    nos folds em que treinaram (`trainF1Mean`, `trainRocAucMean`), para ver o sobreajuste. `cvRocAucMean` é o ROC-AUC
    fora do fold médio, comparável ao `trainRocAucMean`."""
    oof, no_treino = fora_do_fold(fabrica, x, y, folds, com_treino=True)
    # Baselines mantêm o limiar 0,5: com o ajuste virariam "tudo inválido" (recall) ou um corte arbitrário (aceite).
    limiar = escolher_limiar(y, oof) if ajustar_limiar else 0.5
    ids = sorted(set(folds))
    fora = [metricas(y[folds == f], oof[folds == f], limiar) for f in ids]
    dentro = [metricas(y[folds != f], no_treino[f], limiar) for f in ids if f in no_treino]
    f1s = [m["f1"] for m in fora]
    return {"threshold": limiar, "cvF1Mean": float(np.mean(f1s)),
            "cvF1Std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            "cvRocAucMean": _media([m["rocAuc"] for m in fora]),
            "trainF1Mean": _media([m["f1"] for m in dentro]),
            "trainRocAucMean": _media([m["rocAuc"] for m in dentro]),
            "cv": metricas(y, oof, limiar)}


def _parametros(texto):
    """"max_depth=3,min_leaf=5" → {"max_depth": 3.0, "min_leaf": 5.0}; o que não é número fica de fora."""
    saida = {}
    for parte in str(texto).split(","):
        nome, _, valor = parte.partition("=")
        try:
            saida[nome.strip()] = float(valor)
        except ValueError:
            pass
    return saida


def curvas_de_validacao(params, grade):
    """Nota no treino × nota fora do fold ao variar um hiperparâmetro por vez em torno da configuração escolhida.

    Uma curva por hiperparâmetro que varia na grade (k, max_depth, n_estimators, C), com os outros fixos nos valores
    escolhidos. Formato em colunas ({"param", "selected", "values", "trainF1", "valF1", "trainRocAuc", "valRocAuc"}),
    para o relatório ficar curto. Sem as notas de treino na grade (relatório antigo), devolve []."""
    escolhido = _parametros(params)
    linhas = [(_parametros(g["params"]), g) for g in grade if g.get("trainF1Mean") is not None]
    curvas = []
    for nome, valor in escolhido.items():
        pontos = sorted(((p[nome], g) for p, g in linhas
                         if set(p) == set(escolhido) and all(p[o] == escolhido[o] for o in escolhido if o != nome)),
                        key=lambda t: t[0])
        if len(pontos) < 2:
            continue
        curvas.append({"param": nome, "selected": valor, "values": [v for v, _ in pontos],
                       "trainF1": [g["trainF1Mean"] for _, g in pontos], "valF1": [g["cvF1Mean"] for _, g in pontos],
                       "trainRocAuc": [g.get("trainRocAucMean") for _, g in pontos],
                       "valRocAuc": [g.get("cvRocAucMean") for _, g in pontos]})
    return curvas


def _nota_selecao(r):
    """Critério de seleção pela CV agrupada: menor Brier fora do fold (regra própria que mede discriminação e
    calibração juntas, evitando kNN/árvore/boosting descalibrados com N pequeno), com desempate por ROC-AUC e PR-AUC."""
    cv = r.get("cv") or {}
    auc = r.get("cvRocAucMean")
    if auc is None:
        auc = cv.get("rocAuc")
    if auc is None:
        auc = r.get("cvF1Mean", 0.0)
    return (-float(cv.get("brier", 1.0)), float(auc), float(cv.get("prAuc", 0.0)), float(r.get("cvF1Mean", 0.0)))


def cv_aninhada(configs, x, y, grupos, n_externo=5, n_interno=3, semente=SEMENTE, ajustar_limiar=True):
    """Estimativa de generalização de uma família sem usar a mesma validação para escolher e medir.

    Em cada fold externo, a busca de hiperparâmetros e o limiar saem só dos folds internos do treino
    externo; o fold externo só mede. Devolve a média e o desvio entre os folds externos.
    """
    grupos = np.asarray(grupos)
    externos = folds_agrupados(grupos, n_externo, semente, y)
    por_fold = []
    for f in sorted(set(externos)):
        treino, teste = externos != f, externos == f
        xt, yt, gt = x[treino], y[treino], grupos[treino]
        internos = folds_agrupados(gt, max(2, min(n_interno, len(set(gt)))), semente + f + 1, yt)
        melhor = None
        for _, fabrica in configs:
            r = validar(fabrica, xt, yt, internos, ajustar_limiar)
            if melhor is None or _nota_selecao(r) > _nota_selecao(melhor[0]):
                melhor = (r, fabrica)
        r, fabrica = melhor
        if len(set(yt)) < 2:
            proba = np.full(int(teste.sum()), float(np.mean(yt)))
        else:
            proba = fabrica().fit(xt, yt).predict_proba(x[teste])[:, 1]
        por_fold.append(metricas(y[teste], proba, r["threshold"]))
    resumo = {"outerFolds": len(por_fold), "innerFolds": n_interno}
    for chave, nome in (("f1", "f1"), ("precision", "precision"), ("recall", "recall")):
        valores = [m[chave] for m in por_fold]
        resumo[nome + "Mean"] = float(np.mean(valores))
        resumo[nome + "Std"] = float(np.std(valores, ddof=1)) if len(valores) > 1 else 0.0
    return resumo


def ic_bootstrap(y, proba, grupos, limiar, n=1000, semente=SEMENTE, nivel=0.95):
    """Intervalo de confiança do teste: sorteia questões-base (com reposição), não questões soltas."""
    y, proba, grupos = np.asarray(y, dtype=bool), np.asarray(proba, dtype=float), np.asarray(grupos)
    rng = np.random.default_rng(semente)
    bases = sorted(set(grupos))
    indices = [np.where(grupos == g)[0] for g in bases]
    valores = {"f1": [], "precision": [], "recall": [], "prAuc": []}
    for _ in range(n):
        sorteadas = rng.integers(0, len(bases), len(bases))
        ii = np.concatenate([indices[s] for s in sorteadas])
        if not y[ii].any():
            continue
        m = metricas(y[ii], proba[ii], limiar)
        for chave in valores:
            valores[chave].append(m[chave])
    if not valores["f1"]:
        return {"resamples": 0}
    cauda = (1 - nivel) / 2 * 100
    out = {"resamples": len(valores["f1"]), "level": nivel}
    for chave, v in valores.items():
        out[chave] = [float(np.percentile(v, cauda)), float(np.percentile(v, 100 - cauda))]
    return out


# ---------------------------------------------------------------- experimento

GRUPOS_DE_ATRIBUTOS = (
    ("embeddings", "só os 8 de embedding (parecença do texto com a questão original)"),
    ("lexicais", "só os lexicais (tamanho, números, formato do texto)"),
    ("juiz", "só os vereditos do juiz local (ADR 0029)"),
    ("todos", "todos os atributos juntos"),
)


def _auc(y, proba):
    """ROC-AUC, ou None quando só há uma classe (não dá para ordenar válidas e inválidas)."""
    y = np.asarray(y, dtype=bool)
    if len(y) == 0 or y.all() or not y.any():
        return None
    return round(float(roc_auc_score(y, proba)), 4)


def colunas_dos_grupos(nomes):
    """{chave do grupo: índices das colunas}. Compara os grupos presentes (embeddings, lexicais, juiz e todos)."""
    embedding = [i for i, n in enumerate(nomes) if n in FEATURE_NAMES]
    juiz = [i for i, n in enumerate(nomes) if n.startswith("juiz_")]
    lexicais = [i for i, n in enumerate(nomes) if n not in FEATURE_NAMES and not n.startswith("juiz_")]
    grupos = {}
    if embedding:
        grupos["embeddings"] = embedding
    if lexicais:
        grupos["lexicais"] = lexicais
    if juiz:
        grupos["juiz"] = juiz
    if len(grupos) < 2:
        return {}
    grupos["todos"] = list(range(len(nomes)))
    return grupos


def comparar_grupos_de_atributos(fabrica, nomes, dev, teste, folds, familia="", params=""):
    """Quanto cada grupo de atributos sabe sozinho: o mesmo modelo escolhido, treinado só com as colunas de embedding,
    só com as lexicais e com todas.

    Para cada grupo: ROC-AUC fora do fold (a mesma CV agrupada por questão-base do treino) e ROC-AUC no teste 2024
    (o modelo ajustado em todo o desenvolvimento). `byBatch` repete as duas medidas dentro de cada lote, usando as
    previsões do modelo treinado com todos os lotes: dentro de um lote só vale a ordem entre as questões dele, então
    o que distingue um lote do outro (a diferença de geração) não conta como sinal. Só relatório: nada aqui escolhe
    nem muda o modelo exportado.
    """
    grupos = colunas_dos_grupos(nomes)
    if not grupos:
        return None
    x_dev, y_dev = matriz(dev)
    x_teste, y_teste = matriz(teste)
    lotes_dev = np.array([e.get("lote") or "" for e in dev])
    lotes_teste = np.array([e.get("lote") or "" for e in teste])
    lotes = sorted({str(l) for l in (*lotes_dev, *lotes_teste) if l})
    saida = []
    for chave, rotulo in GRUPOS_DE_ATRIBUTOS:
        if chave not in grupos:
            continue
        cols = grupos[chave]
        oof = fora_do_fold(fabrica, x_dev[:, cols], y_dev, folds)
        proba_teste = fabrica().fit(x_dev[:, cols], y_dev).predict_proba(x_teste[:, cols])[:, 1]
        por_lote = {}
        for lote in lotes:
            d, t = lotes_dev == lote, lotes_teste == lote
            por_lote[lote] = {"devItems": int(d.sum()), "testItems": int(t.sum()),
                              "devInvalid": int(y_dev[d].sum()), "testInvalid": int(y_teste[t].sum()),
                              "cvRocAuc": _auc(y_dev[d], oof[d]), "testRocAuc": _auc(y_teste[t], proba_teste[t])}
        saida.append({"key": chave, "label": rotulo, "columns": len(cols), "cvRocAuc": _auc(y_dev, oof),
                      "testRocAuc": _auc(y_teste, proba_teste), "byBatch": por_lote})
    return {"family": familia, "params": params, "groups": saida}


def ler_exemplos(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def matriz(exemplos):
    x = np.array([e["features"] for e in exemplos], dtype=float)
    y = np.array([bool(e["invalid"]) for e in exemplos])
    return x, y


def treinar(exemplos, n_folds=5, semente=SEMENTE, familias_=None, label_source="human", aninhada=True, n_boot=1000,
            nomes=None):
    """Roda o experimento e devolve (relatório, classificador exportado).

    label_source diz de onde vêm os rótulos: "human" (duas pessoas, às cegas) ou "silver"
    (veredito do verificador, só para testar o pipeline; veja silver.py).
    """
    if label_source not in ("human", "silver"):
        raise ValueError(f"label_source deve ser human ou silver, recebi {label_source!r}")
    dev = [e for e in exemplos if e["split"] == SPLIT_DEV]
    teste = [e for e in exemplos if e["split"] == SPLIT_TEST]
    if not dev or not teste:
        raise ValueError(f"preciso de exemplos de desenvolvimento e de teste, recebi {len(dev)} e {len(teste)}")
    nomes = list(nomes or FEATURE_NAMES)
    for e in exemplos:
        if len(e["features"]) != len(nomes):
            raise ValueError(f"{e.get('itemId')}: {len(e['features'])} atributos, esperava {len(nomes)}")
    grupos = [e["baseId"] for e in dev]
    if not 2 <= n_folds <= len(set(grupos)):
        raise ValueError(f"preciso de 2..{len(set(grupos))} folds para {len(set(grupos))} questões-base, recebi {n_folds}")
    x_dev, y_dev = matriz(dev)
    x_teste, y_teste = matriz(teste)
    folds = folds_agrupados(grupos, n_folds, semente, y_dev)
    grupos_teste = [e["baseId"] for e in teste]
    prior = prior_por_grupo(dev, y_dev, teste, y_teste, folds)
    # Leave-one-group-out: cada questão-base fica de fora uma vez.
    logo_folds = np.array([sorted(set(grupos)).index(g) for g in grupos])

    resultados, modelos, probas_teste = [], {}, {}
    for familia in familias_ or familias(semente, nomes):
        melhor, grade = None, []
        for params, fabrica in familia["configs"]:
            r = validar(fabrica, x_dev, y_dev, folds, not familia["baseline"])
            grade.append({"params": params, "cvF1Mean": r["cvF1Mean"], "cvF1Std": r["cvF1Std"],
                          "threshold": r["threshold"], "cvRocAucMean": r["cvRocAucMean"],
                          "trainF1Mean": r["trainF1Mean"], "trainRocAucMean": r["trainRocAucMean"]})
            if melhor is None or _nota_selecao(r) > _nota_selecao(melhor[1]):
                melhor = (params, r, fabrica)
        params, r, fabrica = melhor
        modelo = fabrica().fit(x_dev, y_dev)
        proba_teste = modelo.predict_proba(x_teste)[:, 1]
        resultado = {"family": familia["nome"], "baseline": familia["baseline"], "params": params, **r,
                     "grid": grade, "test": metricas(y_teste, proba_teste, r["threshold"]),
                     "beatsBaselines": False, "meetsRecall": False}
        if n_boot:
            resultado["testCi"] = ic_bootstrap(y_teste, proba_teste, grupos_teste, r["threshold"], n_boot, semente)
        if aninhada:
            resultado["nestedCv"] = cv_aninhada(familia["configs"], x_dev, y_dev, grupos, n_folds, 3, semente,
                                                not familia["baseline"])
        if not familia["baseline"]:
            # LOO agrupado da melhor configuração de cada família, comparável ao k-fold.
            oof = fora_do_fold(fabrica, x_dev, y_dev, logo_folds)
            resultado["logo"] = metricas(y_dev, oof, r["threshold"])
        resultados.append(resultado)
        modelos[familia["nome"]] = (modelo, fabrica)
        probas_teste[familia["nome"]] = proba_teste

    melhor_baseline = max((r["test"]["f1"] for r in resultados if r["baseline"]), default=0.0)
    selecionado, melhor_cv = None, None
    for r in resultados:
        if r["baseline"]:
            continue
        r["beatsBaselines"] = r["test"]["f1"] > melhor_baseline
        r["meetsRecall"] = r["test"]["recall"] >= RECALL_ALVO
        # A escolha usa só a validação cruzada, nunca a edição de teste.
        nota = _nota_selecao(r)
        if melhor_cv is None or nota > melhor_cv:
            selecionado, melhor_cv = r, nota

    relatorio = {"devExamples": len(dev), "testExamples": len(teste), "folds": n_folds, "seed": semente,
                 "results": resultados, "selected": selecionado["family"],
                 "synthetic": any(e.get("synthetic", True) for e in exemplos), "trainer": "scikit-learn",
                 "thresholdRule": REGRA_LIMIAR, "acceptRateTarget": ACEITE_ALVO if REGRA_LIMIAR == "aceite" else None,
                 "labelSource": label_source, "finalResult": label_source == "human",
                 "priorBaseline": prior, "diagnostics": diagnosticar(selecionado, prior),
                 "prCurve": {"family": selecionado["family"], "params": selecionado["params"],
                             **curva_pr(y_teste, probas_teste[selecionado["family"]])},
                 "validationCurves": {"family": selecionado["family"], "params": selecionado["params"],
                                      "curves": curvas_de_validacao(selecionado["params"], selecionado["grid"])},
                 "featureGroups": comparar_grupos_de_atributos(modelos[selecionado["family"]][1], nomes, dev, teste, folds,
                                                               selecionado["family"], selecionado["params"])}
    classificador = exportar(modelos[selecionado["family"]][0], selecionado["family"],
                             selecionado["params"], selecionado["threshold"], nomes)
    return relatorio, classificador


def avaliar_com_e_sem(classificador_proba, limiar, nome, exemplos, split=SPLIT_TEST):
    """RF06: as questões servidas sem o modelo (todas) e com ele (só as aprovadas)."""
    linhas = [e for e in exemplos if e["split"] == split]
    x, y = matriz(linhas)
    rejeita = classificador_proba(x) >= limiar
    servidas = ~rejeita
    razao = lambda a, b: a / b if b else 0.0
    validas, invalidas = int(np.sum(~y)), int(np.sum(y))
    return {
        "split": split, "classifier": nome, "questions": len(linhas), "invalid": invalidas,
        "withoutModel": {"served": len(linhas), "invalidServed": invalidas, "invalidRate": razao(invalidas, len(linhas))},
        "withModel": {"served": int(np.sum(servidas)), "invalidServed": int(np.sum(servidas & y)),
                      "invalidRate": razao(int(np.sum(servidas & y)), int(np.sum(servidas)))},
        "validKept": razao(int(np.sum(servidas & ~y)), validas),
        "invalidBlocked": razao(int(np.sum(rejeita & y)), invalidas),
        # Rótulos humanos, mas questões geradas por LLM: o resultado é sintético.
        "real": False,
    }


def gravar(caminho, valor):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(valor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None):
    raiz = Path(__file__).resolve().parents[2] / "data"
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", type=Path, default=raiz / "features.jsonl")
    ap.add_argument("--modelo", type=Path, default=raiz / "validity-model.json")
    ap.add_argument("--relatorio", type=Path, default=raiz / "validity-report.json")
    ap.add_argument("--avaliacao", type=Path, default=raiz / "enem-eval.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--nomes", type=Path, default=None,
                    help="arquivo com um nome de atributo por linha, quando o features.jsonl traz mais que os 8 do app")
    ap.add_argument("--semente", type=int, default=SEMENTE)
    ap.add_argument("--label-source", choices=("human", "silver"), default="human",
                    help="silver = veredito do verificador, só para testar o pipeline (nunca é resultado)")
    ap.add_argument("--sem-aninhada", action="store_true", help="pula a validação cruzada aninhada (mais rápido)")
    ap.add_argument("--n-boot", type=int, default=1000, help="reamostragens do IC do teste (0 = sem IC)")
    args = ap.parse_args(argv)

    exemplos = ler_exemplos(args.features)
    relatorio, classificador = treinar(exemplos, args.folds, args.semente, label_source=args.label_source,
                                       aninhada=not args.sem_aninhada, n_boot=args.n_boot,
                                       nomes=args.nomes.read_text(encoding="utf-8").split() if args.nomes else None)
    gravar(args.relatorio, relatorio)
    gravar(args.modelo, classificador)

    from exportar import proba_exportado
    avaliacao = avaliar_com_e_sem(lambda x: np.array([proba_exportado(classificador, r) for r in x]),
                                  classificador["threshold"],
                                  f"{classificador['family']} {classificador['params']}", exemplos)
    avaliacao["labelSource"] = args.label_source
    gravar(args.avaliacao, avaliacao)

    print(f"desenvolvimento {relatorio['devExamples']} / teste {relatorio['testExamples']}, {relatorio['folds']} folds agrupados")
    print(f"{'família':20} {'parâmetros':38} {'F1 CV':>13}  {'F1':>6} {'prec':>6} {'recall':>6} {'PR-AUC':>6}")
    for r in relatorio["results"]:
        t = r["test"]
        print(f"{r['family']:20} {r['params']:38} {r['cvF1Mean']:6.3f}±{r['cvF1Std']:.3f}  "
              f"{t['f1']:6.3f} {t['precision']:6.3f} {t['recall']:6.3f} {t['prAuc']:6.3f}")
    if args.label_source == "silver":
        print("ATENÇÃO: rótulos silver (veredito do verificador). Teste do pipeline, não é resultado do projeto.")
    d = relatorio["diagnostics"]
    pb = relatorio["priorBaseline"]
    print(f"baseline prior {'x'.join(pb['keys'])} (sem ler o texto): ROC-AUC CV {pb['cvRocAuc']}, teste {pb['testRocAuc']}")
    if d.get("noSignalBeyondPrior"):
        print(f"AVISO: o modelo escolhido (ROC-AUC CV {d['cvRocAuc']:.3f}) nao passa o baseline de composicao do lote por "
              f"{MARGEM_SOBRE_PRIOR}: o sinal pode ser so area e lote.")
    if d["noSignal"] or d["rejectsAlmostAll"]:
        print(f"AVISO: ROC-AUC CV {d['cvRocAuc']}, teste {d['testRocAuc']}; rejeita {d['testRejectionRate']:.0%} no teste. "
              "Os atributos nao distinguem validas de invalidas (ou o filtro rejeita quase tudo): nao use este modelo.")
    grupos = relatorio.get("featureGroups")
    if grupos:
        print(f"grupos de atributos ({grupos['family']} {grupos['params']}), ROC-AUC CV agrupada / teste 2024:")
        for g in grupos["groups"]:
            cv = "—" if g["cvRocAuc"] is None else f"{g['cvRocAuc']:.3f}"
            ts = "—" if g["testRocAuc"] is None else f"{g['testRocAuc']:.3f}"
            print(f"  {g['key']:11} {g['columns']:2} atributos  CV {cv}  teste {ts}")
    print(f"escolhido pela validação cruzada: {relatorio['selected']} → {args.modelo}")
    print(f"com o modelo: {avaliacao['withModel']['invalidRate']:.1%} de inválidas servidas "
          f"(sem: {avaliacao['withoutModel']['invalidRate']:.1%})")


if __name__ == "__main__":
    main()
