"""Os dois modelos da trilha como modelos pyfunc do MLflow.

- EnemValidityModel: o classificador questao_valida que src/enem/treino.py
  exporta (validity-model.json). A conta de P(inválida) é a mesma que o app
  faz em Go (Logbook, internal/ml/validity); test_models.py confere contra
  previsões geradas pelo código Go (testdata/parity.json), e o Logbook
  confere o Go contra o scikit-learn (src/enem/paridade.py).
  Entrada: uma coluna por atributo (FEATURE_NAMES) ou uma coluna "features".
  Saída: p_invalida e invalida.

- SocraticModel: o modelo socrático publicado, servido pelo Ollama local.
  Entrada: colunas "enunciado" (a nota ou questão) e "aluno" (a fala do aluno).
  Saída: a pergunta do tutor.
"""

import json
import math
import struct

try:
    import pandas as pd
    from mlflow.pyfunc import PythonModel

    DataFrame = pd.DataFrame  # o MLflow lê o type hint de predict (a classe de verdade, não texto) para inferir a assinatura
except ImportError:  # os testes da conta não precisam do MLflow
    DataFrame = object
    PythonModel = object

FEATURE_NAMES = [
    "cos_question_stem", "cos_answer_correct", "cos_answer_best_wrong", "margin_correct_minus_wrong",
    "cos_pair_base", "cos_question_answer", "log_question_words", "log_answer_words",
]

# Mesma instrução do modo socrático do app (stylePrefixSocratic) e do treino.
SOCRATIC_SYSTEM = "Ask one Socratic question at a time based on the note document. Do not lecture."
SOCRATIC_TAG = "hf.co/julsales/logbook-socratic-qwen3-1.7b:Q4_K_M"


def _scale(scaler, x):
    return [(v - m) / s for v, m, s in zip(x, scaler["mean"], scaler["scale"])]


def _sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def _float32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def _leaf(node, x):
    # Como o scikit-learn e o app, compara o atributo convertido para float32.
    while node is not None and node.get("left") is not None:
        node = node["left"] if _float32(x[node.get("feature", 0)]) <= node.get("threshold", 0) else node["right"]
    return node.get("proba", 0) if node else 0


def _value(node, x):
    # LightGBM compara em double com <=; XGBoost em float32 com < (como em src/enem/exportar.py).
    while node.get("left") is not None:
        if node.get("strict"):
            left = _float32(x[node["feature"]]) < _float32(node["threshold"])
        else:
            left = x[node["feature"]] <= node["threshold"]
        node = node["left"] if left else node["right"]
    return node["value"]


class ValidityClassifier:
    """Porte direto de validity.Classifier.Invalid."""

    def __init__(self, data):
        self.data = data
        self.threshold = data["threshold"]

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def proba(self, x):
        d = self.data
        if d.get("logistic"):
            m = d["logistic"]
            z = _scale(m["scaler"], x)
            return _sigmoid(m["bias"] + sum(w * v for w, v in zip(m["weights"], z)))
        if d.get("knn"):
            m = d["knn"]
            z = _scale(m["scaler"], x)
            dist = sorted((sum((p - v) ** 2 for p, v in zip(point, z)), i, m["labels"][i])
                          for i, point in enumerate(m["points"]))
            k = min(m["k"], len(dist))
            return sum(1 for _, _, inv in dist[:k] if inv) / k
        if d.get("tree"):
            return _leaf(d["tree"]["root"], x)
        if d.get("forest"):
            trees = d["forest"]["trees"]
            return sum(_leaf(t, x) for t in trees) / len(trees)
        if d.get("boosting"):
            m = d["boosting"]
            return _sigmoid(m["bias"] + sum(_value(t, x) for t in m["trees"]))
        raise ValueError("validity-model.json sem logistic, knn, tree, forest ou boosting")

    def invalid(self, x):
        p = self.proba(x)
        return p >= self.threshold, p


def _rows(model_input, names=FEATURE_NAMES):
    if hasattr(model_input, "columns"):
        if "features" in model_input.columns:
            return [list(v) for v in model_input["features"]]
        return model_input[list(names)].astype(float).values.tolist()
    return [list(v) for v in model_input]


class EnemValidityModel(PythonModel):
    def load_context(self, context):
        self.classifier = ValidityClassifier.load(context.artifacts["classificador"])

    def predict(self, context, model_input: DataFrame, params=None) -> DataFrame:
        import pandas as pd

        names = self.classifier.data.get("featureNames") or FEATURE_NAMES
        out = [self.classifier.invalid(x) for x in _rows(model_input, names)]
        return pd.DataFrame({"p_invalida": [p for _, p in out], "invalida": [i for i, _ in out]})


class SocraticModel(PythonModel):
    def load_context(self, context):
        self.tag = (context.model_config or {}).get("ollama_tag", SOCRATIC_TAG)
        self.url = (context.model_config or {}).get("ollama_url", "http://127.0.0.1:11434")

    def predict(self, context, model_input: DataFrame, params=None) -> list[str]:
        import urllib.request

        replies = []
        for _, row in model_input.iterrows():
            body = {"model": self.tag, "stream": False, "messages": [
                {"role": "system", "content": SOCRATIC_SYSTEM + "\n\n" + str(row["enunciado"])},
                {"role": "user", "content": str(row["aluno"])}]}
            req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                replies.append(json.loads(resp.read())["message"]["content"])
        return replies
