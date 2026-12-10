import json
import tempfile
import unittest
from pathlib import Path

import service
from main import create_app

PARIDADE = Path(__file__).resolve().parents[1] / "src" / "mlflow" / "testdata" / "parity.json"


def classificador_de_teste(pasta):
    """Regressão logística que só olha cos_answer_correct (atributo 1): alto = válida."""
    modelo = {"family": "logistic_regression", "threshold": 0.5, "featureNames": service.FEATURE_NAMES,
              "logistic": {"scaler": {"mean": [0.0] * 8, "scale": [1.0] * 8},
                           "weights": [0, -8, 0, 0, 0, 0, 0, 0], "bias": 4.0}}
    caminho = Path(pasta) / "validity-model.json"
    caminho.write_text(json.dumps(modelo), encoding="utf-8")
    return caminho


SILVER = Path(__file__).resolve().parents[1] / "data" / "silver"
LOTE = Path(__file__).resolve().parents[1] / "data" / "input" / "go-sem-filtro"


def _jsonl(caminho, n=1):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for _, linha in zip(range(n), f)]


def item_real():
    """Um item derivado e a sua questão-base, do lote silver commitado, e a linha de atributos já calculada."""
    item = _jsonl(LOTE / "labelled-silver.jsonl")[0]
    base = next(b["question"] for b in _jsonl(LOTE / "base-questions.jsonl", 10**6) if b["question"]["id"] == item["baseId"])
    linha = next(r for r in _jsonl(SILVER / "lote-14b-py-juiz" / "features.jsonl", 10**6) if r["itemId"] == item["itemId"])
    return item, base, linha["features"]


def classificador_de_42(pasta):
    """Regressão logística sobre os 42 atributos: só o cos_answer_correct (atributo 1) pesa."""
    nomes = (SILVER / "lote-14b-py-juiz" / "feature-names.txt").read_text(encoding="utf-8").split()
    pesos = [0.0] * len(nomes)
    pesos[1] = -8.0
    modelo = {"family": "logistic_regression", "threshold": 0.5, "featureNames": nomes,
              "logistic": {"scaler": {"mean": [0.0] * len(nomes), "scale": [1.0] * len(nomes)}, "weights": pesos, "bias": 4.0}}
    caminho = Path(pasta) / "validity-model.json"
    caminho.write_text(json.dumps(modelo), encoding="utf-8")
    return caminho


class ServiceTest(unittest.TestCase):
    def test_melhor_de_n(self):
        P = service.Predictor
        self.assertEqual(P.melhor_de_n([0.7, 0.2, 0.4], 0.5), (1, False))
        self.assertEqual(P.melhor_de_n([0.3, 0.3], 0.5), (0, False))  # empate: a primeira
        self.assertEqual(P.melhor_de_n([0.7, 0.9], 0.5), (None, True))  # nenhuma passa: serve a original
        self.assertEqual(P.melhor_de_n([0.5], 0.5), (None, True))  # no limiar já bloqueia, como o app
        with self.assertRaises(ValueError):
            P.melhor_de_n([], 0.5)

    def test_atributos_lexicais_iguais_aos_do_treino(self):
        item, base, features = item_real()
        self.assertEqual(len(features), 42)
        calculados = service.atributos_lexicais(item, base)
        self.assertEqual(calculados, features[8:])

    def test_modelo_de_42_completa_com_o_texto_do_item(self):
        item, base, features = item_real()
        with tempfile.TemporaryDirectory() as d:
            p = service.Predictor.from_file(classificador_de_42(d))
            self.assertEqual(len(p.feature_names), 42)
            completo = p.completar(features[:8], item, base)
            self.assertEqual(completo, features)
            self.assertEqual(p.predict(features[:8], item, base)[:2], p.predict(features)[:2])
            with self.assertRaises(ValueError):  # só os 8, sem o texto: faltam os lexicais
                p.predict(features[:8])

    def test_predictor_e_store(self):
        with tempfile.TemporaryDirectory() as d:
            p = service.Predictor.from_file(classificador_de_teste(d))
            proba, invalida, _ = p.predict([0.5, 0.1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
            self.assertTrue(invalida and proba > 0.9)
            proba, invalida, _ = p.predict([0.5, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
            self.assertFalse(invalida)
            with self.assertRaises(ValueError):
                p.predict([1.0])
            s = service.Store(Path(d) / "p.db")
            id1, _ = s.add("a", [0.0] * 8, 0.2, False, p)
            id2, _ = s.add("b", [1.0] * 8, 0.9, True, p)
            self.assertEqual([r["itemId"] for r in s.list()], ["b", "a"])
            self.assertEqual([r["itemId"] for r in s.list(limit=1, offset=1)], ["a"])
            self.assertEqual((id1, id2), (1, 2))

    def test_origem_dos_rotulos_vem_do_relatorio_ao_lado(self):
        with tempfile.TemporaryDirectory() as d:
            caminho = classificador_de_teste(d)
            self.assertEqual(service.Predictor.from_file(caminho).label_source, "")
            (Path(d) / "validity-report.json").write_text(json.dumps({"labelSource": "silver"}), encoding="utf-8")
            self.assertEqual(service.Predictor.from_file(caminho).label_source, "silver")

    def test_parity_fixture_exists(self):
        self.assertTrue(PARIDADE.is_file())


class MonitorTest(unittest.TestCase):
    def test_conta_requisicoes_erros_e_latencia_por_rota(self):
        m = service.Monitor()
        for ms in (10, 20, 30, 40):
            m.record("/predict", 200, ms)
        m.record("/predict", 422, 500)
        m.record("/reload", 503, 5)
        dados = m.snapshot()
        self.assertEqual((dados["requests"], dados["errors"]), (6, 2))
        rota = next(r for r in dados["routes"] if r["route"] == "/predict")
        self.assertEqual((rota["requests"], rota["errors"], rota["byStatus"]), (5, 1, {"200": 4, "422": 1}))
        self.assertEqual(rota["latencyMs"], {"p50": 30.0, "p95": 500.0, "max": 500.0})
        self.assertGreaterEqual(dados["uptimeSeconds"], 0)

    def test_sem_requisicoes(self):
        dados = service.Monitor().snapshot()
        self.assertEqual((dados["requests"], dados["errors"], dados["routes"]), (0, 0, []))

    def test_a_latencia_usa_so_a_janela_recente_mas_a_contagem_nao(self):
        m = service.Monitor(janela=2)
        for ms in (900, 10, 20):
            m.record("/predict", 200, ms)
        rota = m.snapshot()["routes"][0]
        self.assertEqual(rota["requests"], 3)
        self.assertEqual(rota["latencyMs"]["max"], 20.0)


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover - CI instala api/requirements.txt
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi não instalado (pip install -r api/requirements.txt)")
class ApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        predictor = service.Predictor.from_file(classificador_de_teste(self.tmp.name))
        predictor.label_source = "silver"
        self.client = TestClient(create_app(predictor, service.Store(":memory:")))

    def test_predict_grava_e_lista(self):
        r = self.client.post("/predict", json={"itemId": "q1", "features": [0.5, 0.1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]})
        self.assertEqual(r.status_code, 200, r.text)
        corpo = r.json()
        self.assertTrue(corpo["invalid"])
        self.assertEqual(corpo["labelSource"], "silver")
        self.assertEqual(corpo["modelSource"], "file:validity-model.json")
        self.client.post("/predict", json={"features": [0.5, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]})
        lista = self.client.get("/predictions").json()
        self.assertEqual(len(lista), 2)
        self.assertIsNone(lista[0]["itemId"])
        self.assertEqual(lista[1]["itemId"], "q1")
        self.assertEqual(self.client.get("/health").json()["predictions"], 2)

    def test_best_of_n_serve_a_melhor_ou_cai_para_a_original(self):
        bom = [0.5, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        medio = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        ruim = [0.5, 0.1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        r = self.client.post("/best-of-n", json={"baseId": "b1", "candidates": [
            {"itemId": "c0", "features": ruim}, {"itemId": "c1", "features": bom}, {"itemId": "c2", "features": medio}]})
        self.assertEqual(r.status_code, 200, r.text)
        corpo = r.json()
        self.assertEqual(corpo["chosenIndex"], 1)
        self.assertFalse(corpo["fallbackToOriginal"])
        self.assertEqual([c["itemId"] for c in corpo["candidates"]], ["c0", "c1", "c2"])
        r = self.client.post("/best-of-n", json={"baseId": "b2", "candidates": [{"features": ruim}, {"features": ruim}]})
        corpo = r.json()
        self.assertIsNone(corpo["chosenIndex"])
        self.assertTrue(corpo["fallbackToOriginal"])
        self.assertEqual(len(self.client.get("/predictions").json()), 5)  # as 5 candidatas pontuadas ficam gravadas
        self.assertEqual(self.client.post("/best-of-n", json={"candidates": []}).status_code, 422)
        self.assertEqual(self.client.post("/best-of-n", json={"candidates": [{"features": [1.0]}]}).status_code, 422)

    def test_predict_com_item_e_base_calcula_os_atributos_lexicais(self):
        item, base, features = item_real()
        with tempfile.TemporaryDirectory() as d:
            predictor = service.Predictor.from_file(classificador_de_42(d))
        client = TestClient(create_app(predictor, service.Store(":memory:")))
        r = client.post("/predict", json={"itemId": item["itemId"], "features": features[:8], "item": item, "base": base})
        self.assertEqual(r.status_code, 200, r.text)
        gravada = client.get("/predictions").json()[0]
        self.assertEqual(gravada["features"], features)
        self.assertEqual(client.post("/predict", json={"features": features[:8]}).status_code, 422)

    def test_metrics_conta_as_chamadas_e_os_erros(self):
        self.client.post("/predict", json={"features": [0.5] * 8})
        self.client.post("/predict", json={"features": [1.0]})
        self.client.get("/health")
        self.client.get("/nao-existe/123")
        r = self.client.get("/metrics")
        self.assertEqual(r.status_code, 200, r.text)
        rotas = {x["route"]: x for x in r.json()["routes"]}
        self.assertEqual(sorted(rotas), ["(rota desconhecida)", "/predict"])  # /health e /metrics não contam
        self.assertEqual(rotas["/predict"]["byStatus"], {"200": 1, "422": 1})
        self.assertEqual(rotas["/predict"]["errors"], 1)

    def test_metrics_conta_a_excecao_nao_tratada_como_500(self):
        class Quebrado:
            def predict(self, *args):
                raise RuntimeError("quebrou")

        client = TestClient(create_app(Quebrado(), service.Store(":memory:")), raise_server_exceptions=False)
        self.assertEqual(client.post("/predict", json={"features": [0.5] * 8}).status_code, 500)
        rota = client.get("/metrics").json()["routes"][0]
        self.assertEqual((rota["route"], rota["byStatus"]), ("/predict", {"500": 1}))

    def test_atributos_errados_dao_422(self):
        r = self.client.post("/predict", json={"features": [1.0, 2.0]})
        self.assertEqual(r.status_code, 422)

    def test_reload_le_o_modelo_de_novo(self):
        app = create_app(None, service.Store(":memory:"))
        chamadas = []
        original = service.Predictor.auto

        def auto(cls):
            chamadas.append(1)
            return service.Predictor.from_file(classificador_de_teste(self.tmp.name))

        service.Predictor.auto = classmethod(auto)
        try:
            cliente = TestClient(app)
            cliente.post("/predict", json={"features": [0.5] * 8})
            self.assertEqual(len(chamadas), 1)
            r = cliente.post("/reload")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["modelSource"], "file:validity-model.json")
            self.assertEqual(r.json()["featureNames"], list(service.FEATURE_NAMES))
            self.assertEqual(len(chamadas), 2)
            self.assertEqual(cliente.get("/health").json()["featureNames"], list(service.FEATURE_NAMES))
        finally:
            service.Predictor.auto = original

    def test_sem_modelo_da_503(self):
        app = create_app(None, service.Store(":memory:"))
        original = service.Predictor.auto
        service.Predictor.auto = classmethod(lambda cls: (_ for _ in ()).throw(RuntimeError("sem modelo")))
        try:
            r = TestClient(app).post("/predict", json={"features": [0.0] * 8})
        finally:
            service.Predictor.auto = original
        self.assertEqual(r.status_code, 503)


if __name__ == "__main__":
    unittest.main()
