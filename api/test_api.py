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


class ServiceTest(unittest.TestCase):
    def test_predictor_e_store(self):
        with tempfile.TemporaryDirectory() as d:
            p = service.Predictor.from_file(classificador_de_teste(d))
            proba, invalida = p.predict([0.5, 0.1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
            self.assertTrue(invalida and proba > 0.9)
            proba, invalida = p.predict([0.5, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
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

    def test_atributos_errados_dao_422(self):
        r = self.client.post("/predict", json={"features": [1.0, 2.0]})
        self.assertEqual(r.status_code, 422)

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
