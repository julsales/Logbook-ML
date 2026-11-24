import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import avaliar_filtro as af
from exportar import FEATURE_NAMES


def classificador():
    """Regressão logística que só olha cos_answer_correct (atributo 1): baixo = inválida."""
    return {"family": "logistic_regression", "threshold": 0.5, "featureNames": FEATURE_NAMES,
            "logistic": {"scaler": {"mean": [0.0] * 8, "scale": [1.0] * 8},
                         "weights": [0, -8, 0, 0, 0, 0, 0, 0], "bias": 4.0}}


def exemplos():
    rng = np.random.default_rng(3)
    out = []
    for b in range(40):
        for i in range(3):
            invalida = bool(rng.uniform() < 0.3)
            x = [0.5] * 8
            x[1] = float(rng.uniform(0.0, 0.4) if invalida else rng.uniform(0.6, 1.0))
            out.append({"itemId": f"{b}-{i}", "baseId": f"b{b}", "split": "test", "area": ("humanas", "natureza")[b % 2],
                        "features": x, "invalid": invalida})
    out.append({"itemId": "dev", "baseId": "d", "split": "dev", "area": "humanas", "features": [0.5] * 8, "invalid": True})
    return out


class FiltroTest(unittest.TestCase):
    def test_modelo_perfeito_serve_so_validas(self):
        r = af.avaliar(exemplos(), classificador(), n_boot=50)
        total = r["scopes"]["all"]
        self.assertEqual(total["generated"], 120)  # o split dev fica de fora
        self.assertEqual(total["validServedWith"], 1.0)
        self.assertEqual(total["invalidBlocked"], 1.0)
        self.assertGreater(total["gain"], 0)
        self.assertLessEqual(total["ci95"]["gain"][0], total["gain"] + 1e-9)
        self.assertEqual(set(r["scopes"]), {"all", "humanas", "natureza"})

    def test_repetivel_com_a_mesma_semente(self):
        a = af.avaliar(exemplos(), classificador(), n_boot=50)
        b = af.avaliar(exemplos(), classificador(), n_boot=50)
        self.assertEqual(a, b)

    def test_sem_exemplos_do_split_falha(self):
        with self.assertRaises(ValueError):
            af.avaliar(exemplos(), classificador(), split="nao-existe")

    def test_modelo_que_rejeita_tudo_nao_quebra_o_json(self):
        c = classificador()
        c["threshold"] = 0.0
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "f.jsonl").write_text("".join(json.dumps(e) + "\n" for e in exemplos()), encoding="utf-8")
            (d / "validity-model.json").write_text(json.dumps(c), encoding="utf-8")
            af.main(["--features", str(d / "f.jsonl"), "--modelo", str(d / "validity-model.json"),
                     "--saida", str(d / "o.json"), "--n-boot", "10"])
            total = json.loads((d / "o.json").read_text(encoding="utf-8"))["scopes"]["all"]
            self.assertEqual(total["served"], 0)
            self.assertIsNone(total["validServedWith"])

    def test_cli_marca_silver_como_nao_final(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "f.jsonl").write_text("".join(json.dumps(e) + "\n" for e in exemplos()), encoding="utf-8")
            (d / "validity-model.json").write_text(json.dumps(classificador()), encoding="utf-8")
            (d / "validity-report.json").write_text(json.dumps({"labelSource": "silver"}), encoding="utf-8")
            af.main(["--features", str(d / "f.jsonl"), "--modelo", str(d / "validity-model.json"),
                     "--saida", str(d / "o.json"), "--n-boot", "20"])
            saida = json.loads((d / "o.json").read_text(encoding="utf-8"))
            self.assertEqual(saida["labelSource"], "silver")
            self.assertFalse(saida["finalResult"])
            self.assertEqual(len(saida["manifest"]["featuresSha256"]), 64)


if __name__ == "__main__":
    unittest.main()
