import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import avaliar_filtro as af
from exportar import FEATURE_NAMES


def classificador():
    """RegressÃ£o logÃ­stica que sÃ³ olha cos_answer_correct (atributo 1): baixo = invÃ¡lida."""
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

    def test_best_of_n_escolhe_a_melhor_e_cai_para_a_original(self):
        # 3 candidatas por base; o modelo perfeito escolhe uma valida quando existe e, quando todas sao
        # invalidas, a escolhida ainda e rejeitada e o app serve a questao original (fallback).
        r = af.avaliar(exemplos(), classificador(), n_boot=50)
        b = r["bestOfN"]["all"]
        self.assertEqual(b["baseQuestions"], 40)
        self.assertEqual(b["meanCandidates"], 3.0)
        self.assertEqual(b["validAmongServedGenerated"], 1.0)
        self.assertEqual(b["validWithFallback"], 1.0)
        self.assertGreaterEqual(b["bestPickValid"], b["randomPickValid"])
        self.assertAlmostEqual(b["fallbackRate"], 1 - b["anyCandidateValid"])
        self.assertLessEqual(b["ci95"]["withFallbackGain"][0], b["withFallbackGain"] + 1e-9)

    def test_best_of_n_sem_modelo_util_nao_ganha_do_sorteio(self):
        c = classificador()
        c["logistic"]["weights"] = [0] * 8  # probabilidade igual para todas: escolhe a primeira
        b = af.avaliar(exemplos(), c, n_boot=20)["bestOfN"]["all"]
        self.assertLess(abs(b["bestPickGain"]), 0.2)

    def test_escopos_por_lote(self):
        ex = exemplos()
        for e in ex:
            e["lote"] = "lote-a" if e["baseId"] < "b2" else "lote-b"
        r = af.avaliar(ex, classificador(), n_boot=20)
        self.assertIn("batch-lote-a", r["scopes"])
        self.assertIn("batch-lote-b", r["scopes"])
        self.assertEqual(r["scopes"]["batch-lote-a"]["generated"] + r["scopes"]["batch-lote-b"]["generated"], 120)
        self.assertIn("batch-lote-a", r["bestOfN"])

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
