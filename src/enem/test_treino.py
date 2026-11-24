import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import paridade
import treino
from exportar import FEATURE_NAMES, proba_exportado


def exemplos_sinteticos():
    x, y = paridade.dados_sinteticos(n=300, semente=3)
    out = []
    for i, (linha, invalida) in enumerate(zip(x, y)):
        base = i // 3
        out.append({"itemId": str(i), "baseId": f"b{base}", "split": "test" if base % 5 == 0 else "dev",
                    "features": [float(v) for v in linha], "invalid": bool(invalida)})
    return out


class TreinoTest(unittest.TestCase):
    def test_escolhe_pela_validacao_cruzada_e_exporta_para_o_app(self):
        relatorio, classificador = treino.treinar(exemplos_sinteticos())
        familias = [r["family"] for r in relatorio["results"]]
        self.assertEqual(familias, ["majority", "similarity_rule", "logistic_regression", "knn",
                                    "decision_tree", "random_forest"])
        escolhido = next(r for r in relatorio["results"] if r["family"] == relatorio["selected"])
        self.assertFalse(escolhido["baseline"])
        nao_baselines = [r for r in relatorio["results"] if not r["baseline"]]
        self.assertEqual(escolhido["cvF1Mean"], max(r["cvF1Mean"] for r in nao_baselines))
        self.assertIn("logo", escolhido)
        for r in relatorio["results"]:
            self.assertEqual("logo" in r, not r["baseline"])
            self.assertIn(r["params"], [g["params"] for g in r["grid"]])
        grade_rf = next(r for r in relatorio["results"] if r["family"] == "random_forest")["grid"]
        self.assertEqual(len(grade_rf), 4)
        self.assertEqual(classificador["family"], relatorio["selected"])
        self.assertEqual(classificador["featureNames"], FEATURE_NAMES)
        self.assertGreater(escolhido["test"]["f1"], 0.6)

    def test_rotulos_silver_ficam_marcados_e_nao_sao_resultado(self):
        relatorio, _ = treino.treinar(exemplos_sinteticos(), label_source="silver")
        self.assertEqual(relatorio["labelSource"], "silver")
        self.assertFalse(relatorio["finalResult"])
        humano, _ = treino.treinar(exemplos_sinteticos())
        self.assertEqual(humano["labelSource"], "human")
        with self.assertRaises(ValueError):
            treino.treinar(exemplos_sinteticos(), label_source="outro")

    def test_folds_agrupados_nao_separam_uma_questao_base(self):
        grupos = [f"b{i // 3}" for i in range(60)]
        folds = treino.folds_agrupados(grupos, 5)
        for g in set(grupos):
            self.assertEqual(len({f for f, h in zip(folds, grupos) if h == g}), 1)
        self.assertEqual(set(folds), set(range(5)))

    def test_recusa_folds_demais_e_split_faltando(self):
        exemplos = exemplos_sinteticos()
        with self.assertRaises(ValueError):
            treino.treinar(exemplos, n_folds=1000)
        with self.assertRaises(ValueError):
            treino.treinar([e for e in exemplos if e["split"] == "dev"])

    def test_limiar_prefere_o_recall_alvo(self):
        y = np.array([True, True, True, False, False, False])
        proba = np.array([0.9, 0.6, 0.2, 0.5, 0.1, 0.05])
        t = treino.escolher_limiar(y, proba, 0.8)
        self.assertGreaterEqual(treino.metricas(y, proba, t)["recall"], 0.8)

    def test_avaliacao_com_e_sem_o_modelo(self):
        exemplos = [{"split": "test", "features": [0.0, v] + [0.0] * 6, "invalid": inv}
                    for v, inv in ((0.9, False), (0.9, True), (0.1, True), (0.1, False))]
        exemplos.append({"split": "dev", "features": [0.0] * 8, "invalid": True})
        r = treino.avaliar_com_e_sem(lambda x: np.where(x[:, 1] <= 0.5, 0.9, 0.1), 0.5, "arvore", exemplos)
        self.assertEqual((r["questions"], r["invalid"]), (4, 2))
        self.assertEqual(r["withoutModel"]["invalidRate"], 0.5)
        self.assertEqual((r["withModel"]["served"], r["withModel"]["invalidServed"]), (2, 1))
        self.assertEqual((r["validKept"], r["invalidBlocked"], r["real"]), (0.5, 0.5, False))

    def test_main_grava_os_tres_arquivos(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "features.jsonl").write_text("".join(json.dumps(e) + "\n" for e in exemplos_sinteticos()))
            treino.main(["--features", str(d / "features.jsonl"), "--modelo", str(d / "m.json"),
                         "--relatorio", str(d / "r.json"), "--avaliacao", str(d / "a.json")])
            modelo = json.loads((d / "m.json").read_text())
            self.assertEqual(json.loads((d / "r.json").read_text())["selected"], modelo["family"])
            self.assertIn("withModel", json.loads((d / "a.json").read_text()))


class ParidadeTest(unittest.TestCase):
    def test_exportados_dao_o_mesmo_numero_que_o_scikit_learn(self):
        fixture = paridade.gerar()
        self.assertEqual({m["classifier"]["family"] for m in fixture["models"]}, set(paridade.EXPORTAVEIS))
        for m in fixture["models"]:
            for linha, esperado in zip(fixture["rows"], m["proba"]):
                self.assertAlmostEqual(proba_exportado(m["classifier"], linha), esperado, places=9)


if __name__ == "__main__":
    unittest.main()
