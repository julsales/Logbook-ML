import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

import paridade
import treino
import exportar
from exportar import FEATURE_NAMES, proba_exportado


def exemplos_sinteticos():
    x, y = paridade.dados_sinteticos(n=300, semente=3)
    out = []
    for i, (linha, invalida) in enumerate(zip(x, y)):
        base = i // 3
        out.append({"itemId": str(i), "baseId": f"b{base}", "split": "test" if base % 5 == 0 else "dev",
                    "features": [float(v) for v in linha], "invalid": bool(invalida)})
    return out


class PriorETestes(unittest.TestCase):
    def test_prior_area_lote_acerta_quando_so_a_composicao_decide(self):
        areas = ["matematica", "humanas"] * 40
        dev = [{"area": a, "lote": "l1"} for a in areas]
        y = np.array([a == "matematica" for a in areas])
        teste = [{"area": a, "lote": "l1"} for a in areas[:20]]
        folds = np.array([i % 5 for i in range(80)])
        r = treino.prior_por_grupo(dev, y, teste, y[:20], folds)
        self.assertEqual(r["keys"], ["area", "lote"])
        self.assertGreater(r["cvRocAuc"], 0.99)
        self.assertGreater(r["testRocAuc"], 0.99)

    def test_diagnostico_avisa_quando_o_modelo_nao_passa_do_prior(self):
        sel = {"cv": {"rocAuc": 0.70, "rejectionRate": 0.5}, "test": {"rocAuc": 0.7, "rejectionRate": 0.5}}
        d = treino.diagnosticar(sel, {"cvRocAuc": 0.69, "testRocAuc": 0.7})
        self.assertTrue(d["noSignalBeyondPrior"])
        d = treino.diagnosticar(sel, {"cvRocAuc": 0.60, "testRocAuc": 0.6})
        self.assertFalse(d["noSignalBeyondPrior"])

    def test_boosting_exportado_faz_a_mesma_conta_do_modelo(self):
        ex = [e for e in exemplos_sinteticos() if e["split"] == "dev"]
        x, y = treino.matriz(ex)
        for familia in treino.familias():
            if familia["nome"] not in ("lightgbm", "xgboost"):
                continue
            modelo = familia["configs"][0][1]().fit(x, y)
            c = exportar.exportar(modelo, familia["nome"], "teste", 0.5)
            esperado = modelo.predict_proba(x)[:, 1]
            obtido = np.array([proba_exportado(c, linha) for linha in x])
            self.assertLess(float(np.max(np.abs(esperado - obtido))), 1e-5, familia["nome"])


def exemplos_com_42_atributos():
    """Dois lotes: o atributo lexical 0 (coluna 8) decide a classe; os 8 de embedding são ruído puro."""
    rng = np.random.default_rng(5)
    out = []
    for i in range(400):
        base = i // 4
        invalida = bool(rng.random() < 0.4)
        lexicais = rng.normal(size=34)
        lexicais[0] += 3.0 * invalida
        out.append({"itemId": str(i), "baseId": f"b{base}", "split": "test" if base % 5 == 0 else "dev",
                    "lote": "lote-a" if base % 2 else "lote-b", "invalid": invalida,
                    "features": [float(v) for v in (*rng.normal(size=8), *lexicais)]})
    return out


class GruposDeAtributosTest(unittest.TestCase):
    NOMES = [*FEATURE_NAMES, *[f"lex_{i}" for i in range(34)]]

    def comparar(self, exemplos, nomes=None):
        dev = [e for e in exemplos if e["split"] == "dev"]
        teste = [e for e in exemplos if e["split"] == "test"]
        y = np.array([e["invalid"] for e in dev])
        folds = treino.folds_agrupados([e["baseId"] for e in dev], 5, treino.SEMENTE, y)
        fabrica = next(f for f in treino.familias() if f["nome"] == "logistic_regression")["configs"][2][1]
        return treino.comparar_grupos_de_atributos(fabrica, nomes or self.NOMES, dev, teste, folds,
                                                   "logistic_regression", "C=1")

    def test_o_grupo_que_tem_o_sinal_aparece_e_o_ruido_fica_no_acaso(self):
        r = self.comparar(exemplos_com_42_atributos())
        grupos = {g["key"]: g for g in r["groups"]}
        self.assertEqual(list(grupos), ["embeddings", "lexicais", "todos"])
        self.assertEqual([grupos[k]["columns"] for k in grupos], [8, 34, 42])
        self.assertLess(grupos["embeddings"]["cvRocAuc"], 0.65)
        self.assertGreater(grupos["lexicais"]["cvRocAuc"], 0.9)
        self.assertGreater(grupos["todos"]["testRocAuc"], 0.9)
        self.assertEqual((r["family"], r["params"]), ("logistic_regression", "C=1"))

    def test_cada_lote_tem_as_suas_medidas(self):
        r = self.comparar(exemplos_com_42_atributos())
        por_lote = next(g for g in r["groups"] if g["key"] == "lexicais")["byBatch"]
        self.assertEqual(set(por_lote), {"lote-a", "lote-b"})
        self.assertEqual(sum(v["devItems"] + v["testItems"] for v in por_lote.values()), 400)
        self.assertGreater(por_lote["lote-a"]["cvRocAuc"], 0.9)

    def test_lote_sem_as_duas_classes_no_teste_nao_inventa_auc(self):
        exemplos = exemplos_com_42_atributos()
        for e in exemplos:
            if e["lote"] == "lote-a" and e["split"] == "test":
                e["invalid"] = False
        por_lote = next(g for g in self.comparar(exemplos)["groups"] if g["key"] == "todos")["byBatch"]
        self.assertIsNone(por_lote["lote-a"]["testRocAuc"])
        self.assertIsNotNone(por_lote["lote-b"]["testRocAuc"])

    def test_sem_atributos_lexicais_nao_ha_o_que_comparar(self):
        self.assertIsNone(self.comparar(exemplos_sinteticos(), FEATURE_NAMES))

    def test_o_relatorio_traz_a_comparacao_e_o_modelo_exportado_nao_muda(self):
        logistica = [f for f in treino.familias() if f["nome"] in ("majority", "logistic_regression")]
        relatorio, classificador = treino.treinar(exemplos_com_42_atributos(), familias_=logistica, aninhada=False,
                                                  n_boot=0, nomes=self.NOMES)
        self.assertEqual(relatorio["selected"], "logistic_regression")
        self.assertEqual(relatorio["featureGroups"]["family"], "logistic_regression")
        self.assertEqual(classificador["featureNames"], self.NOMES)  # continua com os 42
        sem, _ = treino.treinar(exemplos_sinteticos(), familias_=logistica, aninhada=False, n_boot=0)
        self.assertIsNone(sem["featureGroups"])


class Memoriza:
    """Modelo que decora o treino (vizinho mais próximo no atributo 0): nota perfeita no treino, fraca fora dele."""

    def fit(self, x, y):
        self.x, self.y = x[:, 0], np.asarray(y, dtype=float)
        return self

    def predict_proba(self, x):
        p = self.y[np.abs(x[:, 0][:, None] - self.x[None, :]).argmin(axis=1)]
        return np.column_stack([1 - p, p])


class DiagnosticosTest(unittest.TestCase):
    def test_matriz_de_confusao_em_toda_metrica(self):
        m = treino.metricas([True, True, False, False, True, False], [0.9, 0.2, 0.8, 0.1, 0.7, 0.3], 0.5)
        self.assertEqual(m["confusion"], {"tp": 2, "fp": 1, "fn": 1, "tn": 2})
        self.assertEqual(sum(m["confusion"].values()), m["n"])
        # as chaves que já existiam continuam (o dashboard e o MLflow leem)
        for chave in ("n", "f1", "precision", "recall", "prAuc", "brier", "rocAuc", "rejectionRate"):
            self.assertIn(chave, m)

    def test_curva_pr_comeca_em_recall_zero_e_termina_em_recall_um(self):
        y = [True, True, False, False, True, False, False, False, True, False]
        c = treino.curva_pr(y, [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
        self.assertEqual((c["recall"][0], c["precision"][0]), (0.0, 1.0))
        self.assertEqual(c["recall"][-1], 1.0)
        self.assertEqual(c["prevalence"], 0.4)
        self.assertEqual(len(c["recall"]), len(c["precision"]))
        self.assertEqual(c["recall"], sorted(c["recall"]))

    def test_curva_pr_tem_no_maximo_50_pontos_e_guarda_as_pontas(self):
        rng = np.random.default_rng(1)
        c = treino.curva_pr(rng.uniform(size=500) < 0.2, rng.uniform(size=500))
        self.assertLessEqual(len(c["recall"]), 50)
        self.assertEqual((c["recall"][0], c["recall"][-1]), (0.0, 1.0))
        curta = treino.curva_pr([True, False, True], [0.9, 0.5, 0.1], max_pontos=2)
        self.assertEqual(len(curta["recall"]), 2)

    def test_curva_pr_sem_invalidas_nao_inventa_pontos(self):
        c = treino.curva_pr([False, False], [0.1, 0.2])
        self.assertEqual((c["recall"], c["precision"], c["prevalence"]), ([], [], 0.0))

    def test_validar_guarda_a_nota_do_treino_ao_lado_da_de_validacao(self):
        x, y = treino.matriz(exemplos_sinteticos())
        folds = np.arange(len(y)) % 5
        r = treino.validar(Memoriza, x, y, folds, True)
        self.assertAlmostEqual(r["trainRocAucMean"], 1.0)  # decorou o treino
        self.assertLess(r["cvRocAucMean"], r["trainRocAucMean"] - 0.1)  # e não generaliza
        self.assertTrue(0 <= r["trainF1Mean"] <= 1)
        self.assertIn("cvF1Mean", r)  # o que já existia continua

    def test_fora_do_fold_sem_treino_devolve_so_as_previsoes(self):
        x, y = treino.matriz(exemplos_sinteticos())
        folds = np.arange(len(y)) % 5
        self.assertEqual(treino.fora_do_fold(Memoriza, x, y, folds).shape, (len(y),))
        oof, no_treino = treino.fora_do_fold(Memoriza, x, y, folds, com_treino=True)
        self.assertEqual(sorted(no_treino), [0, 1, 2, 3, 4])
        self.assertEqual(len(no_treino[0]), int(np.sum(folds != 0)))

    def test_curvas_de_validacao_variam_um_hiperparametro_por_vez(self):
        nota = lambda params, treino_f1: {"params": params, "cvF1Mean": 0.5, "trainF1Mean": treino_f1,
                                          "cvRocAucMean": 0.6, "trainRocAucMean": 0.8}
        grade = [nota(f"n_estimators={n},max_depth={d},min_leaf=3", 0.5 + n / 1000 + d / 100)
                 for n in (50, 200) for d in (3, 6)]
        curvas = {c["param"]: c for c in treino.curvas_de_validacao("n_estimators=200,max_depth=3,min_leaf=3", grade)}
        self.assertEqual(set(curvas), {"n_estimators", "max_depth"})  # min_leaf não varia
        self.assertEqual(curvas["max_depth"]["values"], [3.0, 6.0])
        self.assertEqual(len(curvas["max_depth"]["trainF1"]), 2)
        self.assertAlmostEqual(curvas["max_depth"]["trainF1"][0], 0.5 + 0.2 + 0.03)  # n_estimators fixo em 200
        self.assertAlmostEqual(curvas["max_depth"]["trainF1"][1], 0.5 + 0.2 + 0.06)
        self.assertEqual(curvas["n_estimators"]["values"], [50.0, 200.0])
        self.assertEqual(curvas["n_estimators"]["selected"], 200.0)
        self.assertEqual(curvas["n_estimators"]["valRocAuc"], [0.6, 0.6])

    def test_curvas_de_validacao_sem_notas_de_treino_ou_sem_variacao(self):
        self.assertEqual(treino.curvas_de_validacao("k=5", [{"params": "k=3", "cvF1Mean": 0.5},
                                                           {"params": "k=5", "cvF1Mean": 0.5}]), [])
        self.assertEqual(treino.curvas_de_validacao("", [{"params": "prior", "cvF1Mean": 0.0, "trainF1Mean": 0.0}]), [])

    def test_o_relatorio_traz_confusao_curva_pr_e_treino_x_validacao(self):
        familias = [f for f in treino.familias() if f["nome"] in ("majority", "decision_tree")]
        relatorio, _ = treino.treinar(exemplos_sinteticos(), familias_=familias, aninhada=False, n_boot=0)
        self.assertEqual(relatorio["selected"], "decision_tree")
        for r in relatorio["results"]:
            for chave in ("cv", "test"):
                self.assertEqual(sum(r[chave]["confusion"].values()), r[chave]["n"])
            for g in r["grid"]:
                for chave in ("trainF1Mean", "trainRocAucMean", "cvRocAucMean"):
                    self.assertIn(chave, g)
        self.assertIn("confusion", next(r for r in relatorio["results"] if r["family"] == "decision_tree")["logo"])
        pr = relatorio["prCurve"]
        self.assertEqual(pr["family"], "decision_tree")
        self.assertTrue(0 < len(pr["recall"]) <= 50)
        curvas = relatorio["validationCurves"]
        self.assertEqual((curvas["family"], [c["param"] for c in curvas["curves"]]), ("decision_tree", ["max_depth"]))
        self.assertEqual(len(curvas["curves"][0]["values"]), 4)
        json.dumps(relatorio)  # tudo vai para o JSON do relatório


class TreinoTest(unittest.TestCase):
    def test_escolhe_pela_validacao_cruzada_e_exporta_para_o_app(self):
        relatorio, classificador = treino.treinar(exemplos_sinteticos(), aninhada=False, n_boot=0)
        familias = [r["family"] for r in relatorio["results"]]
        self.assertEqual(familias, ["majority", "similarity_rule", "logistic_regression", "knn",
                                    "decision_tree", "random_forest", "lightgbm", "xgboost"])
        escolhido = next(r for r in relatorio["results"] if r["family"] == relatorio["selected"])
        self.assertFalse(escolhido["baseline"])
        nao_baselines = [r for r in relatorio["results"] if not r["baseline"]]
        self.assertEqual(treino._nota_selecao(escolhido), max(treino._nota_selecao(r) for r in nao_baselines))
        self.assertIn("logo", escolhido)
        for r in relatorio["results"]:
            self.assertEqual("logo" in r, not r["baseline"])
            self.assertIn(r["params"], [g["params"] for g in r["grid"]])
        grade_rf = next(r for r in relatorio["results"] if r["family"] == "random_forest")["grid"]
        self.assertEqual(len(grade_rf), 4)
        self.assertEqual(classificador["family"], relatorio["selected"])
        self.assertEqual(classificador["featureNames"], FEATURE_NAMES)
        self.assertGreater(escolhido["test"]["f1"], 0.6)

    def test_sem_cos_answer_correct_omite_similarity_rule(self):
        nomes = [f"f_{i}" for i in range(len(FEATURE_NAMES))]
        fams = [f["nome"] for f in treino.familias(nomes=nomes)]
        self.assertNotIn("similarity_rule", fams)
        self.assertIn("majority", fams)
        nomes_deslocados = ["extra"] + list(FEATURE_NAMES)
        sim = next(f for f in treino.familias(nomes=nomes_deslocados) if f["nome"] == "similarity_rule")
        self.assertEqual(sim["configs"][0][1]().atributo, 2)

    def test_rotulos_silver_ficam_marcados_e_nao_sao_resultado(self):
        relatorio, _ = treino.treinar(exemplos_sinteticos(), label_source="silver")
        self.assertEqual(relatorio["labelSource"], "silver")
        self.assertFalse(relatorio["finalResult"])
        humano, _ = treino.treinar(exemplos_sinteticos())
        self.assertEqual(humano["labelSource"], "human")
        with self.assertRaises(ValueError):
            treino.treinar(exemplos_sinteticos(), label_source="outro")
    def test_diagnostico_ve_sinal_quando_ha_e_nao_ve_quando_os_rotulos_sao_acaso(self):
        com_sinal, _ = treino.treinar(exemplos_sinteticos(), aninhada=False, n_boot=0)
        d = com_sinal["diagnostics"]
        self.assertFalse(d["noSignal"])
        self.assertGreater(d["cvRocAuc"], 0.8)
        self.assertFalse(d["rejectsAlmostAll"])
        # Mesmos atributos, rotulos sorteados (12% invalidas): nao ha o que aprender.
        rng = np.random.default_rng(5)
        acaso = [{**e, "invalid": bool(rng.uniform() < 0.12)} for e in exemplos_sinteticos()]
        with mock.patch.object(treino, "REGRA_LIMIAR", "recall"):  # a regra "aceite" nunca rejeita quase tudo
            sem_sinal, _ = treino.treinar(acaso, aninhada=False, n_boot=0)
        d = sem_sinal["diagnostics"]
        self.assertTrue(d["noSignal"] or d["rejectsAlmostAll"])
        self.assertIn("rocAuc", sem_sinal["results"][2]["test"])

    def test_metricas_dizem_a_taxa_de_rejeicao_e_nao_inventam_auc_com_uma_classe(self):
        m = treino.metricas([False, False, True, True], [0.1, 0.2, 0.8, 0.9], 0.5)
        self.assertEqual(m["rejectionRate"], 0.5)
        self.assertEqual(m["rocAuc"], 1.0)
        self.assertIsNone(treino.metricas([False, False], [0.1, 0.9], 0.5)["rocAuc"])

    def test_folds_estratificados_nao_separam_bases_e_repartem_as_invalidas(self):
        grupos = [f"b{i // 3}" for i in range(150)]
        y = np.random.default_rng(1).uniform(size=150) < 0.15  # ~15% inválidas, misturadas dentro das bases
        folds = treino.folds_agrupados(grupos, 5, semente=1, y=y)
        por_base = {}
        for g, f in zip(grupos, folds):
            por_base.setdefault(g, set()).add(f)
        self.assertTrue(all(len(v) == 1 for v in por_base.values()))
        invalidas = [int(y[folds == f].sum()) for f in range(5)]
        self.assertEqual(sum(invalidas), int(y.sum()))
        self.assertLessEqual(max(invalidas) - min(invalidas), 2)

    def test_validacao_aninhada_e_ic_do_teste_no_relatorio(self):
        relatorio, _ = treino.treinar(exemplos_sinteticos(), n_boot=50)
        for r in relatorio["results"]:
            n = r["nestedCv"]
            self.assertEqual(n["outerFolds"], 5)
            self.assertTrue(0 <= n["f1Mean"] <= 1)
            lo, hi = r["testCi"]["f1"]
            self.assertLessEqual(lo, hi)
        relatorio, _ = treino.treinar(exemplos_sinteticos(), aninhada=False, n_boot=0)
        self.assertTrue(all("nestedCv" not in r and "testCi" not in r for r in relatorio["results"]))

    def test_ic_bootstrap_sorteia_bases_inteiras(self):
        y = np.array([True, False] * 20)
        proba = np.where(y, 0.9, 0.1)
        grupos = np.array([f"b{i // 2}" for i in range(40)])
        ic = treino.ic_bootstrap(y, proba, grupos, 0.5, n=100)
        self.assertEqual(ic["f1"], [1.0, 1.0])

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
        t = treino.escolher_limiar(y, proba, 0.8, regra="recall")
        self.assertGreaterEqual(treino.metricas(y, proba, t)["recall"], 0.8)

    def test_limiar_por_taxa_de_aceite(self):
        proba = np.linspace(0.0, 1.0, 101)
        t = treino.escolher_limiar(np.zeros(101, dtype=bool), proba, regra="aceite")
        self.assertAlmostEqual(float(np.mean(proba < t)), treino.ACEITE_ALVO, delta=0.02)
        empatadas = np.array([0.0] * 5 + [0.2] * 10 + [0.4] * 5)  # como um kNN com k=5
        t = treino.limiar_por_aceite(empatadas, 0.8)
        self.assertEqual(float(np.mean(empatadas < t)), 0.75)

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
                         "--relatorio", str(d / "r.json"), "--avaliacao", str(d / "a.json"), "--sem-aninhada", "--n-boot", "0"])
            modelo = json.loads((d / "m.json").read_text())
            self.assertEqual(json.loads((d / "r.json").read_text())["selected"], modelo["family"])
            self.assertIn("withModel", json.loads((d / "a.json").read_text()))


class ParidadeTest(unittest.TestCase):
    def test_exportados_dao_o_mesmo_numero_que_o_scikit_learn(self):
        fixture = paridade.gerar()
        self.assertEqual({m["classifier"]["family"] for m in fixture["models"]}, set(paridade.EXPORTAVEIS))
        for m in fixture["models"]:
            for linha, esperado in zip(fixture["rows"], m["proba"]):
                self.assertLess(abs(proba_exportado(m["classifier"], linha) - esperado), m["tolerance"])

    def test_atributos_lexicais_do_app_cobrem_lotes_e_bordas(self):
        fixture = paridade.gerar_lexicais(Path(__file__).resolve().parents[2] / "data")
        self.assertEqual(len(fixture["names"]), 34)
        self.assertGreater(len(fixture["cases"]), 40)
        for caso in fixture["cases"]:
            self.assertEqual(len(caso["features"]), 34, caso["id"])
            self.assertIn(caso["baseId"], fixture["bases"])
        self.assertTrue(any(c["id"].startswith("borda-") for c in fixture["cases"]))


if __name__ == "__main__":
    unittest.main()
