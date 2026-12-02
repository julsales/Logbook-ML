"""Smoke do dashboard com o AppTest do Streamlit: a página abre sem exceção e mostra as abas certas.
Sem o Streamlit instalado (CI só com a biblioteca padrão), os testes são pulados."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # pragma: no cover
    AppTest = None

HERE = Path(__file__).resolve().parent
PRINCIPAIS = ["Dados", "Treino", "Ganho", "Produção"]


@unittest.skipIf(AppTest is None, "streamlit não instalado")
class SmokeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data = Path(self._tmp.name) / "data"

    def tearDown(self):
        self._tmp.cleanup()

    def abrir(self):
        env = {"DATA_ROOT": str(self.data), "API_URL": "", "MLFLOW_URL": ""}
        with mock.patch.dict(os.environ, env):
            at = AppTest.from_file(str(HERE / "app.py"), default_timeout=60).run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        return at

    def texto(self, at) -> str:
        partes = [e.value for e in [*at.markdown, *at.caption, *at.title, *at.header, *at.subheader]]
        partes += [t.label for t in at.tabs]
        return "\n".join(str(p) for p in partes)

    def test_amostra_abre_com_as_quatro_abas_primeiro(self):
        self.data.mkdir()
        at = self.abrir()
        labels = [t.label for t in at.tabs]
        self.assertEqual(labels[:4], PRINCIPAIS)
        self.assertEqual(labels[4:], ["Modelo socrático", "RAG", "Desempenho local", "Planilhas"])
        self.assertNotIn("silver", self.texto(at).lower())

    def test_sem_socratico_e_rag_as_abas_somem(self):
        shutil.copytree(HERE / "sample", self.data)
        for nome in ("socratic-eval.json", "socratic-blind.csv", "socratic-blind-key.csv",
                     "socratic-plausibility.json", "rag-report.json"):
            (self.data / nome).unlink()
        at = self.abrir()
        labels = [t.label for t in at.tabs]
        self.assertEqual(labels[:4], PRINCIPAIS)
        self.assertNotIn("Modelo socrático", labels)
        self.assertNotIn("RAG", labels)
        self.assertNotIn("silver", self.texto(at).lower())

    def test_o_painel_explica_a_regra_que_define_a_questao_invalida(self):
        shutil.copytree(HERE / "sample", self.data)
        lote = self.data / "input" / "lote-x"
        lote.mkdir(parents=True)
        linha = {"itemId": "a", "baseId": "b", "area": "matematica", "questaoValida": False, "labelSource": "silver",
                 "verifier": "juiz", "judgeCommandAgrees": True, "judgeKeepsArea": True, "judgeCopiedText": False,
                 "judgeCriteria": {"consistente_gabarito": True, "mesmo_conteudo": True, "independente": True,
                                   "resposta_unica": True}}
        (lote / "labelled-silver.jsonl").write_text(json.dumps(linha) + "\n", encoding="utf-8")
        (self.data / "pipeline-run.json").write_text(json.dumps({"rodada": "r1", "regraDoRotulo": "completa", "itens": 1, "lotes": []}),
                                                     encoding="utf-8")
        texto = self.texto(self.abrir())
        self.assertIn("Quando uma questão conta como inválida", texto)
        self.assertIn("nota de qualidade", texto)
        self.assertNotIn("silver", texto.lower())

    def test_aba_treino_mostra_a_comparacao_de_grupos_de_atributos(self):
        shutil.copytree(HERE / "sample", self.data)
        texto = self.texto(self.abrir())
        self.assertIn("Quais atributos fazem diferença?", texto)  # a seção existe mesmo sem a comparação no relatório
        caminho = self.data / "validity-report.json"
        relatorio = json.loads(caminho.read_text(encoding="utf-8"))
        lote = lambda cv: {"devItems": 100, "testItems": 20, "devInvalid": 30, "testInvalid": 6, "cvRocAuc": cv, "testRocAuc": cv}
        grupo = lambda chave, cols, cv: {"key": chave, "label": chave, "columns": cols, "cvRocAuc": cv, "testRocAuc": cv,
                                         "byBatch": {"go-sem-filtro": lote(cv), "python-filtrado": lote(0.55)}}
        relatorio["featureGroups"] = {"family": "logistic", "params": "C=1", "groups": [
            grupo("embeddings", 8, 0.63), grupo("lexicais", 34, 0.90), grupo("todos", 42, 0.90)]}
        caminho.write_text(json.dumps(relatorio), encoding="utf-8")
        texto = self.texto(self.abrir())
        self.assertIn("Quais atributos fazem diferença?", texto)
        self.assertIn("quase não acrescentam", texto)
        self.assertIn("Dentro do lote python-filtrado", texto)
        self.assertNotIn("silver", texto.lower())


if __name__ == "__main__":
    unittest.main()
