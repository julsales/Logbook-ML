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
        self.assertIn("O que o modelo aprendeu a barrar", texto)
        self.assertNotIn("silver", texto.lower())


if __name__ == "__main__":
    unittest.main()
