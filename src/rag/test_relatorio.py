import json
import pathlib
import shutil
import tempfile
import unittest

import pontuar
import relatorio

FIXTURE = pathlib.Path(__file__).parent / "testdata" / "go-rag-score"


class Recuperacao(unittest.TestCase):
    def setUp(self):
        self.pasta = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.saida = self.pasta / "rag-report.json"

    def rodada(self, derivadas=True, refazer_id=True, **troca):
        """A rodada do Go como o `rag-eval -retrieval-only` a grava: sem respostas nem dados do chat."""
        r = json.loads((FIXTURE / "run.json").read_text(encoding="utf-8"))
        r.update(chat_model="", citation_protocol="", chat_preprompt_fingerprint="", answers=[])
        if derivadas:
            r["enem"]["derived_relevance_queries"] = 40
            r["general_chat"]["derived_relevance_queries"] = 20
        r.update(troca)
        if refazer_id:
            r["run_id"] = pontuar.impressao_da_rodada(r)
        caminho = self.pasta / "run.json"
        caminho.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        return caminho

    def gravar(self, caminho):
        resumo = relatorio.gerar(caminho, self.saida)
        return resumo, json.loads(self.saida.read_text(encoding="utf-8"))

    def test_relatorio_so_de_recuperacao_com_julgamento_humano_pendente(self):
        origem = json.loads((FIXTURE / "run.json").read_text(encoding="utf-8"))
        _, rep = self.gravar(self.rodada())
        self.assertIsNone(rep["human"])
        self.assertEqual(rep["relevance_basis"], "derived-from-source")
        self.assertEqual(rep["targets_scope"], "retrieval")
        for parte, n in (("enem", 40), ("general_chat", 20)):
            self.assertEqual(rep[parte]["queries"], n)
            self.assertEqual(rep[parte]["derived_relevance_queries"], n)
            self.assertEqual(rep[parte]["hit_at_8"], origem[parte]["hit_at_8"])
            self.assertEqual(rep[parte]["mrr"], origem[parte]["mrr"])
            self.assertNotIn("results", rep[parte])
        self.assertNotIn("answers", rep)

    def test_metas_so_da_recuperacao(self):
        r = json.loads((FIXTURE / "run.json").read_text(encoding="utf-8"))
        for hit, mrr, esperado in ((0.8, 0.5, True), (0.79, 0.9, False), (0.9, 0.49, False)):
            enem = {**r["enem"], "hit_at_8": hit, "mrr": mrr}
            chat = {**r["general_chat"], "hit_at_8": 0.9, "mrr": 0.9}
            self.saida.unlink(missing_ok=True)
            resumo, rep = self.gravar(self.rodada(enem=enem, general_chat=chat))
            self.assertIs(rep["targets_met"], esperado)
            self.assertIn("pending", resumo)

    def test_origem_dos_rotulos(self):
        _, rep = self.gravar(self.rodada(derivadas=False))
        self.assertEqual(rep["relevance_basis"], "human-reviewed")
        r = json.loads((FIXTURE / "run.json").read_text(encoding="utf-8"))
        self.saida.unlink()
        _, rep = self.gravar(self.rodada(derivadas=False, enem={**r["enem"], "derived_relevance_queries": 3}))
        self.assertEqual(rep["relevance_basis"], "mixed")

    def test_so_o_enem_deixa_o_chat_pendente(self):
        zerado = {"queries": 0, "real_queries": 0, "synthetic_queries": 0, "hit_at_8": 0, "mrr": 0, "results": None}
        resumo, rep = self.gravar(self.rodada(general_chat=zerado))
        self.assertIsNone(rep["general_chat"])
        self.assertIsNone(rep["targets_met"])
        self.assertEqual(rep["relevance_basis"], "derived-from-source")
        self.assertEqual(rep["enem"]["queries"], 40)
        self.assertIn("chat not measured", resumo)

    def test_rodada_alterada_ou_incompleta_e_recusada(self):
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "impressão digital"):
            self.gravar(self.rodada(refazer_id=False))
        r = json.loads((FIXTURE / "run.json").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "incompleto"):
            self.gravar(self.rodada(enem={**r["enem"], "queries": 39}))
        self.assertFalse(self.saida.exists())

    def test_nao_sobrescreve_e_main_avisa(self):
        caminho = self.rodada()
        self.assertEqual(relatorio.main(["--run", str(caminho), "--saida", str(self.saida)]), 0)
        self.assertEqual(relatorio.main(["--run", str(caminho), "--saida", str(self.saida)]), 1)


if __name__ == "__main__":
    unittest.main()
