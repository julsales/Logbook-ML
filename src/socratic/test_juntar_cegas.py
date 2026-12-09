import csv
import json
import tempfile
import unittest
from pathlib import Path

import juntar_cegas as jc


def rodada(raiz, nome, manifesto, cenarios):
    pasta = Path(raiz) / nome
    pasta.mkdir()
    (pasta / "socratic-eval.json").write_text(json.dumps({"manifest": manifesto}), encoding="utf-8")
    jc.escrever_csv(pasta / "socratic-blind.csv", ["cenario", "area", "enunciado", "aluno", "resposta_a",
                                                     "resposta_b", "nota_a", "nota_b"],
                    [{"cenario": c, "area": "x", "enunciado": "e", "aluno": "a", "resposta_a": "ra",
                      "resposta_b": "rb", "nota_a": "", "nota_b": ""} for c in cenarios])
    jc.escrever_csv(pasta / "socratic-blind-key.csv", ["cenario", "a", "b"],
                    [{"cenario": c, "a": "with", "b": "without"} for c in cenarios])
    return pasta


class JuntarCegasTest(unittest.TestCase):
    def test_variantes(self):
        self.assertEqual(jc.variante({"language": "pt", "noteLanguage": "pt"}), ("pt-nota", "Português", "Nota"))
        self.assertEqual(jc.variante({"language": "en", "mode": "retrieval"}), ("en-busca", "Inglês", "Busca"))
        self.assertEqual(jc.variante({"language": "en", "noteLanguage": "pt"}),
                         ("en-nota-questao-pt", "Inglês (questão em português)", "Nota"))

    def test_junta_agrupando_por_questao_e_com_chave(self):
        with tempfile.TemporaryDirectory() as d:
            pt = rodada(d, "pt", {"language": "pt", "noteLanguage": "pt"}, ["q1", "q2"])
            en = rodada(d, "en", {"language": "en", "noteLanguage": "en"}, ["q1", "q2"])
            planilha, chave, origem = jc.juntar([pt, en])
        self.assertEqual([l["cenario"] for l in planilha], ["pt-nota/q1", "en-nota/q1", "pt-nota/q2", "en-nota/q2"])
        self.assertEqual([l["idioma"] for l in planilha], ["Português", "Inglês", "Português", "Inglês"])
        self.assertEqual({k["cenario"] for k in chave}, {l["cenario"] for l in planilha})
        self.assertEqual(len(origem), 2)

    def test_recusa_variante_repetida(self):
        with tempfile.TemporaryDirectory() as d:
            a = rodada(d, "a", {"language": "pt"}, ["q1"])
            b = rodada(d, "b", {"language": "pt"}, ["q1"])
            with self.assertRaises(SystemExit):
                jc.juntar([a, b])


if __name__ == "__main__":
    unittest.main()
