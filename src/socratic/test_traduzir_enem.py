"""Testes da tradução das questões para o inglês: sem rede, com um cliente falso."""

import json
import tempfile
import unittest
from pathlib import Path

import avaliacao as av
import traduzir_enem as tr

Q = {"id": "2023-questao_07", "ano": 2023, "area": "matematica",
     "enunciado": "Uma caixa tem 2,5 m de altura e 1.000 litros de capacidade. Qual é o volume da caixa?",
     "alternativas": ["10 litros", "100 litros", "1.000 litros", "2,5 m³", "25 m³"], "gabarito": "C"}
BOA = {"question": "A box is 2.5 m tall and holds 1,000 liters. What is the volume of the box?",
       "alternatives": ["10 liters", "100 liters", "1,000 liters", "2.5 m³", "25 m³"]}


class Validar(unittest.TestCase):
    def test_aceita_traducao_fiel(self):
        self.assertEqual(tr.validar(Q, BOA), (True, ""))

    def test_recusa_problemas(self):
        self.assertEqual(tr.validar(Q, None)[1], "json")
        self.assertEqual(tr.validar(Q, dict(BOA, alternatives=BOA["alternatives"][:4]))[1], "alternativas")
        self.assertEqual(tr.validar(Q, dict(BOA, question=Q["enunciado"], alternatives=Q["alternativas"]))[1],
                         "nao ingles")
        sem_2_5 = dict(BOA, question=BOA["question"].replace("2.5", "3"),
                       alternatives=[a.replace("2.5", "3") for a in BOA["alternatives"]])
        self.assertEqual(tr.validar(Q, sem_2_5)[1], "numeros")


class Cliente:
    modelo = "falso"

    def __init__(self):
        self.sessoes = []

    def completar(self, mensagens, sessao):
        self.sessoes.append(sessao)
        return "<think>ok</think>```json\n" + json.dumps(BOA) + "\n```"


class Principal(unittest.TestCase):
    def test_traduz_retoma_e_le_como_o_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "enem").mkdir()
            linhas = [json.dumps({"id": f"questao_0{i}", "question": Q["enunciado"], "alternatives": Q["alternativas"],
                                  "label": "C", "area": "matematica"}, ensure_ascii=False) for i in (1, 2, 3)]
            (tmp / "enem" / "2023.jsonl").write_text("\n".join(linhas), encoding="utf-8")
            cli = Cliente()
            args = ["--enem", str(tmp / "enem"), "--saida", str(tmp / "en"), "--workers", "1"]
            tr.main(args, cliente=cli)
            self.assertEqual(len(cli.sessoes), 3)
            tr.main(args, cliente=cli)  # retomar nao traduz de novo
            self.assertEqual(len(cli.sessoes), 3)
            qs = av.carregar_questoes(tmp / "en" / "2023.jsonl", 2023)
            self.assertEqual([x["id"] for x in qs], ["2023-questao_01", "2023-questao_02", "2023-questao_03"])
            self.assertEqual((qs[0]["idioma"], qs[0]["gabarito"]), ("en", "C"))
            self.assertTrue(av.documento(qs[0]).startswith("Base question (ENEM 2023, matematica):"))


if __name__ == "__main__":
    unittest.main()
