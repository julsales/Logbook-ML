import csv
import json
import tempfile
import unittest
from pathlib import Path

import rotulagem


def base(id_="2020-q1", area="humanas"):
    return {"split": "dev", "question": {
        "id": id_, "year": 2020, "number": 1, "area": area, "stem": "Texto de apoio.",
        "alternatives": ["um", "dois", "tres", "quatro", "cinco"], "answerKey": "C"}}


def geracao(id_="2020-q1", n=3, valida=True):
    pares = [{"question": f"Pergunta {i}?", "alternatives": ["a", "b", "c", "d", "e"], "key": "B", "answer": "b"} for i in range(n)]
    return {"baseId": id_, "split": "dev", "area": "humanas", "model": "m", "pairs": pares, "rejected": [], "formatValid": valida}


class Itens(unittest.TestCase):
    def test_expande_pares_com_id_opaco_e_estavel(self):
        itens = rotulagem.montar_itens([geracao()], [base()])
        self.assertEqual(len(itens), 3)
        self.assertEqual(len({i["itemId"] for i in itens}), 3)
        self.assertEqual(itens[0]["itemId"], rotulagem.id_opaco("m", "2020-q1", 0))
        self.assertEqual(len(itens[0]["itemId"]), 12)
        self.assertEqual(itens[0]["key"], "C) tres")
        self.assertNotIn("m", itens[0]["itemId"][:0])

    def test_ignora_formato_invalido_e_recusa_base_desconhecida(self):
        self.assertEqual(rotulagem.montar_itens([geracao(valida=False)], [base()]), [])
        with self.assertRaises(ValueError):
            rotulagem.montar_itens([geracao("outra")], [base()])


class Planilhas(unittest.TestCase):
    def test_planilha_cega_e_piloto_igual_para_todos(self):
        with tempfile.TemporaryDirectory() as d:
            bases = [base(f"2020-q{i}") for i in range(1, 6)]
            ger = [geracao(f"2020-q{i}") for i in range(1, 6)]
            Path(d, "b.jsonl").write_text("\n".join(json.dumps(b) for b in bases), encoding="utf-8")
            Path(d, "g.jsonl").write_text("\n".join(json.dumps(g) for g in ger), encoding="utf-8")
            itens, nomes = rotulagem.exportar(Path(d, "b.jsonl"), Path(d, "g.jsonl"), Path(d, "out"), "a,b", 4, 7)
            self.assertEqual((len(itens), nomes), (15, ["a", "b"]))
            def ids(nome):
                with open(Path(d, "out", nome), encoding="utf-8", newline="") as f:
                    leitor = csv.reader(f)
                    cab = next(leitor)
                    self.assertEqual(cab, rotulagem.CABECALHO)
                    return [r[0] for r in leitor]
            self.assertEqual(sorted(ids("pilot-a.csv")), sorted(ids("pilot-b.csv")))
            self.assertEqual(len(ids("pilot-a.csv")), 4)
            self.assertEqual(sorted(ids("sheet-a.csv")), sorted(ids("sheet-b.csv")))
            self.assertNotEqual(ids("sheet-a.csv"), ids("sheet-b.csv"))
            texto = Path(d, "out", "sheet-a.csv").read_text(encoding="utf-8")
            self.assertNotIn("humanas", texto.split("\n", 1)[0])

    def test_le_planilha_com_coluna_extra_e_varios_formatos(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "s.csv")
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([*rotulagem.CABECALHO, "qualidade"])
                w.writerow(["x1", "", "", "", "", "", "1", "sim", "S", "true", "3"])
                w.writerow(["x2", "", "", "", "", "", "0", "não", "n", "False", "1"])
            self.assertEqual(rotulagem.ler_planilha(p), [("x1", [True] * 4), ("x2", [False] * 4)])

    def test_linha_em_branco_e_incompleta_e_meio_preenchida_e_erro(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "s.csv")
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(rotulagem.CABECALHO)
                w.writerow(["x1", "", "", "", "", "", "1", "1", "1", "1"])
                w.writerow(["x2", "", "", "", "", "", "", "", "", ""])
            with self.assertRaises(rotulagem.Incompleta) as c:
                rotulagem.ler_planilha(p)
            self.assertEqual((len(c.exception.rotulos), c.exception.em_branco), (1, 1))
            with open(p, "a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(["x3", "", "", "", "", "", "1", "", "", ""])
            with self.assertRaises(ValueError):
                rotulagem.ler_planilha(p)


class Concordancia(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(rotulagem.kappa_cohen([True, False, True, False], [True, False, True, False]), 1.0)
        self.assertAlmostEqual(rotulagem.kappa_cohen([True, True, False, False], [True, False, True, False]), 0.0)
        self.assertIsNone(rotulagem.kappa_cohen([True, True], [True, True]))

    def test_comparar_so_pareados_e_divergencias(self):
        sim, nao = [True] * 4, [False] * 4
        a = [("1", sim), ("2", sim), ("3", nao), ("so_a", sim)]
        b = [("1", sim), ("2", nao), ("3", nao)]
        r = rotulagem.comparar(a, b)
        self.assertEqual(r["paired"], 3)
        self.assertEqual(r["disagreements"], ["2"])
        self.assertFalse(r["meetsTarget"])


class Juncao(unittest.TestCase):
    def itens(self):
        return rotulagem.montar_itens([geracao(n=2)], [base()])

    def test_concordam_divergem_e_adjudicacao(self):
        itens = self.itens()
        i0, i1 = itens[0]["itemId"], itens[1]["itemId"]
        sim, nao = [True] * 4, [False] * 4
        a, b = [(i0, sim), (i1, sim)], [(i0, sim), (i1, nao)]
        with self.assertRaises(rotulagem.Pendentes) as c:
            rotulagem.juntar(itens, a, b, {})
        self.assertEqual(c.exception.ids, [i1])
        final = rotulagem.juntar(itens, a, b, {i1: False})
        self.assertEqual([(r["questaoValida"], r["adjudicated"], r["synthetic"]) for r in final], [(True, False, True), (False, True, True)])
        self.assertEqual(final[0]["itemId"], i0)

    def test_item_sem_rotulo_de_um_anotador(self):
        itens = self.itens()
        with self.assertRaises(ValueError):
            rotulagem.juntar(itens, [(itens[0]["itemId"], [True] * 4)], [], {})


class Relatorio(unittest.TestCase):
    def test_tabela_por_modelo_conta_diversidade_so_entre_formatos_validos(self):
        import geracao
        g = [
            {"model": "m", "split": "dev", "formatValid": True, "diverse": True, "seconds": 10.0},
            {"model": "m", "split": "dev", "formatValid": True, "diverse": False, "seconds": 20.0},
            {"model": "m", "split": "dev", "formatValid": False, "diverse": False, "seconds": 90.0},
            {"model": "m", "split": "test", "formatValid": True, "diverse": True, "seconds": 5.0},
        ]
        t = geracao.tabela_por_modelo(g)
        dev = t[("m", "dev")]
        self.assertEqual(dev["n"], 3)
        self.assertAlmostEqual(dev["formato"], 200 / 3)
        self.assertAlmostEqual(dev["diversidade"], 50.0)
        self.assertEqual((dev["mediana"], dev["p90"]), (20.0, 90.0))
        self.assertEqual(t[("m", "test")]["n"], 1)
        self.assertEqual(geracao.percentil([], 0.5), 0.0)


if __name__ == "__main__":
    unittest.main()
