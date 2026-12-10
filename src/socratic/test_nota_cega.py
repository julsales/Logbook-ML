import csv
import json
import tempfile
import unittest
from pathlib import Path

import nota_cega as nc

CHAVE = [{"cenario": f"c{i}", "a": "with" if i % 2 == 0 else "without",
          "b": "without" if i % 2 == 0 else "with"} for i in range(6)]


def planilha(com, sem):
    """Monta as linhas da planilha cega: a nota de cada lado cai na coluna que a chave manda."""
    linhas = []
    for i, k in enumerate(CHAVE):
        n_com, n_sem = com[i], sem[i]
        a, b = (n_com, n_sem) if k["a"] == "with" else (n_sem, n_com)
        linhas.append({"cenario": k["cenario"], "nota_a": str(a), "nota_b": str(b)})
    return linhas


class NotaCegaTest(unittest.TestCase):
    def test_separa_por_idioma(self):
        ana = nc.notas_da_planilha(planilha([5, 4, 5, 4, 5, 4], [2, 3, 2, 3, 2, 3]), CHAVE)
        bia = nc.notas_da_planilha(planilha([4, 4, 4, 4, 4, 4], [3, 3, 3, 3, 3, 3]), CHAVE)
        idiomas = {f"c{i}": "Português" if i < 4 else "Inglês" for i in range(6)}
        r = nc.por_idioma({"Ana": ana, "Bia": bia}, idiomas)
        self.assertEqual(sorted(r), ["Inglês", "Português"])
        self.assertEqual(r["Português"]["cenarios"], 4)
        self.assertEqual(r["Inglês"]["cenarios"], 2)


    def test_desembaralha_pela_chave(self):
        notas = nc.notas_da_planilha(planilha([5, 4, 5, 4, 5, 4], [2, 3, 2, 3, 2, 3]), CHAVE)
        self.assertEqual(notas["c0"], (5, 2))
        self.assertEqual(notas["c1"], (4, 3))

    def test_ignora_notas_vazias_ou_fora_de_1_a_5(self):
        linhas = planilha([5] * 6, [2] * 6)
        linhas[0]["nota_a"] = ""
        linhas[1]["nota_b"] = "7"
        notas = nc.notas_da_planilha(linhas, CHAVE)
        self.assertNotIn("c0", notas)
        self.assertNotIn("c1", notas)
        self.assertEqual(len(notas), 4)

    def test_sinal_exato(self):
        self.assertEqual(nc.teste_do_sinal(0, 0), 1.0)
        self.assertAlmostEqual(nc.teste_do_sinal(6, 0), 2 / 64)
        self.assertAlmostEqual(nc.teste_do_sinal(3, 3), 1.0)

    def test_kappa(self):
        iguais = [(1, 1), (3, 3), (5, 5), (2, 2)]
        self.assertAlmostEqual(nc.kappa_quadratico(iguais), 1.0)
        self.assertIsNone(nc.kappa_quadratico([(3, 3), (3, 3)]))
        self.assertLess(nc.kappa_quadratico([(1, 5), (5, 1), (1, 5), (5, 1)]), 0)

    def test_meta_atingida_quando_as_duas_pessoas_preferem_e_a_media_passa(self):
        ana = nc.notas_da_planilha(planilha([4, 4, 5, 4, 4, 5], [2, 3, 2, 3, 2, 3]), CHAVE)
        bia = nc.notas_da_planilha(planilha([4, 3, 4, 4, 5, 4], [3, 2, 3, 2, 3, 2]), CHAVE)
        r = nc.resumir({"Ana": ana, "Bia": bia})
        self.assertEqual(r["avaliadores"], 2)
        self.assertEqual(r["cenarios"], 6)
        self.assertGreaterEqual(r["comModelo"]["media"], 3.5)
        self.assertTrue(r["cadaPessoaPrefere"])
        self.assertTrue(r["atingeMeta"])
        self.assertEqual((r["ganhaCom"], r["ganhaSem"]), (6, 0))
        self.assertAlmostEqual(r["sinalP"], 2 / 64)

    def test_meta_nao_atingida_se_uma_pessoa_prefere_o_base(self):
        ana = nc.notas_da_planilha(planilha([5, 5, 5, 5, 5, 5], [2, 2, 2, 2, 2, 2]), CHAVE)
        bia = nc.notas_da_planilha(planilha([3, 3, 3, 3, 3, 3], [4, 4, 4, 4, 4, 4]), CHAVE)
        r = nc.resumir({"Ana": ana, "Bia": bia})
        self.assertFalse(r["cadaPessoaPrefere"])
        self.assertFalse(r["atingeMeta"])

    def test_meta_nao_atingida_com_media_baixa(self):
        ana = nc.notas_da_planilha(planilha([3, 3, 3, 3, 3, 3], [1, 1, 1, 1, 1, 1]), CHAVE)
        bia = nc.notas_da_planilha(planilha([3, 3, 3, 3, 3, 3], [1, 1, 1, 1, 1, 1]), CHAVE)
        r = nc.resumir({"Ana": ana, "Bia": bia}, media_minima=3.5)
        self.assertFalse(r["atingeMeta"])

    def test_so_conta_cenarios_que_as_duas_avaliaram(self):
        ana = nc.notas_da_planilha(planilha([4] * 6, [2] * 6), CHAVE)
        bia = nc.notas_da_planilha(planilha([4] * 6, [2] * 6), CHAVE)
        del bia["c5"]
        self.assertEqual(nc.resumir({"Ana": ana, "Bia": bia})["cenarios"], 5)

    def test_linha_de_comando_escreve_o_relatorio(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with open(d / "socratic-blind-key.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, ["cenario", "a", "b"])
                w.writeheader()
                w.writerows(CHAVE)
            for nome, com, sem in (("ana", [4] * 6, [2] * 6), ("bia", [5] * 6, [3] * 6)):
                with open(d / f"{nome}.csv", "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, ["cenario", "nota_a", "nota_b"])
                    w.writeheader()
                    w.writerows(planilha(com, sem))
            nc.main(["--rodada", str(d), "--planilha", str(d / "ana.csv"), str(d / "bia.csv")])
            r = json.loads((d / "socratic-human.json").read_text(encoding="utf-8"))
            self.assertTrue(r["atingeMeta"])
            self.assertEqual(r["nomes"], ["ana", "bia"])

    def test_sem_a_chave_local_para_com_erro_claro(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with self.assertRaises(SystemExit) as erro:
                nc.main(["--rodada", str(d), "--planilha", str(d / "ana.csv"), str(d / "bia.csv")])
            self.assertIn("falta a chave", str(erro.exception))


if __name__ == "__main__":
    unittest.main()
