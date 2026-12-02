import csv
import json
import tempfile
import unittest
from pathlib import Path

import rotulagem


# O cabeçalho das planilhas já entregues: só os quatro critérios.
CABECALHO_ANTIGO = ["item_id", "questao_base", "gabarito", "pergunta_derivada", "alternativas_derivadas", "resposta_derivada",
                    *rotulagem.CRITERIOS]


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
                w.writerow([*CABECALHO_ANTIGO, "qualidade"])
                w.writerow(["x1", "", "", "", "", "", "1", "sim", "S", "true", "3"])
                w.writerow(["x2", "", "", "", "", "", "0", "não", "n", "False", "1"])
            lidos = rotulagem.ler_planilha(p)
            self.assertEqual(lidos, [("x1", [True] * 4), ("x2", [False] * 4)])
            # a coluna qualidade sozinha (sem as três perguntas extras) não liga a regra completa
            self.assertFalse(any(v.completo for _, v in lidos))

    def test_linha_em_branco_e_incompleta_e_meio_preenchida_e_erro(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "s.csv")
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(CABECALHO_ANTIGO)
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


def rotulo(criterios=(1, 1, 1, 1), extras=(1, 1, 1), qualidade=3):
    """Um Rotulo como o ler_planilha devolve; extras na ordem concorda_com_comando, nao_copia_texto, mantem_a_area."""
    r = rotulagem.Rotulo(bool(c) for c in criterios)
    if extras is not None:
        r.extras = {n: bool(v) for n, v in zip(rotulagem.EXTRAS, extras)}
        r.qualidade = qualidade
    return r


def escrever_planilha(caminho, linhas, cabecalho=None):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cabecalho or rotulagem.CABECALHO)
        for l in linhas:
            w.writerow(l)


class ColunasExtras(unittest.TestCase):
    def test_a_planilha_exportada_traz_as_tres_perguntas_e_a_nota_vazias(self):
        self.assertEqual(rotulagem.CABECALHO[-4:], ["concorda_com_comando", "nao_copia_texto", "mantem_a_area", "qualidade"])
        with tempfile.TemporaryDirectory() as d:
            itens = rotulagem.montar_itens([geracao(n=2)], [base()])
            rotulagem.gravar_planilha(Path(d, "s.csv"), itens, 1)
            with open(Path(d, "s.csv"), encoding="utf-8", newline="") as f:
                linhas = list(csv.reader(f))
            self.assertEqual(linhas[0], rotulagem.CABECALHO)
            self.assertTrue(all(len(l) == len(rotulagem.CABECALHO) and not any(l[6:]) for l in linhas[1:]))
            with self.assertRaises(rotulagem.Incompleta):  # tudo em branco continua sendo planilha incompleta
                rotulagem.ler_planilha(Path(d, "s.csv"))

    def test_le_as_extras_e_a_nota_e_aplica_a_regra_completa(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "s.csv")
            pre = ["", "", "", "", ""]
            escrever_planilha(p, [["ok", *pre, "1", "1", "1", "1", "1", "1", "1", "3"],
                                  ["nota1", *pre, "1", "1", "1", "1", "1", "1", "1", "1"],
                                  ["copia", *pre, "1", "1", "1", "1", "1", "0", "1", "3"],
                                  ["comando", *pre, "sim", "sim", "sim", "sim", "não", "sim", "sim", "2"],
                                  ["area", *pre, "1", "1", "1", "1", "1", "1", "0", "3"],
                                  ["criterio", *pre, "1", "0", "1", "1", "1", "1", "1", "1"]])
            lidos = dict(rotulagem.ler_planilha(p))
            self.assertTrue(all(v.completo for v in lidos.values()))
            self.assertEqual({k: rotulagem.valido(v) for k, v in lidos.items()},
                             {"ok": True, "nota1": False, "copia": False, "comando": False, "area": False, "criterio": False})
            self.assertTrue(rotulagem.valido(rotulo(qualidade=2)))
            self.assertFalse(rotulagem.valido(rotulo(qualidade=1)))
            self.assertTrue(rotulagem.valido(lidos["nota1"], completa=False))  # a regra dos quatro critérios ignora as extras

    def test_planilha_antiga_so_com_quatro_criterios_continua_valendo_pela_regra_antiga(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "s.csv")
            escrever_planilha(p, [["a", "", "", "", "", "", "1", "1", "1", "1"], ["b", "", "", "", "", "", "1", "0", "1", "1"]],
                              CABECALHO_ANTIGO)
            lidos = rotulagem.ler_planilha(p)
            self.assertEqual([(i, list(v)) for i, v in lidos], [("a", [True] * 4), ("b", [True, False, True, True])])
            self.assertEqual([rotulagem.valido(v) for _, v in lidos], [True, False])
            self.assertEqual({rotulagem.regra_do(v) for _, v in lidos}, {"humana"})
            self.assertIn("quatro critérios", rotulagem.nota_das_regras("s.csv", lidos))

    def test_extras_em_branco_na_planilha_nova_valem_so_os_quatro_criterios_com_aviso(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "s.csv")
            pre = ["", "", "", "", ""]
            escrever_planilha(p, [["a", *pre, "1", "1", "1", "1", "1", "1", "1", "3"], ["b", *pre, "1", "1", "1", "1", "", "", "", ""]])
            lidos = rotulagem.ler_planilha(p)
            self.assertEqual([rotulagem.regra_do(v) for _, v in lidos], ["completa", "humana"])
            self.assertIn("1 de 2 linhas", rotulagem.nota_das_regras("s.csv", lidos))
            self.assertEqual(rotulagem.nota_das_regras("s.csv", lidos[:1]), "")

    def test_extras_pela_metade_ou_nota_invalida_sao_erro_com_a_linha(self):
        pre = ["", "", "", "", ""]
        for linha, trecho in ((["x", *pre, "1", "1", "1", "1", "1", "", "1", "3"], "parte das colunas"),
                              (["x", *pre, "1", "1", "1", "1", "1", "1", "1", ""], "parte das colunas"),
                              (["x", *pre, "1", "1", "1", "1", "1", "1", "1", "5"], "nota de qualidade inválida"),
                              (["x", *pre, "1", "1", "1", "1", "1", "talvez", "1", "2"], "valor inválido")):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d, "s.csv")
                escrever_planilha(p, [linha])
                with self.assertRaisesRegex(ValueError, trecho) as c:
                    rotulagem.ler_planilha(p)
                self.assertIn("linha 2", str(c.exception))


    def test_cabecalho_com_so_parte_das_colunas_extras_e_erro(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "s.csv")
            escrever_planilha(p, [["x", "", "", "", "", "", "1", "1", "1", "1", "1", "3"]], [*CABECALHO_ANTIGO, "mantem_a_area", "qualidade"])
            with self.assertRaisesRegex(ValueError, "parte das colunas extras"):
                rotulagem.ler_planilha(p)


class ConcordanciaExtras(unittest.TestCase):
    def test_kappa_ponderado_da_nota(self):
        self.assertAlmostEqual(rotulagem.kappa_ponderado([1, 2, 3, 3], [1, 2, 3, 3]), 1.0)
        perto = rotulagem.kappa_ponderado([1, 2, 3, 1], [2, 2, 3, 1])  # erra por um ponto
        longe = rotulagem.kappa_ponderado([1, 2, 3, 1], [3, 2, 3, 1])  # erra por dois pontos
        self.assertGreater(perto, longe)
        self.assertIsNone(rotulagem.kappa_ponderado([2, 2], [2, 2]))

    def test_comparar_traz_kappa_das_extras_e_da_nota_so_onde_os_dois_responderam(self):
        a = [("1", rotulo(extras=(1, 1, 1), qualidade=3)), ("2", rotulo(extras=(0, 1, 1), qualidade=1)),
             ("3", rotulo(extras=(1, 1, 0), qualidade=2)), ("4", rotulo(extras=(1, 0, 1), qualidade=2)),
             ("so_a", rotulo())]
        b = [("1", rotulo(extras=(1, 1, 1), qualidade=3)), ("2", rotulo(extras=(0, 1, 1), qualidade=1)),
             ("3", rotulo(extras=(1, 1, 1), qualidade=3)), ("4", rotulo(extras=(1, 0, 1), qualidade=1))]
        r = rotulagem.comparar(a, b)
        self.assertEqual((r["paired"], r["extrasPaired"], r["validityRule"]), (4, 4, "completa"))
        self.assertEqual(set(r["extrasKappa"]), set(rotulagem.EXTRAS))
        self.assertAlmostEqual(r["extrasKappa"]["concorda_com_comando"], 1.0)
        self.assertLess(r["extrasKappa"]["mantem_a_area"], 1.0)
        self.assertAlmostEqual(r["qualityAgreement"], 0.5)
        self.assertLess(r["qualityKappaWeighted"], 1.0)
        self.assertEqual(r["disagreements"], ["3"])  # a nota 2 contra 3 e a área 0 contra 1 divergem na validade; a 4 não

    def test_comparar_com_uma_planilha_antiga_usa_os_quatro_criterios_e_nao_inventa_kappa(self):
        a = [("1", rotulo(extras=(0, 1, 1), qualidade=1)), ("2", rotulo())]
        b = [("1", rotulo(extras=None)), ("2", rotulo(extras=None))]
        r = rotulagem.comparar(a, b)
        self.assertEqual((r["validityRule"], r["extrasPaired"], r["disagreements"]), ("humana", 0, []))
        self.assertIsNone(r["qualityKappaWeighted"])
        self.assertTrue(all(v is None for v in r["extrasKappa"].values()))

    def test_comparar_so_antigas_mantem_o_resultado_de_antes(self):
        sim, nao = [True] * 4, [False] * 4
        r = rotulagem.comparar([("1", sim), ("2", sim), ("3", nao)], [("1", sim), ("2", nao), ("3", nao)])
        self.assertEqual((r["paired"], r["disagreements"], r["validityRule"]), (3, ["2"], "humana"))
        self.assertEqual(set(r["criteriaKappa"]), set(rotulagem.CRITERIOS))

    def test_cli_concordancia_imprime_extras_e_avisa_planilha_antiga(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d:
            pre = ["", "", "", "", ""]
            escrever_planilha(Path(d, "a.csv"), [["1", *pre, "1", "1", "1", "1", "1", "1", "1", "3"], ["2", *pre, "1", "1", "1", "1", "1", "1", "1", "2"]])
            escrever_planilha(Path(d, "b.csv"), [["1", *pre, "1", "1", "1", "1", "1", "1", "1", "3"], ["2", *pre, "1", "1", "1", "1", "0", "1", "1", "1"]])
            escrever_planilha(Path(d, "velha.csv"), [["1", "", "", "", "", "", "1", "1", "1", "1"], ["2", "", "", "", "", "", "1", "1", "1", "1"]], CABECALHO_ANTIGO)
            saida = io.StringIO()
            with contextlib.redirect_stdout(saida):
                self.assertEqual(rotulagem.main(["concordancia", "-a", str(Path(d, "a.csv")), "-b", str(Path(d, "b.csv"))]), 0)
            self.assertIn("kappa concorda_com_comando", saida.getvalue())
            self.assertIn("kappa ponderado da qualidade", saida.getvalue())
            erro = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()) as o, contextlib.redirect_stderr(erro):
                rotulagem.main(["concordancia", "-a", str(Path(d, "a.csv")), "-b", str(Path(d, "velha.csv"))])
            self.assertIn("só os quatro critérios", o.getvalue())
            self.assertIn("velha.csv", erro.getvalue())


class JuncaoExtras(unittest.TestCase):
    def itens(self, n=2):
        return rotulagem.montar_itens([geracao(n=n)], [base()])

    def test_sai_com_os_mesmos_campos_do_juiz_e_a_regra_completa_decide_a_validade(self):
        itens = self.itens()
        i0, i1 = (i["itemId"] for i in itens)
        a = [(i0, rotulo(extras=(1, 1, 1), qualidade=3)), (i1, rotulo(extras=(1, 0, 1), qualidade=3))]
        b = [(i0, rotulo(extras=(1, 1, 1), qualidade=2)), (i1, rotulo(extras=(1, 1, 1), qualidade=3))]
        with self.assertRaises(rotulagem.Pendentes) as c:  # i1: uma pessoa viu cópia, a outra não
            rotulagem.juntar(itens, a, b, {})
        self.assertEqual(c.exception.ids, [i1])
        final = rotulagem.juntar(itens, a, b, {i1: False})
        um, dois = final
        self.assertEqual((um["questaoValida"], um["labelRule"], um["adjudicated"]), (True, "completa", False))
        self.assertEqual(um["judgeCriteria"], {c: True for c in rotulagem.CRITERIOS})
        self.assertEqual((um["judgeCommandAgrees"], um["judgeKeepsArea"], um["judgeCopiedText"], um["judgeQuality"]),
                         (True, True, False, 2))  # a nota é a menor das duas
        self.assertEqual((dois["questaoValida"], dois["adjudicated"], dois["judgeCopiedText"]), (False, True, True))

    def test_adjudicar_como_valida_mantem_os_campos_de_quem_a_decisao_confirma(self):
        itens = self.itens(1)
        i0 = itens[0]["itemId"]
        a = [(i0, rotulo(extras=(1, 0, 1), qualidade=3))]
        b = [(i0, rotulo(extras=(1, 1, 1), qualidade=3))]
        (linha,) = rotulagem.juntar(itens, a, b, {i0: True})
        self.assertTrue(linha["questaoValida"])
        self.assertFalse(linha["judgeCopiedText"])  # senão o pipeline leria os campos e daria inválida
        self.assertTrue(rotulagem.valido_completo([linha["judgeCriteria"][c] for c in rotulagem.CRITERIOS],
                                                  {"concorda_com_comando": linha["judgeCommandAgrees"],
                                                   "nao_copia_texto": not linha["judgeCopiedText"],
                                                   "mantem_a_area": linha["judgeKeepsArea"]}, linha["judgeQuality"]))

    def test_validade_e_campos_nunca_se_contradizem(self):
        import itertools
        itens = self.itens(1)
        i0 = itens[0]["itemId"]
        opcoes = [rotulo(extras=e, qualidade=q) for e in itertools.product((0, 1), repeat=3) for q in (1, 2, 3)]
        opcoes += [rotulo(criterios=(1, 0, 1, 1), extras=(1, 1, 1), qualidade=1)]
        for ra, rb in itertools.product(opcoes, opcoes):
            for decisao in (True, False):
                try:
                    (linha,) = rotulagem.juntar(itens, [(i0, ra)], [(i0, rb)], {i0: decisao})
                except rotulagem.Pendentes:
                    self.fail("com adjudicação não deveria pendurar")
                refeito = rotulagem.valido_completo([linha["judgeCriteria"][c] for c in rotulagem.CRITERIOS],
                                                    {"concorda_com_comando": linha["judgeCommandAgrees"],
                                                     "nao_copia_texto": not linha["judgeCopiedText"],
                                                     "mantem_a_area": linha["judgeKeepsArea"]}, linha["judgeQuality"])
                self.assertEqual(refeito, linha["questaoValida"], (ra, ra.extras, ra.qualidade, rb.extras, rb.qualidade, decisao))

    def test_sem_extras_nas_duas_sai_a_regra_antiga_e_so_judgecriteria(self):
        itens = self.itens(1)
        i0 = itens[0]["itemId"]
        (linha,) = rotulagem.juntar(itens, [(i0, [True] * 4)], [(i0, [True] * 4)], {})
        self.assertEqual((linha["questaoValida"], linha["labelRule"]), (True, "humana"))
        self.assertEqual(list(k for k in linha if k.startswith("judge")), ["judgeCriteria"])
        # uma pessoa com extras e outra sem: não dá para aplicar a regra completa, vale a antiga
        (misto,) = rotulagem.juntar(itens, [(i0, rotulo(extras=(0, 0, 0), qualidade=1))], [(i0, [True] * 4)], {})
        self.assertEqual((misto["questaoValida"], misto["labelRule"]), (True, "humana"))

    def test_o_pipeline_leria_a_linha_como_leria_a_do_juiz(self):
        """Os nomes dos campos são os das linhas do juiz (src/enem/juiz.py)."""
        itens = self.itens(1)
        i0 = itens[0]["itemId"]
        (linha,) = rotulagem.juntar(itens, [(i0, rotulo())], [(i0, rotulo())], {})
        juiz_campos = {"judgeCriteria", "judgeCommandAgrees", "judgeKeepsArea", "judgeCopiedText", "judgeQuality"}
        self.assertTrue(juiz_campos <= set(linha))
        self.assertEqual(set(linha["judgeCriteria"]), set(rotulagem.CRITERIOS))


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
