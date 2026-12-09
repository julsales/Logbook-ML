import json
import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import juiz

BASE = {"split": "dev", "question": {
    "id": "2022-questao_1", "area": "humanas", "year": 2022,
    "stem": "A industrialização transformou profundamente as cidades europeias durante o século XIX e alterou o trabalho.",
    "alternatives": ["a", "b", "c", "d", "e"], "answerKey": "A"}}


def item(i, chave="B", area="humanas", valido=True, alternativas=None):
    return {"itemId": f"i{i}", "baseId": "2022-questao_1", "area": area, "question": "O texto sugere que:",
            "alternatives": alternativas or ["uma mudança", "uma permanência", "um acaso", "um mito", "uma lenda"],
            "derivedKey": chave, "questaoValida": valido}


def veredito(corretas="B", **kw):
    v = {"julgamentos": [{"letra": l, "correta": l in corretas, "motivo": "m"} for l in "ABCDE"],
         "consistente_gabarito": True, "mesmo_conteudo": True, "independente": True,
         "concorda_com_comando": True, "mantem_a_area": True, "qualidade": 3, "motivo": "sem falhas"}
    v.update(kw)
    return v


class Falso:
    def __init__(self, respostas):
        self.respostas = respostas

    def completar_json(self, instrucoes, doc, esquema, pensar=True):
        r = self.respostas(doc) if callable(self.respostas) else self.respostas
        if isinstance(r, Exception):
            raise r
        return json.dumps(r)


class DecidirTest(unittest.TestCase):
    def test_passa_quando_so_o_gabarito_e_correto_e_todos_os_criterios_valem(self):
        d = juiz.decidir(veredito("B"), "B", copiou=False)
        self.assertTrue(d["passes"])
        self.assertEqual(d["qualidade"], 3)
        self.assertTrue(d["criterios"]["resposta_unica"])

    def test_reprova_resposta_unica_quando_ha_duas_corretas_ou_a_correta_nao_e_a_marcada(self):
        self.assertFalse(juiz.decidir(veredito("BC"), "B", False)["criterios"]["resposta_unica"])
        self.assertFalse(juiz.decidir(veredito("C"), "B", False)["criterios"]["resposta_unica"])
        self.assertFalse(juiz.decidir(veredito(""), "B", False)["passes"])

    def test_criterio_humano_zero_reprova_nas_duas_regras_e_forca_a_nota_um(self):
        for campo in ("consistente_gabarito", "mesmo_conteudo", "independente"):
            d = juiz.decidir(veredito("B", **{campo: False}), "B", False)
            self.assertFalse(d["passes"], campo)
            self.assertFalse(juiz.aprovado(d, "humana"), campo)
            self.assertEqual(d["qualidade"], 1, campo)

    def test_comando_area_e_copia_so_reprovam_na_regra_estrita(self):
        casos = [veredito("B", concorda_com_comando=False), veredito("B", mantem_a_area=False)]
        for v in casos:
            d = juiz.decidir(v, "B", False)
            self.assertTrue(juiz.aprovado(d, "humana"))
            self.assertFalse(juiz.aprovado(d, "estrita"))
            self.assertFalse(d["passes"])
        d = juiz.decidir(veredito("B"), "B", copiou=True)
        self.assertTrue(juiz.aprovado(d, "humana"))
        self.assertFalse(juiz.aprovado(d, "estrita"))

    def test_resposta_malformada_levanta(self):
        for ruim in (veredito("B", qualidade=7), {**veredito("B"), "julgamentos": []},
                     {k: v for k, v in veredito("B").items() if k != "independente"}):
            with self.assertRaises(ValueError):
                juiz.decidir(ruim, "B", False)


def linha(**kw):
    """Uma linha de judgements.jsonl que passa em tudo; `kw` troca um campo."""
    base = {"itemId": "i", "criterios": {c: True for c in juiz.CRITERIOS}, "concordaComComando": True,
            "mantemAArea": True, "copiaTexto": False, "qualidade": 3}
    base.update(kw)
    return base


class RegraCompletaTest(unittest.TestCase):
    def test_o_padrao_e_a_regra_completa(self):
        self.assertEqual(juiz.REGRA_PADRAO, "completa")
        self.assertIn("completa", juiz.REGRAS)
        self.assertTrue(juiz.aprovado(linha()))

    def test_qualidade_2_passa_e_qualidade_1_reprova_so_na_completa(self):
        for q, esperado in ((3, True), (2, True), (1, False)):
            self.assertEqual(juiz.aprovado(linha(qualidade=q), "completa"), esperado, q)
            self.assertTrue(juiz.aprovado(linha(qualidade=q), "estrita"), q)  # a nota não entra na estrita
            self.assertTrue(juiz.aprovado(linha(qualidade=q), "humana"), q)

    def test_cada_campo_extra_sozinho_derruba_a_completa(self):
        derrubam = [dict(concordaComComando=False), dict(mantemAArea=False), dict(copiaTexto=True), dict(qualidade=1)]
        for kw in derrubam:
            self.assertFalse(juiz.aprovado(linha(**kw), "completa"), kw)
        for c in juiz.CRITERIOS:
            self.assertFalse(juiz.aprovado(linha(criterios={**linha()["criterios"], c: False}), "completa"), c)

    def test_a_humana_ignora_os_campos_extras_e_a_estrita_ignora_so_a_nota(self):
        for kw in (dict(concordaComComando=False), dict(mantemAArea=False), dict(copiaTexto=True)):
            self.assertTrue(juiz.aprovado(linha(**kw), "humana"), kw)
            self.assertFalse(juiz.aprovado(linha(**kw), "estrita"), kw)

    def test_linha_com_erro_ou_sem_veredito_devolve_none(self):
        self.assertIsNone(juiz.aprovado({"itemId": "i", "erro": "x", "passes": None}, "completa"))
        self.assertIsNone(juiz.aprovado({"itemId": "i"}, "completa"))

    def test_regra_desconhecida_levanta(self):
        with self.assertRaises(ValueError):
            juiz.aprovado(linha(), "qualquer")

    def test_decidir_grava_passes_pela_regra_completa(self):
        self.assertTrue(juiz.decidir(veredito("B", qualidade=2), "B", False)["passes"])
        self.assertFalse(juiz.decidir(veredito("B", qualidade=1), "B", False)["passes"])

    def test_veredito_do_rotulo_le_os_campos_judge_e_devolve_none_sem_eles(self):
        r = {"judgeCriteria": linha()["criterios"], "judgeCommandAgrees": True, "judgeKeepsArea": True,
             "judgeCopiedText": False, "judgeQuality": 2, "questaoValida": False}
        self.assertTrue(juiz.veredito_do_rotulo(r))
        self.assertFalse(juiz.veredito_do_rotulo(dict(r, judgeQuality=1)))
        self.assertFalse(juiz.veredito_do_rotulo(dict(r, judgeKeepsArea=False)))
        self.assertIsNone(juiz.veredito_do_rotulo({"questaoValida": True}))
        self.assertIsNone(juiz.veredito_do_rotulo({k: v for k, v in r.items() if k != "judgeQuality"}))


class ReaplicarTest(unittest.TestCase):
    def test_reaplicar_reescreve_o_rotulo_a_partir_do_judgements_sem_mexer_nele(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            juiz.gravar_jsonl(d / "labelled-silver.jsonl", [dict(item(1), verifier="m/x"), dict(item(2), verifier="m/x")])
            julgamentos = [linha(itemId="i1", qualidade=2), linha(itemId="i2", qualidade=1)]
            juiz.gravar_jsonl(d / "judgements.jsonl", julgamentos)
            antes = (d / "judgements.jsonl").read_bytes()
            juiz.main(["reaplicar", str(d)])
            novas = juiz.ler_jsonl(d / "labelled-silver.jsonl")
            self.assertEqual([n["questaoValida"] for n in novas], [True, False])
            self.assertEqual({n["judgeRule"] for n in novas}, {"completa"})
            self.assertEqual({n["verifier"] for n in novas}, {"m/x"})
            self.assertEqual(novas[1]["judgeRules"], {"humana": True, "estrita": True, "completa": False})
            self.assertEqual((d / "judgements.jsonl").read_bytes(), antes)

    def test_reaplicar_nao_grava_se_algum_item_ficou_sem_veredito(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            juiz.gravar_jsonl(d / "labelled-silver.jsonl", [item(1), item(2)])
            juiz.gravar_jsonl(d / "judgements.jsonl", [linha(itemId="i1")])
            antes = (d / "labelled-silver.jsonl").read_bytes()
            with self.assertRaises(SystemExit):
                juiz.main(["reaplicar", str(d)])
            self.assertEqual((d / "labelled-silver.jsonl").read_bytes(), antes)


class JulgarTest(unittest.TestCase):
    def test_copia_do_texto_base_reprova_sem_perguntar_ao_modelo_se_vale(self):
        copiado = item(1, alternativas=["a industrialização transformou profundamente as cidades europeias durante", "x", "y", "z", "w"])
        linhas = juiz.julgar_todos(Falso(veredito("B")), "m/x", [copiado, item(2)], [BASE], 1)
        self.assertFalse(juiz.aprovado(linhas[0], "estrita"))
        self.assertTrue(linhas[0]["copiaTexto"])
        self.assertTrue(juiz.aprovado(linhas[1], "estrita"))

    def test_falha_de_um_item_vira_linha_com_erro_e_nao_derruba_o_lote(self):
        chamadas = []

        def resp(doc):
            chamadas.append(doc)
            return RuntimeError("openrouter: 503") if len(chamadas) == 1 else veredito("B")

        linhas = juiz.julgar_todos(Falso(resp), "m/x", [item(1), item(2)], [BASE], 1, trabalhadores=1)
        self.assertEqual(sum(1 for l in linhas if "erro" in l), 1)
        self.assertEqual(sum(1 for l in linhas if l["passes"]), 1)
        self.assertIn("Gabarito marcado pelo modelo: B", chamadas[0])
        self.assertIn("Questão-base", chamadas[0])


    def test_modo_cego_omite_gabarito_marcado_e_guarda_sinais_continuos(self):
        chamadas = []

        def resp(doc):
            chamadas.append(doc)
            return {"julgamentos": [{"letra": l, "correta": l == "B", "motivo": "m"} for l in "ABCDE"],
                    "confianca_unica": 0.9, "mesmo_conteudo": True, "independente": True,
                    "concorda_com_comando": True, "mantem_a_area": True, "qualidade": 3,
                    "p_invalida": 0.1, "motivo": "sem falhas"}

        linhas = juiz.julgar_todos(Falso(resp), "m/x", [item(1, chave="B")], [BASE], 1, trabalhadores=1, cego=True)
        self.assertNotIn("Gabarito marcado pelo modelo", chamadas[0])
        self.assertTrue(linhas[0]["passes"])
        self.assertTrue(linhas[0]["cego"])
        self.assertAlmostEqual(linhas[0]["confiancaUnica"], 0.9)
        self.assertAlmostEqual(linhas[0]["pInvalida"], 0.1)


class AtributosTest(unittest.TestCase):
    def test_troca_so_o_rotulo_e_tira_quem_ficou_sem_veredito(self):
        atributos = [{"itemId": f"i{k}", "features": [k], "invalid": False} for k in range(3)]
        rotulados = [{"itemId": "i0", "questaoValida": True}, {"itemId": "i2", "questaoValida": False}]
        novos = juiz.trocar_rotulos(atributos, rotulados)
        self.assertEqual([(n["itemId"], n["invalid"], n["features"]) for n in novos], [("i0", False, [0]), ("i2", True, [2])])
        self.assertTrue(all(n["labelSource"] == "silver" for n in novos))


class ProvedorTest(unittest.TestCase):
    def test_opencode_usa_a_chave_e_a_url_do_plano(self):
        with mock.patch.dict(os.environ, {"OPENCODE_KEY": "k"}):
            c = juiz._completador("m", None, "opencode")
        self.assertIn("opencode.ai", c.url)
        self.assertIn("x-opencode-session", c.cabecalhos)


class RotularTest(unittest.TestCase):
    def test_rotular_troca_o_veredito_marca_silver_com_o_juiz_e_pula_erros(self):
        itens = [item(1, valido=True), item(2, valido=True), item(3, valido=False)]
        ev = lambda ok, conc: {"criterios": {"independente": ok}, "qualidade": 3 if ok else 1, "copiaTexto": False,
                               "concordaComComando": conc, "mantemAArea": True}
        julg = [dict(ev(False, True), itemId="i1"), {"itemId": "i2", "passes": None, "erro": "x"},
                dict(ev(True, False), itemId="i3")]
        saida = juiz.rotular(itens, julg, "m/x")
        self.assertEqual([s["itemId"] for s in saida], ["i1", "i3"])
        self.assertEqual([s["questaoValida"] for s in saida], [False, False])  # i3: o comando discorda
        for s in saida:
            self.assertEqual((s["labelSource"], s["verifier"], s["judgeRule"]), ("silver", "m/x", "completa"))
        self.assertEqual(saida[1]["judgeRules"], {"humana": True, "estrita": False, "completa": False})
        self.assertEqual([s["questaoValida"] for s in juiz.rotular(itens, julg, "m/x", "humana")], [False, True])
        self.assertEqual([s["questaoValida"] for s in juiz.rotular(itens, julg, "m/x", "estrita")], [False, False])

    def test_main_rotular_grava_a_pasta_do_lote_com_aviso_silver(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            juiz.gravar_jsonl(d / "itens.jsonl", [item(1), item(2)])
            juiz.gravar_jsonl(d / "base.jsonl", [BASE])
            original = juiz._completador
            juiz._completador = lambda modelo, env, provedor='openrouter': Falso(veredito("B"))
            try:
                juiz.main(["rotular", "--modelo", "m/x", "--itens", str(d / "itens.jsonl"),
                           "--base", str(d / "base.jsonl"), "--saida", str(d / "out")])
            finally:
                juiz._completador = original
            linhas = juiz.ler_jsonl(d / "out" / "labelled-silver.jsonl")
            self.assertEqual(len(linhas), 2)
            self.assertTrue(all(l["labelSource"] == "silver" and l["verifier"] == "m/x" for l in linhas))
            self.assertTrue((d / "out" / "base-questions.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
