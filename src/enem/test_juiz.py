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
        self.assertEqual([s["questaoValida"] for s in saida], [False, True])
        for s in saida:
            self.assertEqual((s["labelSource"], s["verifier"], s["judgeRule"]), ("silver", "m/x", "humana"))
        self.assertEqual(saida[1]["judgeRules"], {"humana": True, "estrita": False})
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
