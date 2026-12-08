import unittest

import rotulos_finais as rf

CRIT = ("consistente_gabarito", "mesmo_conteudo", "independente", "resposta_unica",
        "concorda_com_comando", "nao_copia_texto", "mantem_a_area")


def pre(i, q="3", **zeros):
    linha = {"item_id": i, **{"pre_" + c: "1" for c in CRIT}, "pre_qualidade": q}
    linha.update({"pre_" + c: "0" for c in zeros})
    return linha


def piloto(i):
    return {"item_id": i, **{c: "1" for c in CRIT}, "qualidade": "2"}


class RotulosFinaisTest(unittest.TestCase):
    def test_piloto_fica_intacto_e_pre_rotulo_vira_rotulo(self):
        r = rf.rotulos_finais([piloto("p1")], [pre("x1")], {})
        self.assertEqual([l["origem"] for l in r], ["piloto A", "pre-rotulo aceito"])
        self.assertEqual(r[0]["qualidade"], "2")
        self.assertEqual(r[1]["qualidade"], "3")

    def test_fora_do_escopo_vira_qualidade_1(self):
        r = rf.rotulos_finais([], [pre("x1"), pre("x2")], {"escopo": {"x1": "mantem_a_area", "x2": None}})
        self.assertEqual((r[0]["mantem_a_area"], r[0]["qualidade"], r[0]["origem"]), ("0", "1", "fora do escopo do ENEM"))
        self.assertEqual((r[1]["mantem_a_area"], r[1]["qualidade"]), ("1", "1"))

    def test_correcao_e_criterio_zero_forca_nota_1(self):
        c = {"corrigidos": {"x1": {"criterios": {"resposta_unica": 0}}}}
        r = rf.rotulos_finais([], [pre("x1")], c)
        self.assertEqual((r[0]["resposta_unica"], r[0]["qualidade"], r[0]["origem"]), ("0", "1", "corrigido na revisao"))

    def test_correcao_tambem_vale_para_item_do_piloto(self):
        c = {"corrigidos": {"p1": {"criterios": {"resposta_unica": 0}},
                            "p2": {"criterios": {"mesmo_conteudo": 1}, "qualidade": 3}}}
        p2 = dict(piloto("p2"), mesmo_conteudo="0", qualidade="1")
        r = rf.rotulos_finais([piloto("p1"), p2], [], c)
        self.assertEqual((r[0]["resposta_unica"], r[0]["qualidade"], r[0]["origem"]), ("0", "1", "corrigido na revisao"))
        self.assertEqual((r[1]["mesmo_conteudo"], r[1]["qualidade"]), ("1", "3"))
        with self.assertRaises(ValueError):
            rf.rotulos_finais([piloto("p1")], [], {"escopo": {"p1": None}})  # escopo só vale para pré-rótulos

    def test_correcao_de_item_que_nao_existe_falha(self):
        with self.assertRaises(ValueError):
            rf.rotulos_finais([], [pre("x1")], {"escopo": {"zz": None}})

    def test_linha_do_pipeline_aplica_a_regra_completa(self):
        rot = {**{c: "1" for c in CRIT}, "qualidade": "2", "origem": "pre-rotulo aceito"}
        self.assertTrue(rf.linha_do_pipeline({"itemId": "x1"}, rot)["questaoValida"])
        self.assertFalse(rf.linha_do_pipeline({"itemId": "x1"}, dict(rot, nao_copia_texto="0"))["questaoValida"])
        self.assertFalse(rf.linha_do_pipeline({"itemId": "x1"}, dict(rot, qualidade="1"))["questaoValida"])
        self.assertEqual(rf.linha_do_pipeline({"itemId": "x1"}, rot)["labelSource"], "human")


if __name__ == "__main__":
    unittest.main()
