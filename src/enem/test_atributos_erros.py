import unittest

import atributos_erros as ae

BASE = {"id": "b1", "area": "humanas", "year": 2022,
        "stem": "A industrialização transformou as cidades europeias no século XIX e alterou o trabalho.\nO texto sugere que:",
        "alternatives": ["uma mudança", "uma permanência", "um acaso", "um mito", "uma lenda"], "answerKey": "A"}


def item(comando="O texto indica que a industrialização trouxe:", chave="B", alts=None):
    return {"itemId": "i1", "baseId": "b1", "area": "humanas", "question": comando, "derivedKey": chave,
            "alternatives": alts or ["Uma queda do trabalho.", "Mudanças nas cidades europeias.", "Um acaso.", "Um mito.", "Uma lenda."]}


def valor(it, nome):
    return ae.atributos(it, BASE)[ae.NOMES_ERROS.index(nome)]


class AtributosErrosTest(unittest.TestCase):
    def test_tamanho_bate_com_os_nomes(self):
        self.assertEqual(len(ae.atributos(item(), BASE)), len(ae.NOMES_ERROS))

    def test_numero_duplicado_por_arredondamento(self):
        self.assertTrue(ae.duplicado_por_arredondamento([146.41, 146.4, 100.0]))
        self.assertTrue(ae.duplicado_por_arredondamento([1.4641, 1.46]))
        self.assertFalse(ae.duplicado_por_arredondamento([0.04, 270.0, 0.0, 0.22, 1.0]))  # inteiros não contam

    def test_numero_com_virgula_e_milhar(self):
        self.assertEqual(ae.numero("1.000,50 reais"), 1000.5)
        self.assertEqual(ae.numero("0,00"), 0.0)
        self.assertIsNone(ae.numero("nenhum"))

    def test_chave_zero(self):
        it = item(comando="Qual é a probabilidade?", chave="C", alts=["0,04", "270", "0,00", "0,22", "1"])
        self.assertEqual(valor(it, "err_chave_zero"), 1.0)

    def test_chave_figura_de_linguagem(self):
        it = item(alts=["Uma queda.", "Ironia sobre o patrão.", "Um acaso.", "Um mito.", "Uma lenda."])
        self.assertEqual(valor(it, "err_chave_figura"), 1.0)
        self.assertEqual(valor(item(), "err_chave_figura"), 0.0)

    def test_comando_fora_do_escopo(self):
        self.assertEqual(valor(item(comando="Qual é a derivada de f em x = 5?"), "err_cmd_fora_do_escopo"), 1.0)
        self.assertEqual(valor(item(comando="Qual a taxa de crescimento no 10º dia?"), "err_cmd_fora_do_escopo"), 1.0)
        self.assertEqual(valor(item(), "err_cmd_fora_do_escopo"), 0.0)

    def test_epoca_que_o_texto_nao_traz(self):
        self.assertEqual(valor(item(comando="No século XX, a industrialização trouxe:"), "err_cmd_epoca_ausente"), 0.0)
        self.assertEqual(valor(item(comando="Na década de 1950, a industrialização trouxe:"), "err_cmd_epoca_ausente"), 1.0)
        # "século" aparece no texto-base: pedir contexto histórico não é erro; inventar o período é.


if __name__ == "__main__":
    unittest.main()
