import json
import unittest

import resolvedor as rv

BASE = {"split": "dev", "question": {"id": "b1", "area": "humanas", "stem": "Texto da base sobre a cidade.\nO texto sugere que:",
                                     "alternatives": ["a", "b", "c", "d", "e"], "answerKey": "A"}}
ITEM = {"itemId": "i1", "baseId": "b1", "question": "O texto indica que a cidade:", "derivedKey": "B",
        "alternatives": ["cresceu.", "mudou.", "parou.", "sumiu.", "voou."]}


def resposta(letra, corretas):
    return json.dumps({"letra": letra, "julgamentos": [{"letra": l, "correta": l in corretas} for l in "ABCDE"]})


class Falso:
    def __init__(self, bruto):
        self.bruto, self.documentos = bruto, []

    def completar_json(self, instrucoes, documento, esquema, pensar=True):
        self.documentos.append(documento)
        if isinstance(self.bruto, Exception):
            raise self.bruto
        return self.bruto


class ResolvedorTest(unittest.TestCase):
    def test_documento_e_o_que_o_aluno_ve(self):
        d = rv.documento(ITEM, BASE)
        self.assertIn("Texto da base", d)
        self.assertIn("O texto indica que a cidade:", d)
        self.assertNotIn("O texto sugere que", d)  # sem o comando original
        self.assertNotIn("Gabarito", d)

    def test_atributos(self):
        self.assertEqual(rv.atributos({"letra": "B", "corretas": ["B"]}, "B"), [1.0, 1.0, 0.2, 0.0, 0.0])
        self.assertEqual(rv.atributos({"letra": "A", "corretas": ["A", "B"]}, "B"), [0.0, 1.0, 0.4, 1.0, 0.0])
        self.assertEqual(rv.atributos(None, "B"), [0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(len(rv.atributos(None, "B")), len(rv.NOMES_RESOLVEDOR))

    def test_resposta_invalida(self):
        with self.assertRaises(ValueError):
            rv.interpretar(json.dumps({"letra": "A", "julgamentos": []}))

    def test_aceita_formatos_fora_do_esquema(self):
        lista = [{"alternativa": l, "correta": l == "C", "justificativa": "x"} for l in "ABCDE"]
        self.assertEqual(rv.interpretar(json.dumps(lista)), {"letra": "C", "corretas": ["C"]})
        self.assertEqual(rv.interpretar(json.dumps({"julgamentos": lista})), {"letra": "C", "corretas": ["C"]})
        duas = [{"alternativa": l, "correta": l in "BC"} for l in "ABCDE"]
        self.assertEqual(rv.interpretar(json.dumps({"julgamentos": duas, "letra": "B"}))["corretas"], ["B", "C"])
        self.assertEqual(rv.interpretar(json.dumps(duas)), {"letra": "", "corretas": ["B", "C"]})  # sem letra final

    def test_sem_letra_final_e_resposta_valida(self):
        nenhuma = [{"alternativa": l, "correta": False} for l in "ABCDE"]
        r = rv.interpretar(json.dumps(nenhuma))
        self.assertEqual(r, {"letra": "", "corretas": []})
        self.assertEqual(rv.atributos(r, "B"), [0.0, 0.0, 0.0, 0.0, 0.0])
        duas = rv.interpretar(json.dumps([{"alternativa": l, "correta": l in "BC"} for l in "ABCDE"]))
        self.assertEqual(rv.atributos(duas, "B"), [0.0, 1.0, 0.4, 1.0, 0.0])

    def test_erro_guarda_a_resposta_bruta(self):
        linha = rv.resolver(Falso('{"julgamentos": []}'), "m", [ITEM], [BASE])[0]
        self.assertIn("erro", linha)
        self.assertEqual(linha["bruto"], '{"julgamentos": []}')
        self.assertNotIn("bruto", rv.resolver(Falso(RuntimeError("caiu")), "m", [ITEM], [BASE])[0])

    def test_resolver_pula_os_feitos_e_guarda_erros(self):
        falso = Falso(resposta("B", ["B"]))
        self.assertEqual(rv.resolver(falso, "m", [ITEM], [BASE], feitos={"i1"}), [])
        linhas = rv.resolver(falso, "m", [ITEM], [BASE])
        self.assertEqual((linhas[0]["letra"], linhas[0]["corretas"], linhas[0]["modelo"]), ("B", ["B"], "m"))
        self.assertIn("erro", rv.resolver(Falso(RuntimeError("caiu")), "m", [ITEM], [BASE])[0])


    def test_ao_terminar_recebe_cada_item(self):
        vistos = []
        rv.resolver(Falso(resposta("B", ["B"])), "m", [ITEM, dict(ITEM, itemId="i2")], [BASE], ao_terminar=vistos.append)
        self.assertEqual(sorted(l["itemId"] for l in vistos), ["i1", "i2"])

if __name__ == "__main__":
    unittest.main()
