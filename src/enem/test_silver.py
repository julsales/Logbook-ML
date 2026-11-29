import unittest

import silver


def dados():
    base = [{"split": "dev", "question": {"id": "2011-q1", "year": 2011, "area": "humanas", "answerKey": "B"}}]
    gen = [{"baseId": "2011-q1", "model": "qwen3:14b", "items": [
        {"question": "p0", "alternatives": list("abcde"), "key": "A"},
        {"question": "p1", "alternatives": list("fghij"), "key": "C"},
    ]}]
    ver = [{"baseId": "2011-q1", "index": 0, "key": "A", "passes": True, "verifier": "v"},
           {"baseId": "2011-q1", "index": 1, "key": "C", "passes": False, "verifier": "v"}]
    return gen, ver, base


class SilverTest(unittest.TestCase):
    def test_junta_geracao_e_veredito_e_marca_como_silver(self):
        linhas = silver.montar(*dados())
        self.assertEqual([l["questaoValida"] for l in linhas], [True, False])
        self.assertEqual([l["answer"] for l in linhas], ["a", "h"])
        self.assertTrue(all(l["labelSource"] == "silver" and l["split"] == "dev" for l in linhas))
        self.assertEqual(len({l["itemId"] for l in linhas}), 2)

    def test_ids_sao_estaveis(self):
        self.assertEqual(silver.montar(*dados())[0]["itemId"], silver.montar(*dados())[0]["itemId"])

    def test_falha_se_o_veredito_discorda_do_gabarito(self):
        gen, ver, base = dados()
        ver[0]["key"] = "B"
        with self.assertRaises(ValueError):
            silver.montar(gen, ver, base)

    def test_falha_sem_veredito(self):
        gen, ver, base = dados()
        with self.assertRaises(ValueError):
            silver.montar(gen, ver[:1], base)


if __name__ == "__main__":
    unittest.main()
