import unittest

import servicos


class ResumoTest(unittest.TestCase):
    def test_resume_o_que_a_api_gravou(self):
        dados = [{"invalid": True, "pInvalid": 0.9, "modelSource": "file:validity-model.json", "modelVersion": "", "labelSource": "silver"},
                 {"invalid": False, "pInvalid": 0.1, "modelSource": "file:validity-model.json", "modelVersion": "", "labelSource": "silver"},
                 {"invalid": False, "pInvalid": 0.2, "modelSource": "registry:m/Production", "modelVersion": "3", "labelSource": "human"}]
        r = servicos.resumo_inferencias(dados)
        self.assertEqual((r["total"], r["bloqueadas"]), (3, 1))
        self.assertAlmostEqual(r["taxaBloqueio"], 1 / 3)
        self.assertEqual(r["versoes"], {"file:validity-model.json v—": 2, "registry:m/Production v3": 1})
        self.assertEqual(r["origemRotulos"], ["human", "silver"])
        self.assertEqual(r["pInvalid"], [0.9, 0.1, 0.2])

    def test_sem_inferencias(self):
        r = servicos.resumo_inferencias([])
        self.assertEqual((r["total"], r["taxaBloqueio"]), (0, None))

    def test_servico_fora_do_ar_nao_levanta(self):
        self.assertEqual(servicos.saude("", "/health"), (False, "não configurado"))
        ok, detalhe = servicos.saude("http://127.0.0.1:9", "/health")
        self.assertFalse(ok)
        self.assertTrue(detalhe)


if __name__ == "__main__":
    unittest.main()
