import unittest

import registry
from registry import silver_bloqueia


class SilverTest(unittest.TestCase):
    def test_silver_nao_vai_para_production(self):
        self.assertTrue(silver_bloqueia({"label_source": "silver"}, "Production"))

    def test_silver_pode_ir_para_staging_e_humano_para_qualquer_estagio(self):
        self.assertFalse(silver_bloqueia({"label_source": "silver"}, "Staging"))
        self.assertFalse(silver_bloqueia({"label_source": "human"}, "Production"))
        self.assertFalse(silver_bloqueia({}, "Production"))


class RegraEnemTest(unittest.TestCase):
    def test_limiar_por_aceite_troca_o_recall_pela_taxa_de_aceite(self):
        base = {"supera_baselines": 1, "limiar_por_aceite": 1, "atinge_recall": 0}
        self.assertTrue(registry.rule("enem", "Staging", {**base, "teste_aceite": 0.8})[0])
        self.assertFalse(registry.rule("enem", "Staging", {**base, "teste_aceite": 0.1})[0])
        self.assertFalse(registry.rule("enem", "Staging", {"supera_baselines": 1, "atinge_recall": 0})[0])


if __name__ == "__main__":
    unittest.main()
