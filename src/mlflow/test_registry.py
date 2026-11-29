import unittest

from registry import silver_bloqueia


class SilverTest(unittest.TestCase):
    def test_silver_nao_vai_para_production(self):
        self.assertTrue(silver_bloqueia({"label_source": "silver"}, "Production"))

    def test_silver_pode_ir_para_staging_e_humano_para_qualquer_estagio(self):
        self.assertFalse(silver_bloqueia({"label_source": "silver"}, "Staging"))
        self.assertFalse(silver_bloqueia({"label_source": "human"}, "Production"))
        self.assertFalse(silver_bloqueia({}, "Production"))


if __name__ == "__main__":
    unittest.main()
