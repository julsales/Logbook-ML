import unittest

from registry import rule, silver_bloqueia


class SocraticRuleTest(unittest.TestCase):
    """O socratico so sobe com a nota cega de duas pessoas (ADR 0023)."""

    NOTAS = {"nota_cega_atinge_meta": 1.0, "nota_cega_avaliadores": 2.0, "nota_cega_sinal_p": 0.03}
    EVAL = {"mcnemar_p": 0.001, "turno_valido_com_modelo": 1.0, "turno_valido_sem_modelo": 0.6}

    def test_sem_nota_cega_nao_vai_nem_para_staging(self):
        ok, why = rule("socratico", "Staging", dict(self.EVAL))
        self.assertFalse(ok)
        self.assertIn("nota cega", why)

    def test_nota_cega_leva_a_staging(self):
        self.assertTrue(rule("socratico", "Staging", dict(self.NOTAS))[0])

    def test_meta_nao_atingida_ou_so_uma_pessoa_barra(self):
        self.assertFalse(rule("socratico", "Staging", {**self.NOTAS, "nota_cega_atinge_meta": 0.0})[0])
        self.assertFalse(rule("socratico", "Staging", {**self.NOTAS, "nota_cega_avaliadores": 1.0})[0])

    def test_production_exige_sinal_e_mcnemar(self):
        self.assertTrue(rule("socratico", "Production", {**self.NOTAS, **self.EVAL})[0])
        self.assertFalse(rule("socratico", "Production", {**self.NOTAS, "nota_cega_sinal_p": 0.4, **self.EVAL})[0])
        self.assertFalse(rule("socratico", "Production", dict(self.NOTAS))[0])


class SilverTest(unittest.TestCase):
    def test_silver_nao_vai_para_production(self):
        self.assertTrue(silver_bloqueia({"label_source": "silver"}, "Production"))

    def test_silver_pode_ir_para_staging_e_humano_para_qualquer_estagio(self):
        self.assertFalse(silver_bloqueia({"label_source": "silver"}, "Staging"))
        self.assertFalse(silver_bloqueia({"label_source": "human"}, "Production"))
        self.assertFalse(silver_bloqueia({}, "Production"))


if __name__ == "__main__":
    unittest.main()
