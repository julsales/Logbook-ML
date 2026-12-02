"""O glossário do dashboard: completo, sem a palavra proibida e com toda chave que o app usa.
Só biblioteca padrão: lê app.py como texto (ast), sem importar o Streamlit."""

import ast
import unittest
from pathlib import Path

import glossario

HERE = Path(__file__).resolve().parent
# As funções do app que recebem chaves do glossário como texto literal.
FUNCOES = {"explicar", "pergunta", "metric_table", "texto", "abertura", "entrada"}


def chaves_usadas_pelo_app() -> set[str]:
    """Todas as strings literais passadas a explicar/pergunta/metric_table/glossario.* em app.py que parecem
    chaves (minúsculas, sem espaço). O primeiro argumento de pergunta e metric_table é texto da tela, não chave."""
    arvore = ast.parse((HERE / "app.py").read_text(encoding="utf-8"))
    chaves = set()
    for no in ast.walk(arvore):
        if not isinstance(no, ast.Call):
            continue
        nome = no.func.attr if isinstance(no.func, ast.Attribute) else getattr(no.func, "id", "")
        if nome not in FUNCOES:
            continue
        args = no.args[1:] if nome in ("pergunta", "metric_table") else no.args
        for a in args:
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                chaves.add(a.value)
    return chaves


class Glossario(unittest.TestCase):
    def test_toda_chave_tem_os_tres_campos_preenchidos(self):
        for chave, e in glossario.GLOSSARIO.items():
            for campo in glossario.CAMPOS:
                with self.subTest(chave=chave, campo=campo):
                    self.assertTrue(str(e.get(campo) or "").strip())

    def test_nenhum_texto_cita_silver(self):
        for chave, e in glossario.GLOSSARIO.items():
            for campo, valor in e.items():
                with self.subTest(chave=chave, campo=campo):
                    self.assertNotIn("silver", f"{chave} {valor}".lower())

    def test_chave_faltando_levanta_keyerror(self):
        for funcao in (glossario.entrada, glossario.texto, glossario.abertura):
            with self.subTest(funcao=funcao.__name__), self.assertRaises(KeyError):
                funcao("nao_existe")

    def test_texto_traz_titulo_e_como_ler(self):
        t = glossario.texto("kappa")
        self.assertIn(glossario.GLOSSARIO["kappa"]["titulo"], t)
        self.assertIn(glossario.GLOSSARIO["kappa"]["como_ler"], t)

    def test_toda_chave_usada_pelo_app_existe(self):
        usadas = chaves_usadas_pelo_app()
        self.assertGreater(len(usadas), 40)  # o app explica cada gráfico, tabela e cartão
        self.assertEqual(sorted(usadas - set(glossario.GLOSSARIO)), [])

    def test_toda_regra_do_rotulo_tem_texto_simples_no_glossario(self):
        import metrics
        for regra in metrics.REGRAS_DO_ROTULO:
            e = glossario.entrada(f"regra_do_rotulo_{regra}".lower())
            self.assertTrue(e["o_que_e"].strip(), regra)
        completa = glossario.GLOSSARIO["regra_do_rotulo_completa"]["o_que_e"]
        self.assertIn("nota de qualidade", completa)
        self.assertNotIn("nota de qualidade", glossario.GLOSSARIO["regra_do_rotulo_humana"]["o_que_e"])

    def test_cada_aba_tem_abertura(self):
        usadas = chaves_usadas_pelo_app()
        for aba in ("aba_dados", "aba_treino", "aba_ganho", "aba_producao"):
            self.assertIn(aba, usadas)


if __name__ == "__main__":
    unittest.main()
