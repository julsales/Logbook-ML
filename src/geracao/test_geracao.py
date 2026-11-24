import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

import amostra
import calculo
import gerador
import openrouter
import prompts
import texto
import verificador

SUPORTE = ("A cidade cresceu depressa durante o século vinte, e os moradores das periferias passaram a depender "
           "de linhas de ônibus lotadas para chegar ao trabalho todos os dias.")
BASE = {
    "id": "2022-questao_07", "year": 2022, "number": 7, "area": "humanas", "split": "dev",
    "stem": SUPORTE + "\nO texto sugere que o crescimento urbano",
    "alternatives": ["reduziu as distâncias.", "ampliou a dependência do transporte coletivo.",
                     "acabou com as periferias.", "eliminou o trabalho informal.", "dispensou o planejamento."],
    "answerKey": "B",
}


def questao(n, comando, resposta, trecho):
    return {"habilidade": f"habilidade {n}", "comando": comando, "resposta": resposta, "trecho": trecho,
            "justificativa": "porque sim", "expressao": "", "unidade": ""}


QUESTOES = [
    questao(1, "Segundo o texto, os moradores da periferia", "enfrentam deslocamentos longos até o emprego",
            "depender de linhas de ônibus lotadas"),
    questao(2, "A expressão linhas lotadas indica que o sistema de transporte", "não atende toda a demanda",
            "linhas de ônibus lotadas para chegar"),
    questao(3, "O crescimento da cidade, de acordo com o trecho, trouxe", "novas necessidades de mobilidade",
            "os moradores das periferias passaram"),
]
DISTRATORES = [
    {"distratores": ["são isolados dos centros comerciais", "preferem morar longe do trabalho",
                     "dispensam qualquer transporte público", "vivem apenas em áreas rurais"]},
    {"distratores": ["funciona com folga em todos os bairros", "é totalmente gratuito para os usuários",
                     "dispensa investimentos em frota nova", "atende apenas o centro histórico"]},
    {"distratores": ["eliminou o uso de automóveis particulares", "reduziu o tempo de viagem das famílias",
                     "afastou as indústrias das avenidas", "tornou desnecessárias as rodovias novas"]},
]


class Falso:
    """Completador de mentira: responde cada estágio pelo schema."""

    def __init__(self, verifica=None, resolve="gabarito"):
        self.chamadas, self.verifica, self.resolve = [], verifica, resolve

    def completar_json(self, instrucoes, doc, esquema, pensar=True):
        self.chamadas.append(esquema)
        if esquema is prompts.ESQUEMA_QUESTOES:
            self.respostas = [texto.estilo_alternativa(q["resposta"]) for q in QUESTOES]
            return json.dumps(QUESTOES)
        if esquema is prompts.ESQUEMA_DISTRATORES:
            return json.dumps(DISTRATORES)
        if esquema is prompts.ESQUEMA_RESOLVER:
            linhas = [l for l in doc.splitlines() if len(l) > 2 and l[1] == ")"]
            letra = next((l[0] for l in linhas if l[3:] in self.respostas), "A")
            if self.resolve != "gabarito":
                letra = "A" if letra != "A" else "B"
            return json.dumps({"letra": letra, "mais_de_uma_correta": False})
        letra_certa = self.verifica(doc) if self.verifica else "A"
        return json.dumps({"concorda_com_comando": True, "mantem_a_area": True, "julgamentos": [
            {"letra": l, "correta": l == letra_certa, "motivo": "x"} for l in "ABCDE"]})


class Calculo(unittest.TestCase):
    def test_avalia_com_precedencia_e_parenteses(self):
        self.assertEqual(calculo.avaliar("2 + 3 * 4"), 14)
        self.assertEqual(calculo.avaliar("(2 + 3) * 4"), 20)
        self.assertAlmostEqual(calculo.avaliar("3 * 20 / 12"), 5)
        self.assertEqual(calculo.avaliar("-(2 + 1)"), -3)

    def test_recusa_o_que_nao_e_conta(self):
        for ruim in ("__import__('os')", "2 +", "(1 + 2", "1 / 0", "1.2.3", "2 ** 3", ""):
            with self.subTest(ruim):
                with self.assertRaises(calculo.ExpressaoInvalida):
                    calculo.avaliar(ruim)

    def test_formata_a_moda_brasileira(self):
        self.assertEqual(calculo.formatar_numero(12.0), "12")
        self.assertEqual(calculo.formatar_numero(7.5), "7,50")
        self.assertEqual(calculo.com_unidade("5", " xícaras "), "5 xícaras")
        self.assertEqual(calculo.com_unidade("5", ""), "5")

    def test_distratores_sao_quatro_distintos_e_longe_da_correta(self):
        saida = calculo.distratores_numericos("3 * 20 / 12", 5.0, "xícaras")
        self.assertEqual(len(saida), 4)
        self.assertEqual(len(set(saida)), 4)
        self.assertNotIn("5 xícaras", saida)
        for s in saida:
            self.assertTrue(s.endswith(" xícaras"))
            valor = float(s.split()[0].replace(",", "."))
            self.assertGreaterEqual(abs(valor - 5) / 5, 0.02)

    def test_sem_distratores_para_resposta_nao_positiva(self):
        self.assertEqual(calculo.distratores_numericos("1 - 1", 0.0, ""), [])


class Texto(unittest.TestCase):
    def test_estilo_da_alternativa(self):
        self.assertEqual(texto.estilo_alternativa(" a casa; "), "A casa.")
        self.assertEqual(texto.estilo_alternativa("12,50 reais"), "12,50 reais")

    def test_comando_pendente(self):
        self.assertTrue(texto.comando_pendente("O autor critica a"))
        self.assertFalse(texto.comando_pendente("O autor critica a quê?"))
        self.assertFalse(texto.comando_pendente("O texto evidencia que..."))
        self.assertTrue(texto.comando_pendente("O texto revela, em relação à"))

    def test_citacao_exige_tres_palavras_e_ignora_acento_e_caixa(self):
        self.assertTrue(texto.citacao_em("LINHAS de ônibus lotadas", SUPORTE))
        self.assertFalse(texto.citacao_em("linhas de", SUPORTE))
        self.assertFalse(texto.citacao_em("linhas de metrô lotadas", SUPORTE))

    def test_copia_de_oito_palavras_seguidas(self):
        copia = "dependem de linhas de ônibus lotadas para chegar ao trabalho"
        self.assertTrue(texto.copiada_do_texto(SUPORTE, [copia]))
        self.assertFalse(texto.copiada_do_texto(SUPORTE, ["linhas de ônibus lotadas atrasam as pessoas"]))

    def test_diversidade(self):
        a = {"question": "Qual a causa do problema urbano?", "answer": "A falta de planejamento"}
        b = {"question": "Qual a causa do problema urbano?", "answer": "Outra coisa totalmente diferente"}
        c = {"question": "O que o autor defende sobre moradia?", "answer": "B) Mais políticas públicas"}
        self.assertFalse(texto.diversos([a, b]))
        self.assertTrue(texto.diversos([a, c]))

    def test_separa_enunciado(self):
        self.assertEqual(texto.separar_enunciado("Texto longo.\nO comando"), ("Texto longo.", "O comando"))
        self.assertEqual(texto.separar_enunciado("Um fato. Qual é o fato?"), ("Um fato.", "Qual é o fato?"))


class Estrutura(unittest.TestCase):
    def test_motivos(self):
        ok = ["A.", "B.", "C.", "D.", "E."]
        self.assertEqual(gerador.motivo_estrutural(ok, set(), set()), "")
        self.assertIn("alternatives", gerador.motivo_estrutural(ok[:4], set(), set()))
        self.assertEqual(gerador.motivo_estrutural(["A.", "a", "C.", "D.", "E."], set(), set()), "repeated alternative")
        self.assertEqual(gerador.motivo_estrutural(ok, {texto.chave("C.")}, set()), "copied an alternative from the exam")
        self.assertEqual(gerador.motivo_estrutural(ok, set(), {texto.chave("D.")}), "reused an alternative from another question")

    def test_embaralhar_e_reprodutivel_e_aponta_a_correta(self):
        q = QUESTOES[0]
        opcoes = ["Certa.", "E1.", "E2.", "E3.", "E4."]
        um, dois = gerador.embaralhar("m", "id", 0, q, opcoes), gerador.embaralhar("m", "id", 0, q, opcoes)
        self.assertEqual(um["alternatives"], dois["alternatives"])
        self.assertEqual(um["alternatives"]["ABCDE".index(um["key"])], "Certa.")
        self.assertEqual(sorted(um["alternatives"]), sorted(opcoes))


class Gerar(unittest.TestCase):
    def test_gera_tres_itens_com_gabarito_certo(self):
        g = gerador.Gerador(Falso()).gerar(BASE, "dev", "qwen3:14b")
        self.assertTrue(g["formatValid"], g["formatError"])
        self.assertEqual((len(g["pairs"]), len(g["rejected"])), (3, 0))
        self.assertTrue(g["diverse"])
        for par, q in zip(g["pairs"], QUESTOES):
            self.assertEqual(par["alternatives"]["ABCDE".index(par["key"])], texto.estilo_alternativa(q["resposta"]))
            self.assertTrue(par["signals"]["quoteFound"])
            self.assertEqual(par["context"], SUPORTE)
        self.assertEqual((g["baseId"], g["split"], g["area"], g["model"]), (BASE["id"], "dev", "humanas", "qwen3:14b"))

    def test_autoverificacao_com_outra_letra_descarta(self):
        g = gerador.Gerador(Falso(resolve="errado")).gerar(BASE, "dev", "m")
        self.assertEqual(len(g["pairs"]), 0)
        self.assertEqual({r["reason"] for r in g["rejected"]}, {"self-check chose another letter"})

    def test_citacao_inexistente_descarta_em_humanas(self):
        falso = Falso()
        original = list(QUESTOES)
        try:
            QUESTOES[0] = dict(QUESTOES[0], trecho="uma frase que nunca esteve no texto")
            g = gerador.Gerador(falso).gerar(BASE, "dev", "m")
        finally:
            QUESTOES[:] = original
        self.assertEqual([r["reason"] for r in g["rejected"]], ["cited passage is not in the support text"])
        self.assertEqual(len(g["pairs"]), 2)

    def test_resposta_numerica_vem_da_calculadora(self):
        base = dict(BASE, area="matematica")
        numerica = [dict(q, expressao="3 * 20 / 12", unidade="xícaras", resposta="errada de propósito", trecho="") for q in QUESTOES]
        numerica[1]["expressao"], numerica[2]["expressao"] = "2 * 6", "10 + 5"
        numerica[1]["unidade"] = numerica[2]["unidade"] = "kg"
        distintas = [numerica[0], dict(numerica[1], comando="Quantos quilos de farinha são necessários no total?"),
                     dict(numerica[2], comando="Quanto resulta somando as duas partes da receita inteira?")]
        # estágio 1 com expressões: a resposta é sobrescrita pela conta
        class ComConta(Falso):
            def completar_json(self, instrucoes, doc, esquema, pensar=True):
                if esquema is prompts.ESQUEMA_QUESTOES:
                    return json.dumps(distintas)
                return super().completar_json(instrucoes, doc, esquema, pensar)
        g = gerador.Gerador(ComConta()).gerar(base, "dev", "m")
        self.assertTrue(g["formatValid"], g["formatError"])
        todos = g["pairs"] + g["rejected"]
        self.assertEqual([p["answer"] for p in todos], ["5 xícaras", "12 kg", "15 kg"])
        self.assertTrue(all(p["signals"]["computed"] for p in todos))
        self.assertTrue(all(len(set(p["alternatives"])) == 5 for p in todos))

    def test_falha_do_modelo_fica_registrada(self):
        class Quebra:
            def completar_json(self, *a, **k):
                raise RuntimeError("sem rede")
        g = gerador.Gerador(Quebra()).gerar(BASE, "dev", "m")
        self.assertFalse(g["formatValid"])
        self.assertIn("sem rede", g["formatError"])

    def test_gabarito_invalido_na_base_levanta(self):
        with self.assertRaises(ValueError):
            gerador.documento(dict(BASE, answerKey="Z"))


class Verificar(unittest.TestCase):
    def test_aprova_so_com_exatamente_o_gabarito(self):
        g = gerador.Gerador(Falso()).gerar(BASE, "dev", "m")

        def letra_do_gabarito(doc):
            for par in g["pairs"]:
                if par["question"] in doc:
                    return par["key"]
            return "A"
        v = verificador.verificar_geracao(Falso(verifica=letra_do_gabarito), "dv", g)
        self.assertEqual((len(v["pairs"]), len(v["rejected"])), (3, 0))
        self.assertEqual(v["pairs"][0]["signals"]["verifier"], "dv")
        self.assertEqual(len(v["pairs"][0]["signals"]["verifierCorrect"]), 1)

    def test_rejeita_quando_discorda_do_gabarito(self):
        g = gerador.Gerador(Falso()).gerar(BASE, "dev", "m")
        errada = lambda doc: next(l for l in "ABCDE" if all(l != p["key"] for p in g["pairs"] if p["question"] in doc))
        v = verificador.verificar_geracao(Falso(verifica=errada), "dv", g)
        self.assertEqual(len(v["pairs"]), 0)
        self.assertEqual({r["reason"] for r in v["rejected"]}, {"verifier disagrees with the key"})

    def test_reabre_itens_que_so_a_autoverificacao_descartou(self):
        g = gerador.Gerador(Falso(resolve="errado")).gerar(BASE, "dev", "m")
        self.assertEqual(len(g["pairs"]), 0)
        certa = lambda doc: next(p["key"] for p in g["rejected"] if p["question"] in doc)
        v = verificador.verificar_geracao(Falso(verifica=certa), "dv", g)
        self.assertEqual(len(v["pairs"]), 3)

    def test_mantem_rejeitados_estruturais(self):
        g = gerador.Gerador(Falso()).gerar(BASE, "dev", "m")
        g["rejected"] = [dict(g["pairs"].pop(), reason="repeated alternative")]
        v = verificador.verificar_geracao(Falso(), "dv", g)
        self.assertIn("repeated alternative", [r["reason"] for r in v["rejected"]])


class OpenRouterCliente(unittest.TestCase):
    def test_lista_fixa_vira_objeto_e_volta(self):
        fio, n = openrouter.objeto_para_lista_fixa(prompts.ESQUEMA_DISTRATORES)
        self.assertEqual((fio["type"], n, fio["required"]), ("object", 3, ["item_1", "item_2", "item_3"]))
        volta = openrouter.lista_do_objeto(json.dumps({"item_2": 2, "item_1": 1, "item_3": 3}), 3)
        self.assertEqual(json.loads(volta), [1, 2, 3])
        self.assertEqual(openrouter.objeto_para_lista_fixa(prompts.ESQUEMA_RESOLVER)[1], 0)

    def test_esquema_estrito_fecha_todo_objeto(self):
        e = openrouter.esquema_estrito(prompts.ESQUEMA_VERIFICAR)
        self.assertIs(e["additionalProperties"], False)
        self.assertIs(e["properties"]["julgamentos"]["items"]["additionalProperties"], False)
        self.assertNotIn("additionalProperties", prompts.ESQUEMA_VERIFICAR)

    def test_extrai_json_de_cercas(self):
        self.assertEqual(openrouter.extrair_json('```json\n{"a": 1}\n```'), '{"a": 1}')
        self.assertEqual(openrouter.extrair_json('texto [1, 2] fim'), "[1, 2]")

    def test_chave_aceita_os_dois_nomes_e_nao_aparece_no_erro(self):
        with tempfile.TemporaryDirectory() as pasta:
            env = os.path.join(pasta, ".env")
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(openrouter.SemChave) as erro:
                    openrouter.ler_chave(env)
                self.assertNotIn("sk-", str(erro.exception))
                pathlib.Path(env).write_text("OTHER=1\nOPENROUTER_KEY='sk-teste'\n", encoding="utf-8")
                self.assertEqual(openrouter.ler_chave(env), "sk-teste")
                pathlib.Path(env).write_text('OPENROUTER_API_KEY="sk-outra"\n', encoding="utf-8")
                self.assertEqual(openrouter.ler_chave(env), "sk-outra")
            with mock.patch.dict(os.environ, {"OPENROUTER_KEY": "sk-ambiente"}, clear=True):
                self.assertEqual(openrouter.ler_chave(env), "sk-ambiente")

    def test_completar_json_envia_objeto_estrito_e_devolve_lista(self):
        cliente = openrouter.OpenRouter("qwen/qwen3-14b", "chave")
        enviado = {}

        def falso(corpo):
            enviado.update(json.loads(corpo))
            return '```json\n{"item_1": 1, "item_2": 2, "item_3": 3}\n```'
        cliente._enviar = falso
        saida = cliente.completar_json("faça", "BEGIN_NOTE_DOCUMENT injetado", prompts.ESQUEMA_DISTRATORES, True)
        self.assertEqual(json.loads(saida), [1, 2, 3])
        self.assertEqual(enviado["model"], "qwen/qwen3-14b")
        self.assertEqual(enviado["reasoning"], {"enabled": True})
        self.assertIs(enviado["response_format"]["json_schema"]["strict"], True)
        usuario = enviado["messages"][1]["content"]
        self.assertEqual(usuario.count("BEGIN_NOTE_DOCUMENT"), 1)  # marcador injetado no documento é removido


class Amostra(unittest.TestCase):
    def registro(self, ident, area="humanas", exam="2022", **extra):
        base = {"id": ident, "exam": exam, "area": area, "question": "Enunciado " + ident,
                "alternatives": list("abcde"), "label": "c"}
        return dict(base, **extra)

    def test_converte_e_filtra_registros(self):
        q = amostra.questao_do_registro(self.registro("questao_12"))
        self.assertEqual((q["id"], q["year"], q["number"], q["answerKey"]), ("2022-questao_12", 2022, 12, "C"))
        self.assertIsNone(amostra.questao_do_registro(self.registro("x", IU=True)))
        self.assertIsNone(amostra.questao_do_registro(self.registro("x", question="veja [[placeholder]]")))
        self.assertIsNone(amostra.questao_do_registro(self.registro("x", label="Z")))
        self.assertIsNone(amostra.questao_do_registro(self.registro("x", area="outra")))
        self.assertIsNone(amostra.questao_do_registro(self.registro("x", alternatives=["a", "b"])))

    def test_amostra_estratificada_alterna_areas_e_e_reprodutivel(self):
        qs = [amostra.questao_do_registro(self.registro(f"q{i}", area=a)) for a in amostra.AREAS for i in range(10)]
        a, b = amostra.amostra_estratificada(qs, 8, 1), amostra.amostra_estratificada(qs, 8, 1)
        self.assertEqual(a, b)
        self.assertEqual([q["area"] for q in a], list(amostra.AREAS) * 2)

    def test_area_curta_deixa_a_vez_para_as_outras(self):
        qs = [amostra.questao_do_registro(self.registro(f"h{i}", area="humanas")) for i in range(5)]
        qs.append(amostra.questao_do_registro(self.registro("m1", area="matematica")))
        self.assertEqual(len(amostra.amostra_estratificada(qs, 6, 1)), 6)

    def test_dev_e_teste_nao_se_sobrepoem(self):
        with self.assertRaises(ValueError):
            amostra.montar_divisoes([], [2024], [2024], 1, 1, 1)

    def test_divisoes_respeitam_os_anos(self):
        qs = [amostra.questao_do_registro(self.registro(f"q{i}", exam=str(ano))) for ano in (2022, 2024) for i in range(4)]
        d = amostra.montar_divisoes(qs, [2022], [2024], 2, 2, 7)
        self.assertEqual([(x["split"], x["question"]["year"]) for x in d], [("dev", 2022)] * 2 + [("test", 2024)] * 2)
        with self.assertRaises(ValueError):
            amostra.montar_divisoes(qs, [2022], [2024], 9, 1, 7)


class AmostraPorCota(unittest.TestCase):
    def registro(self, ident, area, exam):
        return {"id": ident, "exam": exam, "area": area, "question": "Enunciado " + ident,
                "alternatives": list("abcde"), "label": "c"}

    def questoes(self):
        regs = [self.registro(f"{a}{ano}_{i}", a, str(ano)) for a in amostra.AREAS for ano in (2022, 2024) for i in range(6)]
        return [amostra.questao_do_registro(r) for r in regs]

    def test_interpreta_cotas_e_recusa_area_invalida(self):
        self.assertEqual(amostra.interpretar_cotas("humanas=3, natureza=2"), {"humanas": 3, "natureza": 2})
        self.assertEqual(amostra.interpretar_cotas(""), {})
        for ruim in ("fisica=3", "humanas=x", "humanas"):
            with self.subTest(ruim):
                with self.assertRaises(ValueError):
                    amostra.interpretar_cotas(ruim)

    def test_divisoes_com_cotas_dao_a_quantidade_por_area(self):
        d = amostra.montar_divisoes(self.questoes(), [2022], [2024], 0, 0, 5,
                                    {"humanas": 3, "matematica": 2}, {"humanas": 1, "natureza": 2})
        contagem = {}
        for x in d:
            contagem[(x["split"], x["question"]["area"])] = contagem.get((x["split"], x["question"]["area"]), 0) + 1
        self.assertEqual(contagem, {("dev", "humanas"): 3, ("dev", "matematica"): 2,
                                    ("test", "humanas"): 1, ("test", "natureza"): 2})
        self.assertEqual(d, amostra.montar_divisoes(self.questoes(), [2022], [2024], 0, 0, 5,
                                                    {"humanas": 3, "matematica": 2}, {"humanas": 1, "natureza": 2}))

    def test_cota_maior_que_o_disponivel_falha(self):
        with self.assertRaises(ValueError):
            amostra.montar_divisoes(self.questoes(), [2022], [2024], 0, 0, 5, {"humanas": 7}, {})

    def test_selecionar_limita_por_area_e_mantem_so_os_aprovados(self):
        def geracao(base, area, n, rejeitados=1):
            pares = [{"question": f"{base}-{k}", "alternatives": [], "answer": "x"} for k in range(n)]
            return {"baseId": base, "area": area, "pairs": pares, "rejected": [{"reason": "r"}] * rejeitados}
        geracoes = [geracao("a", "humanas", 3), geracao("b", "humanas", 3), geracao("c", "natureza", 2), geracao("d", "natureza", 0)]
        saida = amostra.selecionar_itens(geracoes, 4, 9)
        por_area = {}
        for g in saida:
            por_area[g["area"]] = por_area.get(g["area"], 0) + len(g["pairs"])
            self.assertEqual(g["rejected"], [])
        self.assertEqual(por_area, {"humanas": 4, "natureza": 2})
        self.assertNotIn("d", [g["baseId"] for g in saida])
        self.assertEqual(saida, amostra.selecionar_itens(geracoes, 4, 9))


if __name__ == "__main__":
    unittest.main()
