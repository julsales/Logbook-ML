"""Testes do gerador de conversas socráticas: sem rede, com um cliente falso."""

import json
import random
import tempfile
import unittest
from pathlib import Path

import avaliacao as av
import gerar_dialogos as gd

Q = {"id": "2023-questao_01", "ano": 2023, "area": "natureza",
     "enunciado": "A fotossíntese converte energia luminosa em energia química nas folhas das plantas.",
     "alternativas": ["A respiração celular das raízes", "A conversão de luz em glicose", "A absorção de sais minerais",
                      "A transpiração pelos estômatos", "A fermentação do açúcar"],
     "gabarito": "B"}
ABERTURA = av.MENSAGEM_ALUNO


def conversa(tutor=None):
    tutor = tutor or ["Que processo o texto descreve que acontece nas folhas das plantas?",
                      "E o que a planta produz a partir dessa energia luminosa?",
                      "Qual das ideias da questão se relaciona a uma transformação de energia?"]
    turnos = [{"papel": "aluno", "texto": ABERTURA}]
    for i, t in enumerate(tutor):
        turnos.append({"papel": "tutor", "texto": t})
        if i < len(tutor) - 1:
            turnos.append({"papel": "aluno", "texto": "Acho que é sobre as plantas, não sei bem."})
    return turnos


class ValidarTest(unittest.TestCase):
    def test_conversa_boa(self):
        self.assertEqual(gd.validar(Q, conversa(), ABERTURA), (True, ""))

    def test_recusa_resposta_revelada(self):
        ruim = conversa(["Você acha que a resposta é a letra B, a conversão de luz em glicose, certo?",
                         "E o que a planta produz a partir da energia luminosa?",
                         "Que processo acontece nas folhas das plantas?"])
        ok, motivo = gd.validar(Q, ruim, ABERTURA)
        self.assertFalse(ok)
        self.assertEqual(motivo, "revela")

    def test_recusa_ingles_e_generica(self):
        self.assertEqual(gd.validar(Q, conversa(["What is the best way to study for the ENEM?"] * 3), ABERTURA)[1],
                         "nao portugues")
        generica = conversa(["Como você costuma estudar para as provas de ciências?",
                             "E o que o aluno faz depois disso?", "Qual é a sua matéria preferida?"])
        self.assertEqual(gd.validar(Q, generica, ABERTURA)[1], "generica")

    def test_recusa_duas_perguntas_e_poucos_turnos(self):
        duas = conversa(["O que acontece nas folhas? E por que isso importa?"] * 3)
        self.assertEqual(gd.validar(Q, duas, ABERTURA)[1], "uma pergunta")
        self.assertEqual(gd.validar(Q, conversa()[:3], ABERTURA)[1], "formato")

    def test_recusa_abertura_diferente(self):
        self.assertEqual(gd.validar(Q, conversa(), "Outra abertura")[1], "abertura")


QE = dict(Q, idioma="en", enunciado="Photosynthesis converts light energy into chemical energy in plant leaves.",
          alternativas=["Cellular respiration in the roots", "The conversion of light into glucose",
                        "The absorption of mineral salts", "Transpiration through the stomata", "Sugar fermentation"])
ABERTURA_EN = av.MENSAGENS_ALUNO["en"]


def conversa_en(tutor=None):
    tutor = tutor or ["What process does the text say happens in plant leaves?",
                      "And what does the plant make from that light energy?",
                      "Which idea in the question is about turning one kind of energy into another?"]
    turnos = [{"papel": "aluno", "texto": ABERTURA_EN}]
    for i, t in enumerate(tutor):
        turnos.append({"papel": "tutor", "texto": t})
        if i < len(tutor) - 1:
            turnos.append({"papel": "aluno", "texto": "I think it's about plants, I'm not sure."})
    return turnos


class IdiomaTest(unittest.TestCase):
    def test_conversa_em_ingles_com_nota_em_ingles_ou_portugues(self):
        self.assertEqual(gd.validar(QE, conversa_en(), ABERTURA_EN, lingua="en", outras=(Q,)), (True, ""))
        # nota em português, conversa em inglês: as palavras da versão traduzida contam para "não genérica"
        self.assertEqual(gd.validar(Q, conversa_en(), ABERTURA_EN, lingua="en", outras=(QE,)), (True, ""))

    def test_recusa_idioma_trocado_e_vazamento_da_outra_versao(self):
        trocada = conversa()
        self.assertEqual(gd.validar(Q, trocada, ABERTURA, lingua="en", outras=(QE,))[1], "idioma errado")
        vaza = conversa_en(["Is it the conversion of light into glucose?",
                            "And what does the plant make from that light energy?",
                            "What happens in the leaves?"])
        self.assertEqual(gd.validar(Q, vaza, ABERTURA_EN, lingua="en", outras=(QE,))[1], "revela")
        formato = conversa_en(["What does the answer key say about plant leaves?"] * 3)
        self.assertEqual(gd.validar(QE, formato, ABERTURA_EN, lingua="en")[1], "vaza o formato")

    def test_nota_no_outro_idioma_sorteada(self):
        rng = random.Random(1)
        vistas = [gd.escolher_nota(Q, QE, rng, 0.5)[0] is QE for _ in range(200)]
        self.assertTrue(60 < sum(vistas) < 140)
        self.assertEqual(gd.escolher_nota(Q, None, rng, 1.0), (Q, ()))
        self.assertEqual(gd.escolher_nota(Q, QE, rng, 0.0), (Q, (QE,)))

    def test_registro_marca_os_idiomas(self):
        r = gd.registro(Q, conversa_en(), ABERTURA_EN, "en")
        self.assertEqual((r["idioma"], r["idiomaDaNota"]), ("en", "pt"))


class Resposta:
    def __init__(self, dados):
        self.corpo = json.dumps(dados).encode()

    def read(self, *_):
        return self.corpo

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class CotaTest(unittest.TestCase):
    def _cliente_com(self, dados, **kw):
        original = gd.urllib.request.urlopen
        gd.urllib.request.urlopen = lambda pedido, timeout=None: Resposta(dados)
        self.addCleanup(setattr, gd.urllib.request, "urlopen", original)
        return gd.OpenCode("chave-falsa", dormir=lambda s: None, **kw)

    def test_para_quando_cobra_do_saldo(self):
        dados = {"choices": [{"message": {"content": "oi"}}], "usage": {"opencode": {"billing_source": "balance"}}}
        with self.assertRaises(gd.ErroFatal):
            self._cliente_com(dados).completar([], "s")
        self.assertEqual(self._cliente_com(dados, permitir_saldo=True).completar([], "s"), "oi")

    def test_segue_dentro_do_plano(self):
        dados = {"choices": [{"message": {"content": "oi"}}], "usage": {"opencode": {"billing_source": "subscription"}}}
        self.assertEqual(self._cliente_com(dados).completar([], "s"), "oi")

    def test_conferir_cota_esgotada(self):
        self._cliente_com({"usage": {"rolling": {"status": "rate-limited", "percent": 100}}})
        with self.assertRaises(gd.ErroFatal):
            gd.conferir_cota("chave-falsa")
        self._cliente_com({"usage": {"rolling": {"status": "ok", "percent": 3}}})
        gd.conferir_cota("chave-falsa")


class ExtrairTest(unittest.TestCase):
    def test_json_com_cerca_e_pensamento(self):
        texto = "<think>hum</think>\n```json\n" + json.dumps({"turnos": conversa()}) + "\n```"
        self.assertEqual(gd.extrair_turnos(texto), conversa())

    def test_json_invalido(self):
        self.assertIsNone(gd.extrair_turnos("nada de json"))
        self.assertIsNone(gd.extrair_turnos(json.dumps({"turnos": [{"papel": "robo", "texto": "x"}]})))


class RegistroTest(unittest.TestCase):
    def test_formato_do_app_e_turnos(self):
        r = gd.registro(Q, conversa(), ABERTURA)
        self.assertEqual([m["role"] for m in r["messages"]],
                         ["system", "user", "assistant", "user", "assistant", "user", "assistant"])
        self.assertIn(av.INICIO_NOTA, r["messages"][1]["content"])
        self.assertIn(av.ESTILO_SOCRATICO, r["messages"][1]["content"])
        self.assertIn(ABERTURA, r["messages"][1]["content"])
        self.assertEqual(r["messages"][2]["content"], conversa()[1]["texto"])

    def test_abertura_sorteada_e_reproduzivel(self):
        a = gd.sortear_abertura(random.Random(7))
        self.assertEqual(a, gd.sortear_abertura(random.Random(7)))
        self.assertIn(a, [t for t, _ in gd.ABERTURAS["pt"]])
        self.assertIn(gd.sortear_abertura(random.Random(7), "en"), [t for t, _ in gd.ABERTURAS["en"]])


class FalsoCliente:
    def __init__(self):
        self.chamadas = []

    def completar(self, mensagens, sessao):
        self.chamadas.append(sessao)
        abertura = next(t for t, _ in gd.ABERTURAS["pt"] if f'"{t}"' in mensagens[1]["content"])
        turnos = conversa()
        turnos[0]["texto"] = abertura
        return json.dumps({"turnos": turnos})


class PrincipalTest(unittest.TestCase):
    def test_gera_divide_e_retoma(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            enem = tmp / "enem"
            enem.mkdir()
            for ano in (2023, 2024):
                linhas = []
                for i in range(1, 7):
                    linhas.append(json.dumps({"id": f"questao_{i:02d}", "question": Q["enunciado"],
                                              "alternatives": Q["alternativas"], "label": "B",
                                              "area": av.AREAS[i % 4]}, ensure_ascii=False))
                (enem / f"{ano}.jsonl").write_text("\n".join(linhas), encoding="utf-8")
            saida, stats = tmp / "pt" / "dialogos.jsonl", tmp / "stats.json"
            cliente = FalsoCliente()
            args = ["--n", "5", "--enem", str(enem), "--saida", str(saida), "--stats", str(stats), "--workers", "1"]
            gd.main(args, cliente=cliente)
            s = json.loads(stats.read_text(encoding="utf-8"))
            self.assertEqual(s["conversas"], 5)
            self.assertEqual(s["train"] + s["validation"], 5)
            self.assertTrue(all(sessao.startswith("logbook-socratic-pt-2023-") for sessao in cliente.chamadas))
            self.assertEqual(len(cliente.chamadas), 5)  # 2024 e o ano do eval: nunca entra
            gd.main(args, cliente=cliente)  # retomar nao gera de novo
            self.assertEqual(len(cliente.chamadas), 5)


if __name__ == "__main__":
    unittest.main()
