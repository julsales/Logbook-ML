import json
import pathlib
import tempfile
import unittest

import amostra
import openrouter
import planb
import prompts


def questao(area, n):
    return {"id": f"2022-questao_{n:02d}", "year": 2022, "number": n, "area": area,
            "stem": f"Enunciado {area} {n}", "alternatives": [f"alt {c}" for c in "abcde"], "answerKey": "B"}


def geracao(q, modelo=planb.MODELO_PLANO_B, pares=3, valido=True, diverso=True):
    return {"baseId": q["id"], "model": modelo, "formatValid": valido, "diverse": diverso,
            "pairs": [{"question": f"Pergunta {i}?", "answer": f"Resposta {i}."} for i in range(pares)]}


def banco(por_area):
    bases = [{"split": "dev", "question": questao(a, 100 * i + n)}
             for i, a in enumerate(amostra.AREAS) for n in range(por_area)]
    return bases, [geracao(b["question"]) for b in bases]


class Nota(unittest.TestCase):
    def test_documento_traz_enunciado_alternativas_e_gabarito(self):
        d = planb.documento(questao("humanas", 1))
        self.assertIn("Questão base (ENEM 2022, humanas):\nEnunciado humanas 1\n", d)
        self.assertIn("B) alt b\n", d)
        self.assertTrue(d.endswith("Gabarito: B) alt b\n"))

    def test_nota_marca_os_pares_como_sinteticos(self):
        q = questao("natureza", 3)
        n = planb.nota(q, geracao(q, pares=2))
        self.assertTrue(n.startswith("# ENEM 2022 · natureza · 2022-questao_03\n"))
        self.assertIn(f"## Questões derivadas ({planb.MODELO_PLANO_B}, conteúdo sintético)", n)
        self.assertIn("\nQ: Pergunta 0?\nA: Resposta 0.\n", n)
        self.assertEqual(n.count("\nQ: "), 2)

    def test_nome_do_arquivo_e_seguro(self):
        q = dict(questao("humanas", 1), id="2022-Questão/07 x")
        self.assertEqual(planb.nome_do_arquivo(q), "humanas-2022-quest-o-07-x.md")


class Escolher(unittest.TestCase):
    def test_estratifica_por_area_e_e_reprodutivel(self):
        bases, geracoes = banco(10)
        a = planb.escolher(bases, geracoes, planb.MODELO_PLANO_B, 20, 20261020)
        b = planb.escolher(bases, geracoes, planb.MODELO_PLANO_B, 20, 20261020)
        self.assertEqual([q["id"] for q, _ in a], [q["id"] for q, _ in b])
        for area in amostra.AREAS:
            self.assertEqual(sum(q["area"] == area for q, _ in a), 5)

    def test_ignora_geracao_invalida_pouco_diversa_curta_ou_de_outro_modelo(self):
        bases, geracoes = banco(10)
        ruins = {geracoes[0]["baseId"]: dict(geracoes[0], formatValid=False),
                 geracoes[1]["baseId"]: dict(geracoes[1], diverse=False),
                 geracoes[2]["baseId"]: dict(geracoes[2], pairs=geracoes[2]["pairs"][:2]),
                 geracoes[3]["baseId"]: dict(geracoes[3], model="outro")}
        geracoes = [ruins.get(g["baseId"], g) for g in geracoes]
        escolhidas = planb.escolher(bases, geracoes, planb.MODELO_PLANO_B, 36, 1)
        self.assertEqual(len(escolhidas), 36)
        self.assertFalse(set(ruins) & {q["id"] for q, _ in escolhidas})

    def test_falta_de_elegiveis_manda_gerar_mais(self):
        bases, geracoes = banco(2)
        with self.assertRaises(ValueError) as erro:
            planb.escolher(bases, geracoes, planb.MODELO_PLANO_B, 20, 1)
        self.assertIn("geracao.py gerar", str(erro.exception))


class Pacote(unittest.TestCase):
    def test_escreve_uma_nota_por_questao_com_fim_de_linha_lf(self):
        bases, geracoes = banco(10)
        with tempfile.TemporaryDirectory() as pasta:
            nomes = planb.escrever_pacote(bases, geracoes, planb.MODELO_PLANO_B, 8, 7, pasta + "/saida")
            self.assertEqual(len(nomes), 8)
            for nome in nomes:
                bruto = (pathlib.Path(pasta) / "saida" / nome).read_bytes()
                self.assertNotIn(b"\r", bruto)
                self.assertTrue(bruto.startswith("# ENEM 2022".encode()))

    def test_ler_jsonl_aceita_arquivo_ausente_e_linhas_em_branco(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = pathlib.Path(pasta) / "g.jsonl"
            self.assertEqual(planb.ler_jsonl(caminho), [])
            caminho.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
            self.assertEqual(planb.ler_jsonl(caminho), [{"a": 1}, {"a": 2}])


class EndpointLocal(unittest.TestCase):
    def pedido(self, url, chave, pensar):
        cliente = openrouter.OpenRouter("qwen3:1.7b", chave, url=url)
        enviado = {}

        def falso(corpo):
            enviado.update(json.loads(corpo))
            return '{"item_1": 1, "item_2": 2, "item_3": 3}'
        cliente._enviar = falso
        cliente.completar_json("faça", "texto", prompts.ESQUEMA_DISTRATORES, pensar)
        return enviado

    def test_reconhece_endpoint_no_proprio_computador(self):
        self.assertTrue(openrouter.local("http://127.0.0.1:11434/v1/chat/completions"))
        self.assertTrue(openrouter.local("http://localhost:11434/v1/chat/completions"))
        self.assertFalse(openrouter.local(openrouter.URL))
        self.assertFalse(openrouter.local("https://127.0.0.1.exemplo.com/v1"))

    def test_so_o_endpoint_local_recebe_reasoning_effort(self):
        local = self.pedido("http://127.0.0.1:11434/v1/chat/completions", "", True)
        self.assertEqual(local["reasoning_effort"], "medium")
        self.assertEqual(self.pedido("http://127.0.0.1:11434/v1/chat/completions", "", False)["reasoning_effort"], "none")
        self.assertNotIn("reasoning_effort", self.pedido(openrouter.URL, "chave", True))

    def test_sem_chave_nao_manda_authorization(self):
        capturado = {}

        class Resposta:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n):
                return json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()

        def abrir(pedido, timeout):
            capturado.update({k.lower(): v for k, v in pedido.header_items()})
            return Resposta()
        from unittest import mock
        with mock.patch("urllib.request.urlopen", abrir):
            openrouter.OpenRouter("m", "", url="http://127.0.0.1:11434/v1/chat/completions")._enviar(b"{}")
            self.assertNotIn("authorization", capturado)
            openrouter.OpenRouter("m", "segredo")._enviar(b"{}")
            self.assertEqual(capturado["authorization"], "Bearer segredo")


if __name__ == "__main__":
    unittest.main()
