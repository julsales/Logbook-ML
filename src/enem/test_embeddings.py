import math
import unittest

import numpy as np

import embeddings as emb

BASE = {"id": "b1", "stem": "Enunciado da base", "alternatives": ["certa", "errada um", "errada dois", "errada três", "errada quatro"],
        "answerKey": "A"}
ITEM = {"itemId": "i1", "baseId": "b1", "question": "Pergunta nova?", "answer": "resposta nova"}


class FalsoOllama:
    def __init__(self):
        self.chamadas = []

    def __call__(self, textos):
        self.chamadas.append(list(textos))
        return [np.asarray([float(len(t)), float(sum(map(ord, t)) % 7), 1.0, 0.5], dtype=np.float32) for t in textos]


class ContaTest(unittest.TestCase):
    def test_cosseno(self):
        self.assertAlmostEqual(emb.cosseno([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(emb.cosseno([1, 0], [0, 1]), 0.0)
        self.assertEqual(emb.cosseno([0, 0], [1, 0]), 0.0)
        self.assertEqual(emb.cosseno([1, 0], [1, 0, 0]), 0.0)

    def test_log_palavras_conta_letras_e_digitos_como_o_go(self):
        self.assertAlmostEqual(emb.log_palavras("Uma frase, com 5 palavras!"), math.log1p(5))
        self.assertAlmostEqual(emb.log_palavras("snake_case x2"), math.log1p(3))  # "_" separa, como no unicode.IsLetter
        self.assertEqual(emb.log_palavras(""), 0.0)

    def test_textos_sem_repeticao(self):
        textos = emb.textos_do_lote(BASE, [ITEM, {**ITEM, "itemId": "i2"}])
        self.assertEqual(len(textos), len(set(textos)))
        self.assertIn("Pergunta nova?\nresposta nova", textos)
        self.assertIn("Enunciado da base\ncerta", textos)

    def test_oito_atributos_na_ordem_do_go(self):
        falso = FalsoOllama()
        (atributos,) = emb.calcular(BASE, [ITEM], falso)
        self.assertEqual(len(atributos), len(emb.NOMES))
        v = dict(zip(emb.textos_do_lote(BASE, [ITEM]), falso(emb.textos_do_lote(BASE, [ITEM]))))
        melhor = max(emb.cosseno(v["resposta nova"], v[w]) for w in BASE["alternatives"][1:])
        certa = emb.cosseno(v["resposta nova"], v["certa"])
        self.assertAlmostEqual(atributos[0], emb.cosseno(v["Pergunta nova?"], v["Enunciado da base"]))
        self.assertAlmostEqual(atributos[1], certa)
        self.assertAlmostEqual(atributos[2], melhor)
        self.assertAlmostEqual(atributos[3], certa - melhor)
        self.assertAlmostEqual(atributos[6], math.log1p(2))
        self.assertAlmostEqual(atributos[7], math.log1p(2))

    def test_so_os_itens_sem_cache_chamam_o_ollama(self):
        falso = FalsoOllama()
        bases = [{"question": BASE}]
        rotulados = [ITEM, {**ITEM, "itemId": "i2", "question": "Outra?"}]
        cache = {"i1": [9.0] * 8}
        saida, novos = emb.completar(rotulados, bases, cache, falso)
        self.assertEqual(novos, 1)
        self.assertEqual(saida["i1"], [9.0] * 8)  # o que estava no cache não muda
        self.assertEqual(len(saida["i2"]), 8)
        self.assertNotIn("Pergunta nova?", falso.chamadas[0])  # o texto do i1 não foi pedido
        falso.chamadas.clear()
        emb.completar(rotulados, bases, saida, falso)
        self.assertEqual(falso.chamadas, [])

    def test_base_desconhecida_e_erro_claro(self):
        with self.assertRaisesRegex(ValueError, "base-questions"):
            emb.completar([ITEM], [], {}, FalsoOllama())

    def test_verificar_compara_com_o_cache(self):
        falso = FalsoOllama()
        bases = [{"question": BASE}]
        certo, _ = emb.completar([ITEM], bases, {}, falso)
        self.assertLess(emb.verificar([ITEM], bases, certo, embutir=falso), 1e-9)
        errado = {"i1": [v + 0.5 for v in certo["i1"]]}
        with self.assertRaisesRegex(AssertionError, "diferem"):
            emb.verificar([ITEM], bases, errado, embutir=falso)

    def test_ollama_fora_do_ar_diz_o_que_fazer(self):
        with self.assertRaisesRegex(RuntimeError, "Ollama") as contexto:
            emb.embutir_ollama(["x"], endereco="http://127.0.0.1:9", timeout=1)
        self.assertIn("docker compose --profile embeddings run --rm ollama-modelo", str(contexto.exception))
        self.assertNotIn("serve.sh", str(contexto.exception))


if __name__ == "__main__":
    unittest.main()
