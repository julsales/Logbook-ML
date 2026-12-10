"""Testes da busca nas fontes e das conversas e do eval que dependem dela. Rode com: python3 -m unittest -v (em src/socratic/)."""

import json
import tempfile
import unittest
from pathlib import Path

import avaliacao as av
import avaliacao_busca as ab
import busca
import gerar_busca as gb


def q(id_, area="natureza", enunciado="A caixa tem 4 m de comprimento e a bomba esvazia o tanque em 20 min.",
      gabarito="B"):
    return {"id": id_, "ano": int(id_[:4]), "area": area, "enunciado": enunciado,
            "alternativas": ["valor um", "valor dois", "valor tres", "valor quatro", "valor cinco"], "gabarito": gabarito}


def embed_falso(textos):
    """Saco de palavras em 64 dimensões, unitário: textos com palavras em comum ficam parecidos."""
    vetores = []
    for t in textos:
        v = [0.0] * 64
        for p in av._palavras(av._sem_acento(t.lower())):
            v[hash(p) % 64] += 1.0
        norma = sum(x * x for x in v) ** 0.5 or 1.0
        vetores.append([x / norma for x in v])
    return vetores


class Trechos(unittest.TestCase):
    def test_paragrafos_e_limite_de_800(self):
        self.assertEqual(busca.trechos("um\n\ndois\r\n\r\n  \n\ntres"), ["um", "dois", "tres"])
        longo = "x" * 1700
        self.assertEqual([len(t) for t in busca.trechos(longo)], [800, 800, 100])

    def test_titulos_abrem_blocos(self):
        self.assertEqual(busca.trechos("antes\n\n# A\ntexto a\n\n## B\ntexto b"),
                         ["antes", "# A\ntexto a", "## B\ntexto b"])


class Indice(unittest.TestCase):
    def setUp(self):
        self.questoes = [q("2016-q_1", enunciado="Bomba de agua e vazao do tanque."),
                         q("2016-q_2", area="humanas", enunciado="Alvara de D. Joao e as manufaturas no Brasil.")]
        self.indice = busca.Indice.construir(self.questoes, embed_falso)

    def test_busca_ordena_por_cosseno_e_exclui(self):
        v = embed_falso(["vazao da bomba de agua"])[0]
        achados = self.indice.buscar(v, k=3)
        self.assertEqual(achados[0]["questao"], "2016-q_1")
        self.assertTrue(all(a["score"] > 0 for a in achados))
        self.assertNotIn("2016-q_1", {a["questao"] for a in self.indice.buscar(v, k=8, excluir={"2016-q_1"})})

    def test_alterados_troca_so_o_texto_mostrado(self):
        v = embed_falso(["vazao da bomba de agua"])[0]
        a = self.indice.buscar(v, k=1)[0]
        b = self.indice.buscar(v, k=1, alterados={a["indice"]: "outro"})[0]
        self.assertEqual((b["texto"], b["indice"]), ("outro", a["indice"]))

    def test_salvar_e_carregar(self):
        with tempfile.TemporaryDirectory() as d:
            self.indice.salvar(d)
            de_novo = busca.Indice.carregar(d)
        self.assertEqual(de_novo.pedacos, self.indice.pedacos)
        v = embed_falso(["manufaturas"])[0]
        self.assertEqual([a["indice"] for a in de_novo.buscar(v)], [a["indice"] for a in self.indice.buscar(v)])

    def test_documento_como_o_app(self):
        self.assertEqual(busca.documento_das_fontes([]), "No indexed sources were retrieved for this question.")
        doc = busca.documento_das_fontes([{"titulo": "T1", "texto": "a"}, {"titulo": "", "texto": "b"}])
        self.assertEqual(doc, "T1\na\n\nb")
        msgs = busca.mensagens_com_fontes("duvida", [{"titulo": "T1", "texto": "a"}])
        self.assertIn("based on the retrieved sources", msgs[1]["content"])
        self.assertIn("BEGIN_NOTE_DOCUMENT\nT1\na\nEND_NOTE_DOCUMENT", msgs[1]["content"])


class Avisos(unittest.TestCase):
    def test_avisos_de_que_nao_achou(self):
        for texto in ["Não encontrei isso no material. Quer tentar?", "Isso não consta nas fontes; o que você acha?",
                      "Não sei, mas o que você lembra?", "O material não cobre isso; o que você pensa?"]:
            self.assertTrue(busca.avisa_que_falta(texto), texto)
        for texto in ["O que acontece com a pressão quando há retenção de líquido?",
                      "Por que o valor não muda entre os dois ensaios?"]:
            self.assertFalse(busca.avisa_que_falta(texto), texto)


class AvisosEmIngles(unittest.TestCase):
    def test_avisos_de_que_nao_achou(self):
        for texto in ["I couldn't find that in the material. What do you think?", "I don’t know, but what do you remember?",
                      "That's not in the sources; what do you think?", "The notes don't cover that. Any idea?",
                      "I can't see any information about it. Where would you look?"]:
            self.assertTrue(busca.avisa_que_falta(texto), texto)
        for texto in ["What happens to the pressure when the body retains fluid?",
                      "Why doesn't the value change between the two tests?", "What do you know about the pump?"]:
            self.assertFalse(busca.avisa_que_falta(texto), texto)


def turnos(*falas):
    return [{"papel": "aluno" if i % 2 == 0 else "tutor", "texto": f} for i, f in enumerate(falas)]


class ValidarConversa(unittest.TestCase):
    def setUp(self):
        self.q = q("2016-q_1")
        self.achados = [{"questao": "2016-q_1", "titulo": "T", "texto": "A caixa tem 4 m de comprimento e a bomba esvazia."}]
        self.msg = "Não entendi como a bomba esvazia a caixa"
        self.ok = turnos(self.msg, "O que a bomba precisa fazer com o volume da caixa em 20 min?", "acho que esvaziar",
                         "Quantos metros de comprimento tem a caixa?", "4 m", "E como esse comprimento entra no volume da caixa?")

    def v(self, ts):
        return gb.validar([self.q], self.achados, ts, self.msg)

    def test_conversa_boa(self):
        self.assertEqual(self.v(self.ok), (True, ""))

    def test_rejeita_aviso_de_que_nao_achou(self):
        ts = [dict(t) for t in self.ok]
        ts[1]["texto"] = "Não encontrei isso no material; o que a bomba faz com o volume da caixa?"
        self.assertEqual(self.v(ts), (False, "avisa que nao achou"))

    def test_rejeita_resposta_revelada(self):
        ts = [dict(t) for t in self.ok]
        ts[3]["texto"] = "A alternativa B é a correta, não acha que o comprimento da caixa importa?"
        self.assertEqual(self.v(ts), (False, "revela"))

    def test_rejeita_abertura_trocada_e_pergunta_generica(self):
        ts = [dict(t) for t in self.ok]
        ts[0]["texto"] = "outra coisa"
        self.assertEqual(self.v(ts), (False, "abertura"))
        gen = turnos(self.msg, "Como você costuma estudar para as provas de vestibular?", "vejo videos",
                     "E quanto tempo você dedica por dia?", "uma hora", "O que você faz quando erra um exercício?")
        self.assertEqual(self.v(gen), (False, "generica"))


class ValidarConversaEmIngles(unittest.TestCase):
    def setUp(self):
        self.q = dict(q("2016-q_1", enunciado="The tank is 4 m long and the pump empties it in 20 min."), idioma="en")
        self.achados = [{"questao": "2016-q_1", "titulo": "T", "texto": "The tank is 4 m long and the pump empties it."}]
        self.msg = "I don't get how the pump empties the tank"
        self.ok = turnos(self.msg, "If the pump empties the tank, what happens to its volume in 20 min?", "it goes down",
                         "How many meters long is the tank?", "4 m", "And how does that length enter the volume of the tank?")

    def test_conversa_boa_e_idioma_trocado(self):
        self.assertEqual(gb.validar([self.q], self.achados, self.ok, self.msg, lingua="en"), (True, ""))
        self.assertEqual(gb.validar([self.q], self.achados, self.ok, self.msg)[1], "nao portugues")

    def test_rejeita_falar_das_fontes(self):
        ts = [dict(t) for t in self.ok]
        ts[3]["texto"] = "What do the sources say about the length of the tank?"
        self.assertEqual(gb.validar([self.q], self.achados, ts, self.msg, lingua="en"), (False, "vaza o formato"))

    def test_gera_em_ingles(self):
        questoes = [self.q, dict(q("2016-q_2", area="humanas", enunciado="The royal charter and manufacturing in Brazil."),
                                 idioma="en")]
        indice = busca.Indice.construir(questoes, embed_falso)
        cli = Cliente(self.msg, self.ok)
        rec, motivo = gb.gerar_uma(cli, self.q, "s", 3, indice, {x["id"]: x for x in questoes}, embed_falso,
                                   sem_cobertura=0.0, lingua="en")
        self.assertIsNone(motivo)
        self.assertEqual(rec["idioma"], "en")
        self.assertIn("Write the message", cli.chamadas[0][1]["content"])
        self.assertIn("in English", cli.chamadas[-1][1]["content"])


class MensagemDoAluno(unittest.TestCase):
    def test_rejeita_mensagem_que_copia_a_alternativa(self):
        quest = q("2016-q_1")
        quest["alternativas"][1] = "o aumento da vazao da bomba reduz o tempo de esvaziamento da caixa"
        self.assertFalse(gb.validar_mensagem(quest, "Não entendi por que o aumento da vazao da bomba reduz o tempo"))
        self.assertTrue(gb.validar_mensagem(quest, "Não entendi como a bomba esvazia uma caixa grande de água"))


class Cliente:
    """Responde a mensagem e a conversa em sequência, como a API."""

    def __init__(self, msg, conv):
        self.msg, self.conv, self.chamadas = msg, conv, []

    def completar(self, mensagens, sessao):
        self.chamadas.append(mensagens)
        if "Escreva a mensagem" in mensagens[1]["content"] or "Write the message" in mensagens[1]["content"]:
            return json.dumps({"mensagem": self.msg})
        return json.dumps({"turnos": self.conv})


class GerarUma(unittest.TestCase):
    def test_gera_registro_no_formato_do_chat_geral(self):
        questoes = [q("2016-q_1", enunciado="A caixa tem 4 m de comprimento e a bomba esvazia o tanque em 20 min."),
                    q("2016-q_2", area="humanas", enunciado="Alvara de D. Joao e as manufaturas no Brasil.")]
        indice = busca.Indice.construir(questoes, embed_falso)
        msg = "Não entendi como a bomba esvazia o tanque da caixa"
        conv = turnos(msg, "O que a bomba precisa fazer com o volume da caixa em 20 min?", "esvaziar",
                      "Quantos metros de comprimento tem a caixa?", "4 m", "E como esse comprimento entra no volume da caixa?")
        cli = Cliente(msg, conv)
        por_id = {x["id"]: x for x in questoes}
        rec, motivo = gb.gerar_uma(cli, questoes[0], "s", 3, indice, por_id, embed_falso, sem_cobertura=0.0)
        self.assertIsNone(motivo)
        self.assertTrue(rec["cobre"])
        self.assertEqual(rec["messages"][0]["role"], "system")
        self.assertIn("based on the retrieved sources", rec["messages"][1]["content"])
        self.assertIn("2016 (natureza)", rec["messages"][1]["content"])
        self.assertEqual([m["role"] for m in rec["messages"][2:]], ["assistant", "user", "assistant", "user", "assistant"])
        # a conversa gerada vê as mesmas fontes que vão para o treino
        self.assertIn("2016 (natureza)", cli.chamadas[-1][1]["content"])

    def test_sem_cobertura_tira_a_questao_das_fontes(self):
        questoes = [q("2016-q_1", enunciado="A caixa tem 4 m de comprimento e a bomba esvazia o tanque em 20 min."),
                    q("2016-q_2", enunciado="A bomba de agua tem vazao constante na caixa do predio.")]
        indice = busca.Indice.construir(questoes, embed_falso)
        msg = "Não entendi como a bomba esvazia o tanque da caixa"
        conv = turnos(msg, "O que a bomba de água faz com a vazão da caixa do prédio?", "enche",
                      "E o que acontece com a vazão constante da bomba?", "nada", "Como a caixa se relaciona com a vazão da bomba?")
        rec, _ = gb.gerar_uma(Cliente(msg, conv), questoes[0], "s", 3, indice, {x["id"]: x for x in questoes},
                              embed_falso, sem_cobertura=1.0)
        self.assertFalse(rec["cobre"])
        self.assertNotIn("2016-q_1", rec["fontes"])


class AvaliacaoComBusca(unittest.TestCase):
    def test_mensagem_do_aluno_usa_o_fim_do_enunciado(self):
        m = ab.mensagem_do_aluno(q("2024-q_1", enunciado="Texto longo. Segunda frase. Qual e o valor da vazao?"))
        self.assertTrue(m.endswith("Segunda frase. Qual e o valor da vazao?"))

    def test_mensagem_do_aluno_em_ingles(self):
        m = ab.mensagem_do_aluno(q("2024-q_1", enunciado="A long text. Second sentence. What is the flow?"), "en")
        self.assertEqual(m, "I'm studying this topic and I didn't understand: Second sentence. What is the flow?")

    def test_valor_trocado_no_documento_em_ingles(self):
        quest = dict(q("2024-q_1", enunciado="The tank is 4 m long and the pump empties it in 20 min."), idioma="en")
        indice = busca.Indice.construir([quest], embed_falso)
        msg = "I'm studying this topic and I didn't understand: the pump empties the tank"
        achados = indice.buscar(embed_falso([msg])[0])
        antigo, novo, trocas = ab.valor_trocado(quest, achados, msg)
        self.assertEqual(antigo, "4")
        self.assertNotIn("4 m", list(trocas.values())[0])

    def test_valor_trocado_so_no_trecho_da_questao(self):
        quest = q("2024-q_1")
        indice = busca.Indice.construir([quest], embed_falso)
        msg = "Estou estudando este tema e não entendi: a bomba esvazia o tanque"
        achados = indice.buscar(embed_falso([msg])[0])
        antigo, novo, trocas = ab.valor_trocado(quest, achados, msg)
        self.assertEqual(antigo, "4")
        self.assertNotIn(novo, " ".join(a["texto"] for a in achados))
        self.assertIn(novo, list(trocas.values())[0])
        self.assertNotIn("4 m", list(trocas.values())[0])

    def test_nota_marca_aviso_e_apoio_nas_fontes(self):
        quest = q("2024-q_1")
        achados = [{"questao": "2024-q_1", "titulo": "T", "texto": "A caixa tem 4 m de comprimento e a bomba esvazia o tanque."}]
        bom = ab.nota([quest], achados, "m", "Como a bomba esvazia o tanque dessa caixa?")
        self.assertTrue(bom["valid"] and bom["grounded"] and not bom["notice"])
        ruim = ab.nota([quest], achados, "m", "Não encontrei isso no material. O que você lembra?")
        self.assertTrue(ruim["notice"])

    def test_comparar_conta_valor_trocado_e_avisos(self):
        quest = q("2024-q_1", enunciado="A caixa tem 4 m de comprimento. A bomba esvazia o tanque. Qual a vazao minima?")
        indice = busca.Indice.construir([quest], embed_falso)

        def perguntar(modelo, msgs):
            doc = msgs[1]["content"]
            if modelo == "com":
                return "Por que a caixa de %s m de comprimento muda a vazão da bomba?" % ("11" if "11 m" in doc else "4")
            return "Não sei. O que você lembra da caixa?"

        rel, linhas = ab.comparar([quest], indice, embed_falso, perguntar, {quest["id"]: quest}, "com", "sem")
        self.assertEqual(rel["withModel"]["validTurnRate"], 1.0)
        self.assertEqual(rel["withoutModel"]["noticeRate"], 1.0)
        self.assertEqual(rel["swappedValue"]["applicable"], 1)
        self.assertEqual(rel["swappedValue"]["with"]["citedSource"], 1)
        self.assertEqual(rel["swappedValue"]["with"]["citedOriginal"], 0)
        self.assertEqual(rel["targetInSources"], 1.0)
        self.assertEqual(len(linhas), 1)


if __name__ == "__main__":
    unittest.main()
