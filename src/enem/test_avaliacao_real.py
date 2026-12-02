import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import avaliacao_real as ar
import atributos_lexicais
import exportar
import juiz
import test_geracao as tg  # o completador de mentira e a questão-base do gerador
import test_juiz as tj  # o juiz de mentira


def cand(base="b1", rodada=1, indice=0, ordem=0, rejeitada="", area="humanas"):
    return {"itemId": ar.id_da_candidata(base, rodada, indice), "baseId": base, "area": area, "split": "test",
            "rodada": rodada, "index": indice, "ordem": ordem, "question": "Pergunta?", "derivedKey": "B", "answer": "b",
            "alternatives": ["a", "b", "c", "d", "e"], "codeRejected": rejeitada, "model": "m"}


def pontos(*pares):
    return [{"itemId": i, "baseId": "x", "pInvalid": p} for i, p in pares]


def base_de(valores):
    """Uma base com candidatas dadas como (válida, P); devolve a lista como juntar() a monta."""
    return [{"valida": v, "p": p, "codigo": False, "area": "humanas", "itemId": f"i{k}"} for k, (v, p) in enumerate(valores)]


class Candidatas(unittest.TestCase):
    def geracao(self, rodada, aprovados, barrados, valido=True):
        item = lambda i, motivo=None: dict({"index": i, "question": f"p{rodada}{i}", "alternatives": list("abcde"), "key": "B",
                                            "answer": "b"}, **({"reason": motivo} if motivo else {}))
        return {"baseId": "b1", "area": "humanas", "split": "test", "model": "m", "rodada": rodada, "formatValid": valido,
                "pairs": [item(i) for i in aprovados], "rejected": [item(i, "alternative copies the support text") for i in barrados]}

    def test_cinco_primeiras_em_ordem_de_geracao_com_as_barradas_marcadas(self):
        # rodada 1: itens 0 e 2 aprovados, 1 barrado; rodada 2: 0 barrado, 1 e 2 aprovados
        cs = ar.candidatas_da_base([self.geracao(2, [1, 2], [0]), self.geracao(1, [0, 2], [1])])
        self.assertEqual([(c["rodada"], c["index"]) for c in cs], [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1)])
        self.assertEqual([bool(c["codeRejected"]) for c in cs], [False, True, False, True, False])
        self.assertEqual([c["ordem"] for c in cs], [0, 1, 2, 3, 4])
        self.assertEqual(len({c["itemId"] for c in cs}), 5)

    def test_rodada_que_falhou_deixa_a_base_com_menos_candidatas(self):
        cs = ar.candidatas_da_base([self.geracao(1, [], [], valido=False), self.geracao(2, [0, 1, 2], [])])
        self.assertEqual([(c["rodada"], c["index"]) for c in cs], [(2, 0), (2, 1), (2, 2)])

    def test_montar_candidatas_agrupa_por_base(self):
        g2 = dict(self.geracao(1, [0], []), baseId="b0")
        cs = ar.montar_candidatas([self.geracao(1, [0, 1, 2], []), g2])
        self.assertEqual([c["baseId"] for c in cs], ["b0", "b1", "b1", "b1"])

    def test_o_gerador_indexado_marca_a_posicao_de_cada_item(self):
        g = ar.GeradorIndexado(tg.Falso()).gerar(tg.BASE, "test", "m#r1")
        itens = g["pairs"] + g["rejected"]
        self.assertEqual(sorted(i["index"] for i in itens), [0, 1, 2])
        cs = ar.candidatas_da_base([dict(g, rodada=1)])
        self.assertEqual([c["index"] for c in cs], [0, 1, 2])


class Medidas(unittest.TestCase):
    def test_escolhe_o_menor_p_e_empate_fica_com_a_primeira(self):
        c = base_de([(False, 0.9), (True, 0.2), (False, 0.2)])
        self.assertEqual(ar.escolher(c), 1)
        self.assertAlmostEqual(ar.efeito_da_base(c), 1 - 1 / 3)

    def test_efeito_e_zero_quando_todas_tem_a_mesma_validade_e_negativo_se_o_filtro_erra(self):
        self.assertEqual(ar.efeito_da_base(base_de([(True, 0.1), (True, 0.9)])), 0.0)
        self.assertEqual(ar.efeito_da_base(base_de([(False, 0.1), (False, 0.9)])), 0.0)
        self.assertAlmostEqual(ar.efeito_da_base(base_de([(False, 0.1), (True, 0.9)])), 0 - 0.5)

    def test_auc_de_pares_conta_so_pares_de_validade_diferente_e_empate_vale_meio(self):
        c = base_de([(True, 0.1), (False, 0.9), (True, 0.5), (False, 0.5)])
        # pares válida x inválida: (0.1,0.9) acerta; (0.1,0.5) acerta; (0.5,0.9) acerta; (0.5,0.5) empata
        self.assertEqual(ar.pares_da_base(c), (4, 3.5))
        self.assertEqual(ar.pares_da_base(base_de([(True, 0.1), (True, 0.2)])), (0, 0.0))

    def test_subamostra_e_fixa_pela_semente_e_pelo_id_da_base(self):
        c = base_de([(True, k / 10) for k in range(5)])
        a, b = ar.subamostra(c, 3, "b1"), ar.subamostra(c, 3, "b1")
        self.assertEqual([x["itemId"] for x in a], [x["itemId"] for x in b])
        self.assertEqual(len(a), 3)
        self.assertEqual(ar.subamostra(c[:2], 3, "b1"), c[:2])

    def agregado(self):
        por_base = {
            "b1": base_de([(True, 0.1), (False, 0.8), (False, 0.7), (True, 0.4), (False, 0.9)]),  # escolhe a válida
            "b2": base_de([(False, 0.1), (True, 0.6), (True, 0.7), (True, 0.5), (False, 0.9)]),  # escolhe a inválida
            "b3": base_de([(True, 0.5)]),  # uma só candidata: fora
        }
        return ar.medidas(por_base, limiar=0.3)

    def test_medidas_por_base_e_agregado(self):
        linhas = self.agregado()
        self.assertEqual([l["baseId"] for l in linhas], ["b1", "b2"])
        a = ar.agregar(linhas)
        self.assertEqual(a["bases"], 2)
        self.assertAlmostEqual(a["efeitoPrincipal"], ((1 - 0.4) + (0 - 0.6)) / 2)
        self.assertEqual(a["basesServidas"], 1.0)  # as duas escolhidas têm P 0.1, abaixo de 0.3
        self.assertEqual(a["validaQuandoServida"], 0.5)
        self.assertEqual(a["basesComTres"], 2)

    def test_bootstrap_e_reprodutivel_e_o_intervalo_cobre_a_media(self):
        linhas = ar.medidas({f"b{k}": base_de([(k % 3 != 0, 0.2), (True, 0.5), (False, 0.7)]) for k in range(30)}, 0.3)
        a = ar.bootstrap(linhas, 200, 7)
        self.assertEqual(a, ar.bootstrap(linhas, 200, 7))
        media = ar.agregar(linhas)["efeitoPrincipal"]
        lo, hi = a["efeitoPrincipal"]
        self.assertLessEqual(lo, media)
        self.assertGreaterEqual(hi, media)

    def test_kappa_e_concordancia(self):
        self.assertAlmostEqual(ar.kappa([True, False, True, False], [True, False, True, False]), 1.0)
        self.assertIsNone(ar.kappa([True, True], [True, True]))
        r = ar.concordancia({"a": True, "b": False, "c": True}, {"a": True, "b": True, "x": False})
        self.assertEqual((r["itens"], r["concordancia"]), (2, 0.5))


class Uso(unittest.TestCase):
    def resposta(self, dados):
        resp = mock.MagicMock()
        resp.read.return_value = json.dumps(dados).encode()
        resp.__enter__.return_value = resp
        return resp

    def test_registra_tokens_e_custo_e_pede_o_uso_so_a_openrouter(self):
        dados = {"choices": [{"message": {"content": '{"x": 1}'}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0012}}
        for url, pede in ((ar.openrouter.URL, True), (ar.openrouter.URL_OPENCODE, False)):
            registro = []
            c = ar.ClienteComUso("m", "chave-secreta", url=url, registro=registro, papel="gerador")
            with mock.patch("urllib.request.urlopen", return_value=self.resposta(dados)) as u:
                texto = c._enviar(json.dumps({"model": "m"}).encode())
            self.assertEqual(texto, '{"x": 1}')
            self.assertEqual(("usage" in json.loads(u.call_args[0][0].data)), pede)
            self.assertEqual(registro, [{"papel": "gerador", "modelo": "m", "tokensEntrada": 10, "tokensSaida": 5, "custo": 0.0012, "erro": False}])
            self.assertNotIn("chave-secreta", json.dumps(registro))

    def test_resumo_soma_por_papel_e_conta_chamadas_sem_custo(self):
        r = ar.resumo_de_uso([{"papel": "juiz", "tokensEntrada": 5, "tokensSaida": 2, "custo": None, "erro": False},
                              {"papel": "juiz", "tokensEntrada": 1, "tokensSaida": 1, "custo": None, "erro": True},
                              {"papel": "gerador", "tokensEntrada": 9, "tokensSaida": 3, "custo": 0.5, "erro": False}])
        self.assertEqual((r["juiz"]["chamadas"], r["juiz"]["tokensEntrada"], r["juiz"]["erros"], r["juiz"]["chamadasSemCusto"]), (2, 6, 1, 2))
        self.assertEqual(r["gerador"]["custoUsd"], 0.5)


class Juiz(unittest.TestCase):
    def test_julga_so_o_que_falta_e_retoma_depois_de_erro(self):
        base = {"split": "test", "question": tg.BASE}
        cs = [dict(cand("b1", 1, k, k), baseId=tg.BASE["id"], alternatives=["x1", "x2", "x3", "x4", "x5"], derivedKey="B") for k in range(3)]
        falso = tj.Falso(tj.veredito("B"))
        with tempfile.TemporaryDirectory() as d:
            arq = Path(d, "j.jsonl")
            self.assertEqual(ar.julgar_lote(falso, "juiz-x", cs, [base], arq, trabalhadores=1), 3)
            self.assertEqual(ar.julgar_lote(falso, "juiz-x", cs, [base], arq, trabalhadores=1), 0)  # retoma sem refazer
            linhas = ar.ler_jsonl(arq)
            self.assertEqual(len(linhas), 3)
            self.assertTrue(all(l["judge"] == "juiz-x" for l in linhas))
            v = ar.vereditos(arq, "juiz-x")
            self.assertEqual(set(v), {c["itemId"] for c in cs})
            # uma linha com erro é refeita na rodada seguinte e não conta como veredito
            gravar = ar.gravar_jsonl
            gravar(arq, [linhas[0], {"itemId": cs[1]["itemId"], "baseId": cs[1]["baseId"], "judge": "juiz-x", "run": 1, "erro": "x"}])
            self.assertEqual(set(ar.vereditos(arq)), {cs[0]["itemId"]})
            self.assertEqual(ar.julgar_lote(falso, "juiz-x", cs, [base], arq, trabalhadores=1), 2)


class Pontuacao(unittest.TestCase):
    def classificador(self):
        n = len(exportar.FEATURE_NAMES) + len(atributos_lexicais.NOMES)
        return {"family": "logistic_regression", "featureNames": [*exportar.FEATURE_NAMES, *atributos_lexicais.NOMES],
                "logistic": {"scaler": {"mean": [0.0] * n, "scale": [1.0] * n}, "weights": [0.0] * n, "bias": 0.0}}

    def test_pontua_com_os_42_atributos_e_recusa_modelo_com_outros_atributos(self):
        embutir = lambda textos: [__import__("numpy").ones(3, dtype="float32") * (1 + len(t) % 3) for t in textos]
        cs = [dict(cand("x", 1, k, k), baseId=tg.BASE["id"], alternatives=["Um dos efeitos.", "Outro efeito.", "Terceiro efeito.", "Quarto efeito.", "Quinto efeito."],
                   question="O texto sugere que:", area="humanas") for k in range(2)]
        saida = ar.pontuar(cs, [{"split": "test", "question": tg.BASE}], self.classificador(), embutir)
        self.assertEqual([s["itemId"] for s in saida], [c["itemId"] for c in cs])
        self.assertTrue(all(abs(s["pInvalid"] - 0.5) < 1e-9 for s in saida))  # pesos zero: sigmoide(0)
        ruim = dict(self.classificador(), featureNames=["a", "b"])
        with self.assertRaises(ValueError):
            ar.pontuar(cs, [{"split": "test", "question": tg.BASE}], ruim, embutir)

    def test_candidata_sem_cinco_alternativas_recebe_p_igual_a_um_e_marca(self):
        embutir = lambda textos: [__import__("numpy").ones(3, dtype="float32") for _ in textos]
        ruim = dict(cand("x", 1, 0, 0, rejeitada="got 1 alternatives, want 5"), baseId=tg.BASE["id"], alternatives=["so uma"])
        boa = dict(cand("x", 1, 1, 1), baseId=tg.BASE["id"], alternatives=["Um dos efeitos.", "Outro efeito.", "Terceiro efeito.", "Quarto efeito.", "Quinto efeito."],
                   question="O texto sugere que:")
        saida = {s["itemId"]: s for s in ar.pontuar([ruim, boa], [{"split": "test", "question": tg.BASE}], self.classificador(), embutir)}
        self.assertEqual((saida[ruim["itemId"]]["pInvalid"], saida[ruim["itemId"]]["semAtributos"]), (1.0, True))
        self.assertNotIn("semAtributos", saida[boa["itemId"]])
        self.assertFalse(ar.pode_pontuar(ruim))
        self.assertTrue(ar.pode_pontuar(boa))

    def test_o_vetor_tem_os_42_atributos(self):
        c = dict(cand("x"), alternatives=["Um dos efeitos.", "Outro efeito.", "Terceiro efeito.", "Quarto efeito.", "Quinto efeito."],
                 question="O texto sugere que:")
        x = ar.vetor_de_atributos(c, {"question": tg.BASE}, [0.0] * len(exportar.FEATURE_NAMES))
        self.assertEqual(len(x), len(exportar.FEATURE_NAMES) + len(atributos_lexicais.NOMES))


class Avaliar(unittest.TestCase):
    def pasta(self, d):
        d = Path(d)
        cs, js, ps = [], [], []
        for b in range(6):
            for k in range(5):
                c = cand(f"b{b}", 1 + k // 3, k % 3, k, rejeitada="x" if k == 4 else "")
                cs.append(c)
                valida = (k % 2 == 0) if b % 2 == 0 else (k != 1)  # fixo, só para ter variação
                js.append({"itemId": c["itemId"], "baseId": c["baseId"], "judge": "j", "run": 1, "criterios": {x: valida for x in juiz.CRITERIOS},
                           "concordaComComando": True, "mantemAArea": True, "copiaTexto": False, "qualidade": 3 if valida else 1})
                ps.append({"itemId": c["itemId"], "baseId": c["baseId"], "pInvalid": 0.1 if valida else 0.8})
        ar.gravar_jsonl(d / "candidates.jsonl", cs)
        ar.gravar_jsonl(d / "judgements.jsonl", js)
        ar.gravar_jsonl(d / "scores.jsonl", ps)
        return cs

    def test_avaliar_de_ponta_a_ponta_com_o_filtro_perfeito(self):
        with tempfile.TemporaryDirectory() as d:
            self.pasta(d)
            r = ar.avaliar(d)
            self.assertEqual(r["basesNaMedidaPrincipal"], 6)
            self.assertGreater(r["medidas"]["efeitoPrincipal"], 0)  # P baixa só nas válidas: escolhe sempre uma válida
            self.assertEqual(r["medidas"]["aucDePares"], 1.0)
            self.assertEqual(r["medidas"]["validaEscolhida"], 1.0)
            self.assertTrue(r["provisorio"])
            self.assertEqual(r["limiar"], ar.LIMIAR)
            self.assertEqual(r["contagens"]["candidatas"], 30)
            self.assertEqual(r["contagens"]["barradasPeloCodigo"], 6)
            self.assertIn("criterioDeSucesso", r)
            texto = ar.resumo_em_texto(r)
            self.assertIn("provisória", texto)
            self.assertNotIn("chave", texto.lower())

    def test_base_sem_duas_candidatas_julgadas_fica_fora_e_e_listada(self):
        with tempfile.TemporaryDirectory() as d:
            cs = self.pasta(d)
            so_uma = [c for c in cs if c["baseId"] == "b0"][1:]
            js = [l for l in ar.ler_jsonl(Path(d, "judgements.jsonl")) if l["itemId"] not in {c["itemId"] for c in so_uma}]
            ar.gravar_jsonl(Path(d, "judgements.jsonl"), js)
            r = ar.avaliar(d)
            self.assertEqual(r["basesNaMedidaPrincipal"], 5)
            self.assertEqual(r["basesSemDuasCandidatasJulgadas"], ["b0"])

    def test_checagens_entram_no_resultado(self):
        with tempfile.TemporaryDirectory() as d:
            self.pasta(d)
            js = ar.ler_jsonl(Path(d, "judgements.jsonl"))
            ar.gravar_jsonl(Path(d, "judgements-repetido.jsonl"), js[:10])
            ar.gravar_jsonl(Path(d, "judgements-juiz2.jsonl"), [dict(l, judge="j2") for l in js[:8]])
            c = ar.avaliar(d)["checagensDoJuiz"]
            self.assertEqual((c["juizPrincipalDeNovo"]["itens"], c["juizPrincipalDeNovo"]["concordancia"]), (10, 1.0))
            self.assertEqual(c["segundoJuiz"]["itens"], 8)

    def test_segundo_juiz_deepseek_entra_com_campos_e_o_glm_fica_como_substituido(self):
        with tempfile.TemporaryDirectory() as d:
            self.pasta(d)
            js = ar.ler_jsonl(Path(d, "judgements.jsonl"))
            ar.gravar_jsonl(Path(d, "judgements-juiz2.jsonl"), [dict(l, judge="glm") for l in js[:8]])
            ar.gravar_jsonl(Path(d, "judgements-deepseek.jsonl"), [dict(l, judge="deepseek-v4.1-flash") for l in js[:10]])
            r = ar.avaliar(d)
            c = r["checagensDoJuiz"]
            self.assertEqual((c["segundoJuizDeepSeek"]["itens"], c["segundoJuizDeepSeek"]["concordancia"]), (10, 1.0))
            self.assertEqual(c["segundoJuizDeepSeek"]["modelo"], "deepseek-v4.1-flash")
            self.assertIn("consistente_gabarito", c["segundoJuizDeepSeek"]["campos"])
            self.assertEqual(c["segundoJuiz"]["itens"], 8)  # o glm continua registrado
            self.assertIn("substituído", ar.resumo_em_texto(r))

    def test_sorteio_das_checagens_e_fixo(self):
        cs = [cand("b", 1, k, k) for k in range(5)] + [cand("c", 1, k, k) for k in range(5)]
        a = ar.sorteio_para_checagem(cs, 4, "segundo-juiz")
        self.assertEqual(a, ar.sorteio_para_checagem(cs, 4, "segundo-juiz"))
        self.assertEqual(len(set(a)), 4)
        self.assertNotEqual(a, ar.sorteio_para_checagem(cs, 4, "repetido"))


class JuizContraLotes(unittest.TestCase):
    def linha(self, item_id, valida=True, **kw):
        base = {"itemId": item_id, "baseId": "b", "judge": "j", "run": 1,
                "criterios": {c: valida for c in juiz.CRITERIOS}, "concordaComComando": True, "mantemAArea": True,
                "copiaTexto": False, "qualidade": 3 if valida else 1}
        base.update(kw)
        return base

    def pasta(self, d, nome, n_validos, n_invalidos):
        p = Path(d, nome)
        itens, julg = [], []
        for k in range(n_validos + n_invalidos):
            i = f"{nome}-{k}"
            itens.append(dict(cand("b", 1, k % 3, k), itemId=i, baseId="b"))
            julg.append(self.linha(i, k < n_validos))
        ar.gravar_jsonl(p / "labelled-silver.jsonl", itens)
        ar.gravar_jsonl(p / "judgements.jsonl", julg)
        return p

    def test_amostra_e_fixa_e_mistura_validos_e_invalidos_dos_dois_lotes(self):
        with tempfile.TemporaryDirectory() as d:
            lotes = [self.pasta(d, "a", 20, 20), self.pasta(d, "b", 3, 40)]
            a1, a2 = ar.amostra_dos_lotes(lotes, 30), ar.amostra_dos_lotes(lotes, 30)
            self.assertEqual([x["item"]["itemId"] for x in a1], [x["item"]["itemId"] for x in a2])
            self.assertEqual(len(a1), 30)
            self.assertEqual({x["lote"] for x in a1}, {"a", "b"})
            validos = lambda lote: sum(bool(juiz.aprovado(x["antigo"], "completa")) for x in a1 if x["lote"] == lote)
            self.assertEqual(validos("a"), 7)  # metade de 15, arredondada para baixo
            self.assertEqual(validos("b"), 3)  # só há 3 válidos nesse lote: a amostra não inventa

    def test_concordancia_na_regra_completa_e_por_campo(self):
        pares = [{"antigo": self.linha("1"), "novo": self.linha("1")},
                 {"antigo": self.linha("2"), "novo": self.linha("2", concordaComComando=False)},
                 {"antigo": self.linha("3", False), "novo": self.linha("3", False)},
                 {"antigo": self.linha("4"), "novo": {"itemId": "4", "erro": "x"}}]
        r = ar.comparar_juizes(pares)
        self.assertEqual(r["itens"], 3)  # o item com erro no juiz novo fica de fora
        self.assertAlmostEqual(r["regraCompleta"]["concordancia"], 2 / 3)
        self.assertTrue(r["abaixoDe90PorCentoNaRegraCompleta"])
        self.assertAlmostEqual(r["campos"]["concorda_com_comando"]["concordancia"], 2 / 3)
        self.assertEqual(r["campos"]["copia_texto"]["concordancia"], 1.0)
        self.assertEqual(set(r["campos"]), set(ar.CAMPOS_DO_JUIZ_COMPARADOS))
        self.assertEqual(ar.comparar_juizes([{"antigo": self.linha("1"), "novo": None}]), {"itens": 0})


class Protocolo(unittest.TestCase):
    def test_constantes_fixadas_na_issue(self):
        self.assertEqual((ar.N_CANDIDATAS, ar.RODADAS, ar.REPLICAS, ar.SEMENTE), (5, 2, 1000, 20261202))
        self.assertEqual(ar.LIMIAR, 0.17731965861512142)
        self.assertEqual(ar.REGRA, "completa")
        self.assertEqual(ar.MODELO_GERADOR, "qwen/qwen3-14b")

    def test_bases_de_2024_sao_so_as_de_texto_com_cinco_alternativas(self):
        bases = ar.bases_de_2024()
        self.assertGreater(len(bases), 100)
        self.assertTrue(all(b["question"]["year"] == 2024 and len(b["question"]["alternatives"]) == 5 for b in bases))
        ids = [b["question"]["id"] for b in bases]
        self.assertEqual(ids, sorted(ids))


if __name__ == "__main__":
    unittest.main()
