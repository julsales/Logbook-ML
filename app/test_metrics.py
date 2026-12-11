"""Testes do leitor de relatórios. Rode com: python3 -m unittest -v (dentro de dashboard/)."""

import json
import tempfile
import unittest
from pathlib import Path

import metrics


def write(root: Path, name: str, value) -> None:
    path = root / name
    if isinstance(value, str):
        path.write_text(value, encoding="utf-8")
    else:
        path.write_text(json.dumps(value), encoding="utf-8")


def by_name(board, name):
    return next(m for m in board.metrics if m.name == name)


class Pipeline(unittest.TestCase):
    def test_passos_da_ultima_execucao_em_ordem(self):
        run = {"passos": {"dados": {"ok": True, "segundos": 0.1}, "treino": {"ok": False, "erro": "sem teste"}}}
        self.assertEqual([p["passo"] for p in metrics.pipeline_steps(run)], ["dados", "treino"])
        self.assertFalse(metrics.pipeline_steps(run)[1]["ok"])
        self.assertEqual(metrics.pipeline_steps(None), [])

    def test_passo_pulado_aparece_como_pulado_e_nao_como_falha(self):
        run = {"passos": {"publicar": {"ok": True}, "inferencia": {"ok": True, "pulado": True, "motivo": "outro modelo"},
                          "treino": {"ok": False, "erro": "sem teste"}}}
        rotulos = [metrics.step_label(p) for p in metrics.pipeline_steps(run)]
        self.assertEqual(rotulos, ["✓ ok", "– pulado: outro modelo", "✗ sem teste"])
        status = {"passos": [{"passo": "publicar", "situacao": "ok"}, {"passo": "inferencia", "situacao": "pulado"}]}
        self.assertEqual(metrics.status_progress(status), (2, 2))
        self.assertIn("pulado", metrics.STATUS_ICON)

    def test_diz_qual_versao_pontuou_as_inferencias_da_execucao(self):
        self.assertIsNone(metrics.inference_note(None))
        self.assertIsNone(metrics.inference_note({"rodada": "r1"}))
        nota = metrics.inference_note({"rodada": "r1", "inferencia": {
            "inferencias": 7, "modelSource": "registry:logbook-enem-validade/Production", "modelVersion": "3"}})
        self.assertIn("r1", nota)
        self.assertIn("v3", nota)
        self.assertIn("Production", nota)
        nota = metrics.inference_note({"rodada": "r2", "inferencia": {"pulado": True, "motivo": "esperam a promoção",
                                                                       "modelVersion": "2"}})
        self.assertIn("pulou", nota)
        self.assertIn("esperam a promoção", nota)

    def test_status_ao_vivo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(metrics.read_status(root))
            self.assertEqual(metrics.log_tail(root), "")
            write(root, "pipeline-status.json", {"situacao": "rodando", "passos": [
                {"passo": "dados", "situacao": "ok"}, {"passo": "treino", "situacao": "rodando"},
                {"passo": "publicar", "situacao": "pendente"}]})
            write(root, "pipeline-run.log", "\n".join(f"linha {i}" for i in range(100)))
            self.assertEqual(metrics.status_progress(metrics.read_status(root)), (1, 3))
            self.assertEqual(metrics.log_tail(root, 3), "linha 97\nlinha 98\nlinha 99")

    def test_best_of_n_vira_uma_linha_por_escopo(self):
        filtro = {"bestOfN": {"all": {"baseQuestions": 71, "randomPickValid": 0.726, "bestPickValid": 0.817,
                                      "bestPickGain": 0.091, "fallbackRate": 0.38, "validWithFallback": 0.944}}}
        (linha,) = metrics.best_of_n_rows(filtro)
        self.assertEqual((linha["escopo"], linha["bases"], linha["comFallback"]), ("all", 71, 0.944))
        self.assertEqual(metrics.best_of_n_rows(None), [])

    def test_o_dashboard_le_o_relatorio_da_execucao(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "pipeline-run.json", {"rodada": "r1", "passos": {}})
            self.assertTrue(metrics.has_any_report(root))
            self.assertEqual(metrics.load_reports(root)["pipeline"]["rodada"], "r1")


class EmptyRepo(unittest.TestCase):
    def test_every_metric_is_missing_without_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            board = metrics.build(Path(tmp))
        self.assertTrue(board.metrics)
        self.assertEqual({m.status for m in board.metrics}, {metrics.MISSING})
        self.assertEqual(board.errors, [])

    def test_covers_every_area_of_the_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            sections = {m.section for m in metrics.build(Path(tmp)).metrics}
        self.assertEqual(len(sections), 7)


class Reports(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_labelling_kappa_target(self):
        write(self.root, "label-agreement.json",
              {"paired": 40, "kappa": 0.55, "criteriaKappa": {"mesmo_conteudo": None}, "disagreements": ["x"], "meetsTarget": False})
        board = metrics.build(self.root)
        self.assertEqual(by_name(board, "Kappa de Cohen (questao_valida)").status, metrics.FAIL)
        self.assertEqual(by_name(board, "Kappa, mesmo_conteudo").value, "indefinido")

    def test_classifier_uses_selected_family(self):
        test = {"n": 100, "f1": 0.7, "precision": 0.6, "recall": 0.85, "prAuc": 0.75, "brier": 0.18}
        write(self.root, "validity-report.json", {
            "selected": "logistic",
            "results": [
                {"family": "prior", "baseline": True, "params": "", "cvF1Mean": 0.3, "test": {**test, "f1": 0.3}},
                {"family": "knn", "baseline": False, "params": "k=5", "cvF1Mean": 0.5, "test": {**test, "f1": 0.9},
                 "beatsBaselines": True, "meetsRecall": True},
                {"family": "logistic", "baseline": False, "params": "C=1", "cvF1Mean": 0.6, "test": test,
                 "beatsBaselines": True, "meetsRecall": True},
            ]})
        board = metrics.build(self.root)
        f1 = by_name(board, "F1 da classe inválida no teste 2024")
        self.assertEqual((f1.value, f1.status), ("0.70", metrics.OK))
        self.assertIn("logistic", f1.note)
        self.assertEqual(len(board.tables["classifier"]), 3)

    def test_valid_rate_per_model_from_labelled(self):
        rows = [{"model": "qwen3:4b", "questaoValida": True}, {"model": "qwen3:4b", "questaoValida": False},
                {"model": "qwen3:1.7b", "questaoValida": False}]
        write(self.root, "labelled.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
        board = metrics.build(self.root)
        self.assertEqual(by_name(board, "Questões válidas, qwen3:4b").value, "50.0% (1/2)")

    def test_socratic_blind_scores_are_unblinded_by_key(self):
        write(self.root, "socratic-blind.csv",
              "cenario,area,enunciado,aluno,resposta_a,resposta_b,nota_a,nota_b\n"
              "q1,natureza,x,y,a,b,5,3\nq2,natureza,x,y,a,b,2,4\nq3,natureza,x,y,a,b,,\n")
        write(self.root, "socratic-blind-key.csv", "cenario,a,b\nq1,with,without\nq2,without,with\nq3,with,without\n")
        board = metrics.build(self.root)
        score = by_name(board, "Nota pedagógica cega (1–5), com o modelo")
        self.assertEqual(score.value, "4.50")
        self.assertIn("sem o modelo: 2.50", score.note)
        self.assertIn("2 cenários", score.note)

    def test_socratic_eval_with_and_without(self):
        write(self.root, "socratic-eval.json", {
            "scenarios": 60, "mcnemarP": 0.01, "beatsBaseline": True, "real": False,
            "withModel": {"model": "m", "validTurnRate": 0.8, "leakRate": 0.05, "portugueseRate": 1.0},
            "withoutModel": {"model": "b", "validTurnRate": 0.5, "leakRate": 0.1, "portugueseRate": 0.95}})
        board = metrics.build(self.root)
        self.assertEqual(by_name(board, "Turno socrático válido, com o modelo").status, metrics.OK)
        self.assertEqual(by_name(board, "Vazamento da resposta, com o modelo").status, metrics.OK)

    def test_rag_human_metrics_missing_until_answers(self):
        write(self.root, "rag-report.json", {"enem": {"hit_at_8": 0.9, "mrr": 0.4}, "general_chat": {}, "human": {"answers": 0}})
        board = metrics.build(self.root)
        self.assertEqual(by_name(board, "Hit@8, ENEM (40 consultas)").status, metrics.OK)
        self.assertEqual(by_name(board, "MRR, ENEM (40 consultas)").status, metrics.FAIL)
        self.assertEqual(by_name(board, "Precisão das citações").status, metrics.MISSING)

    def test_rag_retrieval_report_leaves_the_answers_pending(self):
        write(self.root, "rag-report.json", {
            "corpus_kind": "real", "relevance_basis": "derived-from-source", "human": None,
            "enem": {"queries": 40, "hit_at_8": 0.9, "mrr": 0.6}, "general_chat": {"queries": 20, "hit_at_8": 0.9, "mrr": 0.6}})
        board = metrics.build(self.root)
        hit = by_name(board, "Hit@8, chat (20 perguntas)")
        self.assertEqual(hit.status, metrics.OK)
        self.assertEqual(hit.note, "corpus real · consultas geradas a partir da fonte")
        for name in ("Fidelidade das respostas (humana)", "Precisão das citações",
                     "Relevância da resposta (1–5, dois avaliadores)"):
            self.assertEqual(by_name(board, name).status, metrics.MISSING)
            self.assertEqual(by_name(board, name).note, "julgamento humano pendente")

    def test_rag_enem_only_report_leaves_the_chat_pending(self):
        write(self.root, "rag-report.json", {"general_chat": None, "human": None,
                                             "enem": {"queries": 40, "hit_at_8": 0.75, "mrr": 0.48}})
        board = metrics.build(self.root)
        self.assertEqual(by_name(board, "Hit@8, ENEM (40 consultas)").status, metrics.FAIL)
        chat = by_name(board, "Hit@8, chat (20 perguntas)")
        self.assertEqual(chat.status, metrics.MISSING)
        self.assertEqual(chat.note, "falta o corpus de notas do chat")

    def test_bench_latency(self):
        write(self.root, "bench.json", {"model": "qwen3:1.7b", "machine": {"os": "linux", "arch": "amd64", "cpus": 4, "ramGB": 8, "vramGB": 0},
                                        "derive": {"medianSeconds": 25.2, "meetsLatency": True},
                                        "tutor": {"medianSeconds": 12.0, "meetsLatency": False}})
        board = metrics.build(self.root)
        self.assertEqual(by_name(board, "Três questões derivadas (mediana)").value, "25.2 s")
        self.assertEqual(by_name(board, "Resposta do tutor (mediana)").status, metrics.FAIL)

    def test_broken_file_is_reported_not_raised(self):
        write(self.root, "bench.json", "{not json")
        board = metrics.build(self.root)
        self.assertTrue(any("bench.json" in e for e in board.errors))


class LotesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def item(self, i, area, valida, concorda=True, mantem=True, criterios=None):
        return {"itemId": f"i{i}", "baseId": f"b{i % 2}", "area": area, "questaoValida": valida, "model": "gerador",
                "labelSource": "silver", "verifier": "juiz", "judgeCommandAgrees": concorda, "judgeKeepsArea": mantem,
                "judgeCopiedText": False,
                "judgeCriteria": criterios or {c: True for c in metrics.CRITERIOS}}

    def test_resume_o_lote_por_area_e_criterio(self):
        pasta = self.root / "input" / "lote-x"
        pasta.mkdir(parents=True)
        linhas = [self.item(0, "matematica", True), self.item(1, "matematica", False, mantem=False,
                                                              criterios={**{c: True for c in metrics.CRITERIOS}, "resposta_unica": False}),
                  self.item(2, "linguagens", False, concorda=False)]
        (pasta / "labelled-silver.jsonl").write_text("\n".join(json.dumps(x) for x in linhas), encoding="utf-8")
        (lote,) = metrics.load_lotes(self.root)
        self.assertEqual((lote["itens"], lote["invalidos"], lote["bases"]), (3, 2, 2))
        self.assertEqual(lote["origem"], ["silver"])
        self.assertEqual(lote["juiz"], ["juiz"])
        mat = lote["porArea"]["matematica"]
        self.assertEqual((mat["itens"], mat["invalidos"], mat["naoMantemArea"], mat["criterios"]["resposta_unica"]), (2, 1, 1, 1))
        self.assertEqual(lote["porArea"]["linguagens"]["comandoDiscorda"], 1)
        self.assertNotIn("natureza", lote["porArea"])

    def test_regra_do_rotulo_vem_da_execucao_ou_dos_lotes(self):
        self.assertEqual(metrics.regra_do_rotulo({"regraDoRotulo": "completa"}), "completa")
        self.assertIsNone(metrics.regra_do_rotulo({"itens": 3}))  # execução de antes de a regra ser registrada
        self.assertIsNone(metrics.regra_do_rotulo({"regraDoRotulo": "inventada"}))
        self.assertEqual(metrics.regra_do_rotulo(None, [{"temJuiz": True}, {"temJuiz": True}]), "completa")
        self.assertEqual(metrics.regra_do_rotulo(None, [{"temJuiz": False}]), "questaoValida")
        self.assertEqual(metrics.regra_do_rotulo(None, [{"temJuiz": True}, {"temJuiz": False}]), "mista")
        self.assertIsNone(metrics.regra_do_rotulo(None, []))

    def test_lote_humano_nao_tem_juiz(self):
        pasta = self.root / "input" / "lote-h"
        pasta.mkdir(parents=True)
        (pasta / "labelled.jsonl").write_text(json.dumps({"itemId": "a", "baseId": "b", "area": "humanas", "questaoValida": True}),
                                              encoding="utf-8")
        (lote,) = metrics.load_lotes(self.root)
        self.assertFalse(lote["temJuiz"])
        self.assertEqual(lote["origem"], ["humano"])

    def test_soma_os_lotes_num_conjunto_so(self):
        for nome, linhas in (("lote-x", [self.item(0, "matematica", True), self.item(1, "matematica", False, concorda=False)]),
                             ("lote-y", [self.item(2, "matematica", False, mantem=False,
                                                   criterios={**{c: True for c in metrics.CRITERIOS}, "independente": False}),
                                         self.item(3, "humanas", True)])):
            pasta = self.root / "input" / nome
            pasta.mkdir(parents=True)
            (pasta / "labelled.jsonl").write_text("\n".join(json.dumps(x) for x in linhas), encoding="utf-8")
        juntos = metrics.somar_lotes(metrics.load_lotes(self.root))
        self.assertEqual((juntos["itens"], juntos["invalidos"]), (4, 2))
        self.assertEqual(list(juntos["porArea"]), ["humanas", "matematica"])
        mat = juntos["porArea"]["matematica"]
        self.assertEqual((mat["itens"], mat["invalidos"], mat["comandoDiscorda"], mat["naoMantemArea"]), (3, 2, 1, 1))
        self.assertEqual(mat["criterios"]["independente"], 1)

    def test_soma_sem_lotes(self):
        self.assertEqual(metrics.somar_lotes([]), {"itens": 0, "invalidos": 0, "porArea": {}})

    def test_lote_json_da_o_nome_legivel(self):
        pasta = self.root / "input" / "go-sem-filtro"
        pasta.mkdir(parents=True)
        (pasta / "labelled.jsonl").write_text(json.dumps(self.item(0, "humanas", True)), encoding="utf-8")
        (pasta / "lote.json").write_text(json.dumps({"nome": "Gerador Go, sem filtro", "descricao": "Sem descarte."}),
                                         encoding="utf-8")
        (lote,) = metrics.load_lotes(self.root)
        self.assertEqual((lote["nome"], lote["pasta"], lote["lote"], lote["descricao"]),
                         ("Gerador Go, sem filtro", "go-sem-filtro", "go-sem-filtro", "Sem descarte."))

    def test_sem_lote_json_o_nome_e_a_pasta(self):
        pasta = self.root / "input" / "lote-x"
        pasta.mkdir(parents=True)
        (pasta / "labelled.jsonl").write_text(json.dumps(self.item(0, "humanas", True)), encoding="utf-8")
        (lote,) = metrics.load_lotes(self.root)
        self.assertEqual((lote["nome"], lote["pasta"], lote["descricao"]), ("lote-x", "lote-x", ""))
        self.assertEqual((lote["dev"], lote["teste"]), (0, 0))

    def test_sem_pasta_input(self):
        self.assertEqual(metrics.load_lotes(self.root), [])

    def test_load_lotes_segue_entrada_do_pipeline(self):
        for sub, nome, n in (("input", "silver-a", 2), ("input-humano", "lote-py", 1)):
            pasta = self.root / sub / nome
            pasta.mkdir(parents=True)
            linhas = [self.item(i, "humanas", True) for i in range(n)]
            (pasta / "labelled.jsonl").write_text("\n".join(json.dumps(x) for x in linhas), encoding="utf-8")
        # Caminho relativo e caminho absoluto de outro host remapeiam para root/<subpasta>.
        for entrada in ("data/input-humano", "/home/dev/Logbook-ML/data/input-humano"):
            (lote,) = metrics.load_lotes(self.root, {"entrada": entrada})
            self.assertEqual((lote["lote"], lote["itens"]), ("lote-py", 1))
            _, rotulo = metrics.pasta_de_lotes(self.root, {"entrada": entrada})
            self.assertEqual(rotulo, "data/input-humano/")
        # Quando o pipeline apontou para data/input, respeita data/input.
        (lote_s,) = metrics.load_lotes(self.root, {"entrada": "data/input"})
        self.assertEqual((lote_s["lote"], lote_s["itens"]), ("silver-a", 2))
        # Sem pipeline, prefere input-humano quando existe com lotes.
        (lote_padrao,) = metrics.load_lotes(self.root)
        self.assertEqual(lote_padrao["lote"], "lote-py")

    def test_andamento_da_rotulagem(self):
        pasta = self.root / "labeling" / "lote-x"
        pasta.mkdir(parents=True)
        (pasta / "sheet-a.csv").write_text(
            "item_id,consistente_gabarito,mesmo_conteudo,independente,resposta_unica\n"
            "a,sim,sim,sim,sim\nb,sim,,sim,sim\nc,,,,\n", encoding="utf-8")
        (andamento,) = metrics.load_rotulagem(self.root)
        self.assertEqual((andamento["planilha"], andamento["itens"], andamento["preenchidos"]), ("sheet-a", 3, 1))

    def test_grade_e_comparacao(self):
        rel = {"selected": "knn", "results": [
            {"family": "majority", "baseline": True, "cvF1Mean": 0.0, "test": {"f1": 0.0}},
            {"family": "knn", "baseline": False, "params": "k=5", "cvF1Mean": 0.4, "cvF1Std": 0.1,
             "logo": {"f1": 0.38}, "test": {"f1": 0.45, "recall": 0.8},
             "grid": [{"params": "k=3", "cvF1Mean": 0.3, "cvF1Std": 0.1}, {"params": "k=5", "cvF1Mean": 0.4, "cvF1Std": 0.1}]}]}
        grade = metrics.grade_de_hiperparametros(rel)
        self.assertEqual([(g["params"], g["escolhida"]) for g in grade], [("k=3", False), ("k=5", True)])
        tabela = metrics.comparacao_de_modelos(rel)
        self.assertEqual([x["escolhido"] for x in tabela], [False, True])
        self.assertEqual((tabela[1]["logo"], tabela[1]["configuracoes"]), (0.38, 2))
        self.assertEqual(metrics.comparacao_de_modelos(None), [])


class GruposDeAtributosTest(unittest.TestCase):
    @staticmethod
    def relatorio(emb=0.63, lex=0.90, todos=0.90, lote_py=0.55):
        lote = lambda cv: {"devItems": 100, "testItems": 20, "devInvalid": 30, "testInvalid": 6, "cvRocAuc": cv, "testRocAuc": cv}
        grupo = lambda chave, cols, cv: {"key": chave, "label": chave, "columns": cols, "cvRocAuc": cv, "testRocAuc": cv,
                                         "byBatch": {"go": lote(cv), "py": lote(lote_py)}}
        return {"featureGroups": {"family": "logistic_regression", "params": "C=1", "groups": [
            grupo("embeddings", 8, emb), grupo("lexicais", 34, lex), grupo("todos", 42, todos)]}}

    def test_sem_a_comparacao_devolve_none_e_nenhuma_frase(self):
        self.assertIsNone(metrics.grupos_de_atributos(None))
        self.assertIsNone(metrics.grupos_de_atributos({"results": []}))
        self.assertEqual(metrics.leitura_dos_grupos(None), [])

    def test_agrupa_pooled_e_por_lote(self):
        c = metrics.grupos_de_atributos(self.relatorio())
        self.assertEqual([(g["chave"], g["colunas"], g["cv"]) for g in c["grupos"]],
                         [("embeddings", 8, 0.63), ("lexicais", 34, 0.9), ("todos", 42, 0.9)])
        self.assertEqual(len(c["lotes"]), 6)
        self.assertEqual({(x["itens"], x["invalidas"]) for x in c["lotes"]}, {(120, 36)})

    def test_leitura_diz_que_embedding_nao_acrescenta_e_que_o_lote_python_nao_tem_sinal(self):
        frases = " ".join(metrics.leitura_dos_grupos(metrics.grupos_de_atributos(self.relatorio())))
        self.assertIn("0,63", frases)
        self.assertIn("quase não acrescentam", frases)
        self.assertIn("Dentro do lote py, nenhum grupo mostra sinal claro", frases)
        self.assertNotIn("Dentro do lote go", frases)

    def test_leitura_quando_so_o_embedding_importa(self):
        frases = " ".join(metrics.leitura_dos_grupos(metrics.grupos_de_atributos(self.relatorio(emb=0.9, lex=0.6, todos=0.9))))
        self.assertIn("Quase todo o sinal vem dos atributos de embedding", frases)


class JuizesTest(unittest.TestCase):
    def test_tabela_de_juizes_ordena_pela_cv_e_marca_api(self):
        j = lambda nome, cv, local: {"juiz": nome, "local": local, "cvRocAuc": cv, "testRocAuc": 0.6, "testRocAucIc": [0.5, 0.7],
                                     "dev": {"aceita": 0.8, "invalidasServidas": 0.35, "invalidasSemFiltro": 0.4,
                                             "invalidasEntreRejeitadas": 0.6}, "teste": {"aceita": 0.9}}
        linhas = metrics.tabela_de_juizes({"juizes": [j("llama-3.1-8b", 0.5, True), j("hy4-flash", 0.7, False)]})
        self.assertEqual([x["juiz"] for x in linhas], ["hy4-flash", "llama-3.1-8b"])
        self.assertEqual((linhas[0]["local"], linhas[0]["aceitaDev"], linhas[0]["invalidasServidasDev"]), (False, 80, 35))
        self.assertEqual(metrics.tabela_de_juizes(None), [])

    def test_grupo_do_juiz_tem_rotulo_e_frase(self):
        rel = {"featureGroups": {"family": "knn", "params": "k=5", "groups": [
            {"key": k, "columns": c, "cvRocAuc": v, "testRocAuc": v, "byBatch": {}}
            for k, c, v in (("embeddings", 8, 0.5), ("lexicais", 34, 0.5), ("juiz", 11, 0.6), ("todos", 53, 0.6))]}}
        c = metrics.grupos_de_atributos(rel)
        self.assertIn("só juiz (11)", [g["rotulo"] for g in c["grupos"]])
        self.assertIn("juiz local sozinhos", " ".join(metrics.leitura_dos_grupos(c)))


def relatorio_com_diagnosticos(com_novos=True):
    """Um relatório do treino com o modelo escolhido (árvore) e um baseline; sem as chaves novas, é um relatório antigo."""
    def metricas(f1, confusao):
        m = {"n": 20, "f1": f1, "precision": 0.5, "recall": 0.8, "prAuc": 0.6, "brier": 0.2}
        return {**m, "confusion": confusao} if com_novos else m

    def nota(params, treino, valid):
        g = {"params": params, "cvF1Mean": valid, "cvF1Std": 0.02, "threshold": 0.4}
        return {**g, "trainF1Mean": treino, "trainRocAucMean": 0.95, "cvRocAucMean": 0.7} if com_novos else g

    rel = {"selected": "decision_tree", "results": [
        {"family": "majority", "baseline": True, "params": "prior", "grid": [], "cvF1Mean": 0.0,
         "cv": metricas(0.0, {"tp": 0, "fp": 0, "fn": 8, "tn": 12}),
         "test": {"n": 20, "f1": 0.0, "precision": 0.0, "recall": 0.0}},
        {"family": "decision_tree", "baseline": False, "params": "max_depth=4,min_leaf=5", "cvF1Mean": 0.60,
         "cv": metricas(0.6, {"tp": 6, "fp": 4, "fn": 2, "tn": 8}),
         "test": metricas(0.62, {"tp": 7, "fp": 6, "fn": 1, "tn": 6}),
         "grid": [nota("max_depth=2,min_leaf=5", 0.55, 0.52), nota("max_depth=4,min_leaf=5", 0.90, 0.60),
                  nota("max_depth=6,min_leaf=5", 0.99, 0.55)]}]}
    if com_novos:
        rel["prCurve"] = {"family": "decision_tree", "params": "max_depth=4,min_leaf=5", "prevalence": 0.4, "n": 20,
                          "recall": [0.0, 0.5, 1.0], "precision": [1.0, 0.7, 0.4]}
        rel["validationCurves"] = {"family": "decision_tree", "params": "max_depth=4,min_leaf=5", "curves": [
            {"param": "max_depth", "selected": 4.0, "values": [2.0, 4.0, 6.0], "trainF1": [0.55, 0.9, 0.99],
             "valF1": [0.52, 0.6, 0.55], "trainRocAuc": [0.8, 0.95, 0.95], "valRocAuc": [0.7, 0.7, 0.7]}]}
    return rel


class DiagnosticosDoTreinoTest(unittest.TestCase):
    def test_matrizes_de_confusao_do_modelo_escolhido_na_cv_e_no_teste(self):
        m = metrics.matrizes_de_confusao(relatorio_com_diagnosticos())
        self.assertEqual(m["familia"], "decision_tree")
        self.assertEqual(m["cv"], {"tp": 6, "fp": 4, "fn": 2, "tn": 8})
        self.assertEqual(m["teste"], {"tp": 7, "fp": 6, "fn": 1, "tn": 6})

    def test_relatorio_antigo_sem_as_chaves_novas_nao_quebra(self):
        antigo = relatorio_com_diagnosticos(com_novos=False)
        self.assertIsNone(metrics.matrizes_de_confusao(antigo))
        self.assertIsNone(metrics.curva_pr(antigo))
        self.assertIsNone(metrics.treino_x_validacao(antigo))
        self.assertEqual(metrics.leitura_do_ajuste(metrics.treino_x_validacao(antigo)), [])
        for vazio in (None, {}, {"results": []}, {"selected": "x", "results": [{"family": "x"}]}):
            self.assertIsNone(metrics.matrizes_de_confusao(vazio))
            self.assertIsNone(metrics.curva_pr(vazio))
            self.assertIsNone(metrics.treino_x_validacao(vazio))
        # a tabela de comparação e a grade continuam funcionando com o relatório antigo
        self.assertEqual(len(metrics.comparacao_de_modelos(antigo)), 2)
        self.assertEqual(len(metrics.grade_de_hiperparametros(antigo)), 3)

    def test_matriz_parcial_ou_malformada_vira_none_so_naquela_parte(self):
        rel = relatorio_com_diagnosticos()
        rel["results"][1]["cv"]["confusion"] = {"tp": 1}
        m = metrics.matrizes_de_confusao(rel)
        self.assertIsNone(m["cv"])
        self.assertIsNotNone(m["teste"])

    def test_curva_pr_traz_a_curva_do_modelo_e_o_ponto_de_cada_baseline(self):
        c = metrics.curva_pr(relatorio_com_diagnosticos())
        self.assertEqual((c["recall"], c["precisao"], c["prevalencia"]), ([0.0, 0.5, 1.0], [1.0, 0.7, 0.4], 0.4))
        self.assertEqual(c["modelo"], {"recall": 0.8, "precisao": 0.5})
        self.assertEqual([(b["familia"], b["recall"], b["precisao"]) for b in c["baselines"]], [("majority", 0.0, 0.0)])

    def test_curva_pr_vazia_ou_torta_e_ignorada(self):
        rel = relatorio_com_diagnosticos()
        rel["prCurve"] = {"recall": [], "precision": [], "prevalence": 0.0}
        self.assertIsNone(metrics.curva_pr(rel))
        rel["prCurve"] = {"recall": [0.0, 1.0], "precision": [1.0]}
        self.assertIsNone(metrics.curva_pr(rel))

    def test_treino_x_validacao_traz_a_curva_e_a_lacuna_da_configuracao_escolhida(self):
        tv = metrics.treino_x_validacao(relatorio_com_diagnosticos())
        self.assertEqual((tv["familia"], len(tv["curvas"])), ("decision_tree", 1))
        c = tv["curvas"][0]
        self.assertEqual((c["param"], c["rotulo"], c["valores"]), ("max_depth", "profundidade máxima", [2.0, 4.0, 6.0]))
        self.assertEqual(c["treinoF1"], [0.55, 0.9, 0.99])
        self.assertAlmostEqual(tv["escolhida"]["lacuna"], 0.30)

    def test_leitura_do_ajuste_diz_sobreajuste_quando_a_diferenca_e_grande(self):
        frases = " ".join(metrics.leitura_do_ajuste(metrics.treino_x_validacao(relatorio_com_diagnosticos())))
        self.assertIn("0,90", frases)
        self.assertIn("0,60", frases)
        self.assertIn("sobreajuste", frases)
        self.assertIn("profundidade máxima", frases)

    def test_leitura_do_ajuste_diz_que_generaliza_quando_a_diferenca_e_pequena(self):
        rel = relatorio_com_diagnosticos()
        rel["results"][1]["grid"][1]["trainF1Mean"] = 0.62
        frases = " ".join(metrics.leitura_do_ajuste(metrics.treino_x_validacao(rel)))
        self.assertIn("A diferença é pequena", frases)
        self.assertNotIn("sobreajuste", frases)

    def test_grade_com_notas_de_treino_sem_curvas_ainda_da_a_lacuna(self):
        rel = relatorio_com_diagnosticos()
        del rel["validationCurves"]
        tv = metrics.treino_x_validacao(rel)
        self.assertEqual(tv["curvas"], [])
        self.assertEqual(len(metrics.leitura_do_ajuste(tv)), 2)


class GanhoTest(unittest.TestCase):
    def test_ganho_principal_em_pontos_percentuais(self):
        filtro = {"bestOfN": {"all": {"baseQuestions": 71, "meanCandidates": 2.4, "randomPickValid": 0.726,
                                      "bestPickValid": 0.817, "bestPickGain": 0.091,
                                      "validWithFallback": 0.90, "withFallbackGain": 0.174, "fallbackRate": 0.15,
                                      "ci95": {"bestPickGain": [0.018, 0.165], "withFallbackGain": [0.05, 0.25]}},
                              "humanas": {"bestPickGain": 0.5}}}
        g = metrics.ganho_principal(filtro)
        self.assertAlmostEqual(g["pp"], 9.1)
        self.assertEqual([round(x, 1) for x in g["ic95"]], [1.8, 16.5])
        self.assertEqual((g["sorteio"], g["escolha"], g["bases"]), (0.726, 0.817, 71))
        self.assertAlmostEqual(g["comFallback"], 0.90)
        self.assertAlmostEqual(g["ganhoComFallbackPp"], 17.4)
        self.assertAlmostEqual(g["fallback"], 0.15)
        self.assertAlmostEqual(g["mediaCandidatas"], 2.4)

    def test_sem_relatorio_ou_sem_escopo_all(self):
        self.assertIsNone(metrics.ganho_principal(None))
        self.assertIsNone(metrics.ganho_principal({"bestOfN": {"humanas": {"bestPickGain": 0.1}}}))
        self.assertIsNone(metrics.ganho_principal({"bestOfN": {"all": {"randomPickValid": 0.5}}}))

    def test_sem_intervalo(self):
        self.assertIsNone(metrics.ganho_principal({"bestOfN": {"all": {"bestPickGain": -0.02}}})["ic95"])


class AbasTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_sem_arquivos_nenhuma_aba_opcional(self):
        self.assertEqual(metrics.abas_com_dados(self.root), [])

    def test_arquivos_vazios_escondem_a_aba(self):
        write(self.root, "socratic-eval.json", {})
        write(self.root, "rag-report.json", "")
        write(self.root, "bench.json", [])
        write(self.root, "socratic-blind.csv", "cenario,nota_a,nota_b\n")
        write(self.root, "labelled.jsonl", "\n\n")
        self.assertEqual(metrics.abas_com_dados(self.root), [])

    def test_cada_aba_aparece_com_seu_arquivo_na_ordem(self):
        write(self.root, "bench.json", {"model": "x"})
        write(self.root, "socratic-human.json", {"atingeMeta": False})
        self.assertEqual(metrics.abas_com_dados(self.root), ["socratic", "bench"])
        write(self.root, "rag-report.json", {"enem": {}})
        (self.root / "labeling").mkdir()
        write(self.root, "labeling/sheet-a.csv", "item_id\na\n")
        self.assertEqual(metrics.abas_com_dados(self.root), ["socratic", "rag", "bench", "tables"])

    def test_arquivo_quebrado_conta_como_presente(self):
        write(self.root, "rag-report.json", "{not json")
        self.assertEqual(metrics.abas_com_dados(self.root), ["rag"])


class TextoNaTelaTest(unittest.TestCase):
    def test_sem_silver(self):
        self.assertEqual(metrics.sem_silver("rótulos silver: teste do pipeline"), "rótulos: teste do pipeline")
        self.assertEqual(metrics.sem_silver("data/evals/enem-filtro/2026-11-24-final-silver"),
                         "data/evals/enem-filtro/2026-11-24-final")
        self.assertEqual(metrics.sem_silver("labelled-silver.jsonl"), "labelled.jsonl")
        self.assertNotIn("silver", metrics.sem_silver("Silver e SILVER").lower())


class SafeCellTest(unittest.TestCase):
    def test_formula_cells_become_text(self):
        self.assertEqual(metrics.safe_cell("=1+1"), "'=1+1")
        self.assertEqual(metrics.safe_cell("@SUM(A1)"), "'@SUM(A1)")
        self.assertEqual(metrics.safe_cell("Qual é a função?"), "Qual é a função?")
        self.assertEqual(metrics.safe_cell(-3), -3)


if __name__ == "__main__":
    unittest.main()
