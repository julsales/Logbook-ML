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


class SafeCellTest(unittest.TestCase):
    def test_formula_cells_become_text(self):
        self.assertEqual(metrics.safe_cell("=1+1"), "'=1+1")
        self.assertEqual(metrics.safe_cell("@SUM(A1)"), "'@SUM(A1)")
        self.assertEqual(metrics.safe_cell("Qual é a função?"), "Qual é a função?")
        self.assertEqual(metrics.safe_cell(-3), -3)


if __name__ == "__main__":
    unittest.main()
