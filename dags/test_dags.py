import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import inferir

PASTA = Path(__file__).resolve().parent


def dag_ids_e_tarefas(arquivo):
    arvore = ast.parse((PASTA / arquivo).read_text(encoding="utf-8"))
    ids, tarefas = [], []
    for no in ast.walk(arvore):
        if isinstance(no, ast.Call):
            for kw in no.keywords:
                if kw.arg in ("dag_id", "task_id") and isinstance(kw.value, ast.Constant):
                    (ids if kw.arg == "dag_id" else tarefas).append(kw.value.value)
    return ids, tarefas


class DagsTest(unittest.TestCase):
    """O Airflow não roda nos testes; confere a estrutura das DAGs pelo código."""

    def test_dag_de_treino(self):
        ids, _ = dag_ids_e_tarefas("treino_enem.py")
        self.assertEqual(ids, ["treino_enem"])
        # uma tarefa por passo do pipeline (criadas num laço sobre PASSOS), na mesma ordem de src/pipeline/run.py
        arvore = ast.parse((PASTA / "treino_enem.py").read_text(encoding="utf-8"))
        passos = next(ast.literal_eval(no.value) for no in arvore.body
                      if isinstance(no, ast.Assign) and no.targets[0].id == "PASSOS")
        sys.path.insert(0, str(PASTA.parent / "src" / "pipeline"))
        import run
        self.assertEqual(list(passos), [p for p in run.PASSOS if p != "inferencia"])

    def test_dag_de_inferencia(self):
        ids, tarefas = dag_ids_e_tarefas("inferencia_enem.py")
        self.assertEqual(ids, ["inferencia_enem"])
        self.assertEqual(tarefas, ["api_no_ar", "inferir_novas"])


class InferirTest(unittest.TestCase):
    def test_processa_a_caixa_e_move_os_arquivos(self):
        with tempfile.TemporaryDirectory() as d:
            caixa, saida = Path(d) / "inbox", Path(d) / "results"
            caixa.mkdir()
            (caixa / "a.jsonl").write_text(
                json.dumps({"itemId": "x", "features": [1] * 8}) + "\n\n" + json.dumps({"features": [2] * 8}) + "\n",
                encoding="utf-8")
            chamadas = []

            def postar(api, caminho, corpo):
                chamadas.append((api, caminho, corpo))
                return {"id": len(chamadas), "invalid": corpo["features"][0] == 2}

            resumo = inferir.processar(caixa, saida, "http://api", postar)
            self.assertEqual(resumo, {"a.jsonl": (2, 0)})
            self.assertEqual(chamadas[0], ("http://api", "/predict", {"itemId": "x", "features": [1] * 8}))
            linhas = [json.loads(l) for l in (saida / "a.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([l["invalid"] for l in linhas], [False, True])
            self.assertTrue((caixa / "processados" / "a.jsonl").exists())
            self.assertFalse((caixa / "a.jsonl").exists())
            self.assertEqual(inferir.processar(caixa, saida, "http://api", postar), {})

    def test_erro_em_uma_linha_nao_derruba_as_outras(self):
        with tempfile.TemporaryDirectory() as d:
            caixa = Path(d) / "inbox"
            caixa.mkdir()
            (caixa / "b.jsonl").write_text('{"features": [1]}\nnão é json\n{"semFeatures": 1}\n', encoding="utf-8")

            def postar(api, caminho, corpo):
                return {"ok": True}

            resumo = inferir.processar(caixa, Path(d) / "r", "http://api", postar)
            self.assertEqual(resumo, {"b.jsonl": (1, 2)})


if __name__ == "__main__":
    unittest.main()
