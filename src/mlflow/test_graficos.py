import tempfile
import unittest
from pathlib import Path

try:
    import matplotlib  # noqa: F401
except ImportError:  # pragma: no cover - a imagem de treino traz o matplotlib
    matplotlib = None

import graficos

RELATORIO = {
    "selected": "knn",
    "results": [
        {"family": "majority", "baseline": True, "cv": {}, "test": {}},
        {"family": "knn", "baseline": False, "params": "k=5",
         "cv": {"confusion": {"tp": 3, "fp": 1, "fn": 2, "tn": 4}},
         "test": {"confusion": {"tp": 1, "fp": 0, "fn": 0, "tn": 0}}},
    ],
    "prCurve": {"family": "knn", "prevalence": 0.4, "recall": [0.0, 0.5, 1.0], "precision": [1.0, 0.8, 0.4]},
    "validationCurves": {"curves": [{"param": "k", "values": [3, 5], "trainF1": [0.9, 0.8], "valF1": [0.5, 0.6]}]},
}


class NormalizarTest(unittest.TestCase):
    def test_cada_linha_da_matriz_vira_fracao_da_classe_real(self):
        contagens, fracoes = graficos.matriz({"tp": 3, "fp": 1, "fn": 2, "tn": 4})
        self.assertEqual(contagens, [[4, 1], [2, 3]])  # linhas: válida, inválida; colunas: liberada, barrada
        self.assertEqual(fracoes, [[0.8, 0.2], [0.4, 0.6]])

    def test_classe_sem_exemplos_nao_divide_por_zero(self):
        self.assertEqual(graficos.matriz({"tp": 1, "fp": 0, "fn": 0, "tn": 0})[1], [[0.0, 0.0], [0.0, 1.0]])


@unittest.skipIf(matplotlib is None, "matplotlib não instalado")
class DesenharTest(unittest.TestCase):
    def test_um_png_por_grafico(self):
        with tempfile.TemporaryDirectory() as d:
            arquivos = graficos.desenhar(RELATORIO, d)
            self.assertEqual(sorted(a.name for a in arquivos),
                             ["curva-pr.png", "matriz-de-confusao.png", "treino-x-validacao.png"])
            for a in arquivos:
                self.assertEqual(a.read_bytes()[:4], b"\x89PNG")

    def test_relatorio_sem_esses_campos_nao_gera_nada(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(graficos.desenhar({"selected": "knn", "results": []}, d), [])
            self.assertEqual(graficos.desenhar({"queries": 3}, d), [])
            self.assertEqual(list(Path(d).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
