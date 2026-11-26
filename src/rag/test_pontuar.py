import copy
import json
import pathlib
import shutil
import tempfile
import unittest

import pontuar

FIXTURE = pathlib.Path(__file__).parent / "testdata" / "go-rag-score"


class Paridade(unittest.TestCase):
    """O `run.json`, as planilhas e o relatório vêm do `rag-score` em Go (veja o docstring de pontuar.py)."""

    def setUp(self):
        self.pasta = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.pasta, True)

    def test_impressao_da_rodada_e_a_do_go(self):
        rodada = json.loads((FIXTURE / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(pontuar.impressao_da_rodada(rodada), rodada["run_id"])

    def test_relatorio_e_resumo_iguais_aos_do_go(self):
        saida = self.pasta / "rag-report.json"
        resumo = pontuar.pontuar(FIXTURE / "run.json", FIXTURE / "sheet-a.csv", FIXTURE / "sheet-b.jsonl", saida)
        self.assertEqual(saida.read_bytes(), (FIXTURE / "rag-report.json").read_bytes())
        self.assertEqual(resumo, (FIXTURE / "stdout.txt").read_text(encoding="utf-8").strip())

    def test_nao_sobrescreve_relatorio(self):
        saida = self.pasta / "rag-report.json"
        pontuar.pontuar(FIXTURE / "run.json", FIXTURE / "sheet-a.csv", FIXTURE / "sheet-b.jsonl", saida)
        with self.assertRaises(FileExistsError):
            pontuar.pontuar(FIXTURE / "run.json", FIXTURE / "sheet-a.csv", FIXTURE / "sheet-b.jsonl", saida)


class Validacao(unittest.TestCase):
    def setUp(self):
        self.pasta = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.rodada = json.loads((FIXTURE / "run.json").read_text(encoding="utf-8"))
        self.a = pontuar.ler_julgamentos(FIXTURE / "sheet-a.csv")
        self.b = pontuar.ler_julgamentos(FIXTURE / "sheet-b.jsonl")

    def escrever_rodada(self, rodada, refazer_id=True):
        if refazer_id:
            rodada["run_id"] = pontuar.impressao_da_rodada(rodada)
        caminho = self.pasta / "run.json"
        caminho.write_text(json.dumps(rodada, ensure_ascii=False), encoding="utf-8")
        return caminho

    def pontuar(self, rodada_caminho):
        return pontuar.pontuar(rodada_caminho, FIXTURE / "sheet-a.csv", FIXTURE / "sheet-b.jsonl",
                               self.pasta / "saida.json")

    def pontuar_humanos(self, a=None, b=None):
        return pontuar.pontuar_humanos(self.rodada["run_id"], self.rodada["answers"], a or self.a, b or self.b)

    def test_rodada_alterada_muda_a_impressao(self):
        rodada = copy.deepcopy(self.rodada)
        rodada["answers"][0]["body"] += " alterada"
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "impressão digital"):
            self.pontuar(self.escrever_rodada(rodada, refazer_id=False))

    def test_protocolo_de_citacao_mudou(self):
        rodada = copy.deepcopy(self.rodada)
        rodada["citation_protocol"] = "outro"
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "protocolo"):
            self.pontuar(self.escrever_rodada(rodada))

    def test_experimento_incompleto(self):
        rodada = copy.deepcopy(self.rodada)
        rodada["answers"].pop()
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "incompleto"):
            self.pontuar(self.escrever_rodada(rodada))

    def test_campo_desconhecido_na_rodada(self):
        rodada = copy.deepcopy(self.rodada)
        rodada["extra"] = 1
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "inválido"):
            self.pontuar(self.escrever_rodada(rodada))

    def test_duas_pessoas_distintas(self):
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "duas pessoas"):
            self.pontuar_humanos(b=copy.deepcopy(self.a))

    def test_planilha_de_outra_rodada(self):
        a = copy.deepcopy(self.a)
        a[0]["run_id"] = "outra"
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "outra rodada"):
            self.pontuar_humanos(a=a)

    def test_relevancia_fora_de_1_a_5(self):
        a = copy.deepcopy(self.a)
        a[0]["relevance"] = 6
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "incompleto"):
            self.pontuar_humanos(a=a)

    def test_planilha_incompleta(self):
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "incompleta"):
            self.pontuar_humanos(a=self.a[:-1])

    def test_planilha_mistura_avaliadores(self):
        a = copy.deepcopy(self.a)
        a[1]["rater"] = "rater-c"
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "mistura"):
            self.pontuar_humanos(a=a)

    def test_toda_fonte_citada_precisa_de_julgamento(self):
        a = copy.deepcopy(self.a)
        com_citacao = next(j for j in a if j["citations"])
        com_citacao["citations"].pop()
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "precisa de julgamento"):
            self.pontuar_humanos(a=a)

    def test_trecho_ausente_da_fonte(self):
        a = copy.deepcopy(self.a)
        citacao = next(c for j in a for c in j["citations"] if c["source_excerpt"])
        citacao["source_excerpt"] = "texto que a fonte não tem"
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "trecho"):
            self.pontuar_humanos(a=a)

    def test_frase_ausente_da_resposta(self):
        a = copy.deepcopy(self.a)
        citacao = next(c for j in a for c in j["citations"] if c["sentence"])
        citacao["sentence"] = "frase que a resposta não tem"
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "frase"):
            self.pontuar_humanos(a=a)

    def test_citacao_apoiada_exige_frase_e_trecho(self):
        a = copy.deepcopy(self.a)
        citacao = next(c for j in a for c in j["citations"] if c["supported"])
        citacao["sentence"] = ""
        with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "apoiada"):
            self.pontuar_humanos(a=a)


class Leitura(unittest.TestCase):
    def test_booleano_opcional(self):
        for texto in ("true", "1", "sim", " SIM "):
            self.assertIs(pontuar._booleano_opcional(texto), True)
        for texto in ("false", "0", "não", "nao", "NÃO"):
            self.assertIs(pontuar._booleano_opcional(texto), False)
        self.assertIsNone(pontuar._booleano_opcional("  "))
        with self.assertRaises(pontuar.PlanilhaInvalida):
            pontuar._booleano_opcional("talvez")

    def test_csv_com_colunas_erradas(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = pathlib.Path(pasta) / "x.csv"
            caminho.write_text("a,b\n1,2\n", encoding="utf-8")
            with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "colunas"):
                pontuar.ler_julgamentos(caminho)

    def test_jsonl_com_campo_desconhecido_ou_tipo_errado(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = pathlib.Path(pasta) / "x.jsonl"
            for linha in ('{"extra": 1}', '{"relevance": true}', '{"faithful": "sim"}', "isto não é json",
                          '{"citations": [{"supported": 1}]}'):
                caminho.write_text(linha + "\n", encoding="utf-8")
                with self.assertRaisesRegex(pontuar.PlanilhaInvalida, "linha 1"):
                    pontuar.ler_julgamentos(caminho)

    def test_json_go_escapa_como_o_go(self):
        self.assertEqual(pontuar.json_go({"a": "<b> & ç "}), '{"a":"\\u003cb\\u003e \\u0026 ç\\u2028"}')

    def test_floats_inteiros_saem_sem_ponto(self):
        self.assertEqual(pontuar.sem_float_inteiro({"a": 4.0, "b": [1.0, 0.5], "c": True}),
                         {"a": 4, "b": [1, 0.5], "c": True})


if __name__ == "__main__":
    unittest.main()
