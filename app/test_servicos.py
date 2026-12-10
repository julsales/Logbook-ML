import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import servicos


class ResumoTest(unittest.TestCase):
    def test_resume_o_que_a_api_gravou(self):
        dados = [{"invalid": True, "pInvalid": 0.9, "modelSource": "file:validity-model.json", "modelVersion": "", "labelSource": "silver"},
                 {"invalid": False, "pInvalid": 0.1, "modelSource": "file:validity-model.json", "modelVersion": "", "labelSource": "silver"},
                 {"invalid": False, "pInvalid": 0.2, "modelSource": "registry:m/Production", "modelVersion": "3", "labelSource": "human"}]
        r = servicos.resumo_inferencias(dados)
        self.assertEqual((r["total"], r["bloqueadas"]), (3, 1))
        self.assertAlmostEqual(r["taxaBloqueio"], 1 / 3)
        self.assertEqual(r["versoes"], {"file:validity-model.json v—": 2, "registry:m/Production v3": 1})
        self.assertEqual(r["origemRotulos"], ["human", "silver"])
        self.assertEqual(r["pInvalid"], [0.9, 0.1, 0.2])

    def test_sem_inferencias(self):
        r = servicos.resumo_inferencias([])
        self.assertEqual((r["total"], r["taxaBloqueio"]), (0, None))

    def test_servico_fora_do_ar_nao_levanta(self):
        self.assertEqual(servicos.saude("", "/health"), (False, "não configurado"))
        ok, detalhe = servicos.saude("http://127.0.0.1:9", "/health")
        self.assertFalse(ok)
        self.assertTrue(detalhe)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            corpo = b"OK"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)
        else:
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def log_message(self, *args):
        pass


class SaudeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_health_em_texto_simples_conta_como_no_ar(self):
        self.assertEqual(servicos.saude(self.url, "/health"), (True, "no ar"))

    def test_erro_http_mostra_o_codigo(self):
        ok, detalhe = servicos.saude(self.url, "/quebrado")
        self.assertFalse(ok)
        self.assertIn("HTTP 500", detalhe)

    def test_porta_fechada(self):
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            porta = s.getsockname()[1]
        ok, detalhe = servicos.saude(f"http://127.0.0.1:{porta}", "/health")
        self.assertFalse(ok)
        self.assertTrue(detalhe)


class MonitoramentoTest(unittest.TestCase):
    DADOS = {"startedAt": "2026-12-08T10:00:00+00:00", "uptimeSeconds": 90, "requests": 13, "errors": 2, "routes": [
        {"route": "/predict", "requests": 8, "errors": 2, "byStatus": {"200": 6, "422": 2},
         "latencyMs": {"p50": 12.0, "p95": 40.0, "max": 55.0}},
        {"route": "/best-of-n", "requests": 2, "errors": 0, "byStatus": {"200": 2},
         "latencyMs": {"p50": 30.0, "p95": 90.0, "max": 90.0}},
        {"route": "/predictions", "requests": 3, "errors": 0, "byStatus": {"200": 3},
         "latencyMs": {"p50": 500.0, "p95": 900.0, "max": 900.0}}]}

    def test_os_cartoes_contam_so_as_rotas_de_inferencia(self):
        r = servicos.resumo_monitoramento(self.DADOS)
        self.assertEqual((r["requisicoes"], r["erros"], r["taxaErro"]), (10, 2, 0.2))
        self.assertEqual(r["p95"], 90.0)  # a pior das rotas de inferência, sem a listagem
        self.assertEqual([x["Rota"] for x in r["rotas"]], ["/predict", "/best-of-n", "/predictions"])
        self.assertEqual(r["rotas"][0]["Status"], "200: 6, 422: 2")

    def test_api_recem_subida(self):
        r = servicos.resumo_monitoramento({"uptimeSeconds": 1, "routes": []})
        self.assertEqual((r["requisicoes"], r["erros"], r["taxaErro"], r["p95"], r["rotas"]), (0, 0, None, None, []))


if __name__ == "__main__":
    unittest.main()
