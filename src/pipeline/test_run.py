import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import run
import embeddings  # noqa: E402 - run.py põe src/enem no caminho

REPO = Path(__file__).resolve().parents[2]
LOTE_REAL = REPO / "data" / "input" / "go-sem-filtro"


class FalsoOllama:
    def __init__(self):
        self.textos = 0

    def __call__(self, textos):
        self.textos += len(textos)
        return [np.asarray([float(len(t)), float(sum(map(ord, t)) % 11), 1.0], dtype=np.float32) for t in textos]


class FalsoPasso:
    """Troca os passos pesados por funções que só registram o que fizeram."""

    def __init__(self, falha_em=None):
        self.falha_em, self.rodados = falha_em, []

    def __enter__(self):
        self.original = dict(run.FUNCOES)
        for nome in run.PASSOS:
            if nome in ("dados", "inferencia"):
                continue
            run.FUNCOES[nome] = self.fazer(nome)
        return self

    def __exit__(self, *args):
        run.FUNCOES.clear()
        run.FUNCOES.update(self.original)

    def fazer(self, nome):
        def passo(ctx):
            self.rodados.append(nome)
            if nome == self.falha_em:
                raise run.ErroDePipeline(f"{nome} quebrou")
            if nome != "publicar":
                for arquivo in run.PUBLICADOS:
                    (ctx["trabalho"] / arquivo).write_text(f"{ctx['estado']['rodada']}\n", encoding="utf-8")
                return {}
            return self.original["publicar"](ctx)
        return passo


class FalsaVersao:
    def __init__(self, version, run_id="", tags=None, current_stage="None"):
        self.version, self.run_id, self.tags, self.current_stage = str(version), run_id, dict(tags or {}), current_stage


class FalsoRegistro:
    """Um Model Registry em memória com o que o passo registro usa do MLflow."""

    def __init__(self, versoes=()):
        self.versoes = list(versoes)
        self.transicoes = []

    # mlflow
    def register_model(self, uri, nome):
        v = FalsaVersao(len(self.versoes) + 1, run_id=uri.split("/")[1])
        self.versoes.append(v)
        return v

    # MlflowClient
    def search_model_versions(self, filtro):
        return list(self.versoes)

    def set_model_version_tag(self, nome, versao, chave, valor):
        next(v for v in self.versoes if v.version == str(versao)).tags[chave] = valor

    def transition_model_version_stage(self, nome, versao, estagio):
        self.transicoes.append((str(versao), estagio))
        next(v for v in self.versoes if v.version == str(versao)).current_stage = estagio


def ler(caminho):
    return [json.loads(l) for l in Path(caminho).read_text(encoding="utf-8").splitlines() if l.strip()]


def gravar(caminho, linhas):
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    Path(caminho).write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in linhas), encoding="utf-8")


CAMPOS_DO_JUIZ = ("judgeCriteria", "judgeCommandAgrees", "judgeKeepsArea", "judgeCopiedText", "judgeQuality",
                  "judgeRule", "judgeRules")


def sem_campos_do_juiz(rotulos):
    """As mesmas linhas como as de um lote sem a avaliação do juiz: só vale o questaoValida de cada uma."""
    return [{k: v for k, v in r.items() if k not in CAMPOS_DO_JUIZ} for r in rotulos]


def copiar_lote(destino, bases_n=6, origem="silver", sem_cache=True):
    """Um lote pequeno tirado do lote real: as primeiras questões-base e os seus itens."""
    todas = ler(LOTE_REAL / "base-questions.jsonl")
    bases = [b for b in todas if b["split"] == "dev"][:bases_n // 2] + [b for b in todas if b["split"] == "test"][:bases_n // 2]
    ids = {b["question"]["id"] for b in bases}
    rotulos = [dict(l, labelSource=origem) for l in ler(LOTE_REAL / "labelled-silver.jsonl") if l["baseId"] in ids]
    gravar(Path(destino) / "base-questions.jsonl", bases)
    gravar(Path(destino) / ("labelled-silver.jsonl" if origem == "silver" else "labelled.jsonl"), rotulos)
    if not sem_cache:
        gravar(Path(destino) / "features.jsonl", [l for l in ler(LOTE_REAL / "features.jsonl") if l["baseId"] in ids])
    return rotulos


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dados = Path(self.tmp.name) / "data"
        self.entrada = self.dados / "input"
        self.anterior = {k: os.environ.get(k) for k in ("DATA_DIR", "INPUT_DIR", "ATRIBUTOS_ERROS", "ATRIBUTOS_RESOLVEDOR", "ATRIBUTOS_JUIZ", "ATRIBUTOS_BASE")}
        os.environ["DATA_DIR"], os.environ["INPUT_DIR"] = str(self.dados), str(self.entrada)
        self.addCleanup(self.restaurar)

    def trab(self, rodada):
        return self.dados / ".work" / rodada

    def restaurar(self):
        for k, v in self.anterior.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_sem_lotes_diz_o_que_colocar(self):
        self.entrada.mkdir(parents=True)
        with self.assertRaisesRegex(run.ErroDePipeline, "labelled"):
            run.descobrir(self.entrada)
        with self.assertRaisesRegex(run.ErroDePipeline, "não existe"):
            run.descobrir(self.entrada / "nao-existe")

    def test_lote_sem_base_de_questoes(self):
        copiar_lote(self.entrada / "a")
        (self.entrada / "a" / "base-questions.jsonl").unlink()
        with self.assertRaisesRegex(run.ErroDePipeline, "base-questions"):
            run.descobrir(self.entrada)

    def test_silver_e_humano_nao_se_misturam(self):
        copiar_lote(self.entrada / "silver", origem="silver")
        copiar_lote(self.entrada / "humano", origem="human")
        with self.assertRaisesRegex(run.ErroDePipeline, "nunca se misturam"):
            run.executar(["dados"])

    def test_rotulo_com_campo_faltando(self):
        rotulos = copiar_lote(self.entrada / "a")
        del rotulos[0]["questaoValida"]
        gravar(self.entrada / "a" / "labelled-silver.jsonl", rotulos)
        with self.assertRaisesRegex(run.ErroDePipeline, "questaoValida"):
            run.executar(["dados"])

    def test_dados_e_atributos_geram_o_features_do_treino(self):
        rotulos = copiar_lote(self.entrada / "a")
        falso = FalsoOllama()
        estado = run.executar(["dados", "atributos"], "t1", embutir=falso)
        self.assertEqual(estado["labelSource"], "silver")
        linhas = ler(self.trab("t1") / "features.jsonl")
        nomes = (self.trab("t1") / "feature-names.txt").read_text(encoding="utf-8").split()
        self.assertEqual(len(linhas), len(rotulos))
        self.assertEqual(len(nomes), 42)
        self.assertTrue(all(len(l["features"]) == 42 for l in linhas))
        self.assertEqual({l["lote"] for l in linhas}, {"a"})
        self.assertEqual(estado["atributos"]["embeddingCalculados"], len(rotulos))
        self.assertTrue((self.dados / "pipeline-status.json").is_file())
        self.assertFalse((self.dados / "features.jsonl").exists())  # nada é publicado antes do passo publicar
        self.assertTrue((self.entrada / "a" / "features.jsonl").is_file())  # cache de embedding do lote

    def test_flags_de_erro_so_entram_quando_pedidas(self):
        copiar_lote(self.entrada / "a", sem_cache=False)
        import atributos_erros
        os.environ["ATRIBUTOS_ERROS"] = "1"
        estado = run.executar(["dados", "atributos"], "t1", embutir=FalsoOllama())
        nomes = (self.trab("t1") / "feature-names.txt").read_text(encoding="utf-8").split()
        self.assertEqual(nomes[42:], list(atributos_erros.NOMES_ERROS))
        self.assertTrue(all(len(l["features"]) == len(nomes) for l in ler(self.trab("t1") / "features.jsonl")))
        self.assertTrue(estado["atributos"]["flagsDeErro"])

    def test_resolvedor_le_as_respostas_guardadas_no_lote(self):
        rotulos = copiar_lote(self.entrada / "a", sem_cache=False)
        import resolvedor
        os.environ["ATRIBUTOS_RESOLVEDOR"] = "1"
        with self.assertRaisesRegex(run.ErroDePipeline, "resolvedor.jsonl"):
            run.executar(["dados", "atributos"], "t1", embutir=FalsoOllama())
        primeiro = rotulos[0]
        gravar(self.entrada / "a" / resolvedor.ARQUIVO,
               [{"itemId": primeiro["itemId"], "modelo": "m", "letra": primeiro["derivedKey"], "corretas": [primeiro["derivedKey"]]}])
        run.executar(["dados", "atributos"], "t2", embutir=FalsoOllama())
        nomes = (self.trab("t2") / "feature-names.txt").read_text(encoding="utf-8").split()
        self.assertEqual(nomes[42:], list(resolvedor.NOMES_RESOLVEDOR))
        linhas = {l["itemId"]: l["features"][42:] for l in ler(self.trab("t2") / "features.jsonl")}
        self.assertEqual(linhas[primeiro["itemId"]], [1.0, 1.0, 0.2, 0.0, 0.0])
        self.assertEqual(linhas[rotulos[1]["itemId"]][-1], 1.0)  # sem resposta guardada

    def test_juizes_leem_os_vereditos_guardados_no_lote(self):
        rotulos = copiar_lote(self.entrada / "a", sem_cache=False)
        import atributos_juiz
        os.environ["ATRIBUTOS_JUIZ"] = "qwen3-14b,llama-3.1-8b"
        with self.assertRaisesRegex(run.ErroDePipeline, "qwen3-14b"):
            run.executar(["dados", "atributos"], "t1", embutir=FalsoOllama())
        primeiro = rotulos[0]
        for juiz, qualidade in (("qwen3-14b", 3), ("llama-3.1-8b", 1)):
            gravar(self.entrada / "a" / atributos_juiz.PASTA / f"{juiz}.jsonl",
                   [{"itemId": primeiro["itemId"], "criterios": {c: True for c in atributos_juiz.CRITERIOS},
                     "concordaComComando": True, "mantemAArea": True, "copiaTexto": False, "qualidade": qualidade,
                     "corretas": [primeiro["derivedKey"]]}])
        estado = run.executar(["dados", "atributos"], "t2", embutir=FalsoOllama())
        nomes = (self.trab("t2") / "feature-names.txt").read_text(encoding="utf-8").split()
        base_n = len(atributos_juiz.ATRIBUTOS_BASE_ENXUTOS)
        self.assertEqual(nomes[:base_n], [n for n in nomes[:base_n] if n in atributos_juiz.ATRIBUTOS_BASE_ENXUTOS])
        self.assertEqual(nomes[base_n:], atributos_juiz.nomes(["qwen3-14b", "llama-3.1-8b"]))
        self.assertEqual(nomes[base_n], "juiz_qwen3_14b_consistente_gabarito")
        linhas = {l["itemId"]: l["features"][base_n:] for l in ler(self.trab("t2") / "features.jsonl")}
        n = len(atributos_juiz.CAMPOS)
        self.assertEqual(linhas[primeiro["itemId"]][:n], [1.0] * 6 + [0.0, 1.0, 0.2, 1.0, 0.0])
        self.assertAlmostEqual(linhas[primeiro["itemId"]][n + 7], 1 / 3)
        self.assertEqual(linhas[rotulos[1]["itemId"]][n - 1], 1.0)  # sem veredito guardado
        self.assertEqual(estado["atributos"]["juizes"], ["qwen3-14b", "llama-3.1-8b"])
        # Com ATRIBUTOS_BASE=todos, mantém todos os 42 atributos de texto + embedding antes do juiz.
        os.environ["ATRIBUTOS_BASE"] = "todos"
        run.executar(["dados", "atributos"], "t3", embutir=FalsoOllama())
        nomes_todos = (self.trab("t3") / "feature-names.txt").read_text(encoding="utf-8").split()
        self.assertEqual(nomes_todos[42:], atributos_juiz.nomes(["qwen3-14b", "llama-3.1-8b"]))

    def test_juiz_de_api_e_so_de_estudo(self):
        import atributos_juiz
        self.assertFalse(atributos_juiz.so_estudo(["llama-3.1-8b"]))
        self.assertTrue(atributos_juiz.so_estudo(list(atributos_juiz.PAINEL)))  # o app chama um juiz só
        self.assertTrue(atributos_juiz.so_estudo(["hy4-flash"]))
        self.assertEqual(atributos_juiz.nomes(["llama-3.1-8b"])[0], "juiz_consistente_gabarito")
        os.environ["ATRIBUTOS_JUIZ"] = "painel"
        self.assertEqual(atributos_juiz.juizes_pedidos(), list(atributos_juiz.PAINEL))
        os.environ["ATRIBUTOS_JUIZ"] = ""
        self.assertEqual(atributos_juiz.juizes_pedidos(), [])

    def test_rodar_de_novo_nao_chama_o_ollama(self):
        copiar_lote(self.entrada / "a")
        run.executar(["dados", "atributos"], "t1", embutir=FalsoOllama())
        antes = ler(self.trab("t1") / "features.jsonl")
        falso = FalsoOllama()
        estado = run.executar(["dados", "atributos"], "t2", embutir=falso)
        self.assertEqual(falso.textos, 0)
        self.assertEqual(estado["atributos"]["embeddingCalculados"], 0)
        self.assertEqual(ler(self.trab("t2") / "features.jsonl"), antes)

    def test_trocar_o_rotulo_nao_exige_recalcular_e_vale_no_features(self):
        rotulos = sem_campos_do_juiz(copiar_lote(self.entrada / "a"))
        gravar(self.entrada / "a" / "labelled-silver.jsonl", rotulos)
        run.executar(["dados", "atributos"], "t1", embutir=FalsoOllama())
        rotulos[0]["questaoValida"] = not rotulos[0]["questaoValida"]
        gravar(self.entrada / "a" / "labelled-silver.jsonl", rotulos)
        falso = FalsoOllama()
        run.executar(["dados", "atributos"], "t2", embutir=falso)
        self.assertEqual(falso.textos, 0)
        primeiro = next(l for l in ler(self.trab("t2") / "features.jsonl") if l["itemId"] == rotulos[0]["itemId"])
        self.assertEqual(primeiro["invalid"], not rotulos[0]["questaoValida"])

    def test_o_rotulo_vem_dos_campos_do_juiz_e_nao_do_questaovalida_nem_do_cache(self):
        rotulos = copiar_lote(self.entrada / "a", sem_cache=False)
        for r in rotulos:  # questaoValida velho e o contrário do que o juiz diz; o cache também diz o contrário
            r["questaoValida"] = not run.juiz.veredito_do_rotulo(r)
        gravar(self.entrada / "a" / "labelled-silver.jsonl", rotulos)
        gravar(self.entrada / "a" / "features.jsonl",
               [dict(l, invalid=not l.get("invalid", False)) for l in ler(self.entrada / "a" / "features.jsonl")])
        estado = run.executar(["dados", "atributos"], "t1", embutir=FalsoOllama())
        linhas = {l["itemId"]: l for l in ler(self.trab("t1") / "features.jsonl")}
        for r in rotulos:
            self.assertEqual(linhas[r["itemId"]]["invalid"], not run.juiz.veredito_do_rotulo(r, "completa"), r["itemId"])
        invalidas = sum(1 for l in linhas.values() if l["invalid"])
        self.assertEqual(estado["lotes"][0]["invalidos"], invalidas)
        self.assertEqual((estado["regraDoRotulo"], estado["lotes"][0]["regraDoRotulo"]), ("completa", "completa"))

    def test_a_nota_de_qualidade_1_deixa_a_questao_invalida(self):
        ok = {"judgeCriteria": {c: True for c in run.juiz.CRITERIOS}, "judgeCommandAgrees": True, "judgeKeepsArea": True,
              "judgeCopiedText": False, "judgeQuality": 3, "questaoValida": False}
        self.assertEqual(run.rotulo_valido(ok), (True, "completa"))
        self.assertEqual(run.rotulo_valido(dict(ok, judgeQuality=1)), (False, "completa"))
        self.assertEqual(run.rotulo_valido(dict(ok, judgeQuality=2)), (True, "completa"))
        self.assertEqual(run.rotulo_valido(dict(ok, judgeCopiedText=True)), (False, "completa"))

    def test_sem_campos_do_juiz_vale_o_questaovalida_e_o_estado_diz_isso(self):
        rotulos = sem_campos_do_juiz(copiar_lote(self.entrada / "a"))
        gravar(self.entrada / "a" / "labelled-silver.jsonl", rotulos)
        estado = run.executar(["dados", "atributos"], "t1", embutir=FalsoOllama())
        self.assertEqual((estado["regraDoRotulo"], estado["lotes"][0]["regraDoRotulo"]), ("questaoValida", "questaoValida"))
        self.assertEqual(estado["lotes"][0]["invalidos"], sum(1 for r in rotulos if not r["questaoValida"]))
        invalidos = {l["itemId"]: l["invalid"] for l in ler(self.trab("t1") / "features.jsonl")}
        self.assertEqual(invalidos, {r["itemId"]: not r["questaoValida"] for r in rotulos})

    def test_lotes_com_e_sem_campos_do_juiz_ficam_marcados_como_mistos(self):
        completo = copiar_lote(self.entrada / "a")
        gravar(self.entrada / "b" / "labelled-silver.jsonl", sem_campos_do_juiz(completo))
        gravar(self.entrada / "b" / "base-questions.jsonl", ler(self.entrada / "a" / "base-questions.jsonl"))
        estado = run.executar(["dados"], "t1")
        self.assertEqual(estado["regraDoRotulo"], "mista")
        self.assertEqual({l["lote"]: l["regraDoRotulo"] for l in estado["lotes"]}, {"a": "completa", "b": "questaoValida"})

    def test_o_lote_commitado_tem_os_numeros_da_regra_completa(self):
        for nome, validas in (("go-sem-filtro", 38), ("python-filtrado", 276)):
            linhas = ler(REPO / "data" / "input" / nome / "labelled-silver.jsonl")
            self.assertEqual(sum(run.rotulo_valido(l)[0] for l in linhas), validas, nome)
            self.assertEqual(sum(l["questaoValida"] for l in linhas), validas, nome)  # o arquivo já está na regra completa

    def test_dados_novos_so_calculam_os_itens_novos(self):
        copiar_lote(self.entrada / "a", bases_n=4, sem_cache=False)
        falso = FalsoOllama()
        run.executar(["dados", "atributos"], "t1", embutir=falso)
        self.assertEqual(falso.textos, 0)  # o lote já trazia os atributos de embedding
        rotulos = ler(self.entrada / "a" / "labelled-silver.jsonl")
        novo = dict(rotulos[0], itemId="novo-1", question="Qual é a pergunta nova?", answer="uma resposta nova")
        gravar(self.entrada / "a" / "labelled-silver.jsonl", rotulos + [novo])
        estado = run.executar(["dados", "atributos"], "t2", embutir=falso)
        self.assertEqual(estado["atributos"]["embeddingCalculados"], 1)
        self.assertEqual(len(ler(self.trab("t2") / "features.jsonl")), len(rotulos) + 1)

    def test_texto_mudou_com_o_mesmo_id_recalcula_so_esse_item(self):
        copiar_lote(self.entrada / "a", bases_n=4)
        falso = FalsoOllama()
        run.executar(["dados", "atributos"], "t1", embutir=falso)
        rotulos = ler(self.entrada / "a" / "labelled-silver.jsonl")
        rotulos[0]["question"] = "Uma pergunta que mudou de texto, mas manteve o mesmo itemId?"
        gravar(self.entrada / "a" / "labelled-silver.jsonl", rotulos)
        estado = run.executar(["dados", "atributos"], "t2", embutir=falso)
        self.assertEqual(estado["atributos"]["embeddingCalculados"], 1)
        estado = run.executar(["dados", "atributos"], "t3", embutir=falso)
        self.assertEqual(estado["atributos"]["embeddingCalculados"], 0)  # o cache foi atualizado, sem duplicar linhas
        cache = ler(self.entrada / "a" / "features.jsonl")
        self.assertEqual(len(cache), len(rotulos))
        self.assertEqual(len({l["itemId"] for l in cache}), len(rotulos))

    def test_cache_do_go_sem_marca_continua_valendo(self):
        copiar_lote(self.entrada / "a", bases_n=4, sem_cache=False)
        falso = FalsoOllama()
        estado = run.executar(["dados", "atributos"], "t1", embutir=falso)
        self.assertEqual(estado["atributos"]["embeddingCalculados"], 0)

    def test_lote_com_todos_os_atributos_guardados_nunca_chama_o_ollama(self):
        copiar_lote(self.entrada / "a", bases_n=4, sem_cache=False)
        # Sem `embutir` injetado o pipeline usaria o Ollama de verdade: aqui qualquer chamada a ele derruba o teste,
        # e o endereço aponta para uma porta fechada para o caso de o teste não pegar.
        with mock.patch.object(embeddings, "embutir_ollama", side_effect=AssertionError("chamou o Ollama")), \
                mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:9"}):
            estado = run.executar(["dados", "atributos"], "t1")
        self.assertEqual(estado["atributos"]["embeddingCalculados"], 0)
        self.assertTrue((self.trab("t1") / "features.jsonl").is_file())

    def test_itens_sem_atributos_e_sem_ollama_param_cedo_e_dizem_o_que_fazer(self):
        copiar_lote(self.entrada / "a", bases_n=4)  # sem features.jsonl: todos precisam do Ollama
        n = len(ler(self.entrada / "a" / "labelled-silver.jsonl"))
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:9"}):
            with self.assertRaises(run.ErroDePipeline) as ctx:
                run.executar(["dados", "atributos"], "t1")
        mensagem = str(ctx.exception)
        self.assertIn(f"{n} itens não têm os atributos de embedding", mensagem)
        self.assertIn("a: " + str(n), mensagem)
        self.assertIn("docker compose --profile embeddings run --rm ollama-modelo", mensagem)
        self.assertIn("docker compose run --rm pipeline", mensagem)
        self.assertNotIn("serve.sh", mensagem)
        # Parou antes de calcular ou gravar qualquer coisa.
        self.assertFalse((self.entrada / "a" / "features.jsonl").exists())
        self.assertFalse((self.trab("t1") / "features.jsonl").exists())

    def test_so_um_item_novo_sem_ollama_diz_que_falta_um(self):
        copiar_lote(self.entrada / "a", bases_n=4, sem_cache=False)
        rotulos = ler(self.entrada / "a" / "labelled-silver.jsonl")
        novo = dict(rotulos[0], itemId="novo-1", question="Qual é a pergunta nova?", answer="uma resposta nova")
        gravar(self.entrada / "a" / "labelled-silver.jsonl", rotulos + [novo])
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:9"}):
            with self.assertRaisesRegex(run.ErroDePipeline, r"1 item não tem os atributos de embedding guardados \(a: 1\)"):
                run.executar(["dados", "atributos"], "t1")

    def test_os_lotes_commitados_trazem_todos_os_atributos_de_embedding(self):
        for nome in ("go-sem-filtro", "python-filtrado"):
            pasta = REPO / "data" / "input" / nome
            rotulos = ler(pasta / "labelled-silver.jsonl")
            bases = {b["question"]["id"]: b["question"] for b in ler(pasta / "base-questions.jsonl")}
            cache = {l["itemId"]: l for l in ler(pasta / "features.jsonl")}
            self.assertEqual({r["itemId"] for r in rotulos} - set(cache), set(), nome)
            for r in rotulos:
                linha = cache[r["itemId"]]
                self.assertEqual(len(linha["features"]), 8, nome)
                self.assertEqual(linha["textSha"], embeddings.texto_sha(bases[r["baseId"]], r), nome)

    def test_ollama_so_sobe_no_perfil_embeddings(self):
        texto = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
        for servico in ("ollama", "ollama-modelo"):
            self.assertIn(f"  {servico}:\n    image: ollama/ollama:0.13.0\n    profiles: [embeddings]\n", texto)
        pipeline = texto[texto.index("  pipeline:"):texto.index("  mlflow:")]
        self.assertNotIn("ollama-modelo", pipeline)  # o `docker compose up` não espera nem baixa o modelo
        self.assertNotIn("service_completed_successfully", pipeline)

    def test_erro_de_script_mostra_o_fim_da_saida_dele(self):
        with self.assertRaises(run.ErroDePipeline) as e:
            run.rodar(["-c", "import sys; print('linha de saida'); sys.stderr.write('explodiu no passo\\n'); sys.exit(3)"])
        self.assertIn("código 3", str(e.exception))
        self.assertIn("explodiu no passo", str(e.exception))

    def test_passo_sem_dados_pede_o_passo_dados(self):
        with self.assertRaisesRegex(run.ErroDePipeline, "passo dados"):
            run.executar(["treino"])

    def execucao(self, rodada, falha_em=None):
        copiar_lote(self.entrada / "a")
        with FalsoPasso(falha_em) as falso:
            try:
                run.executar([p for p in run.PASSOS if p != "inferencia"], rodada, embutir=FalsoOllama())
            except run.ErroDePipeline:
                pass
        return falso

    def status(self):
        return json.loads((self.dados / "pipeline-status.json").read_text(encoding="utf-8"))

    def test_execucao_completa_publica_tudo_e_o_status_fica_ok(self):
        self.execucao("boa")
        for nome in run.PUBLICADOS:
            self.assertEqual((self.dados / nome).read_text(encoding="utf-8").strip().splitlines()[0][:3] != "", True)
        publicado = json.loads((self.dados / "pipeline-run.json").read_text(encoding="utf-8"))
        self.assertEqual(publicado["rodada"], "boa")
        self.assertEqual(self.status()["situacao"], "ok")
        self.assertEqual([p["situacao"] for p in self.status()["passos"]], ["ok"] * 7)

    def test_falha_no_meio_nao_troca_os_resultados_da_ultima_execucao_completa(self):
        self.execucao("boa")
        antes = {n: (self.dados / n).read_bytes() for n in run.PUBLICADOS}
        antes_estado = (self.dados / "pipeline-run.json").read_bytes()
        falso = self.execucao("ruim", falha_em="mlflow")
        self.assertNotIn("registro", falso.rodados)
        self.assertNotIn("publicar", falso.rodados)
        self.assertEqual({n: (self.dados / n).read_bytes() for n in run.PUBLICADOS}, antes)
        self.assertEqual((self.dados / "pipeline-run.json").read_bytes(), antes_estado)
        st = self.status()
        self.assertEqual((st["situacao"], st["rodada"]), ("falhou", "ruim"))
        self.assertIn("mlflow quebrou", st["erro"])
        self.assertEqual({p["passo"]: p["situacao"] for p in st["passos"]}["mlflow"], "falhou")
        self.assertEqual({p["passo"]: p["situacao"] for p in st["passos"]}["publicar"], "pendente")

    def test_publicar_recusa_quando_um_passo_nao_terminou(self):
        copiar_lote(self.entrada / "a")
        run.executar(["dados"], "parcial")
        with self.assertRaisesRegex(run.ErroDePipeline, "não publiquei"):
            run.executar(["publicar"], "parcial")
        self.assertFalse((self.dados / "pipeline-run.json").exists())

    def test_status_ao_vivo_marca_o_passo_atual(self):
        copiar_lote(self.entrada / "a")
        vistos = []

        def espiar(ctx):
            vistos.append(json.loads((ctx["dados"] / "pipeline-status.json").read_text(encoding="utf-8")))
            return {}

        original = run.FUNCOES["atributos"]
        run.FUNCOES["atributos"] = espiar
        try:
            run.executar(["dados", "atributos"], "vivo")
        finally:
            run.FUNCOES["atributos"] = original
        (st,) = vistos
        self.assertEqual((st["situacao"], st["passoAtual"]), ("rodando", "atributos"))
        situacoes = {p["passo"]: p["situacao"] for p in st["passos"]}
        self.assertEqual((situacoes["dados"], situacoes["atributos"], situacoes["treino"]), ("ok", "rodando", "pendente"))

    def test_inferencia_pulada_aparece_como_pulada_e_a_execucao_fica_ok(self):
        def pular(ctx):
            ctx["estado"]["inferencia"] = {"pulado": True, "motivo": "a API serve outro modelo"}
            return ctx["estado"]["inferencia"]

        original = run.FUNCOES["inferencia"]
        run.FUNCOES["inferencia"] = pular
        self.addCleanup(run.FUNCOES.__setitem__, "inferencia", original)
        with mock.patch.dict(os.environ, {"LOGBOOK_API_URL": "http://api"}):
            copiar_lote(self.entrada / "a")
            with FalsoPasso():
                run.executar(list(run.PASSOS), "pulada", embutir=FalsoOllama())
        st = self.status()
        passos = {p["passo"]: p for p in st["passos"]}
        self.assertEqual(passos["inferencia"]["situacao"], "pulado")
        self.assertIn("outro modelo", passos["inferencia"]["motivo"])
        self.assertEqual(st["situacao"], "ok")
        publicado = json.loads((self.dados / "pipeline-run.json").read_text(encoding="utf-8"))
        self.assertTrue(publicado["passos"]["inferencia"]["pulado"])

    def test_so_ficam_as_ultimas_execucoes_de_trabalho(self):
        copiar_lote(self.entrada / "a")
        for n in range(run.EXECUCOES_GUARDADAS + 2):
            run.executar(["dados"], f"r{n}")
            os.utime(self.trab(f"r{n}"), (n + 1, n + 1))
        self.assertEqual(len([p for p in (self.dados / ".work").iterdir()]), run.EXECUCOES_GUARDADAS)

    def rodar_main(self, *args, treinar=None):
        antes = os.environ.get("TREINAR")
        if treinar is None:
            os.environ.pop("TREINAR", None)
        else:
            os.environ["TREINAR"] = treinar
        self.addCleanup(lambda: os.environ.pop("TREINAR", None) if antes is None else os.environ.__setitem__("TREINAR", antes))
        saida = io.StringIO()
        with contextlib.redirect_stdout(saida):
            run.main(list(args))
        return saida.getvalue()

    def test_sem_treino_nao_toca_em_nada_e_diz_que_pulou(self):
        self.dados.mkdir(parents=True)
        (self.dados / "pipeline-run.json").write_text('{"rodada": "antiga"}', encoding="utf-8")
        (self.dados / "validity-report.json").write_text("{}", encoding="utf-8")
        for argumentos, env in ((("--sem-treino",), None), ((), "0"), ((), "false"), ((), "não")):
            texto = self.rodar_main(*argumentos, treinar=env)
            self.assertIn("treino desligado", texto)
            self.assertIn("última execução", texto)
        self.assertEqual(sorted(p.name for p in self.dados.iterdir()), ["pipeline-run.json", "validity-report.json"])
        self.assertEqual((self.dados / "pipeline-run.json").read_text(encoding="utf-8"), '{"rodada": "antiga"}')

    def test_sem_treino_e_sem_execucao_anterior_avisa(self):
        self.assertIn("ainda não há nenhuma execução", self.rodar_main(treinar="0"))

    def test_no_training_nao_depende_do_pipeline_nem_do_ollama(self):
        linhas = (REPO / "docker-compose.yml").read_text(encoding="utf-8").splitlines()
        inicio = linhas.index("  no-training:")
        bloco = []
        for linha in linhas[inicio + 1:]:
            if linha.startswith("  ") and not linha.startswith("   "):
                break
            bloco.append(linha)
        texto = "\n".join(bloco)
        self.assertIn("profiles: [no-training]", texto)  # `docker compose up` sozinho continua treinando
        dependencias = [l.strip().rstrip(":") for l in bloco if l.startswith("      ") and l.rstrip().endswith(":")]
        self.assertEqual(sorted(dependencias), ["airflow", "api", "dashboard", "mlflow"])

    def test_o_padrao_continua_sendo_treinar(self):
        self.addCleanup(os.environ.pop, "TREINAR", None)
        os.environ.pop("TREINAR", None)
        self.assertFalse(run.treino_desligado())
        for valor in ("1", "true", "sim", ""):
            os.environ["TREINAR"] = valor
            self.assertFalse(run.treino_desligado(), valor)
        os.environ.pop("TREINAR", None)
        self.assertTrue(run.treino_desligado(sem_treino=True))

    def test_os_dados_do_repositorio_reproduzem_as_features_commitadas(self):
        os.environ["INPUT_DIR"] = str(REPO / "data" / "input")
        run.executar(["dados", "atributos"], "real", embutir=FalsoOllama())
        feitos = {l["itemId"]: l for l in ler(self.trab("real") / "features.jsonl")}
        referencia = {l["itemId"]: l for l in ler(REPO / "data" / "silver" / "lote-14b-py-juiz" / "features.jsonl")}
        self.assertEqual(set(feitos), set(referencia))
        pior = max(abs(a - b) for k in referencia for a, b in zip(feitos[k]["features"], referencia[k]["features"]))
        self.assertLess(pior, 1e-9)
        # O silver commitado em data/silver/ foi treinado com a regra antiga (humana); o pipeline usa a completa.
        regras = {r["itemId"]: r["judgeRules"] for n in ("go-sem-filtro", "python-filtrado")
                  for r in ler(REPO / "data" / "input" / n / "labelled-silver.jsonl")}
        self.assertTrue(all(referencia[k]["invalid"] == (not regras[k]["humana"]) for k in referencia))
        self.assertTrue(all(feitos[k]["invalid"] == (not regras[k]["completa"]) for k in referencia))



class RegistroTest(unittest.TestCase):
    def registrar(self, registro, sha="abc", regra=(True, "passou"), regra_prod=(False, "silver"), atributos=None):
        ctx = {"estado": {"mlflow": {"runId": "r" * 32}, "treino": {"modeloSha256": sha},
                          "atributos": atributos or {}}}
        with mock.patch.object(run, "abrir_registro", return_value=(registro, registro)), \
                mock.patch.object(run, "regra_de_staging", return_value=regra), \
                mock.patch.object(run, "regra_de_production", return_value=regra_prod), \
                contextlib.redirect_stdout(io.StringIO()):
            return run.passo_registro(ctx), ctx

    def test_modelo_novo_vira_versao_nova_marcada_com_o_sha(self):
        registro = FalsoRegistro([FalsaVersao(1, tags={"modelo_sha256": "outro"}, current_stage="Production")])
        resultado, ctx = self.registrar(registro, regra_prod=(True, "ok"))
        self.assertEqual(len(registro.versoes), 2)
        self.assertEqual(registro.versoes[1].tags["modelo_sha256"], "abc")
        self.assertEqual((resultado["versao"], resultado["estagio"], resultado["reutilizada"]), ("2", "Staging", False))
        self.assertEqual(ctx["estado"]["registro"], resultado)

    def test_sem_production_ainda_primeira_versao_valida_vai_para_production(self):
        registro = FalsoRegistro()
        resultado, _ = self.registrar(registro, regra=(True, "ok"), regra_prod=(True, "ok"))
        self.assertEqual((resultado["versao"], resultado["estagio"], resultado["reutilizada"]),
                         ("1", "Production", False))

    def test_sem_production_mas_falha_regra_de_production_fica_em_staging(self):
        registro = FalsoRegistro()
        resultado, _ = self.registrar(registro, regra=(True, "ok"), regra_prod=(False, "silver"))
        self.assertEqual((resultado["versao"], resultado["estagio"], resultado["reutilizada"]),
                         ("1", "Staging", False))

    def test_o_mesmo_modelo_reusa_a_versao_e_mantem_o_estagio(self):
        registro = FalsoRegistro([FalsaVersao(1, tags={"modelo_sha256": "abc"}, current_stage="Production"),
                                  FalsaVersao(2, tags={"modelo_sha256": "outro"})])
        resultado, _ = self.registrar(registro)
        self.assertEqual(len(registro.versoes), 2)  # nenhuma versão nova
        self.assertEqual(registro.transicoes, [])  # o estágio dado por uma pessoa fica
        self.assertEqual((resultado["versao"], resultado["estagio"], resultado["reutilizada"]), ("1", "Production", True))

    def test_modelo_com_atributos_de_estudo_nunca_vai_para_staging(self):
        for atributos in ({"flagsDeErro": True}, {"resolvedor": True}):
            registro = FalsoRegistro()
            resultado, _ = self.registrar(registro, atributos=atributos)
            self.assertEqual(len(registro.versoes), 1)
            self.assertEqual(registro.transicoes, [])
            self.assertEqual(resultado["estagio"], "None")
            self.assertIn("estudo", resultado["regra"])

    def test_rodar_duas_vezes_com_os_mesmos_dados_cria_uma_versao_so(self):
        registro = FalsoRegistro()
        self.registrar(registro)
        segundo, _ = self.registrar(registro)
        self.assertEqual(len(registro.versoes), 1)
        self.assertTrue(segundo["reutilizada"])



NOMES_8 = ["cos_question_stem", "cos_answer_correct"]
NOMES_42 = NOMES_8 + ["lex_comprimento"]


class InferenciaTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dados = Path(self.tmp.name)
        (self.dados / "feature-names.txt").write_text("\n".join(NOMES_42) + "\n", encoding="utf-8")
        gravar(self.dados / "features.jsonl", [{"itemId": "t1", "split": "test", "features": [0.1, 0.2, 0.3]},
                                               {"itemId": "d1", "split": "dev", "features": [0.1, 0.2, 0.3]}])
        self.ctx = {"dados": self.dados, "estado": {"rodada": "r1"}}

    def inferir(self, servido, processar=None):
        import inferir

        processar = processar or mock.Mock(return_value={"r1.jsonl": (1, 0)})
        with mock.patch.dict(os.environ, {"LOGBOOK_API_URL": "http://api"}), \
                mock.patch.object(run, "esperar_api"), \
                mock.patch.object(run, "requisitar", return_value=servido), \
                mock.patch.object(inferir, "processar", processar), \
                contextlib.redirect_stdout(io.StringIO()):
            return run.passo_inferencia(self.ctx), processar

    def test_production_com_outros_atributos_pula_sem_falhar(self):
        servido = {"modelSource": "registry:logbook-enem-validade/Production", "modelVersion": "2",
                   "featureNames": NOMES_8}
        resultado, processar = self.inferir(servido)
        processar.assert_not_called()
        self.assertTrue(resultado["pulado"])
        self.assertEqual(resultado["modelVersion"], "2")
        self.assertIn("versão 2 em Production", resultado["motivo"])
        self.assertIn("esperam a promoção", resultado["motivo"])
        self.assertEqual(self.ctx["estado"]["inferencia"], resultado)

    def test_registra_a_versao_que_pontuou(self):
        servido = {"modelSource": "registry:logbook-enem-validade/Production", "modelVersion": "3",
                   "featureNames": NOMES_42}
        resultado, processar = self.inferir(servido)
        processar.assert_called_once()
        self.assertEqual(resultado, {"inferencias": 1, "modelSource": servido["modelSource"], "modelVersion": "3"})
        self.assertEqual(self.ctx["estado"]["inferencia"], resultado)


if __name__ == "__main__":
    unittest.main()
