#!/usr/bin/env python3
"""Pipeline principal da trilha de ML, de ponta a ponta, com um comando.

  docker compose up --build       # roda o pipeline e sobe MLflow, API, Airflow e dashboard
  python3 src/pipeline/run.py     # só o pipeline, na máquina (pip install -r requirements.txt)

Passos, nesta ordem (`--passo NOME` roda um só; o Airflow usa isso, uma tarefa por passo):

  dados       lê e confere os lotes de data/input/ (cada pasta com labelled.jsonl e base-questions.jsonl) e
              define quem é inválida: a regra `completa` do juiz (src/enem/juiz.py) quando a linha traz os campos
              dele, senão o questaoValida da linha
  atributos   os 8 atributos de embedding (guardados no lote; Ollama só para itens sem eles) e os 34 lexicais -> data/features.jsonl
  treino      baselines e 6 famílias, grade, k-fold agrupado, leave-one-group-out, teste 2024 -> validity-*.json
  filtro      avaliação com e sem o modelo e Best-of-N -> filtro-eval.json
  mlflow      rodadas nos experimentos de baseline, comparação, hiperparâmetros e do modelo
  registro    registra a rodada no Model Registry e tenta Staging (Production é decisão de uma pessoa); o mesmo
              modelo (mesmo SHA-256) reusa a versão que já existe, com o estágio dela
  publicar    só se todos os passos acima deram certo: troca, de uma vez, os resultados de data/ pelos desta execução
  inferencia  manda os itens de teste para a API (só com LOGBOOK_API_URL); o dashboard mostra o que ela gravou. A API
              serve a versão em Production: se ela lê outros atributos que os desta execução, o passo é pulado
              (não falha) até a promoção, e o estado guarda qual versão pontuou ou por que pulou

Execução segura: tudo é feito em data/.work/<execução>/ e só o passo publicar toca nos resultados de data/. Se um
passo falhar, os resultados da última execução completa continuam valendo. Enquanto roda, o pipeline escreve
data/pipeline-status.json (passo atual, situação de cada passo) e data/pipeline-run.log, que o dashboard mostra.

Trocar os dados é só trocar o que está em data/input/ (ou apontar INPUT_DIR para outra pasta) e rodar de
novo. Os atributos de embedding de itens que já os têm (features.jsonl do lote, por itemId e textSha) não são
recalculados e, se todos os itens já os têm, o Ollama nem é chamado. Só itens sem eles precisam do Ollama (no Compose, o
perfil opcional `embeddings`); sem ele, o passo para cedo e diz quantos itens faltam e qual comando usar.
Cada execução grava data/pipeline-run.json, que o dashboard mostra, e uma cópia dos resultados em
data/evals/enem/<rodada>-pipeline/.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
for sub in ("src", "src/enem", "src/mlflow", "src/geracao", "dags"):
    sys.path.insert(0, str(RAIZ / sub))

import juiz  # noqa: E402 - a regra do rótulo mora lá (ADR 0019)

PASSOS = ("dados", "atributos", "treino", "filtro", "mlflow", "registro", "publicar", "inferencia")
PUBLICADOS = ("features.jsonl", "feature-names.txt", "validity-report.json", "validity-model.json", "enem-eval.json",
              "filtro-eval.json")
ARQUIVOS_ROTULOS = ("labelled.jsonl", "labelled-silver.jsonl")
CAMPOS = ("itemId", "baseId", "split", "area", "question", "answer")
ESTADO = "pipeline-run.json"  # o resultado publicado; durante a execução o estado fica em .work/<execução>/estado.json
STATUS = "pipeline-status.json"
LOG = "pipeline-run.log"
EXECUCOES_GUARDADAS = 3
MODELO_ENEM = "logbook-enem-validade"


class ErroDePipeline(Exception):
    """Problema que a pessoa resolve (dado faltando, serviço fora do ar), com uma mensagem que diz o quê."""


def pastas():
    dados = Path(os.environ.get("DATA_DIR") or RAIZ / "data")
    return dados, Path(os.environ.get("INPUT_DIR") or dados / "input")


def ler_jsonl(caminho):
    caminho = Path(caminho)
    if not caminho.is_file():
        return []
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def gravar_jsonl(caminho, linhas):
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        for linha in linhas:
            f.write(json.dumps(linha, ensure_ascii=False) + "\n")


def gravar_json(caminho, valor):
    """Grava e troca de uma vez: quem lê (o dashboard) nunca vê o arquivo pela metade."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(f".{caminho.name}.tmp")
    temporario.write_text(json.dumps(valor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporario, caminho)


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for pedaco in iter(lambda: f.read(1 << 20), b""):
            h.update(pedaco)
    return h.hexdigest()


def agora():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- dados

class Lote:
    def __init__(self, pasta):
        self.pasta = Path(pasta)
        self.nome = self.pasta.name
        self.rotulos = next((self.pasta / a for a in ARQUIVOS_ROTULOS if (self.pasta / a).is_file()), None)
        self.bases = self.pasta / "base-questions.jsonl"
        self.cache = self.pasta / "features.jsonl"


def descobrir(entrada):
    """Os lotes de `entrada`: cada subpasta com labelled.jsonl (ou labelled-silver.jsonl), ou a própria pasta."""
    entrada = Path(entrada)
    if not entrada.is_dir():
        raise ErroDePipeline(f"a pasta de entrada {entrada} não existe (veja data/input/README.md)")
    candidatas = [entrada] if any((entrada / a).is_file() for a in ARQUIVOS_ROTULOS) else \
        sorted(p for p in entrada.iterdir() if p.is_dir())
    lotes = [Lote(p) for p in candidatas]
    lotes = [l for l in lotes if l.rotulos is not None]
    if not lotes:
        raise ErroDePipeline(f"nenhum lote em {entrada}: cada pasta precisa de labelled.jsonl (ou labelled-silver.jsonl) "
                             "e base-questions.jsonl (veja data/input/README.md)")
    for l in lotes:
        if not l.bases.is_file():
            raise ErroDePipeline(f"o lote {l.nome} não tem base-questions.jsonl")
    return lotes


def origem_dos_rotulos(linhas):
    """human ou silver. Silver (veredito do verificador) nunca se mistura com rótulos humanos (ADR 0015)."""
    origens = {l.get("labelSource") or "human" for l in linhas}
    if len(origens) > 1:
        raise ErroDePipeline(f"rótulos de origens diferentes na mesma execução ({', '.join(sorted(origens))}): "
                             "rótulos silver nunca se misturam com humanos; separe em execuções diferentes")
    origem = origens.pop() if origens else "human"
    if origem not in ("human", "silver"):
        raise ErroDePipeline(f"labelSource desconhecido: {origem!r} (use human ou silver)")
    return origem


def rotulos_do_lote(lote):
    linhas = ler_jsonl(lote.rotulos)
    for n, linha in enumerate(linhas, 1):
        faltam = [c for c in CAMPOS if c not in linha] + (["questaoValida"] if "questaoValida" not in linha else [])
        if faltam:
            raise ErroDePipeline(f"{lote.rotulos}, linha {n}: faltam os campos {', '.join(faltam)}")
        if linha["split"] not in ("dev", "test"):
            raise ErroDePipeline(f"{lote.rotulos}, linha {n}: split deve ser dev ou test, veio {linha['split']!r}")
    return linhas


# O estado guarda só a chave da regra; o painel (app/metrics.py) a traduz em texto simples.
FONTE_DO_ROTULO = "questaoValida"  # a linha não traz os campos do juiz: vale o que o lote já diz


def rotulo_valido(rotulo, regra=juiz.REGRA_PADRAO):
    """(válida, de onde veio) para uma linha de labelled*.jsonl: a regra do juiz sobre os campos do veredito
    quando a linha os traz; senão `questaoValida` da linha (rótulo humano sem as colunas extras, outro lote).
    O rótulo nunca vem do cache de atributos."""
    veredito = juiz.veredito_do_rotulo(rotulo, regra)
    if veredito is None:
        return bool(rotulo["questaoValida"]), FONTE_DO_ROTULO
    return veredito, regra


def resumo_do_rotulo(linhas, regra=juiz.REGRA_PADRAO):
    """Qual regra definiu as questões inválidas de um lote: o nome da regra, `questaoValida` ou `mista`."""
    fontes = {rotulo_valido(l, regra)[1] for l in linhas}
    return fontes.pop() if len(fontes) == 1 else ("mista" if fontes else FONTE_DO_ROTULO)


def passo_dados(ctx):
    lotes = descobrir(ctx["entrada"])
    todas, resumo = [], []
    regras = set()
    for l in lotes:
        linhas = rotulos_do_lote(l)
        todas += linhas
        bases = {b["question"]["id"] for b in ler_jsonl(l.bases)}
        sem_base = sorted({x["baseId"] for x in linhas} - bases)
        if sem_base:
            raise ErroDePipeline(f"lote {l.nome}: questões-base fora de base-questions.jsonl: {', '.join(sem_base[:3])}")
        invalidas = sum(1 for x in linhas if not rotulo_valido(x)[0])
        regra_do_lote = resumo_do_rotulo(linhas)
        regras.add(regra_do_lote)
        resumo.append({"lote": l.nome, "itens": len(linhas), "invalidos": invalidas, "regraDoRotulo": regra_do_lote,
                       "labelsSha256": sha256(l.rotulos)[:16], "baseSha256": sha256(l.bases)[:16]})
        print(f"  {l.nome}: {len(linhas)} itens ({invalidas} inválidos, regra {regra_do_lote}), "
              f"{sum(1 for x in linhas if x['split'] == 'test')} no teste")
    origem = origem_dos_rotulos(todas)
    for sp in ("dev", "test"):
        if not any(x["split"] == sp for x in todas):
            raise ErroDePipeline(f"nenhum item com split {sp}: o treino precisa dos dois (dev e test)")
    ctx["estado"].update({"lotes": resumo, "labelSource": origem, "itens": len(todas),
                          "regraDoRotulo": regras.pop() if len(regras) == 1 else "mista",
                          "entrada": str(ctx["entrada"])})
    if origem == "silver":
        print("  rótulos silver: teste do pipeline, o resultado não é do projeto (ADR 0015)")
    return ctx["estado"]


# ---------------------------------------------------------------- atributos

def linha_de_atributos(rotulo, features8, lote):
    return {"itemId": rotulo["itemId"], "baseId": rotulo["baseId"], "split": rotulo["split"], "area": rotulo["area"],
            "model": rotulo.get("model", ""), "features": features8, "invalid": not rotulo_valido(rotulo)[0],
            "labelSource": rotulo.get("labelSource") or "human", "lote": lote}


def cache_do_lote(lote, rotulos, bases, FEATURE_NAMES, embeddings):
    """O cache de atributos de embedding do lote: {itemId: [8 atributos]} só dos itens cujo texto não mudou."""
    antigas = ler_jsonl(lote.cache)
    por_base = {b["question"]["id"]: b["question"] for b in bases}
    atuais = {r["itemId"]: embeddings.texto_sha(por_base.get(r["baseId"]), r) for r in rotulos}
    # O vetor guardado só vale se o texto do item é o mesmo de quando foi calculado; um lote que reusa
    # itemId com outro texto é recalculado. Linhas sem a marca (do `classify-features` do Go) são aceitas.
    cache = {l["itemId"]: l["features"][:len(FEATURE_NAMES)] for l in antigas
             if l.get("textSha") in (None, atuais.get(l["itemId"]))}
    return antigas, atuais, cache


def exigir_ollama(faltam):
    """Antes de calcular, confere que o Ollama responde; se não, para com a mensagem do que fazer.

    `faltam` é {nome do lote: quantos itens sem atributos}. Só é chamada quando há itens sem cache: com tudo em
    cache o Ollama nunca é tocado (nem precisa existir)."""
    import embeddings

    try:
        embeddings.embutir_ollama(["teste"], timeout=15)
    except RuntimeError as erro:
        total = sum(faltam.values())
        lotes = ", ".join(f"{nome}: {n}" for nome, n in faltam.items())
        raise ErroDePipeline(
            f"{total} {'item não tem' if total == 1 else 'itens não têm'} os atributos de embedding guardados ({lotes}) "
            f"e o cálculo precisa do Ollama com o modelo {embeddings.MODELO}.\n{erro}\n"
            "Depois de subir o Ollama, rode o pipeline de novo (docker compose run --rm pipeline). "
            "Os lotes que já trazem features.jsonl completo, como os de data/input/ do repositório, não precisam dele.") from erro


def com_flags_de_erro():
    """ATRIBUTOS_ERROS=1 acrescenta as flags por tipo de erro (src/enem/atributos_erros.py). Desligado por padrão:
    o app ainda não as calcula, então o modelo publicado continua com os atributos que ele sabe montar."""
    return os.environ.get("ATRIBUTOS_ERROS", "").strip().lower() in ("1", "sim", "true", "yes")


def com_resolvedor():
    """ATRIBUTOS_RESOLVEDOR=1 acrescenta as respostas de um LLM que resolve cada item sem o gabarito
    (src/enem/resolvedor.py, guardadas em resolvedor.jsonl de cada lote). Só treino e estudo: o app não faz a chamada."""
    return os.environ.get("ATRIBUTOS_RESOLVEDOR", "").strip().lower() in ("1", "sim", "true", "yes")


def juizes():
    """ATRIBUTOS_JUIZ=<juiz>[,<juiz>...] (ou 1/painel) acrescenta os vereditos guardados de juízes LLM
    (src/enem/atributos_juiz.py, juizes/<juiz>.jsonl de cada lote). ADR 0029."""
    import atributos_juiz
    return atributos_juiz.juizes_pedidos()


def passo_atributos(ctx):
    import atributos_lexicais as lexicais
    import embeddings
    from exportar import FEATURE_NAMES

    lotes = []
    for lote in descobrir(ctx["entrada"]):
        rotulos, bases = rotulos_do_lote(lote), ler_jsonl(lote.bases)
        antigas, atuais, cache = cache_do_lote(lote, rotulos, bases, FEATURE_NAMES, embeddings)
        lotes.append((lote, rotulos, bases, antigas, atuais, cache))
    faltam = {lote.nome: len(embeddings.sem_cache(rotulos, cache)) for lote, rotulos, _, _, _, cache in lotes}
    faltam = {nome: n for nome, n in faltam.items() if n}
    embutir = ctx.get("embutir")
    if faltam and embutir is None:
        exigir_ollama(faltam)  # falha logo, antes de qualquer cálculo, com o comando para subir o Ollama
    embutir = embutir or embeddings.embutir_ollama
    saida, calculados = [], 0
    for lote, rotulos, bases, antigas, atuais, cache in lotes:
        completos, novos = embeddings.completar(rotulos, bases, cache, embutir)
        calculados += novos
        if novos:  # o cache do lote guarda só os 8 atributos de embedding, para a próxima execução
            refeitos = {r["itemId"] for r in rotulos if r["itemId"] not in cache}
            gravar_jsonl(lote.cache, [l for l in antigas if l["itemId"] not in refeitos] + [
                {"itemId": r["itemId"], "baseId": r["baseId"], "split": r["split"], "area": r["area"],
                 "model": r.get("model", ""), "features": completos[r["itemId"]], "textSha": atuais[r["itemId"]]}
                for r in rotulos if r["itemId"] in refeitos])
        # `invalid` vem sempre do rótulo atual (a regra do juiz sobre os campos da linha), nunca do cache.
        linhas = [linha_de_atributos(r, completos[r["itemId"]], lote.nome) for r in rotulos]
        saida += lexicais.aumentar(linhas, rotulos, bases, lote.nome)
        print(f"  {lote.nome}: {len(rotulos)} itens, {novos} com atributos de embedding calculados agora"
              + ("" if novos else " (todos já estavam guardados em features.jsonl, sem Ollama)"))
    if not saida:
        raise ErroDePipeline("nenhum item com atributos")
    nomes = [*FEATURE_NAMES, *lexicais.NOMES]
    if com_flags_de_erro():
        import atributos_erros as erros
        por_base = {b["question"]["id"]: b["question"] for _, _, bases, _, _, _ in lotes for b in bases}
        por_item = {r["itemId"]: r for _, rotulos, _, _, _, _ in lotes for r in rotulos}
        for linha in saida:
            item = por_item[linha["itemId"]]
            linha["features"] = list(linha["features"]) + erros.atributos(item, por_base[item["baseId"]])
        nomes += list(erros.NOMES_ERROS)
    if com_resolvedor():
        import resolvedor
        respostas, chaves = {}, {}
        for lote, rotulos, _, _, _, _ in lotes:
            arquivo = lote.pasta / resolvedor.ARQUIVO
            if not arquivo.is_file():
                raise ErroDePipeline(f"ATRIBUTOS_RESOLVEDOR=1, mas o lote {lote.nome} não tem {resolvedor.ARQUIVO}: "
                                     f"rode python3 src/enem/resolvedor.py rodar --lote {lote.pasta} --modelo <modelo>")
            respostas.update({l["itemId"]: l for l in resolvedor.ler_jsonl(arquivo) if "erro" not in l})
            chaves.update({r["itemId"]: r.get("derivedKey") for r in rotulos})
        for linha in saida:
            linha["features"] = list(linha["features"]) + resolvedor.atributos(respostas.get(linha["itemId"]),
                                                                              chaves.get(linha["itemId"]))
        nomes += list(resolvedor.NOMES_RESOLVEDOR)
    pedidos = juizes()
    if pedidos:
        import atributos_juiz
        if atributos_juiz.base_enxuta() and not com_flags_de_erro() and not com_resolvedor():
            manter = [i for i, n in enumerate(nomes) if n in atributos_juiz.ATRIBUTOS_BASE_ENXUTOS]
            nomes = [nomes[i] for i in manter]
            for linha in saida:
                linha["features"] = [linha["features"][i] for i in manter]
        chaves = {r["itemId"]: r.get("derivedKey") for _, rotulos, _, _, _, _ in lotes for r in rotulos}
        raciocinio, cego = {}, {}
        for juiz in pedidos:
            vereditos = {}
            for lote, _, _, _, _, _ in lotes:
                arquivo = lote.pasta / atributos_juiz.PASTA / f"{juiz}.jsonl"
                if not arquivo.is_file():
                    raise ErroDePipeline(f"ATRIBUTOS_JUIZ pede o juiz {juiz}, mas o lote {lote.nome} não tem {arquivo}: "
                                         f"rode python3 src/enem/juiz.py rotular e grave o judgements.jsonl ali")
                vereditos.update(atributos_juiz.ler(arquivo))
            # O app precisa chamar o juiz do mesmo jeito que os vereditos de treino saíram (com ou sem raciocínio, cego ou não).
            raciocinio[juiz] = all(v.get("pensar", True) for v in vereditos.values())
            cego[juiz] = bool(vereditos) and all(v.get("cego", False) for v in vereditos.values())
            for linha in saida:
                linha["features"] = list(linha["features"]) + atributos_juiz.atributos(
                    vereditos.get(linha["itemId"]), chaves.get(linha["itemId"]))
        nomes += atributos_juiz.nomes(pedidos)
    gravar_jsonl(ctx["trabalho"] / "features.jsonl", saida)
    (ctx["trabalho"] / "feature-names.txt").write_text("\n".join(nomes) + "\n", encoding="utf-8", newline="\n")
    ctx["estado"]["atributos"] = {"itens": len(saida), "colunas": len(nomes), "flagsDeErro": com_flags_de_erro(),
                                  "resolvedor": com_resolvedor(), "juizes": pedidos,
                                  "juizRaciocinio": raciocinio if pedidos else {},
                                  "juizCego": cego if pedidos else {},
                                  "embeddingCalculados": calculados,
                                  "featuresSha256": sha256(ctx["trabalho"] / "features.jsonl")}
    return ctx["estado"]["atributos"]


# ---------------------------------------------------------------- treino e avaliação

def pasta_da_rodada(ctx, base="enem"):
    return ctx["trabalho"] / "evals" / base / f"{ctx['estado']['rodada']}-pipeline"


def passo_treino(ctx):
    import treino

    d = ctx["trabalho"]
    origem = ctx["estado"].get("labelSource") or origem_dos_rotulos(
        [r for l in descobrir(ctx["entrada"]) for r in rotulos_do_lote(l)])
    argumentos = ["--features", str(d / "features.jsonl"), "--nomes", str(d / "feature-names.txt"),
                  "--modelo", str(d / "validity-model.json"), "--relatorio", str(d / "validity-report.json"),
                  "--avaliacao", str(d / "enem-eval.json"), "--label-source", origem]
    if ctx.get("rapido"):
        argumentos += ["--sem-aninhada", "--n-boot", "0"]
    treino.main(argumentos)
    juiz_do_modelo = None
    if (ctx["estado"].get("atributos") or {}).get("juizes"):
        import atributos_juiz
        juizes_usados = ctx["estado"]["atributos"]["juizes"]
        e_cego = len(juizes_usados) == 1 and (ctx["estado"]["atributos"].get("juizCego") or {}).get(juizes_usados[0], False)
        juiz_do_modelo = atributos_juiz.metadados(juizes_usados, cego=e_cego)
        if juiz_do_modelo:
            juiz_do_modelo["raciocinio"] = (ctx["estado"]["atributos"].get("juizRaciocinio") or {}).get(
                juiz_do_modelo["nome"], True)
    # O app lê daqui qual juiz local chamar, com qual prompt, e de que regra saiu o limiar (ADR 0029).
    modelo = json.loads((d / "validity-model.json").read_text(encoding="utf-8"))
    relatorio = json.loads((d / "validity-report.json").read_text(encoding="utf-8"))
    for chave in ("thresholdRule", "acceptRateTarget"):
        if relatorio.get(chave) is not None:
            modelo[chave] = relatorio[chave]
    if juiz_do_modelo:
        modelo["juiz"] = juiz_do_modelo
    (d / "validity-model.json").write_text(json.dumps(modelo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rodada = pasta_da_rodada(ctx)
    rodada.mkdir(parents=True, exist_ok=True)
    for nome in ("validity-report.json", "validity-model.json", "enem-eval.json", "feature-names.txt"):
        shutil.copy2(d / nome, rodada / nome)
    notas = [f"# Execução do pipeline {ctx['estado']['rodada']}", "",
             f"- Logbook-ML: {commit()}",
             f"- Rótulos: {origem}, regra {ctx['estado'].get('regraDoRotulo', '—')}",
             f"- Dados: {', '.join(l['lote'] + ' (' + str(l['itens']) + ' itens)' for l in ctx['estado'].get('lotes', []))}",
             f"- SHA-256 do features.jsonl: {sha256(d / 'features.jsonl')}",
             f"- SHA-256 do validity-model.json: {sha256(d / 'validity-model.json')}",
             "- Comando: docker compose up --build  (ou python3 src/pipeline/run.py)"]
    (rodada / "NOTES.md").write_text("\n".join(notas) + "\n", encoding="utf-8")
    relatorio = json.loads((d / "validity-report.json").read_text(encoding="utf-8"))
    ctx["estado"]["treino"] = {"selecionado": relatorio["selected"], "labelSource": origem,
                               "regraDoRotulo": ctx["estado"].get("regraDoRotulo"),
                               "modeloSha256": sha256(d / "validity-model.json")}
    return ctx["estado"]["treino"]


def passo_filtro(ctx):
    d = ctx["trabalho"]
    rodada = pasta_da_rodada(ctx, "enem-filtro")
    rodada.mkdir(parents=True, exist_ok=True)
    comando = [sys.executable, str(RAIZ / "src" / "enem" / "avaliar_filtro.py"), "--features", str(d / "features.jsonl"),
               "--modelo", str(d / "validity-model.json"), "--saida", str(rodada / "filtro-eval.json"),
               "--commit", commit()]
    if ctx.get("rapido"):
        comando += ["--n-boot", "100"]
    rodar(comando[1:])
    shutil.copy2(rodada / "filtro-eval.json", d / "filtro-eval.json")
    (rodada / "NOTES.md").write_text(f"# Avaliação com e sem o modelo, execução {ctx['estado']['rodada']}\n\n"
                                     f"- Logbook-ML: {commit()}\n- SHA-256 do features.jsonl: {sha256(d / 'features.jsonl')}\n"
                                     f"- SHA-256 do validity-model.json: {sha256(d / 'validity-model.json')}\n",
                                     encoding="utf-8")
    return {"arquivo": "filtro-eval.json"}


def commit():
    from git_head import head

    try:
        return head(RAIZ)
    except (OSError, IndexError, SystemExit):
        return ""


# ---------------------------------------------------------------- MLflow e registro

def rodar(comando):
    """Roda um script do repositório e devolve o stdout (a saída também aparece no console)."""
    r = subprocess.run([sys.executable, *comando], capture_output=True, text=True, cwd=RAIZ)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        # O painel só mostra a mensagem do erro: ela leva o fim do que o script escreveu, não só o código de saída.
        fim = "\n".join((r.stderr or r.stdout).strip().splitlines()[-6:])
        raise ErroDePipeline(f"{Path(comando[0]).name} terminou com código {r.returncode}" + (f":\n{fim}" if fim else ""))
    return r.stdout


def passo_mlflow(ctx):
    import re

    d, rodada = ctx["trabalho"], pasta_da_rodada(ctx)
    nome = f"{ctx['estado']['rodada']}-pipeline"
    saida = rodar(["src/mlflow/log_run.py", "enem-train", "--dir", str(d), "--name", nome,
                   "--artifact", str(d / "validity-model.json"), "--artifact", str(rodada / "NOTES.md")])
    achou = re.search(r"rodada ([0-9a-f]{32}) registrada", saida)
    if not achou:
        raise ErroDePipeline("não achei o id da rodada do MLflow na saída do log_run.py")
    ctx["estado"]["mlflow"] = {"runId": achou.group(1), "nome": nome}
    rodar(["src/mlflow/log_experimentos.py", "--relatorio", str(d / "validity-report.json"), "--nome", nome])
    filtro = pasta_da_rodada(ctx, "enem-filtro")
    if (filtro / "filtro-eval.json").is_file():
        rodar(["src/mlflow/log_run.py", "enem-filter", "--dir", str(filtro), "--name", nome])
    return ctx["estado"]["mlflow"]


TAG_SHA = "modelo_sha256"  # o SHA-256 do validity-model.json de cada versão do Registry


def abrir_registro():
    """(mlflow, MlflowClient) já apontados para o tracking do repositório."""
    from common import setup

    mlflow = setup()
    from mlflow import MlflowClient

    return mlflow, MlflowClient()


def regra_de_staging(client, run_id):
    """(passa, motivo) da regra de Staging do ENEM para a rodada (registry.py)."""
    import registry

    return registry.rule("enem", "Staging", registry.run_metrics(client, "enem", run_id))


def regra_de_production(client, run_id):
    """(passa, motivo) da regra de Production do ENEM (só rótulos humanos; ADR 0015)."""
    import registry

    tags = client.get_run(run_id).data.tags
    if registry.silver_bloqueia(tags, "Production"):
        return False, "rótulos silver não entram em Production (ADR 0015)"
    return registry.rule("enem", "Production", registry.run_metrics(client, "enem", run_id))


def tem_production(client, nome):
    """True se já existe alguma versão em Production no Model Registry."""
    return any(v.current_stage == "Production" for v in client.search_model_versions(f"name='{nome}'"))


def versao_com_o_modelo(client, nome, sha):
    """A versão do Registry que já guarda este mesmo validity-model.json, ou None."""
    for v in client.search_model_versions(f"name='{nome}'"):
        if (v.tags or {}).get(TAG_SHA) == sha:
            return v
    return None


def passo_registro(ctx):
    """Registra o modelo desta execução. O mesmo modelo (mesmo SHA-256) reusa a versão que já existe, com o estágio
    que ela tem: rodar de novo com os mesmos dados não cria versão nova (ADR 0022)."""
    from common import ENEM_MODEL

    run_id = (ctx["estado"].get("mlflow") or {}).get("runId")
    if not run_id:
        raise ErroDePipeline("rode o passo mlflow antes do registro")
    sha = (ctx["estado"].get("treino") or {}).get("modeloSha256")
    mlflow, client = abrir_registro()
    existente = versao_com_o_modelo(client, ENEM_MODEL, sha) if sha else None
    if existente is not None:
        estagio = existente.current_stage or "None"
        print(f"  {ENEM_MODEL} versão {existente.version}: o mesmo modelo já está registrado ({estagio}); "
              "nenhuma versão nova")
        ctx["estado"]["registro"] = {"versao": existente.version, "estagio": estagio, "reutilizada": True,
                                     "regra": "mesmo modelo de uma versão já registrada"}
        return ctx["estado"]["registro"]
    versao = mlflow.register_model(f"runs:/{run_id}/modelo", ENEM_MODEL)
    if sha:
        client.set_model_version_tag(ENEM_MODEL, versao.version, TAG_SHA, sha)
    atributos = ctx["estado"].get("atributos") or {}
    import atributos_juiz
    if atributos.get("flagsDeErro") or atributos.get("resolvedor") or atributos_juiz.so_estudo(atributos.get("juizes") or []):
        # O app não calcula as flags de erro nem chama o resolvedor ou um juiz de API (ADR 0025, 0026, 0029):
        # modelo só de estudo. Juízes locais (Ollama) o app chama, então esses modelos seguem a regra de Staging.
        ok, motivo = False, ("atributos só de estudo (ATRIBUTOS_ERROS/ATRIBUTOS_RESOLVEDOR ou juiz de API), "
                             "o app não os calcula")
    else:
        ok, motivo = regra_de_staging(client, run_id)
    estagio = "None"
    if ok:
        if not tem_production(client, ENEM_MODEL):
            ok_prod, motivo_prod = regra_de_production(client, run_id)
            if ok_prod:
                client.transition_model_version_stage(ENEM_MODEL, versao.version, "Production")
                client.set_model_version_tag(ENEM_MODEL, versao.version, "regra_de_promocao", motivo_prod)
                estagio, motivo = "Production", motivo_prod
            else:
                client.transition_model_version_stage(ENEM_MODEL, versao.version, "Staging")
                client.set_model_version_tag(ENEM_MODEL, versao.version, "regra_de_promocao", motivo)
                estagio = "Staging"
        else:
            client.transition_model_version_stage(ENEM_MODEL, versao.version, "Staging")
            client.set_model_version_tag(ENEM_MODEL, versao.version, "regra_de_promocao", motivo)
            estagio = "Staging"
    print(f"  {ENEM_MODEL} versão {versao.version}: {estagio if ok else 'sem estágio (' + motivo + ')'}")
    if estagio == "Production":
        print("  nenhuma versão estava em Production: primeira versão válida promovida automaticamente")
    else:
        print("  Production é decisão de uma pessoa: python3 src/mlflow/registry.py promover enem "
              f"{versao.version} Production")
    ctx["estado"]["registro"] = {"versao": versao.version, "estagio": estagio, "regra": motivo, "reutilizada": False}
    return ctx["estado"]["registro"]


# ---------------------------------------------------------------- publicação

def passo_publicar(ctx):
    """Troca os resultados de data/ pelos desta execução, só se todos os passos anteriores deram certo."""
    antes = PASSOS[:PASSOS.index("publicar")]
    pendentes = [p for p in antes if not (ctx["estado"]["passos"].get(p) or {}).get("ok")]
    if pendentes:
        raise ErroDePipeline(f"não publiquei: o passo {pendentes[0]} não terminou com sucesso; "
                             "os resultados de data/ continuam os da última execução completa")
    faltam = [n for n in PUBLICADOS if not (ctx["trabalho"] / n).is_file()]
    if faltam:
        raise ErroDePipeline(f"não publiquei: faltam {', '.join(faltam)} em {ctx['trabalho']}")
    destino = ctx["dados"]
    # Tudo é copiado para nomes temporários antes de qualquer troca; as trocas são rápidas e o estado vai por último.
    temporarios = []
    for nome in PUBLICADOS:
        tmp = destino / f".{nome}.novo"
        shutil.copy2(ctx["trabalho"] / nome, tmp)
        temporarios.append((tmp, destino / nome))
    for origem in (ctx["trabalho"] / "evals").glob("*/*"):
        alvo = destino / "evals" / origem.parent.name / origem.name
        if alvo.exists():
            shutil.rmtree(alvo)
        alvo.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(origem, alvo)
    for tmp, final in temporarios:
        os.replace(tmp, final)
    ctx["publicado"] = True
    print(f"  resultados de {ctx['estado']['rodada']} publicados em {destino}")
    return {"arquivos": list(PUBLICADOS)}


# ---------------------------------------------------------------- inferência

def requisitar(api, caminho, metodo="GET"):
    pedido = urllib.request.Request(api.rstrip("/") + caminho, method=metodo,
                                    data=b"{}" if metodo == "POST" else None,
                                    headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=30) as r:
        return json.load(r)


def esperar_api(api, segundos=180, pausa=3.0):
    """A API sobe junto com o pipeline: espera até ela responder."""
    limite = time.monotonic() + segundos
    while True:
        try:
            requisitar(api, "/health")
            return
        except (urllib.error.URLError, OSError) as erro:
            if time.monotonic() >= limite:
                raise ErroDePipeline(f"a API em {api} não respondeu em {segundos}s: {erro}") from erro
            time.sleep(pausa)


def passo_inferencia(ctx):
    api = os.environ.get("LOGBOOK_API_URL", "").strip()
    if not api:
        print("  LOGBOOK_API_URL não definida: sem API, a inferência fica para a DAG inferencia_enem")
        return {"pulado": True, "motivo": "LOGBOOK_API_URL não definida"}
    import inferir

    esperar_api(api)
    try:
        servido = requisitar(api, "/reload", "POST")
    except (urllib.error.URLError, OSError) as erro:
        raise ErroDePipeline(f"a API em {api} não recarregou o modelo: {erro}") from erro
    d = ctx["dados"]
    modelo = {"modelSource": servido.get("modelSource", ""), "modelVersion": servido.get("modelVersion", "")}
    motivo = modelo_de_outros_atributos(servido, d / "feature-names.txt")
    if motivo:
        print(f"  {motivo}")
        ctx["estado"]["inferencia"] = {"pulado": True, "motivo": motivo, **modelo}
        return ctx["estado"]["inferencia"]
    teste = [l for l in ler_jsonl(d / "features.jsonl") if l["split"] == "test"]
    caixa = d / "inference" / "inbox"
    gravar_jsonl(caixa / f"{ctx['estado']['rodada']}.jsonl", [{"itemId": l["itemId"], "features": l["features"]} for l in teste])
    resumo = inferir.processar(caixa, d / "inference" / "results", api)
    ok = sum(v[0] for v in resumo.values())
    erros = sum(v[1] for v in resumo.values())
    print(f"  {ok} inferências gravadas pela API, {erros} erros")
    if erros:
        raise ErroDePipeline(f"{erros} inferências falharam")
    ctx["estado"]["inferencia"] = {"inferencias": ok, **modelo}
    return ctx["estado"]["inferencia"]


def modelo_de_outros_atributos(servido, nomes_desta_execucao):
    """O motivo para não pontuar, se o modelo que a API serve lê outros atributos que os desta execução; senão "".

    A API serve a versão em Production (decisão de uma pessoa), não necessariamente o modelo que esta execução
    treinou. Uma API antiga, que não diz os atributos, não é barrada."""
    nomes_api = servido.get("featureNames")
    if nomes_api is None or not Path(nomes_desta_execucao).is_file():
        return ""
    nomes = [n.strip() for n in Path(nomes_desta_execucao).read_text(encoding="utf-8").splitlines() if n.strip()]
    if list(nomes_api) == nomes:
        return ""
    fonte, versao = servido.get("modelSource", ""), servido.get("modelVersion", "")
    if "/Production" in fonte:
        return (f"a API serve a versão {versao} em Production, com outros atributos ({len(nomes_api)} contra "
                f"{len(nomes)}); as inferências desta execução esperam a promoção")
    return (f"a API serve {fonte} v{versao or '—'}, com outros atributos ({len(nomes_api)} contra {len(nomes)}); "
            "as inferências desta execução não foram feitas")


# ---------------------------------------------------------------- orquestração

FUNCOES = {"dados": passo_dados, "atributos": passo_atributos, "treino": passo_treino, "filtro": passo_filtro,
           "mlflow": passo_mlflow, "registro": passo_registro, "publicar": passo_publicar,
           "inferencia": passo_inferencia}


def passos_do_plano():
    """Os passos que uma execução inteira faz: a inferência só existe quando há uma API para ela."""
    return [p for p in PASSOS if p != "inferencia" or os.environ.get("LOGBOOK_API_URL", "").strip()]


def pasta_de_trabalho(dados, rodada):
    return dados / ".work" / rodada


def carregar_estado(dados, rodada, novo):
    """(estado, pasta de trabalho). Um passo avulso (Airflow) acha a execução pelo nome ou a mais recente."""
    trabalho_raiz = dados / ".work"
    if novo:
        rodada = rodada or datetime.now().strftime("%Y-%m-%d-%H%M%S")
        trabalho = pasta_de_trabalho(dados, rodada)
        if trabalho.exists():
            shutil.rmtree(trabalho)
        trabalho.mkdir(parents=True)
        antigas = sorted((p for p in trabalho_raiz.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for velha in antigas[:-EXECUCOES_GUARDADAS]:
            shutil.rmtree(velha, ignore_errors=True)
        return {"rodada": rodada, "inicio": agora(), "commit": commit(), "passos": {}}, trabalho
    if rodada:
        trabalho = pasta_de_trabalho(dados, rodada)
    else:
        existentes = sorted((p for p in trabalho_raiz.iterdir() if (p / "estado.json").is_file()),
                            key=lambda p: p.stat().st_mtime) if trabalho_raiz.is_dir() else []
        if not existentes:
            raise ErroDePipeline(f"nenhuma execução em {trabalho_raiz}: rode o passo dados antes (ou o pipeline inteiro)")
        trabalho = existentes[-1]
    if not (trabalho / "estado.json").is_file():
        raise ErroDePipeline(f"sem {trabalho / 'estado.json'}: rode o passo dados antes (ou o pipeline inteiro)")
    return json.loads((trabalho / "estado.json").read_text(encoding="utf-8")), trabalho


def situacao_dos_passos(ctx, atual=None):
    plano = ctx["plano"]
    passos = ctx["estado"]["passos"]
    saida = []
    for nome in plano:
        info = passos.get(nome) or {}
        if nome == atual:
            situacao = "rodando"
        elif info.get("pulado"):
            situacao = "pulado"
        elif info.get("ok"):
            situacao = "ok"
        elif "ok" in info:
            situacao = "falhou"
        else:
            situacao = "pendente"
        saida.append({"passo": nome, "situacao": situacao, "segundos": info.get("segundos"), "erro": info.get("erro", ""),
                      "motivo": info.get("motivo", "")})
    return saida


def salvar(ctx, atual=None, erro=""):
    """Estado da execução (em .work/), situação ao vivo para o dashboard e, depois de publicar, o resultado."""
    estado = ctx["estado"]
    gravar_json(ctx["trabalho"] / "estado.json", estado)
    passos = situacao_dos_passos(ctx, atual)
    if any(p["situacao"] == "falhou" for p in passos):
        geral = "falhou"
    elif atual:
        geral = "rodando"
    elif all(p["situacao"] in ("ok", "pulado") for p in passos):
        geral = "ok"
    else:
        geral = "em andamento"
    gravar_json(ctx["dados"] / STATUS, {
        "rodada": estado["rodada"], "situacao": geral, "passoAtual": atual, "inicio": estado.get("inicio"),
        "fim": agora() if geral in ("ok", "falhou") else None, "passos": passos, "erro": erro,
        "entrada": str(ctx["entrada"]), "atualizadoEm": agora()})
    if (estado["passos"].get("publicar") or {}).get("ok"):
        gravar_json(ctx["dados"] / ESTADO, estado)


def executar(passos, rodada=None, rapido=False, embutir=None):
    dados, entrada = pastas()
    dados.mkdir(parents=True, exist_ok=True)
    estado, trabalho = carregar_estado(dados, rodada, passos[0] == "dados")
    plano = passos_do_plano()
    plano += [p for p in passos if p not in plano]
    ctx = {"dados": dados, "trabalho": trabalho, "entrada": entrada, "estado": estado, "rapido": rapido, "embutir": embutir,
           "plano": sorted(plano, key=PASSOS.index)}
    print(f"==> Pipeline {estado['rodada']}: dados em {entrada}")
    for passo in passos:
        print(f"==> {passo}")
        salvar(ctx, atual=passo)
        inicio = datetime.now()
        try:
            resultado = FUNCOES[passo](ctx)
        except Exception as erro:  # noqa: BLE001 - qualquer falha fica registrada para o dashboard e relançada
            mensagem = str(erro).strip()[-800:] or type(erro).__name__
            estado["passos"][passo] = {"ok": False, "erro": mensagem}
            salvar(ctx, erro=f"{passo}: {mensagem}")
            raise
        estado["passos"][passo] = {"ok": True, "segundos": round((datetime.now() - inicio).total_seconds(), 1),
                                   "fim": agora()}
        if isinstance(resultado, dict) and resultado.get("pulado"):
            estado["passos"][passo].update(pulado=True, motivo=resultado.get("motivo", ""))
        estado["fim"] = agora()
        salvar(ctx)
    copia = f" (cópia em data/evals/enem/{estado['rodada']}-pipeline)" if "publicar" in passos else ""
    print(f"==> Pronto. Resultados de {estado['rodada']} em {dados}{copia}" if "publicar" in passos else "==> Pronto.")
    return estado


class Tee:
    """Escreve no console e no log que o dashboard mostra."""

    def __init__(self, destino, arquivo):
        self.destino, self.arquivo = destino, arquivo

    def write(self, texto):
        self.destino.write(texto)
        self.arquivo.write(texto)
        self.arquivo.flush()
        return len(texto)

    def flush(self):
        self.destino.flush()
        self.arquivo.flush()

    def __getattr__(self, nome):
        return getattr(self.destino, nome)


NAO_TREINAR = ("0", "false", "nao", "não", "no", "off")


def treino_desligado(sem_treino=False):
    """True quando a pessoa pediu para subir tudo sem treinar (--sem-treino ou TREINAR=0)."""
    return sem_treino or os.environ.get("TREINAR", "1").strip().lower() in NAO_TREINAR


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--passo", choices=PASSOS, help="roda só este passo (o padrão é o pipeline inteiro)")
    ap.add_argument("--rodada", help="nome da execução (o Airflow passa a data da execução)")
    ap.add_argument("--rapido", action="store_true", help="sem CV aninhada e com IC menor: para testar, não para resultado")
    ap.add_argument("--sem-treino", action="store_true",
                    help="não treina: deixa os resultados e o modelo da última execução como estão (o mesmo que TREINAR=0)")
    args = ap.parse_args(argv)
    if not args.passo and treino_desligado(args.sem_treino):
        dados, _ = pastas()
        if (dados / "pipeline-run.json").is_file():
            print("treino desligado (TREINAR=0): os resultados e o modelo da última execução continuam valendo; "
                  "nada foi treinado nem trocado.")
        else:
            print("treino desligado (TREINAR=0), mas ainda não há nenhuma execução completa em "
                  f"{dados}: os serviços sobem sem resultados. Tire o TREINAR=0 (ou rode `docker compose up --build`) "
                  "para treinar a primeira vez.")
        return
    passos = [args.passo] if args.passo else passos_do_plano()
    dados, _ = pastas()
    dados.mkdir(parents=True, exist_ok=True)
    log = open(dados / LOG, "w" if passos[0] == "dados" else "a", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    try:
        executar(passos, args.rodada, args.rapido)
    except Exception as erro:  # noqa: BLE001
        sys.exit(f"erro: {erro}")


if __name__ == "__main__":
    main()
