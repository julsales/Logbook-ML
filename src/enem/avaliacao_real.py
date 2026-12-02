#!/usr/bin/env python3
"""Mede o filtro do ENEM com geração de verdade: candidatas novas, juiz com a regra completa, melhor-de-N.

O protocolo está fixado por escrito na issue #62 (LOG-56) antes de qualquer candidata existir: bases de 2024
(texto, cinco alternativas), gerador Python com qwen/qwen3-14b, N = 5 candidatas por base (duas rodadas do gerador,
que dá 3 itens cada, e as 5 primeiras na ordem em que saíram), sem o verificador do DeepSeek (itens barrados pelas
checagens de código ficam, marcados, e também são julgados), juiz tencent/hy4-flash pelo OpenCode Go com a regra
`completa` (src/enem/juiz.py), classificador exportado do treino do PR #60 e limiar fixo vindo só do dev do lote
Python. A medida principal, dentro de cada base: fração de válidas da candidata escolhida (menor P(inválida)) menos a
fração média de válidas das N candidatas. O resultado é provisório: o rótulo é de um juiz de IA, não de pessoas.

Passos (cada um retoma de onde parou; tudo vai para a pasta --saida):
  python3 src/enem/avaliacao_real.py gerar   --saida data/evals/enem-real/2026-12-02 [--limite 5]   # OpenRouter
  python3 src/enem/avaliacao_real.py julgar  --saida ...                                              # OpenCode Go
  python3 src/enem/avaliacao_real.py pontuar --saida ... --modelo data/validity-model.json            # Ollama local
  python3 src/enem/avaliacao_real.py checagens --saida ...      # segundo juiz (40) e juiz principal de novo (30)
  python3 src/enem/avaliacao_real.py lotes-existentes --saida ... --lote data/input/go-sem-filtro --lote data/input/python-filtrado
  python3 src/enem/avaliacao_real.py avaliar --saida ...        # results.json e summary.md, sem chamar nenhuma API

As chaves vêm do ambiente ou de um .env (--env-geracao, --env-juiz) e nunca são impressas nem gravadas.
"""

import argparse
import collections
import hashlib
import json
import math
import random
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
for sub in ("src/enem", "src/geracao"):
    sys.path.insert(0, str(RAIZ / sub))

import atributos_lexicais  # noqa: E402
import embeddings  # noqa: E402
import exportar  # noqa: E402
import gerador  # noqa: E402
import juiz  # noqa: E402
import openrouter  # noqa: E402

MODELO_GERADOR = "qwen/qwen3-14b"
MODELO_JUIZ = "hy4-flash"  # tencent/hy4-flash no plano OpenCode Go (hy4-flash-free não existe lá: lista de modelos de 2026-12-02)
MODELO_JUIZ_2 = "glm-5.3-flash"
N_CANDIDATAS = 5
RODADAS = 2  # cada rodada do gerador dá 3 itens
ANO = 2024
SEMENTE = 20261202  # bootstrap e sorteios; fixada na issue #62
REPLICAS = 1000
LIMIAR = 0.17731965861512142  # fixado na issue #62, do dev do lote Python
SIMILARIDADE = 0.93  # o padrão do `geracao.py gerar`
N_SEGUNDO_JUIZ, N_REPETIDOS = 40, 30
REGRA = "completa"


def ler_jsonl(caminho):
    caminho = Path(caminho)
    if not caminho.is_file():
        return []
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def gravar_jsonl(caminho, linhas):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        for l in linhas:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")


def anexar(caminho, linha, trava):
    with trava, open(caminho, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(linha, ensure_ascii=False) + "\n")


def aparar_cauda(caminho):
    caminho = Path(caminho)
    if caminho.is_file():
        dados = caminho.read_bytes()
        if dados and not dados.endswith(b"\n"):
            caminho.write_bytes(dados[:dados.rfind(b"\n") + 1])


# ---------------------------------------------------------------- uso e custo

class ClienteComUso(openrouter.OpenRouter):
    """O cliente do repositório, mais o registro do campo `usage` de cada resposta (tokens e custo), para o relatório
    mostrar o gasto de verdade. Só a requisição muda (pede o uso); a lógica de tentativas é a do original."""

    def __init__(self, *args, registro=None, papel="", arquivo_uso=None, **kw):
        super().__init__(*args, **kw)
        self.registro, self.papel = registro if registro is not None else [], papel
        self.arquivo_uso, self._trava = arquivo_uso, threading.Lock()  # com arquivo, cada resposta é gravada na hora

    def _enviar(self, corpo):
        if "openrouter.ai" in self.url:  # só a OpenRouter devolve o custo; as outras recebem o pedido como está
            pedido = json.loads(corpo)
            pedido["usage"] = {"include": True}
            corpo = json.dumps(pedido).encode("utf-8")
        ultimo = None
        for tentativa in range(4):
            if tentativa:
                self.dormir(2 << tentativa)
            cabecalhos = {"Content-Type": "application/json", **self.cabecalhos}
            if self.chave:
                cabecalhos["Authorization"] = f"Bearer {self.chave}"
            req = urllib.request.Request(self.url, data=corpo, method="POST", headers=cabecalhos)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resposta:
                    dados = json.loads(resposta.read(8 << 20))
            except urllib.error.HTTPError as erro:
                try:
                    dados = json.loads(erro.read(8 << 20))
                except ValueError:
                    dados = {"error": {"message": f"HTTP {erro.code}"}}
            except (OSError, ValueError) as erro:
                ultimo = RuntimeError(f"falha de rede ou resposta ilegível: {type(erro).__name__}")
                continue
            self._anotar(dados)
            if dados.get("error"):
                ultimo = RuntimeError(f"{self.papel or 'api'}: {dados['error'].get('message', 'erro')}")
                continue
            escolhas = dados.get("choices") or []
            texto = ((escolhas[0].get("message") or {}).get("content") or "").strip() if escolhas else ""
            if not texto:
                ultimo = RuntimeError("resposta vazia")
                continue
            return texto
        raise ultimo

    def _anotar(self, dados):
        uso = dados.get("usage") or {}
        linha = {"papel": self.papel, "modelo": self.modelo, "tokensEntrada": uso.get("prompt_tokens"),
                 "tokensSaida": uso.get("completion_tokens"), "custo": uso.get("cost"), "erro": bool(dados.get("error"))}
        self.registro.append(linha)
        if self.arquivo_uso:
            anexar(self.arquivo_uso, linha, self._trava)


def resumo_de_uso(registros):
    """Chamadas, tokens e custo (USD, quando a API informa) por papel."""
    saida = {}
    for r in registros:
        s = saida.setdefault(r["papel"], {"chamadas": 0, "tokensEntrada": 0, "tokensSaida": 0, "custoUsd": 0.0,
                                          "chamadasSemCusto": 0, "erros": 0})
        s["chamadas"] += 1
        s["tokensEntrada"] += r.get("tokensEntrada") or 0
        s["tokensSaida"] += r.get("tokensSaida") or 0
        s["erros"] += int(bool(r.get("erro")))
        if r.get("custo") is None:
            s["chamadasSemCusto"] += 1
        else:
            s["custoUsd"] += float(r["custo"])
    for s in saida.values():
        s["custoUsd"] = round(s["custoUsd"], 6)
    return saida


# ---------------------------------------------------------------- bases

def bases_de_2024(pasta=None):
    """As questões-base usáveis de 2024, pelas regras do app (src/geracao/amostra.py): sem imagem, cinco alternativas,
    gabarito válido e área explícita. Ordem fixa por id."""
    import amostra

    questoes = [q for q in amostra.ler_questoes(pasta or RAIZ / "data" / "enem") if q["year"] == ANO]
    return [{"split": "test", "question": q} for q in sorted(questoes, key=lambda q: q["id"])]


# ---------------------------------------------------------------- geração

class GeradorIndexado(gerador.Gerador):
    """O gerador do repositório, só que cada item sai com `index`: a posição em que o modelo o escreveu. Sem isso
    não dá para recuperar a ordem de geração depois que os itens se separam em aprovados e barrados."""

    def _construir(self, *args):
        itens, motivos = super()._construir(*args)
        for i, item in enumerate(itens):
            item["index"] = i
        return itens, motivos


def gerar_base(ger, base, rodada):
    """Uma rodada do gerador numa base; o rótulo da rodada entra no sorteio da posição do gabarito."""
    g = ger.gerar(base["question"], base["split"], f"{MODELO_GERADOR}#r{rodada}")
    g["rodada"] = rodada
    return g


def id_da_candidata(base_id, rodada, indice):
    return hashlib.sha256(f"{base_id}\x00{rodada}\x00{indice}".encode()).hexdigest()[:12]


def candidatas_da_base(geracoes, n=N_CANDIDATAS):
    """As `n` primeiras candidatas de uma base na ordem de geração: os itens da rodada 1 (aprovados e barrados pelo
    código, pela posição em que foram escritos), depois os da rodada 2. Item barrado fica, com o motivo em
    `codeRejected`. Rodada que falhou no formato não dá itens; a base fica com menos candidatas."""
    saida = []
    for g in sorted(geracoes, key=lambda g: g["rodada"]):
        itens = [dict(i, _motivo="") for i in g.get("pairs") or []] + \
                [dict(i, _motivo=i.get("reason", "") or "rejected") for i in g.get("rejected") or []]
        for item in sorted(itens, key=lambda i: i.get("index", 0)):
            saida.append({
                "itemId": id_da_candidata(g["baseId"], g["rodada"], item.get("index", 0)),
                "baseId": g["baseId"], "area": g["area"], "split": g["split"], "rodada": g["rodada"],
                "index": item.get("index", 0), "ordem": len(saida), "question": item["question"],
                "alternatives": item["alternatives"], "derivedKey": item["key"], "answer": item["answer"],
                "codeRejected": item["_motivo"], "model": g["model"]})
    return saida[:n]


def montar_candidatas(geracoes):
    por_base = collections.defaultdict(list)
    for g in geracoes:
        por_base[g["baseId"]].append(g)
    saida = []
    for base_id in sorted(por_base):
        saida += candidatas_da_base(por_base[base_id])
    return saida


def cmd_gerar(a):
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    bases = bases_de_2024(a.enem)
    (saida / "bases-ids.txt").write_text("\n".join(b["question"]["id"] for b in bases) + "\n", encoding="utf-8")
    arquivo = saida / "generations.jsonl"
    aparar_cauda(arquivo)
    feitos = {(g["baseId"], g["rodada"]) for g in ler_jsonl(arquivo)}
    tarefas = [(b, r) for b in bases for r in range(1, RODADAS + 1) if (b["question"]["id"], r) not in feitos]
    if a.limite:  # o ensaio: as primeiras bases (com as duas rodadas) e nada mais
        ids = [b["question"]["id"] for b in bases][:a.limite]
        tarefas = [(b, r) for b, r in tarefas if b["question"]["id"] in ids]
    chave = openrouter.ler_chave(a.env)
    registro, trava = [], threading.Lock()
    cliente = ClienteComUso(MODELO_GERADOR, chave, registro=registro, papel="gerador", arquivo_uso=saida / "usage.jsonl")
    ger = GeradorIndexado(cliente, gerador.Embedder() if SIMILARIDADE > 0 else None, SIMILARIDADE)

    def uma(tarefa):
        base, rodada = tarefa
        g = gerar_base(ger, base, rodada)
        anexar(arquivo, g, trava)
        print(f"{g['baseId']} rodada {rodada}: {len(g['pairs'])} aprovados, {len(g['rejected'])} barrados, "
              f"formato {'ok' if g['formatValid'] else 'inválido'}", flush=True)

    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        list(pool.map(uma, tarefas))
    candidatas = montar_candidatas(ler_jsonl(arquivo))
    gravar_jsonl(saida / "candidates.jsonl", candidatas)
    print(f"{len(tarefas)} gerações novas; {len(candidatas)} candidatas em {saida / 'candidates.jsonl'}")
    print(json.dumps(resumo_de_uso(registro), ensure_ascii=False))


def gravar_uso(caminho, registro):
    with open(caminho, "a", encoding="utf-8", newline="\n") as f:
        for r in registro:
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- juiz

def cliente_do_juiz(modelo, env, registro, papel):
    chave = openrouter.ler_chave(env, openrouter.NOMES_OPENCODE)
    return ClienteComUso(modelo, chave, url=openrouter.URL_OPENCODE, temperatura=0.0, max_tokens=8000,
                         cabecalhos={"x-opencode-session": "logbook-ml-juiz", "User-Agent": "logbook-ml/1.0"},
                         registro=registro, papel=papel)


def julgar_candidata(completador, modelo, candidata, bases_por_id, repeticao):
    linha = {"itemId": candidata["itemId"], "baseId": candidata["baseId"], "judge": modelo, "run": repeticao}
    try:
        linha.update(juiz.julgar_item(completador, candidata, bases_por_id[candidata["baseId"]]))
    except Exception as erro:  # noqa: BLE001 - uma falha vira linha com erro, não derruba o lote
        linha.update(erro=f"{type(erro).__name__}: {erro}"[:200], passes=None)
    return linha


def julgar_lote(completador, modelo, candidatas, bases, arquivo, repeticao=1, trabalhadores=4):
    """Julga as candidatas que ainda não estão em `arquivo` (retoma) e anexa cada veredito assim que sai."""
    bases_por_id = {b["question"]["id"]: b for b in bases}
    aparar_cauda(arquivo)
    feitos = {(l["itemId"], l["judge"], l["run"]) for l in ler_jsonl(arquivo) if not l.get("erro")}
    pendentes = [c for c in candidatas if (c["itemId"], modelo, repeticao) not in feitos]
    trava = threading.Lock()

    def uma(c):
        l = julgar_candidata(completador, modelo, c, bases_por_id, repeticao)
        anexar(arquivo, l, trava)

    with ThreadPoolExecutor(max(1, trabalhadores)) as pool:
        list(pool.map(uma, pendentes))
    return len(pendentes)


def vereditos(arquivo, modelo=None, repeticao=1):
    """{itemId: válida (bool)} pela regra completa, só das linhas sem erro; a última linha de um item vale."""
    saida = {}
    for l in ler_jsonl(arquivo):
        if l.get("erro") or (modelo and l["judge"] != modelo) or l["run"] != repeticao:
            continue
        v = juiz.aprovado(l, REGRA)
        if v is not None:
            saida[l["itemId"]] = v
    return saida


def cmd_julgar(a):
    saida = Path(a.saida)
    registro = []
    candidatas = ler_jsonl(saida / "candidates.jsonl")
    bases = {b["question"]["id"]: b for b in bases_de_2024(a.enem)}
    usadas = [bases[i] for i in sorted({c["baseId"] for c in candidatas})]
    cliente = cliente_do_juiz(a.modelo, a.env, registro, "juiz")
    n = julgar_lote(cliente, a.modelo, candidatas, usadas, saida / "judgements.jsonl", 1, a.workers)
    gravar_uso(saida / "usage.jsonl", registro)
    erros = sum(1 for l in ler_jsonl(saida / "judgements.jsonl") if l.get("erro"))
    print(f"{n} candidatas julgadas agora por {a.modelo}; {erros} linhas com erro no arquivo (rode de novo para refazê-las)")
    print(json.dumps(resumo_de_uso(registro), ensure_ascii=False))


# ---------------------------------------------------------------- pontuação

def vetor_de_atributos(candidata, base, vetor_embedding):
    """Os 42 atributos de uma candidata, na ordem do pipeline: 8 de embedding e depois os 34 lexicais."""
    return list(vetor_embedding) + atributos_lexicais.atributos(candidata, base["question"])


def pode_pontuar(c):
    """Os atributos pedem cinco alternativas e um gabarito entre A e E; o item que o código barrou por estrutura pode não ter."""
    return len(c.get("alternatives") or []) == 5 and c.get("derivedKey") in tuple("ABCDE")


def pontuar(candidatas, bases, classificador, embutir=embeddings.embutir_ollama):
    """P(inválida) de cada candidata pelo classificador exportado. Os embeddings saem do Ollama, por base."""
    esperados = [*exportar.FEATURE_NAMES, *atributos_lexicais.NOMES]
    if classificador.get("featureNames") and list(classificador["featureNames"]) != esperados:
        raise ValueError("os atributos do modelo não são os 8 de embedding mais os 34 lexicais do pipeline")
    por_base = {b["question"]["id"]: b for b in bases}
    saida = []
    agrupadas = collections.defaultdict(list)
    for c in candidatas:
        if not pode_pontuar(c):  # sem cinco alternativas e gabarito não há atributos: vale P(inválida) = 1, o pior
            saida.append({"itemId": c["itemId"], "baseId": c["baseId"], "pInvalid": 1.0, "semAtributos": True})
            continue
        agrupadas[c["baseId"]].append(c)
    for base_id, itens in sorted(agrupadas.items()):
        base = por_base[base_id]
        for c, emb in zip(itens, embeddings.calcular(base["question"], itens, embutir)):
            x = vetor_de_atributos(c, base, emb)
            saida.append({"itemId": c["itemId"], "baseId": base_id, "pInvalid": exportar.proba_exportado(classificador, x)})
    return saida


def cmd_pontuar(a):
    saida = Path(a.saida)
    candidatas = ler_jsonl(saida / "candidates.jsonl")
    bases = {b["question"]["id"]: b for b in bases_de_2024(a.enem)}
    usadas = [bases[i] for i in sorted({c["baseId"] for c in candidatas})]
    classificador = json.loads(Path(a.modelo).read_text(encoding="utf-8"))
    linhas = pontuar(candidatas, usadas, classificador)
    gravar_jsonl(saida / "scores.jsonl", linhas)
    sha = hashlib.sha256(Path(a.modelo).read_bytes()).hexdigest()
    (saida / "model.json").write_text(json.dumps({"arquivo": str(a.modelo), "sha256": sha, "familia": classificador.get("family"),
                                                  "params": classificador.get("params"), "limiarFixado": LIMIAR,
                                                  "limiarDoModelo": classificador.get("threshold")}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(linhas)} candidatas pontuadas; modelo sha256 {sha[:16]}")


# ---------------------------------------------------------------- medidas

def juntar(candidatas, vereditos_, pontos):
    """Por base: lista (em ordem de geração) de {valida, p, codigo}; só candidatas julgadas e pontuadas."""
    p = {s["itemId"]: s["pInvalid"] for s in pontos}
    por_base = collections.defaultdict(list)
    for c in sorted(candidatas, key=lambda c: (c["baseId"], c["ordem"])):
        if c["itemId"] in vereditos_ and c["itemId"] in p:
            por_base[c["baseId"]].append({"valida": bool(vereditos_[c["itemId"]]), "p": p[c["itemId"]],
                                          "codigo": bool(c["codeRejected"]), "area": c["area"], "itemId": c["itemId"]})
    return por_base


def escolher(cands):
    """A candidata de menor P(inválida); empate fica com a que saiu antes."""
    return min(range(len(cands)), key=lambda i: (cands[i]["p"], i))


def efeito_da_base(cands):
    return float(cands[escolher(cands)]["valida"]) - sum(c["valida"] for c in cands) / len(cands)


def pares_da_base(cands):
    """(pares com um válido e um inválido, soma dos acertos); empate de P conta meio."""
    pares, acertos = 0, 0.0
    for i, x in enumerate(cands):
        for y in cands[i + 1:]:
            if x["valida"] == y["valida"]:
                continue
            inv, val = (x, y) if not x["valida"] else (y, x)
            pares += 1
            acertos += 1.0 if inv["p"] > val["p"] else 0.5 if inv["p"] == val["p"] else 0.0
    return pares, acertos


def subamostra(cands, n, base_id, semente=SEMENTE):
    """n candidatas sorteadas (uma sorteio por base, só pela semente e pelo id), na ordem original."""
    if len(cands) <= n:
        return list(cands)
    escolhidas = sorted(random.Random(f"{semente}|{base_id}").sample(range(len(cands)), n))
    return [cands[i] for i in escolhidas]


def medidas(por_base, limiar=LIMIAR, n_sub=3, semente=SEMENTE):
    """As medidas por base, prontas para somar ou reamostrar."""
    linhas = []
    for base_id, cands in sorted(por_base.items()):
        if len(cands) < 2:
            continue
        esc = cands[escolher(cands)]
        pares, acertos = pares_da_base(cands)
        sub = subamostra(cands, n_sub, base_id, semente)
        linha = {"baseId": base_id, "n": len(cands), "efeito": efeito_da_base(cands), "pares": pares, "acertos": acertos,
                 "servida": esc["p"] < limiar, "validaEscolhida": float(esc["valida"]),
                 "validasMedia": sum(c["valida"] for c in cands) / len(cands)}
        if len(cands) >= n_sub:
            linha["efeitoSub"] = efeito_da_base(sub)
        linhas.append(linha)
    return linhas


def agregar(linhas):
    n = len(linhas)
    sub = [l["efeitoSub"] for l in linhas if "efeitoSub" in l]
    pares = sum(l["pares"] for l in linhas)
    servidas = [l for l in linhas if l["servida"]]
    return {
        "bases": n,
        "efeitoPrincipal": sum(l["efeito"] for l in linhas) / n if n else None,
        "validaEscolhida": sum(l["validaEscolhida"] for l in linhas) / n if n else None,
        "validaMediaDasCandidatas": sum(l["validasMedia"] for l in linhas) / n if n else None,
        "aucDePares": sum(l["acertos"] for l in linhas) / pares if pares else None,
        "pares": pares,
        "basesServidas": len(servidas) / n if n else None,
        "validaQuandoServida": sum(l["validaEscolhida"] for l in servidas) / len(servidas) if servidas else None,
        "efeitoComTresCandidatas": sum(sub) / len(sub) if sub else None, "basesComTres": len(sub),
    }


def bootstrap(linhas, replicas=REPLICAS, semente=SEMENTE, nivel=0.95):
    """Intervalo percentil de cada medida, sorteando bases com reposição."""
    if not linhas:
        return {}
    rng = random.Random(semente)
    chaves = list(agregar(linhas))
    valores = {k: [] for k in chaves if k not in ("bases", "pares", "basesComTres")}
    for _ in range(replicas):
        amostra = [linhas[rng.randrange(len(linhas))] for _ in linhas]
        a = agregar(amostra)
        for k in valores:
            if a[k] is not None:
                valores[k].append(a[k])
    cauda = (1 - nivel) / 2
    saida = {}
    for k, v in valores.items():
        if len(v) >= max(10, replicas // 2):
            v = sorted(v)
            saida[k] = [v[int(cauda * (len(v) - 1))], v[int(round((1 - cauda) * (len(v) - 1)))]]
    return saida


def kappa(a, b):
    """Kappa de Cohen entre dois rótulos binários; None quando a concordância ao acaso é 1."""
    if not a:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def concordancia(v1, v2):
    """Concordância entre dois conjuntos de vereditos, nos itens que os dois julgaram."""
    ids = sorted(set(v1) & set(v2))
    a, b = [v1[i] for i in ids], [v2[i] for i in ids]
    return {"itens": len(ids), "concordancia": sum(x == y for x, y in zip(a, b)) / len(ids) if ids else None,
            "kappa": kappa(a, b), "validasJuizA": sum(a), "validasJuizB": sum(b)}


def sorteio_para_checagem(candidatas, n, rotulo, semente=SEMENTE):
    ids = sorted(c["itemId"] for c in candidatas)
    return sorted(random.Random(f"{semente}|{rotulo}").sample(ids, min(n, len(ids))))


def contagens(candidatas, por_base, vereditos_):
    """O que ajuda a ler o resultado sem interpretar: quantas candidatas, quantas barradas pelo código, quantas válidas."""
    julgadas = [c for c in candidatas if c["itemId"] in vereditos_]
    barradas = [c for c in julgadas if c["codeRejected"]]
    por_area = collections.Counter(c["area"] for c in candidatas)
    ordem = collections.defaultdict(lambda: [0, 0])
    for c in julgadas:
        ordem[c["ordem"]][0] += 1
        ordem[c["ordem"]][1] += int(vereditos_[c["itemId"]])
    return {
        "candidatas": len(candidatas), "julgadas": len(julgadas), "bases": len({c["baseId"] for c in candidatas}),
        "validasPeloJuiz": sum(vereditos_[c["itemId"]] for c in julgadas),
        "barradasPeloCodigo": len(barradas),
        "validasEntreBarradasPeloCodigo": sum(vereditos_[c["itemId"]] for c in barradas),
        "validasEntreNaoBarradas": sum(vereditos_[c["itemId"]] for c in julgadas if not c["codeRejected"]),
        "candidatasPorBase": dict(sorted(collections.Counter(len(v) for v in por_base.values()).items())),
        "candidatasPorArea": dict(sorted(por_area.items())),
        "validasPorPosicao": {str(k): {"julgadas": v[0], "validas": v[1]} for k, v in sorted(ordem.items())},
    }


def avaliar(saida, limiar=LIMIAR):
    saida = Path(saida)
    candidatas = ler_jsonl(saida / "candidates.jsonl")
    v = vereditos(saida / "judgements.jsonl", None, 1)
    pontos = ler_jsonl(saida / "scores.jsonl")
    por_base = juntar(candidatas, v, pontos)
    linhas = medidas(por_base, limiar)
    resultado = {
        "protocolo": "issue #62 (LOG-56): pré-registro", "provisorio": True, "limiar": limiar, "regra": REGRA,
        "replicasBootstrap": REPLICAS, "semente": SEMENTE,
        "basesNaMedidaPrincipal": len(linhas),
        "basesSemDuasCandidatasJulgadas": sorted(b for b, c in por_base.items() if len(c) < 2)
        + sorted({c["baseId"] for c in candidatas} - set(por_base)),
        "medidas": agregar(linhas), "intervalos95": bootstrap(linhas),
        "contagens": contagens(candidatas, por_base, v),
        "porArea": {a: {"bases": sum(1 for l in linhas if _area(l["baseId"], candidatas) == a)}
                    for a in sorted({c["area"] for c in candidatas})},
    }
    inferior = (resultado["intervalos95"].get("efeitoPrincipal") or [None])[0]
    resultado["criterioDeSucesso"] = {"extremoInferiorAcimaDeZero": inferior is not None and inferior > 0,
                                      "extremoInferior": inferior}
    checagens = {}
    if (saida / "judgements-juiz2.jsonl").is_file():
        checagens["segundoJuiz"] = concordancia(vereditos(saida / "judgements.jsonl"), vereditos(saida / "judgements-juiz2.jsonl"))
    if (saida / "judgements-deepseek.jsonl").is_file():  # o segundo juiz que vale (o glm acima foi substituído)
        pares = [{"antigo": l, "novo": n} for l, n in _pares(saida / "judgements.jsonl", saida / "judgements-deepseek.jsonl")]
        checagens["segundoJuizDeepSeek"] = {**concordancia(vereditos(saida / "judgements.jsonl"), vereditos(saida / "judgements-deepseek.jsonl")),
                                            **{k: v for k, v in comparar_juizes(pares).items() if k in ("campos",)}}
        checagens["segundoJuizDeepSeek"]["modelo"] = _modelo_de(saida / "judgements-deepseek.jsonl")
    if (saida / "judgements-repetido.jsonl").is_file():
        checagens["juizPrincipalDeNovo"] = concordancia(vereditos(saida / "judgements.jsonl"),
                                                        vereditos(saida / "judgements-repetido.jsonl"))
    if checagens:
        resultado["checagensDoJuiz"] = checagens
    uso = ler_jsonl(saida / "usage.jsonl")
    if uso:
        resultado["uso"] = resumo_de_uso(uso)
    return resultado


def _pares(arquivo_a, arquivo_b):
    """Pares (linha do juiz A, linha do juiz B) dos itens que os dois julgaram sem erro."""
    a = {l["itemId"]: l for l in ler_jsonl(arquivo_a) if not l.get("erro") and "criterios" in l}
    b = {l["itemId"]: l for l in ler_jsonl(arquivo_b) if not l.get("erro") and "criterios" in l}
    return [(a[i], b[i]) for i in sorted(set(a) & set(b))]


def _modelo_de(arquivo):
    linhas = ler_jsonl(arquivo)
    return linhas[0]["judge"] if linhas else ""


def _area(base_id, candidatas):
    return next((c["area"] for c in candidatas if c["baseId"] == base_id), "")


def resumo_em_texto(r):
    m, ic = r["medidas"], r["intervalos95"]
    f = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"
    iv = lambda k: f"[{ic[k][0]:.3f}, {ic[k][1]:.3f}]" if k in ic else "—"
    linhas = [
        "# Avaliação com geração real (provisória)", "",
        "Rótulos de um juiz de IA, não de pessoas. Protocolo fixado na issue #62 (LOG-56) antes de gerar. Medido uma vez.", "",
        f"- Bases na medida principal: {r['basesNaMedidaPrincipal']}; candidatas: {r['contagens']['candidatas']}; "
        f"válidas pelo juiz: {r['contagens']['validasPeloJuiz']}",
        f"- Limiar fixo: {r['limiar']:.4f}",
        f"- **Medida principal** (válida da escolhida menos média das candidatas): {f(m['efeitoPrincipal'])} {iv('efeitoPrincipal')}",
        f"  - válida da escolhida {f(m['validaEscolhida'])}, média das candidatas {f(m['validaMediaDasCandidatas'])}",
        f"- AUC dentro da base (pares válida x inválida, {m['pares']} pares): {f(m['aucDePares'])} {iv('aucDePares')}",
        f"- Bases servidas sem fallback (escolhida abaixo do limiar): {f(m['basesServidas'])} {iv('basesServidas')}; "
        f"válidas entre elas: {f(m['validaQuandoServida'])} {iv('validaQuandoServida')}",
        f"- Com 3 candidatas sorteadas ({m['basesComTres']} bases): {f(m['efeitoComTresCandidatas'])} {iv('efeitoComTresCandidatas')}",
        f"- Critério de sucesso (extremo inferior > 0): {'ATINGIDO' if r['criterioDeSucesso']['extremoInferiorAcimaDeZero'] else 'NÃO atingido'}",
    ]
    for nome, c in (r.get("checagensDoJuiz") or {}).items():
        rotulo = f"{nome} (substituído pelo DeepSeek)" if nome == "segundoJuiz" and "segundoJuizDeepSeek" in r["checagensDoJuiz"] else nome
        linhas.append(f"- Juiz, {rotulo}: {c['itens']} itens, concordância {f(c['concordancia'])}, kappa {f(c['kappa'])}, "
                      f"válidas {c['validasJuizA']} (principal) contra {c['validasJuizB']}")
    return "\n".join(linhas) + "\n"


def cmd_avaliar(a):
    saida = Path(a.saida)
    r = avaliar(saida)
    (saida / "results.json").write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (saida / "summary.md").write_text(resumo_em_texto(r), encoding="utf-8")
    print(resumo_em_texto(r))


def cmd_checagens(a):
    saida = Path(a.saida)
    candidatas = ler_jsonl(saida / "candidates.jsonl")
    bases = {b["question"]["id"]: b for b in bases_de_2024(a.enem)}
    usadas = [bases[i] for i in sorted({c["baseId"] for c in candidatas})]
    registro = []
    por_id = {c["itemId"]: c for c in candidatas}
    segundo = [por_id[i] for i in sorteio_para_checagem(candidatas, N_SEGUNDO_JUIZ, "segundo-juiz")]
    repetidos = [por_id[i] for i in sorteio_para_checagem(candidatas, N_REPETIDOS, "repetido")]
    julgar_lote(cliente_do_juiz(a.juiz2, a.env, registro, "juiz2"), a.juiz2, segundo, usadas, saida / "judgements-juiz2.jsonl", 1, a.workers)
    # o mesmo juiz principal de novo: run 2, no arquivo à parte (o julgamento principal fica intocado)
    julgar_lote(cliente_do_juiz(a.modelo, a.env, registro, "juiz-repetido"), a.modelo, repetidos, usadas,
                saida / "judgements-repetido.jsonl", 1, a.workers)
    gravar_uso(saida / "usage.jsonl", registro)
    print(json.dumps(resumo_de_uso(registro), ensure_ascii=False))


# ---------------------------------------------------------------- o juiz do OpenCode contra os rótulos dos lotes de treino

CAMPOS_DO_JUIZ_COMPARADOS = ("consistente_gabarito", "mesmo_conteudo", "independente", "resposta_unica",
                             "concorda_com_comando", "mantem_a_area", "copia_texto", "qualidade", "qualidade_2_ou_mais")


def campos_do_veredito(linha):
    """Os campos de uma linha de judgements.jsonl (a antiga, da OpenRouter, ou a nova, do OpenCode), pelos mesmos nomes."""
    c = linha["criterios"]
    return {**{k: bool(c[k]) for k in juiz.CRITERIOS}, "concorda_com_comando": bool(linha["concordaComComando"]),
            "mantem_a_area": bool(linha["mantemAArea"]), "copia_texto": bool(linha["copiaTexto"]),
            "qualidade": linha["qualidade"], "qualidade_2_ou_mais": linha["qualidade"] >= 2}


def amostra_dos_lotes(lotes, n=30, semente=SEMENTE):
    """n itens dos lotes já julgados (judgements.jsonl + labelled-silver.jsonl), com semente fixa: metade de cada lote, e
    em cada lote metade válidos e metade inválidos pelo veredito guardado (a regra completa), quando houver. Cada lote
    é uma pasta com labelled-silver.jsonl, judgements.jsonl e base-questions.jsonl."""
    rng = random.Random(f"{semente}|lotes-existentes")
    por_lote = max(1, n // len(lotes))
    saida = []
    for pasta in lotes:
        pasta = Path(pasta)
        itens = {i["itemId"]: i for i in ler_jsonl(pasta / "labelled-silver.jsonl")}
        julg = {j["itemId"]: j for j in ler_jsonl(pasta / "judgements.jsonl") if not j.get("erro") and "criterios" in j}
        ids = sorted(set(itens) & set(julg))
        validos = [i for i in ids if juiz.aprovado(julg[i], REGRA)]
        invalidos = [i for i in ids if not juiz.aprovado(julg[i], REGRA)]
        n_val = min(len(validos), por_lote // 2)
        n_inv = min(len(invalidos), por_lote - n_val)
        n_val = min(len(validos), por_lote - n_inv)  # se faltam inválidos, completa com válidos
        escolhidos = rng.sample(validos, n_val) + rng.sample(invalidos, n_inv)
        saida += [{"lote": pasta.name, "item": itens[i], "antigo": julg[i]} for i in sorted(escolhidos)]
    return saida


def comparar_juizes(pares):
    """Concordância entre o veredito guardado e o novo: na regra completa e campo a campo. `pares` traz
    {"antigo": linha, "novo": linha} só de itens com os dois vereditos."""
    pares = [p for p in pares if p["novo"] and not p["novo"].get("erro") and "criterios" in p["novo"]]
    if not pares:
        return {"itens": 0}
    completa_a = [bool(juiz.aprovado(p["antigo"], REGRA)) for p in pares]
    completa_n = [bool(juiz.aprovado(p["novo"], REGRA)) for p in pares]
    campos = {}
    for c in CAMPOS_DO_JUIZ_COMPARADOS:
        a = [campos_do_veredito(p["antigo"])[c] for p in pares]
        b = [campos_do_veredito(p["novo"])[c] for p in pares]
        campos[c] = {"concordancia": sum(x == y for x, y in zip(a, b)) / len(pares)}
        if c not in ("qualidade",):
            campos[c]["kappa"] = kappa(a, b)
    return {"itens": len(pares), "regraCompleta": {"concordancia": sum(x == y for x, y in zip(completa_a, completa_n)) / len(pares),
                                                   "kappa": kappa(completa_a, completa_n), "validasAntigo": sum(completa_a),
                                                   "validasNovo": sum(completa_n)}, "campos": campos,
            "abaixoDe90PorCentoNaRegraCompleta": sum(x == y for x, y in zip(completa_a, completa_n)) / len(pares) < 0.9}


def cmd_lotes_existentes(a):
    saida = Path(a.saida)
    amostra = amostra_dos_lotes(a.lote, a.n)
    bases = {}
    for pasta in a.lote:
        for b in ler_jsonl(Path(pasta) / "base-questions.jsonl"):
            bases[(Path(pasta).name, b["question"]["id"])] = b
    registro = []
    cliente = cliente_do_juiz(a.modelo, a.env, registro, "juiz-lotes-existentes")
    arquivo = saida / "judgements-lotes-existentes.jsonl"
    aparar_cauda(arquivo)
    feitos = {(l["lote"], l["itemId"]) for l in ler_jsonl(arquivo) if not l.get("erro")}
    trava = threading.Lock()

    def um(x):
        item = dict(x["item"])
        linha = julgar_candidata(cliente, a.modelo, item, {item["baseId"]: bases[(x["lote"], item["baseId"])]}, 1)
        anexar(arquivo, dict(linha, lote=x["lote"]), trava)

    pendentes = [x for x in amostra if (x["lote"], x["item"]["itemId"]) not in feitos]
    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        list(pool.map(um, pendentes))
    gravar_uso(saida / "usage.jsonl", registro)
    novos = {(l["lote"], l["itemId"]): l for l in ler_jsonl(arquivo)}
    pares = [{"antigo": x["antigo"], "novo": novos.get((x["lote"], x["item"]["itemId"]))} for x in amostra]
    r = comparar_juizes(pares)
    r.update(modeloNovo=a.modelo, modeloGuardado="tencent/hy4-flash (OpenRouter)", semente=SEMENTE,
             lotes={p.name if hasattr(p, "name") else str(p): sum(1 for x in amostra if x["lote"] == Path(p).name) for p in a.lote})
    (saida / "judge-comparison-existing-batches.json").write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(r, indent=2, ensure_ascii=False))


def cmd_deepseek(a):
    """O segundo juiz de outra família nas MESMAS 40 candidatas do primeiro (o glm, substituído): DeepSeek pelo OpenCode Go."""
    saida = Path(a.saida)
    candidatas = ler_jsonl(saida / "candidates.jsonl")
    bases = {b["question"]["id"]: b for b in bases_de_2024(a.enem)}
    usadas = [bases[i] for i in sorted({c["baseId"] for c in candidatas})]
    por_id = {c["itemId"]: c for c in candidatas}
    amostra = [por_id[i] for i in sorteio_para_checagem(candidatas, N_SEGUNDO_JUIZ, "segundo-juiz")]
    registro = []
    julgar_lote(cliente_do_juiz(a.modelo, a.env, registro, "juiz-deepseek"), a.modelo, amostra, usadas, saida / "judgements-deepseek.jsonl", 1, a.workers)
    gravar_uso(saida / "usage.jsonl", registro)
    print(json.dumps(resumo_de_uso(registro), ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def comum(p):
        p.add_argument("--saida", type=Path, required=True)
        p.add_argument("--enem", type=Path, default=None, help="pasta com os <ano>.jsonl (padrão: data/enem)")
        p.add_argument("--workers", type=int, default=4)

    g = sub.add_parser("gerar")
    comum(g)
    g.add_argument("--limite", type=int, default=0, help="o ensaio: só as N primeiras bases (0 = todas)")
    g.add_argument("--env", default=None, help="arquivo .env com OPENROUTER_API_KEY")
    j = sub.add_parser("julgar")
    comum(j)
    j.add_argument("--modelo", default=MODELO_JUIZ)
    j.add_argument("--env", default=None, help="arquivo .env com OPENCODE_KEY")
    p = sub.add_parser("pontuar")
    comum(p)
    p.add_argument("--modelo", type=Path, default=RAIZ / "data" / "validity-model.json")
    c = sub.add_parser("checagens")
    comum(c)
    c.add_argument("--modelo", default=MODELO_JUIZ)
    c.add_argument("--juiz2", default=MODELO_JUIZ_2)
    c.add_argument("--env", default=None)
    l = sub.add_parser("lotes-existentes", help="re-julga ~30 itens dos lotes de treino com o juiz do OpenCode e compara com o veredito guardado")
    comum(l)
    l.add_argument("--lote", type=Path, action="append", required=True, help="pasta de um lote (repita para os dois)")
    l.add_argument("--n", type=int, default=30)
    l.add_argument("--modelo", default=MODELO_JUIZ)
    l.add_argument("--env", default=None)
    d = sub.add_parser("deepseek", help="o segundo juiz (DeepSeek, OpenCode Go) nas mesmas 40 candidatas")
    comum(d)
    d.add_argument("--modelo", default="deepseek-v4.1-flash")
    d.add_argument("--env", default=None)
    e = sub.add_parser("avaliar")
    comum(e)
    args = ap.parse_args(argv)
    {"gerar": cmd_gerar, "julgar": cmd_julgar, "pontuar": cmd_pontuar, "checagens": cmd_checagens, "lotes-existentes": cmd_lotes_existentes, "deepseek": cmd_deepseek, "avaliar": cmd_avaliar}[args.cmd](args)


if __name__ == "__main__":
    main()
