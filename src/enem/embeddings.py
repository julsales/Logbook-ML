"""Os 8 atributos de embedding do classificador questao_valida, em Python.

É a mesma conta de `internal/ml/validity/features.go` do Logbook (`PairFeatures`): os textos da
questão-base e do item derivado viram vetores do `nomic-embed-text` (Ollama, `/api/embed`) e os
atributos são cossenos e o log do número de palavras. Com isso o pipeline calcula sozinho os
atributos de um lote novo, sem o Logbook. O app continua calculando os mesmos 8 em Go na hora de
filtrar; `verificar` compara as duas contas em itens que já têm atributos do Go.

Os vetores são float32, como no Go, e a soma dos cossenos é float64.

Uso (um lote com labelled.jsonl, base-questions.jsonl e, se houver, features.jsonl):
  python3 src/enem/embeddings.py verificar data/input/go-sem-filtro   # confere 5 itens contra o Go
"""

import argparse
import hashlib
import json
import math
import os
import sys
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

MODELO = "nomic-embed-text"  # ai.EmbedModel do Logbook
HOST_PADRAO = "http://127.0.0.1:11434"
LOTE_DE_TEXTOS = 64
NOMES = [
    "cos_question_stem", "cos_answer_correct", "cos_answer_best_wrong", "margin_correct_minus_wrong",
    "cos_pair_base", "cos_question_answer", "log_question_words", "log_answer_words",
]
LETRAS = "ABCDE"


def host():
    return os.environ.get("OLLAMA_HOST", HOST_PADRAO).strip() or HOST_PADRAO


def embutir_ollama(textos, modelo=MODELO, endereco=None, timeout=300):
    """Vetores float32 dos textos, na mesma ordem. Erro claro se o Ollama ou o modelo não responderem."""
    endereco = (endereco or host()).rstrip("/")
    if not endereco.startswith(("http://", "https://")):
        endereco = "http://" + endereco
    vetores = []
    for i in range(0, len(textos), LOTE_DE_TEXTOS):
        corpo = json.dumps({"model": modelo, "input": textos[i:i + LOTE_DE_TEXTOS]}).encode()
        pedido = urllib.request.Request(endereco + "/api/embed", data=corpo,
                                        headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(pedido, timeout=timeout) as r:
                resposta = json.load(r)
        except urllib.error.HTTPError as erro:
            raise RuntimeError(f"o Ollama em {endereco} respondeu {erro.code} para {modelo} "
                               f"(o modelo foi baixado? `ollama pull {modelo}`)") from erro
        except (urllib.error.URLError, OSError) as erro:
            raise RuntimeError(f"não consegui falar com o Ollama em {endereco}: {erro}. Há atributos de embedding "
                               "a calcular e eles precisam dele (no Docker Compose: `docker compose --profile "
                               "embeddings run --rm ollama-modelo`; fora dele: `ollama serve`, `ollama pull "
                               f"{MODELO}` e a variável OLLAMA_HOST)") from erro
        lote = resposta.get("embeddings") or []
        if len(lote) != len(textos[i:i + LOTE_DE_TEXTOS]):
            raise RuntimeError(f"o Ollama devolveu {len(lote)} vetores para {len(textos[i:i + LOTE_DE_TEXTOS])} textos")
        vetores += [np.asarray(v, dtype=np.float32) for v in lote]
    return vetores


def cosseno(a, b):
    """Cosseno em float64 de dois vetores float32; 0 se os tamanhos diferem ou a norma é zero."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size == 0 or a.size != b.size:
        return 0.0
    na, nb = float(np.dot(a, a)), float(np.dot(b, b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b)) / (math.sqrt(na) * math.sqrt(nb))


def log_palavras(texto):
    """log1p do número de palavras; uma palavra é uma sequência de letras e dígitos (como o `logWords` do Go)."""
    n, dentro = 0, False
    for c in texto:
        eh = unicodedata.category(c).startswith("L") or unicodedata.category(c) == "Nd"
        if eh and not dentro:
            n += 1
        dentro = eh
    return math.log1p(n)


def textos_do_lote(base, itens):
    """Todos os textos que o lote precisa embutir (sem repetição, em ordem)."""
    certa = alternativa_certa(base)
    erradas = alternativas_erradas(base)
    textos = [base["stem"], certa, base["stem"] + "\n" + certa, *erradas]
    for item in itens:
        textos += [item["question"], item["answer"], item["question"] + "\n" + item["answer"]]
    return list(dict.fromkeys(textos))


def alternativa_certa(base):
    return base["alternatives"][LETRAS.index(base["answerKey"])]


def alternativas_erradas(base):
    return [a for i, a in enumerate(base["alternatives"]) if LETRAS[i] != base["answerKey"]]


def atributos_do_par(vetores, base, item):
    """Os 8 atributos de um item derivado; `vetores` mapeia texto -> vetor."""
    certa = alternativa_certa(base)
    erradas = alternativas_erradas(base)
    v = vetores.__getitem__
    resposta = v(item["answer"])
    melhor_errada = max((cosseno(resposta, v(w)) for w in erradas), default=0.0) if erradas else 0.0
    cos_certa = cosseno(resposta, v(certa))
    return [
        cosseno(v(item["question"]), v(base["stem"])),
        cos_certa,
        melhor_errada,
        cos_certa - melhor_errada,
        cosseno(v(item["question"] + "\n" + item["answer"]), v(base["stem"] + "\n" + certa)),
        cosseno(v(item["question"]), v(item["answer"])),
        log_palavras(item["question"]),
        log_palavras(item["answer"]),
    ]


def texto_sha(base, item):
    """Impressão digital dos textos de que os 8 atributos dependem (base e item derivado). O cache guarda esta
    marca: se o texto de um item muda e o itemId fica igual, o vetor guardado deixa de valer."""
    partes = [base["stem"], base["alternatives"], base["answerKey"]] if base else []
    partes += [item["question"], item["answer"]]
    return hashlib.sha256(json.dumps(partes, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def calcular(base, itens, embutir=embutir_ollama):
    """Um vetor de 8 atributos por item (na ordem de `itens`). `embutir(textos)` devolve os vetores."""
    textos = textos_do_lote(base, itens)
    vetores = dict(zip(textos, embutir(textos)))
    return [atributos_do_par(vetores, base, item) for item in itens]


def sem_cache(rotulados, cache):
    """Os itens rotulados que ainda não têm os 8 atributos em `cache` (e por isso precisam do Ollama)."""
    return [linha for linha in rotulados if linha["itemId"] not in cache]


def completar(rotulados, bases, cache, embutir=embutir_ollama):
    """Devolve {itemId: [8 atributos]} para todos os itens rotulados.

    `cache` é {itemId: [8 atributos]} de execuções anteriores (ou do `classify-features` do Logbook): o que já
    está nele não é calculado de novo. Só os itens novos chamam o Ollama, agrupados por questão-base.
    """
    por_base = {b["question"]["id"]: b["question"] for b in bases}
    saida = {i: list(f) for i, f in cache.items()}
    faltam = {}
    for linha in rotulados:
        if linha["itemId"] not in saida:
            if linha["baseId"] not in por_base:
                raise ValueError(f"{linha['itemId']}: a questão-base {linha['baseId']} não está em base-questions.jsonl")
            faltam.setdefault(linha["baseId"], []).append(linha)
    for base_id, itens in faltam.items():
        for linha, atributos in zip(itens, calcular(por_base[base_id], itens, embutir)):
            saida[linha["itemId"]] = atributos
    return saida, sum(len(v) for v in faltam.values())


def ler_jsonl(caminho):
    caminho = Path(caminho)
    if not caminho.is_file():
        return []
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def verificar(rotulados, bases, cache, n=5, tolerancia=1e-3, embutir=embutir_ollama):
    """Recalcula `n` itens que já têm atributos do Go e devolve a maior diferença. Levanta se passar da tolerância."""
    comuns = [linha for linha in rotulados if linha["itemId"] in cache][:n]
    if not comuns:
        raise ValueError("nenhum item do lote tem atributos do Go para comparar")
    novos, _ = completar(comuns, bases, {}, embutir)
    pior = max(abs(a - b) for linha in comuns for a, b in zip(novos[linha["itemId"]], cache[linha["itemId"]]))
    if pior > tolerancia:
        raise AssertionError(f"os atributos em Python diferem dos do Go em até {pior:.2g} (tolerância {tolerancia:g})")
    return pior


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verificar", help="recalcula alguns itens e compara com features.jsonl (do Go)")
    v.add_argument("lote", type=Path)
    v.add_argument("-n", type=int, default=5)
    args = ap.parse_args(argv)
    rotulados = ler_jsonl(args.lote / "labelled.jsonl") or ler_jsonl(args.lote / "labelled-silver.jsonl")
    cache = {linha["itemId"]: linha["features"][:8] for linha in ler_jsonl(args.lote / "features.jsonl")}
    pior = verificar(rotulados, ler_jsonl(args.lote / "base-questions.jsonl"), cache, args.n)
    print(f"ok: {args.n} itens conferidos, maior diferença {pior:.2g}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, AssertionError, ValueError) as erro:
        sys.exit(f"erro: {erro}")
