"""Levanta, dos dados versionados, as estatísticas descritivas que o relatório usa.

Não treina nada e não chama modelo nenhum: só conta e resume arquivos do repositório. Grava
resultados/dados.json, que figuras.py lê para desenhar as figuras e gerar numeros.tex.

Uso (a árvore precisa ter data/input-humano/ e o pilot-b.csv preenchido):
  python3 reports/relatorio-sbc/coletar.py --repo <raiz do Logbook-ML> --rotulos-antigos <jsonl> [--piloto-b <csv>]
"""

import argparse
import collections
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

LETRAS = "ABCDE"
AREAS = ["linguagens", "humanas", "natureza", "matematica"]
TESTE = "2024"


def ler_jsonl(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def auc(y, s):
    """ROC-AUC pela soma de postos (empates com o posto médio)."""
    pares = sorted(zip(s, y))
    postos, i = [0.0] * len(pares), 0
    while i < len(pares):
        j = i
        while j + 1 < len(pares) and pares[j + 1][0] == pares[i][0]:
            j += 1
        for k in range(i, j + 1):
            postos[k] = (i + j) / 2 + 1
        i = j + 1
    pos = sum(1 for _, v in pares if v)
    neg = len(pares) - pos
    if not pos or not neg:
        return None
    return (sum(p for p, (_, v) in zip(postos, pares) if v) - pos * (pos + 1) / 2) / (pos * neg)


def confusao(rotulo_invalido, previsto_invalido):
    c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for y, p in zip(rotulo_invalido, previsto_invalido):
        c["tp" if y and p else "fp" if p else "fn" if y else "tn"] += 1
    return c


def enem(repo):
    linhas = []
    for arquivo in sorted((repo / "data" / "enem").glob("*.jsonl")):
        for r in ler_jsonl(arquivo):
            r["edicao"] = arquivo.stem[:4]
            linhas.append(r)
    texto_so = [r for r in linhas if not r.get("IU")]
    palavras = lambda r: len(r["question"].split())
    edicoes = sorted({r["edicao"] for r in linhas})
    razao = {"maior": 0, "menor": 0, "igual": 0, "mais_longa_sem_empate": 0}
    for r in linhas:
        tam = [max(len(a.split()), 1) for a in r["alternatives"]]
        i = LETRAS.index(r["label"])
        erradas = statistics.mean(t for k, t in enumerate(tam) if k != i)
        razao["maior" if tam[i] > erradas else "menor" if tam[i] < erradas else "igual"] += 1
        razao["mais_longa_sem_empate"] += all(tam[i] > t for k, t in enumerate(tam) if k != i)
    return {
        "registros": len(linhas),
        "so_texto": len(texto_so),
        "com_imagem": len(linhas) - len(texto_so),
        "edicoes": edicoes,
        "dev_so_texto": sum(r["edicao"] != TESTE for r in texto_so),
        "teste_so_texto": sum(r["edicao"] == TESTE for r in texto_so),
        "area_so_texto": dict(collections.Counter(r["area"] for r in texto_so)),
        "edicao_area": {e: dict(collections.Counter(r["area"] for r in texto_so if r["edicao"] == e)) for e in edicoes},
        "imagem_por_edicao": {e: sum(bool(r.get("IU")) for r in linhas if r["edicao"] == e)
                              / sum(r["edicao"] == e for r in linhas) for e in edicoes},
        "letra": {l: sum(r["label"] == l for r in linhas) / len(linhas) for l in LETRAS},
        "palavras_por_area": {a: [palavras(r) for r in linhas if r["area"] == a] for a in AREAS},
        "palavras_dev": [palavras(r) for r in linhas if r["edicao"] != TESTE],
        "palavras_teste": [palavras(r) for r in linhas if r["edicao"] == TESTE],
        "certa_vs_erradas": {k: v / len(linhas) for k, v in razao.items()},
    }


def lote(repo):
    sys.path[:0] = [str(repo / "src" / "enem"), str(repo / "src" / "geracao")]
    import atributos_lexicais
    import juiz
    import resolvedor

    pasta = repo / "data" / "input-humano" / "lote-py"
    itens = ler_jsonl(pasta / "labelled.jsonl")
    bases = {b["question"]["id"]: b["question"] for b in ler_jsonl(pasta / "base-questions.jsonl")}
    emb = {l["itemId"]: l["features"] for l in ler_jsonl(pasta / "features.jsonl")}
    invalido = {i["itemId"]: not i["questaoValida"] for i in itens}
    y = [invalido[i["itemId"]] for i in itens]

    falhas = collections.Counter()
    for i in itens:
        if invalido[i["itemId"]]:
            for criterio, ok in i["judgeCriteria"].items():
                falhas[criterio] += not ok
            falhas["concorda_com_comando"] += not i["judgeCommandAgrees"]
            falhas["mantem_a_area"] += not i["judgeKeepsArea"]
            falhas["nao_copia_texto"] += bool(i["judgeCopiedText"])

    nomes = ["cos_question_stem", "cos_answer_correct", "cos_answer_best_wrong", "margin_correct_minus_wrong",
             "cos_pair_base", "cos_question_answer", "log_question_words", "log_answer_words",
             *atributos_lexicais.NOMES]
    x = [emb[i["itemId"]] + atributos_lexicais.atributos(i, bases[i["baseId"]]) for i in itens]
    colunas = {n: [linha[k] for linha in x] for k, n in enumerate(nomes)}
    dev = [k for k, i in enumerate(itens) if i["split"] == "dev"]
    por_atributo = {n: auc([y[k] for k in dev], [colunas[n][k] for k in dev]) for n in nomes}

    juizes = {}
    for arquivo in sorted((pasta / "juizes").glob("*.jsonl")):
        vereditos = {}
        for v in ler_jsonl(arquivo):
            if not v.get("erro"):
                vereditos.setdefault(v["itemId"], v)
        saida = {"julgados": sum(i["itemId"] in vereditos for i in itens)}
        for parte in ("dev", "test", None):
            sel = [i for i in itens if i["itemId"] in vereditos and (parte is None or i["split"] == parte)]
            yy = [invalido[i["itemId"]] for i in sel]
            pred = [not juiz.aprovado(vereditos[i["itemId"]]) for i in sel]
            c = confusao(yy, pred)
            n = sum(c.values())
            po = (c["tp"] + c["tn"]) / n
            pe = ((c["tp"] + c["fp"]) * (c["tp"] + c["fn"]) + (c["fn"] + c["tn"]) * (c["fp"] + c["tn"])) / n ** 2
            saida[parte or "todos"] = {**c, "n": n, "kappa": (po - pe) / (1 - pe) if pe < 1 else None}
        juizes[arquivo.stem] = saida

    respostas = {r["itemId"]: r for r in ler_jsonl(pasta / resolvedor.ARQUIVO)}
    disparou = []
    for i in itens:
        r = respostas.get(i["itemId"])
        if r and "letra" in r:
            disparou.append((invalido[i["itemId"]],
                             r["letra"] != i["derivedKey"] or r["corretas"] != [i["derivedKey"]]))

    with open(repo / "data" / "labeling" / "lote-py" / "rotulos-finais.csv", encoding="utf-8") as f:
        origem = collections.Counter(l["origem"] for l in csv.DictReader(f) if l["item_id"] in invalido)

    destaque = ["cos_answer_correct", "margin_correct_minus_wrong", "resp_apoio_no_texto", "resp_razao_comprimento"]
    return {
        "itens": len(itens),
        "validos": len(itens) - sum(y),
        "invalidos": sum(y),
        "partes": {p: {"validos": sum(i["split"] == p and not invalido[i["itemId"]] for i in itens),
                       "invalidos": sum(i["split"] == p and invalido[i["itemId"]] for i in itens),
                       "bases": len({i["baseId"] for i in itens if i["split"] == p})} for p in ("dev", "test")},
        "areas": {a: {"validos": sum(i["area"] == a and not invalido[i["itemId"]] for i in itens),
                      "invalidos": sum(i["area"] == a and invalido[i["itemId"]] for i in itens)} for a in AREAS},
        "falhas": dict(falhas),
        "origem": dict(origem),
        "n_atributos": len(nomes),
        "auc_por_atributo_dev": por_atributo,
        "distribuicoes": {n: {"validos": [v for v, inv in zip(colunas[n], y) if not inv],
                              "invalidos": [v for v, inv in zip(colunas[n], y) if inv]} for n in destaque},
        "juizes": juizes,
        "resolvedor": {"respondidos": len(disparou),
                       "disparos": sum(d for _, d in disparou),
                       "disparos_invalidos": sum(d and inv for inv, d in disparou),
                       "invalidos_respondidos": sum(inv for inv, _ in disparou)},
    }


def piloto(repo, piloto_b):
    """Kappa entre os avaliadores A e B no piloto, pelo mesmo comando do projeto."""
    pasta = repo / "data" / "labeling" / "lote-py"
    b = Path(piloto_b) if piloto_b else pasta / "pilot-b.csv"
    saida = subprocess.run([sys.executable, str(repo / "src" / "geracao" / "rotulagem.py"), "concordancia",
                            "-a", str(pasta / "pilot-a.csv"), "-b", str(b)],
                           capture_output=True, text=True, check=False).stdout
    valores = {}
    for linha in saida.splitlines():
        partes = linha.split()
        if linha.startswith("kappa questao_valida"):
            valores["questao_valida"] = float(partes[2])
        elif partes[:1] == ["kappa"] and len(partes) == 3:
            valores[partes[1]] = float(partes[2])
        elif linha.startswith("itens pareados"):
            valores["pareados"] = int(partes[-1])
    return valores


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else None


def vies_dos_juizes(repo, rotulos_antigos):
    """Quanto os juízes concordam com cada versão dos rótulos: antes da limpeza (ADR 0024), depois (ADR 0027)
    e com o avaliador A no piloto. Só contagem; serve para dizer se a revisão aproximou os rótulos dos juízes."""
    import juiz
    import rotulagem

    pasta = repo / "data" / "input-humano" / "lote-py"
    novos = {i["itemId"]: i["questaoValida"] for i in ler_jsonl(pasta / "labelled.jsonl")}
    antigos = {i["itemId"]: i["questaoValida"] for i in ler_jsonl(rotulos_antigos)}
    with open(repo / "data" / "labeling" / "lote-py" / "pilot-a.csv", encoding="utf-8-sig") as f:
        piloto_a = {}
        for l in csv.DictReader(f):
            extras = ("concorda_com_comando", "nao_copia_texto", "mantem_a_area")
            ok = all(l[c].strip() == "1" for c in (*juiz.CRITERIOS, *extras)) and int(l["qualidade"]) >= 2
            piloto_a[l["item_id"]] = ok
    saida = {"mudaram": sum(novos[k] != antigos[k] for k in novos),
             "mudaram_teste": sum(novos[i["itemId"]] != antigos[i["itemId"]]
                                  for i in ler_jsonl(pasta / "labelled.jsonl") if i["split"] == "test"),
             "invalidos_antes": sum(not v for v in antigos.values()), "juizes": {}}
    for arquivo in sorted((pasta / "juizes").glob("*.jsonl")):
        vereditos = {}
        for v in ler_jsonl(arquivo):
            if not v.get("erro"):
                vereditos.setdefault(v["itemId"], v)
        linha = {}
        for nome, rotulos in (("antes", antigos), ("depois", novos), ("avaliadorA", piloto_a)):
            ids = [k for k in rotulos if k in vereditos]
            linha[nome] = {"n": len(ids), "kappa": kappa([rotulos[k] for k in ids],
                                                       [juiz.aprovado(vereditos[k]) for k in ids])}
        saida["juizes"][arquivo.stem] = linha
    return saida


RODADAS_SOCRATICAS = [
    ("pt-nota", "2026-12-08-105327-bilingue-notas-pt"), ("pt-busca", "2026-12-08-111109-bilingue-busca-pt"),
    ("en-nota", "2026-12-08-111359-bilingue-notas-en"), ("en-nota-pt", "2026-12-08-111945-bilingue-notas-en-nota-pt"),
    ("en-busca", "2026-12-08-113510-bilingue-busca-en")]


def do_git(repo, ref, caminho):
    return json.loads(subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{caminho}"], check=True,
                                     capture_output=True, text=True).stdout)


def outros_componentes(repo, ref_rag, ref_socratico):
    """Geração (arquivos desta árvore) e RAG e socrático, lidos dos branches onde as rodadas foram gravadas."""
    pasta = repo / "data" / "evals" / "enem-real" / "2026-12-02"
    geracoes = ler_jsonl(pasta / "generations.jsonl")
    real = json.loads((pasta / "results.json").read_text(encoding="utf-8"))
    rag = do_git(repo, ref_rag, "data/rag-report.json")
    socratico = {}
    for chave, nome in RODADAS_SOCRATICAS:
        r = do_git(repo, ref_socratico, f"data/evals/socratic/{nome}/socratic-eval.json")
        socratico[chave] = {"ajustado": r["withModel"]["validTurnRate"], "base": r["withoutModel"]["validTurnRate"],
                            "p": r["mcnemarP"], "n": r["withModel"]["replies"]}
    treino = do_git(repo, ref_socratico, "data/socratic-train.json")
    checagens = real["checagensDoJuiz"]
    return {
        "geracao": {"n": len(geracoes), "formato": sum(bool(g["formatValid"]) for g in geracoes),
                    "diversas": sum(bool(g["diverse"]) for g in geracoes)},
        "geracaoReal": {"efeito": real["medidas"]["efeitoPrincipal"], "ic": real["intervalos95"]["efeitoPrincipal"],
                        "kappaOutro": checagens["segundoJuiz"]["kappa"],
                        "kappaDeepseek": checagens["segundoJuizDeepSeek"]["kappa"],
                        "kappaRepetido": checagens["juizPrincipalDeNovo"]["kappa"]},
        "rag": {k: rag[k] for k in ("enem", "general_chat", "corpus_sizes")},
        "socratico": socratico,
        "socraticoTreino": {k: treino[k] for k in ("train_examples", "minutes", "peak_vram_gb", "eval_loss")},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--piloto-b", default=None)
    ap.add_argument("--ref-rag", default="origin/feat/rag-retrieval-report")
    ap.add_argument("--ref-socratico", default="origin/feat/ml-socratic")
    ap.add_argument("--rotulos-antigos", type=Path, required=True,
                    help="labelled.jsonl de antes da limpeza: git show 5d7cab4:data/input-humano/lote-py/labelled.jsonl")
    args = ap.parse_args(argv)
    repo = args.repo.resolve()
    dados = {"enem": enem(repo), "lote": lote(repo), "piloto": piloto(repo, args.piloto_b)}
    dados["vies"] = vies_dos_juizes(repo, args.rotulos_antigos)
    dados["outros"] = outros_componentes(repo, args.ref_rag, args.ref_socratico)
    destino = Path(__file__).resolve().parent / "resultados" / "dados.json"
    destino.write_text(json.dumps(dados, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(destino)
    print(json.dumps({"enem": {k: v for k, v in dados["enem"].items() if not k.startswith("palavras")},
                      "lote": {k: v for k, v in dados["lote"].items() if k != "distribuicoes"},
                      "piloto": dados["piloto"], "vies": dados["vies"], "outros": dados["outros"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
