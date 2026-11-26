#!/usr/bin/env python3
"""Pontua as duas planilhas humanas da avaliação do RAG (RF08), sem o Logbook.

  python3 src/rag/pontuar.py --run data/rag-eval/run.json --a rater-a.csv --b rater-b.jsonl

O `rag-eval` (Go, no Logbook) grava o `run.json` e as planilhas em branco; duas pessoas
preenchem uma cada. Este passo confere a rodada e as planilhas e grava `data/rag-report.json`,
byte a byte o mesmo relatório que o antigo `rag-score` do Logbook gravava. O teste de paridade
usa uma rodada e planilhas geradas por esse comando em Go (`testdata/go-rag-score/`).
Só biblioteca padrão.
"""

import argparse
import csv
import hashlib
import json
import pathlib
import re
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[2]
PROTOCOLO = "turn-reference-human-alignment-v2"
NOTA_DO_PROTOCOLO = (
    ": two humans independently align displayed turn-level references to verbatim answer claims and source "
    "excerpts. Precision measures reference support under human alignment, not model-produced inline citation "
    "accuracy or claim coverage. Unaligned references are unsupported; retrieved-only sources are excluded from "
    "the denominator."
)
COLUNAS = ["run_id", "answer_id", "rater", "kind", "source_id", "sentence", "faithful", "relevance", "supported",
           "source_excerpt"]
CAMPOS_DA_RODADA = {
    "run_id", "revision", "ran_at", "embedding_model", "chat_model", "output_language", "corpus_kind",
    "citation_protocol", "corpus_fingerprints", "corpus_sizes", "query_fingerprint", "chat_preprompt_fingerprint",
    "enem", "general_chat", "answers",
}
CAMPOS_DA_PLANILHA = {"run_id", "answer_id", "rater", "faithful", "relevance", "citations"}
CAMPOS_DA_CITACAO = {"source_id", "sentence", "source_excerpt", "supported"}


class PlanilhaInvalida(ValueError):
    pass


# --- JSON como o Go escreve: <, > e & escapados -------------------------------------------------------

def _escapar_html(texto):
    return (texto.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def json_go(valor):
    """JSON compacto como o `json.Marshal` do Go."""
    return _escapar_html(json.dumps(valor, ensure_ascii=False, separators=(",", ":")))


def impressao(valores):
    """sha256 da lista ordenada, como `rageval.Fingerprint`."""
    return hashlib.sha256(json_go(sorted(valores)).encode("utf-8")).hexdigest()


def impressao_da_rodada(rodada):
    """Impressão da rodada sem o próprio run_id, como `ragEvalRun.fingerprint`."""
    copia = dict(rodada)
    copia["run_id"] = ""
    return impressao([json_go(copia)])


def sem_float_inteiro(valor):
    """O Go escreve 4 para 4.0; o Python escreveria 4.0."""
    if isinstance(valor, float) and valor.is_integer() and abs(valor) < 1e21:
        return int(valor)
    if isinstance(valor, dict):
        return {k: sem_float_inteiro(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [sem_float_inteiro(v) for v in valor]
    return valor


def escrever_json(caminho, valor):
    caminho = pathlib.Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    texto = _escapar_html(json.dumps(sem_float_inteiro(valor), ensure_ascii=False, indent=2))
    with open(caminho, "x", encoding="utf-8", newline="\n") as f:  # evidência nunca é sobrescrita
        f.write(texto + "\n")


# --- leitura das planilhas ------------------------------------------------------------------------------

def _booleano_opcional(valor):
    valor = valor.strip().lower()
    if valor == "":
        return None
    if valor in ("true", "1", "sim"):
        return True
    if valor in ("false", "0", "não", "nao"):
        return False
    raise PlanilhaInvalida("o julgamento deve ser true/false, 1/0 ou sim/não")


def _planilha_csv(caminho):
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        try:
            linhas = list(csv.reader(f, strict=True))
        except csv.Error:
            raise PlanilhaInvalida("CSV de julgamentos inválido") from None
    if not linhas or linhas[0] != COLUNAS:
        raise PlanilhaInvalida("colunas inesperadas no CSV de julgamentos")
    if any(len(l) != len(COLUNAS) for l in linhas[1:]):
        raise PlanilhaInvalida("linha de julgamento inválida")
    planilha, indices = [], {}
    for l in linhas[1:]:
        if l[3] != "answer":
            continue
        if l[1] in indices:
            raise PlanilhaInvalida("julgamento de resposta duplicado")
        relevancia = None
        if l[7] != "":
            if not re.fullmatch(r"[+-]?\d+", l[7]):
                raise PlanilhaInvalida("a relevância deve ser de 1 a 5")
            relevancia = int(l[7])
        indices[l[1]] = len(planilha)
        planilha.append({"run_id": l[0], "answer_id": l[1], "rater": l[2], "faithful": _booleano_opcional(l[6]),
                         "relevance": relevancia, "citations": []})
    for l in linhas[1:]:
        if l[3] == "answer":
            continue
        if l[3] != "citation":
            raise PlanilhaInvalida("tipo de julgamento desconhecido")
        i = indices.get(l[1])
        if i is None or planilha[i]["run_id"] != l[0] or planilha[i]["rater"] != l[2]:
            raise PlanilhaInvalida("citação sem julgamento de resposta correspondente")
        planilha[i]["citations"].append({"source_id": l[4], "sentence": l[5], "source_excerpt": l[9],
                                         "supported": _booleano_opcional(l[8])})
    return planilha


def _booleano_ou_nulo(v):
    return v is None or isinstance(v, bool)


def _inteiro_ou_nulo(v):
    return v is None or (isinstance(v, int) and not isinstance(v, bool))


def _registro_jsonl_valido(j):
    if not isinstance(j, dict) or not set(j) <= CAMPOS_DA_PLANILHA:
        return False
    textos = all(isinstance(j.get(k, ""), str) for k in ("run_id", "answer_id", "rater"))
    citacoes = j.get("citations") or []
    if not (textos and _booleano_ou_nulo(j.get("faithful")) and _inteiro_ou_nulo(j.get("relevance"))
            and isinstance(citacoes, list)):
        return False
    return all(isinstance(c, dict) and set(c) <= CAMPOS_DA_CITACAO and _booleano_ou_nulo(c.get("supported"))
               and all(isinstance(c.get(k, ""), str) for k in ("source_id", "sentence", "source_excerpt"))
               for c in citacoes)


def _planilha_jsonl(caminho):
    planilha = []
    for n, linha in enumerate(pathlib.Path(caminho).read_text(encoding="utf-8").splitlines(), 1):
        if not linha.strip():
            continue
        try:
            j = json.loads(linha)
        except ValueError:
            j = None
        if not _registro_jsonl_valido(j):
            raise PlanilhaInvalida(f"registro de avaliação inválido na linha {n}")
        planilha.append({
            "run_id": j.get("run_id", ""), "answer_id": j.get("answer_id", ""), "rater": j.get("rater", ""),
            "faithful": j.get("faithful"), "relevance": j.get("relevance"),
            "citations": [{"source_id": c.get("source_id", ""), "sentence": c.get("sentence", ""),
                           "source_excerpt": c.get("source_excerpt", ""), "supported": c.get("supported")}
                          for c in j.get("citations") or []]})
    return planilha


def ler_julgamentos(caminho):
    if pathlib.Path(caminho).suffix.lower() == ".csv":
        return _planilha_csv(caminho)
    return _planilha_jsonl(caminho)


# --- validação e pontuação ------------------------------------------------------------------------------

def _evidencia(corpo, fonte, citacao):
    frase, trecho = citacao["sentence"].strip(), citacao["source_excerpt"].strip()
    if frase and frase not in corpo:
        raise PlanilhaInvalida("a frase da citação não está na resposta")
    if trecho and trecho not in fonte:
        raise PlanilhaInvalida("o trecho da citação não está na fonte recuperada")
    if citacao["supported"] and (not frase or not trecho):
        raise PlanilhaInvalida("citação apoiada exige a afirmação literal da resposta e o trecho da fonte")


def _referencias(resposta, citacoes):
    fontes = {}
    for f in resposta["sources"]:
        if not f["id"] or f["id"] in fontes:
            raise PlanilhaInvalida("identidades das fontes recuperadas inválidas")
        fontes[f["id"]] = f
    esperadas = set()
    for ident in resposta["cited_sources"] or []:
        if not ident or ident in esperadas or ident not in fontes:
            raise PlanilhaInvalida("identidades das fontes citadas inválidas")
        esperadas.add(ident)
    if len(citacoes) != len(esperadas):
        raise PlanilhaInvalida("toda fonte citada precisa de julgamento humano")
    vistas = set()
    for c in citacoes:
        if c["source_id"] not in esperadas or c["source_id"] in vistas or c["supported"] is None:
            raise PlanilhaInvalida("julgamentos de citação incompletos")
        _evidencia(resposta["body"], fontes[c["source_id"]]["text"], c)
        vistas.add(c["source_id"])


def _validar_planilha(run_id, respostas, planilha):
    if not run_id or len(planilha) != len(respostas) or not respostas:
        raise PlanilhaInvalida("planilha de julgamentos incompleta")
    por_id = {}
    for r in respostas:
        if not r["id"] or r["id"] in por_id:
            raise PlanilhaInvalida("identidades das respostas inválidas")
        por_id[r["id"]] = r
    avaliador, julgamentos = "", {}
    for j in planilha:
        nome = j["rater"].strip()
        r = por_id.get(j["answer_id"])
        if (r is None or j["answer_id"] in julgamentos or j["run_id"] != run_id or not nome
                or j["faithful"] is None or j["relevance"] is None or not 1 <= j["relevance"] <= 5):
            raise PlanilhaInvalida("julgamento inválido, de outra rodada ou incompleto")
        if not avaliador:
            avaliador = nome
        if avaliador != nome:
            raise PlanilhaInvalida("a planilha mistura avaliadores")
        _referencias(r, j["citations"])
        julgamentos[j["answer_id"]] = j
    return avaliador, julgamentos


def pontuar_humanos(run_id, respostas, a, b):
    avaliador_a, primeira = _validar_planilha(run_id, respostas, a)
    avaliador_b, segunda = _validar_planilha(run_id, respostas, b)
    if avaliador_a == avaliador_b:
        raise PlanilhaInvalida("são necessárias duas pessoas distintas")
    n = len(respostas)
    fieis = discordancias = citadas = recuperadas = alinhadas = apoiadas = relevancia = 0
    for r in respostas:
        x, y = primeira[r["id"]], segunda[r["id"]]
        fieis += 1 if x["faithful"] and y["faithful"] else 0
        discordancias += 1 if x["faithful"] != y["faithful"] else 0
        relevancia += x["relevance"] + y["relevance"]
        citadas += len(r["cited_sources"] or [])
        recuperadas += len(r["sources"])
        for planilha in (x, y):
            for c in planilha["citations"]:
                alinhadas += 1 if c["sentence"].strip() else 0
                apoiadas += 1 if c["supported"] else 0
    return {
        "answers": n,
        "faithfulness_both_raters": fieis / n,
        "citation_precision": apoiadas / (2 * citadas) if citadas > 0 else 0.0,
        "mean_relevance": relevancia / (2 * n),
        "cited_sources": citadas,
        "retrieved_sources": recuperadas,
        "human_aligned_reference_judgments": alinhadas,
        "faithfulness_disagreements": discordancias,
    }


def ler_rodada(caminho):
    try:
        rodada = json.loads(pathlib.Path(caminho).read_text(encoding="utf-8"))
    except ValueError:
        rodada = None
    if not isinstance(rodada, dict) or not set(rodada) <= CAMPOS_DA_RODADA:
        raise PlanilhaInvalida("JSON de avaliação inválido")
    return rodada


def pontuar(caminho_rodada, caminho_a, caminho_b, saida):
    """Grava o relatório e devolve a linha de resumo."""
    r = ler_rodada(caminho_rodada)
    if not r.get("run_id") or r["run_id"] != impressao_da_rodada(r):
        raise PlanilhaInvalida("a impressão digital da rodada difere")
    if r.get("citation_protocol") != PROTOCOLO:
        raise PlanilhaInvalida("o protocolo de citação mudou; gere uma nova rodada")
    if len(r["answers"]) != 20 or r["enem"]["queries"] != 40 or r["general_chat"]["queries"] != 20:
        raise PlanilhaInvalida("experimento RF08 incompleto")
    humano = pontuar_humanos(r["run_id"], r["answers"], ler_julgamentos(caminho_a), ler_julgamentos(caminho_b))
    recuperacao_ok = all(r[k]["hit_at_8"] >= 0.8 and r[k]["mrr"] >= 0.5 for k in ("enem", "general_chat"))
    metas = (recuperacao_ok and humano["faithfulness_both_raters"] >= 0.8
             and humano["citation_precision"] >= 0.8 and humano["mean_relevance"] >= 4 and humano["cited_sources"] > 0)
    relatorio = {
        "run_id": r["run_id"], "revision": r["revision"], "embedding_model": r["embedding_model"],
        "chat_model": r["chat_model"], "output_language": r["output_language"], "corpus_kind": r["corpus_kind"],
        "corpus_fingerprints": r["corpus_fingerprints"], "corpus_sizes": r["corpus_sizes"],
        "query_fingerprint": r["query_fingerprint"], "chat_preprompt_fingerprint": r["chat_preprompt_fingerprint"],
        "enem": r["enem"], "general_chat": r["general_chat"], "human": humano, "targets_met": bool(metas),
        "citation_protocol": r["citation_protocol"] + NOTA_DO_PROTOCOLO,
    }
    escrever_json(saida, relatorio)
    return (f"Faithfulness={humano['faithfulness_both_raters']:.4f} citation precision="
            f"{humano['citation_precision']:.4f} mean relevance={humano['mean_relevance']:.4f}; "
            f"targets met={'true' if metas else 'false'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run.json da rodada (gravado pelo rag-eval)")
    p.add_argument("--a", required=True, help="planilha da primeira pessoa (CSV ou JSONL)")
    p.add_argument("--b", required=True, help="planilha da segunda pessoa (CSV ou JSONL)")
    p.add_argument("--saida", default=str(RAIZ / "data" / "rag-report.json"), help="relatório novo; nunca sobrescreve")
    a = p.parse_args(argv)
    try:
        print(pontuar(a.run, a.a, a.b, a.saida))
    except (PlanilhaInvalida, OSError, KeyError, TypeError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
