#!/usr/bin/env python3
"""Grava o relatório de recuperação do RAG (RF08) a partir de uma rodada do Logbook.

  python3 src/rag/relatorio.py --run data/rag-run-01/run.json

O `rag-eval` (Go, no Logbook) mede Hit@8 e MRR e grava o `run.json`. Este passo confere a rodada
e grava `data/rag-report.json`, que o dashboard e o MLflow leem, com a origem das consultas e o
julgamento humano das respostas pendente (`human: null`). Com as duas planilhas preenchidas, o
relatório completo sai de `pontuar.py`. Numa rodada só do ENEM (`rag-eval -enem-only`), o chat
fica pendente (`general_chat: null`) e as metas ficam sem resposta (`targets_met: null`).
Só biblioteca padrão.
"""

import argparse
import sys

import pontuar

METAS = (("hit_at_8", 0.8), ("mrr", 0.5))
PARTES = (("enem", 40), ("general_chat", 20))
DA_RODADA = ("run_id", "revision", "ran_at", "embedding_model", "corpus_kind", "corpus_fingerprints",
             "corpus_sizes", "query_fingerprint")


def _origem(partes):
    """De onde vêm os itens relevantes: da própria fonte da consulta, de revisão humana, ou os dois."""
    derivadas = sum(p.get("derived_relevance_queries", 0) for p in partes)
    if derivadas == 0:
        return "human-reviewed"
    return "derived-from-source" if derivadas == sum(p["queries"] for p in partes) else "mixed"


def gerar(caminho_rodada, saida):
    """Grava o relatório e devolve a linha de resumo."""
    r = pontuar.ler_rodada(caminho_rodada)
    if not r.get("run_id") or r["run_id"] != pontuar.impressao_da_rodada(r):
        raise pontuar.PlanilhaInvalida("a impressão digital da rodada difere")
    so_enem = r["general_chat"]["queries"] == 0 and not r["answers"]
    medidas = PARTES[:1] if so_enem else PARTES
    if any(r[parte]["queries"] != n for parte, n in medidas):
        raise pontuar.PlanilhaInvalida("experimento RF08 incompleto")
    partes = {parte: {k: v for k, v in r[parte].items() if k != "results"} for parte, _ in medidas}
    # A meta vale para os dois recuperadores: sem o chat ainda não há resposta.
    metas = None if so_enem else all(p[chave] >= meta for p in partes.values() for chave, meta in METAS)
    pontuar.escrever_json(saida, {
        **{k: r[k] for k in DA_RODADA},
        "relevance_basis": _origem(partes.values()),
        **{parte: partes.get(parte) for parte, _ in PARTES},
        "human": None,
        "targets_met": metas,
        "targets_scope": "retrieval",
    })
    medido = {parte: f"Hit@8={p['hit_at_8']:.4f} MRR={p['mrr']:.4f}" for parte, p in partes.items()}
    resposta = "pending" if metas is None else str(metas).lower()
    return (f"ENEM {medido['enem']}; chat {medido.get('general_chat', 'not measured')}; "
            f"retrieval targets met={resposta}; human judgment pending")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run.json da rodada (gravado pelo rag-eval)")
    p.add_argument("--saida", default=str(pontuar.RAIZ / "data" / "rag-report.json"),
                   help="relatório novo; nunca sobrescreve")
    a = p.parse_args(argv)
    try:
        print(gerar(a.run, a.saida))
    except (pontuar.PlanilhaInvalida, OSError, KeyError, TypeError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
