#!/usr/bin/env python3
"""Registra o treino do classificador em três experimentos separados do MLflow (requisito da disciplina).

O `validity-report.json` do treino traz tudo; este script o divide em:

  logbook-enem-baseline         uma rodada por baseline (classe majoritária, regra de similaridade, prior)
  logbook-enem-comparacao       uma rodada por família de modelo, com a melhor configuração: CV, teste, LOGO
  logbook-enem-hiperparametros  uma rodada por configuração da grade de cada família, com o F1 de CV

A rodada que o Model Registry usa continua sendo a de `log_run.py enem-train` (experimento
logbook-modelo-enem); estas só dão a visão por experimento. Cada rodada leva a tag `grupo` com o nome da
execução, e `label_source` quando os rótulos são silver.

Uso: python3 src/mlflow/log_experimentos.py --relatorio data/validity-report.json --nome 2026-12-01-pipeline
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from log_run import flatten  # noqa: E402

BASELINE = "logbook-enem-baseline"
COMPARACAO = "logbook-enem-comparacao"
HIPERPARAMETROS = "logbook-enem-hiperparametros"


def rodadas(relatorio):
    """[(experimento, nome, métricas, parâmetros)] a partir do relatório do treino."""
    saida = []
    for r in relatorio["results"]:
        sem_grade = {k: v for k, v in r.items() if k != "grid"}
        metricas, params = flatten(sem_grade)
        experimento = BASELINE if r["baseline"] else COMPARACAO
        saida.append((experimento, r["family"], metricas, params))
        if not r["baseline"]:
            for g in r.get("grid", []):
                metricas_g, params_g = flatten({"cvF1Mean": g["cvF1Mean"], "cvF1Std": g["cvF1Std"],
                                                "threshold": g["threshold"]})
                params_g.update({"family": r["family"], "params": str(g["params"])})
                saida.append((HIPERPARAMETROS, f"{r['family']} {g['params']}", metricas_g, params_g))
    return saida


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--relatorio", type=Path, required=True)
    ap.add_argument("--nome", required=True, help="nome da execução (vira a tag grupo)")
    args = ap.parse_args(argv)
    relatorio = json.loads(args.relatorio.read_text(encoding="utf-8"))

    from common import setup

    contagem = {}
    for experimento, nome, metricas, params in rodadas(relatorio):
        mlflow = setup(experimento)
        with mlflow.start_run(run_name=nome):
            for k, v in params.items():
                mlflow.log_param(k[:250], v[:6000])
            mlflow.log_metrics({k[:250]: v for k, v in metricas.items()})
            tags = {"grupo": args.nome, "logbook.kind": "enem-" + experimento.rsplit("-", 1)[-1]}
            if relatorio.get("labelSource"):
                tags["label_source"] = str(relatorio["labelSource"])
            if relatorio["selected"] == nome:
                tags["selecionado"] = "sim"
            mlflow.set_tags(tags)
        contagem[experimento] = contagem.get(experimento, 0) + 1
    for experimento, n in contagem.items():
        print(f"{n} rodadas em {experimento}")


if __name__ == "__main__":
    main()
