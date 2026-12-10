#!/usr/bin/env python3
"""Registra no MLflow um treino ou uma avaliação da trilha de ML.

O treino (src/enem/treino.py, src/socratic/) e os comandos do Logbook
(geração de questões, rotulagem, avaliação do RAG, do chat e do modo
socrático, desempenho) escrevem seus relatórios JSON em data/. Este script
só lê esses relatórios e cria uma rodada no MLflow: números viram métricas,
textos viram parâmetros e os arquivos vão como artefatos. Não depende do
código do Logbook.

Os treinos (enem-train e socratic-train) também registram o modelo como
pyfunc em "modelo", pronto para o Model Registry (registry.py).

Uso:
  python3 src/mlflow/log_run.py enem-train
  python3 src/mlflow/log_run.py socratic-eval --artifact data/socratic-blind.csv

O banco é mlruns/mlflow.db (common.py); veja com src/mlflow/ui.sh.
"""

import argparse
import json
import tempfile
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data"

# Cada tipo de rodada: experimento do MLflow e relatórios lidos de data/.
KINDS = {
    "derive": ("logbook-derivadas", ["derive-report.json"]),
    "labels": ("logbook-rotulagem", ["label-agreement.json"]),
    "enem-train": ("logbook-modelo-enem", ["validity-report.json", "enem-eval.json"]),
    "enem-eval": ("logbook-modelo-enem", ["enem-eval.json"]),
    "enem-filter": ("logbook-modelo-enem", ["filtro-eval.json"]),
    "socratic-train": ("logbook-modelo-socratico", ["socratic-train.json", "socratic-pt-stats.json"]),
    "socratic-eval": ("logbook-modelo-socratico", ["socratic-eval.json", "socratic-human.json"]),
    "rag": ("logbook-rag", ["rag-report.json"]),
    "bench": ("logbook-desempenho", ["bench.json"]),
}

# Campos que identificam um item de lista (por exemplo, uma família de modelo).
LIST_KEYS = ("family", "model", "split", "name", "area")


def _key(part):
    return re.sub(r"[^0-9A-Za-z_\-. /:]", "_", str(part))


def flatten(value, prefix=""):
    """Achata um relatório em (métricas, parâmetros).

    Números e booleanos viram métricas (booleano = 0/1); textos viram parâmetros.
    Itens de lista são nomeados pelos campos de LIST_KEYS que tiverem, ou pelo índice.
    """
    metrics, params = {}, {}

    def walk(v, path):
        if isinstance(v, bool):
            metrics[path] = float(v)
        elif isinstance(v, (int, float)):
            metrics[path] = float(v)
        elif isinstance(v, str):
            params[path] = v
        elif isinstance(v, dict):
            for k, sub in v.items():
                walk(sub, f"{path}.{_key(k)}" if path else _key(k))
        elif isinstance(v, list):
            if v and all(not isinstance(x, (dict, list)) for x in v):
                params[path] = ",".join(str(x) for x in v)[:500]
                return
            for i, sub in enumerate(v):
                name = str(i)
                if isinstance(sub, dict):
                    ids = [_key(sub[k]) for k in LIST_KEYS if isinstance(sub.get(k), str) and sub[k]]
                    if ids:
                        name = "/".join(ids)
                walk(sub, f"{path}.{name}" if path else name)

    walk(value, prefix)
    return metrics, params


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def summary_metrics(kind, base):
    """Métricas com nome fixo, usadas para escolher e promover versões (registry.py)."""
    out = {}
    if kind == "enem-train":
        report = _read(base / "validity-report.json") or {}
        selected = next((r for r in report.get("results", []) if r.get("family") == report.get("selected")), None)
        if selected:
            for k in ("f1", "precision", "recall", "prAuc", "brier"):
                if isinstance(selected.get("test", {}).get(k), (int, float)):
                    out[f"teste_{k}"] = float(selected["test"][k])
            out["cv_f1"] = float(selected.get("cvF1Mean", 0))
            out["supera_baselines"] = float(bool(selected.get("beatsBaselines")))
            out["atinge_recall"] = float(bool(selected.get("meetsRecall")))
            if isinstance(selected.get("test", {}).get("rejectionRate"), (int, float)):
                out["teste_aceite"] = 1.0 - float(selected["test"]["rejectionRate"])
            out["limiar_por_aceite"] = float(report.get("thresholdRule") == "aceite")
    if kind in ("enem-train", "enem-eval"):
        ev = _read(base / "enem-eval.json") or {}
        for side, name in (("withModel", "com_modelo"), ("withoutModel", "sem_modelo")):
            if isinstance(ev.get(side, {}).get("invalidRate"), (int, float)):
                out[f"invalidas_servidas_{name}"] = float(ev[side]["invalidRate"])
    if kind == "socratic-train":
        train = _read(base / "socratic-train.json") or {}
        if isinstance(train.get("eval_loss"), (int, float)):
            out["eval_loss"] = float(train["eval_loss"])
    if kind == "socratic-eval":
        ev = _read(base / "socratic-eval.json") or {}
        if "mcnemarP" in ev:
            out["mcnemar_p"] = float(ev["mcnemarP"])
        for side, name in (("withModel", "com_modelo"), ("withoutModel", "sem_modelo")):
            if isinstance(ev.get(side, {}).get("validTurnRate"), (int, float)):
                out[f"turno_valido_{name}"] = float(ev[side]["validTurnRate"])
        # Nota cega de duas pessoas (src/socratic/nota_cega.py), junto da rodada congelada que elas avaliaram.
        human = _read(base / "socratic-human.json") or {}
        if "atingeMeta" in human:
            out["nota_cega_atinge_meta"] = float(bool(human["atingeMeta"]))
            out["nota_cega_avaliadores"] = float(human.get("avaliadores", 0))
            out["nota_cega_sinal_p"] = float(human.get("sinalP", 1.0))
            for side, name in (("comModelo", "com_modelo"), ("semModelo", "sem_modelo")):
                if isinstance(human.get(side, {}).get("media"), (int, float)):
                    out[f"nota_cega_{name}"] = float(human[side]["media"])
    return out


def log_model(mlflow, kind, base):
    """Registra o modelo treinado como pyfunc em "modelo"."""
    import models

    code = [str(Path(models.__file__))]
    if kind == "enem-train" and (base / "validity-model.json").is_file():
        import pandas as pd

        # Um exemplo de entrada (coluna "features") deixa o MLflow inferir a assinatura do modelo.
        data = json.loads((base / "validity-model.json").read_text(encoding="utf-8"))
        n = len(data.get("featureNames") or models.FEATURE_NAMES)
        mlflow.pyfunc.log_model("modelo", python_model=models.EnemValidityModel(), code_paths=code,
                                artifacts={"classificador": str(base / "validity-model.json")},
                                input_example=pd.DataFrame({"features": [[0.0] * n]}),
                                pip_requirements=["mlflow==2.22.1", "pandas", "numpy"])
    elif kind == "socratic-train":
        mlflow.pyfunc.log_model("modelo", python_model=models.SocraticModel(), code_paths=code,
                                model_config={"ollama_tag": models.SOCRATIC_TAG},
                                pip_requirements=["mlflow==2.22.1", "pandas"])


def git_commit(repo=None):
    """Commit de um repositório (sem precisar do git instalado, como no Docker)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from git_head import head

    try:
        return head(repo or ROOT.parent)
    except (OSError, IndexError, SystemExit):
        return ""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=sorted(KINDS))
    p.add_argument("--dir", default=str(ROOT), help="pasta com os relatórios (padrão: data)")
    p.add_argument("--name", help="nome da rodada no MLflow")
    p.add_argument("--artifact", action="append", default=[], help="arquivo ou pasta extra para anexar")
    args = p.parse_args(argv)

    from common import setup  # só aqui, para os testes não dependerem do MLflow
    from graficos import desenhar

    experiment, files = KINDS[args.kind]
    base = Path(args.dir)
    reports = [base / f for f in files if (base / f).is_file()]
    if not reports:
        sys.exit(f"erro: nenhum relatório de {args.kind} em {base} ({', '.join(files)})")

    mlflow = setup(experiment)
    with mlflow.start_run(run_name=args.name or args.kind) as run:
        tags = {"logbook.kind": args.kind, "logbook-ml.commit": git_commit()}
        for path in reports:
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics, params = flatten(data, path.stem)
            # Todo resultado diz se o dado é real ou sintético (requisito da proposta).
            for flag in ("synthetic", "real"):
                if f"{path.stem}.{flag}" in metrics:
                    tags["logbook.dados"] = "sintético" if (metrics[f"{path.stem}.{flag}"] == 1) == (flag == "synthetic") else "real"
            # Rótulos silver (veredito do verificador) só testam o pipeline: ficam marcados.
            if isinstance(data, dict) and data.get("labelSource"):
                tags["label_source"] = str(data["labelSource"])
            for k, v in params.items():
                mlflow.log_param(k[:250], v[:6000])
            mlflow.log_metrics({k[:250]: v for k, v in metrics.items()})
            mlflow.log_artifact(str(path), "relatorios")
            with tempfile.TemporaryDirectory() as tmp:
                for imagem in desenhar(data, tmp):
                    mlflow.log_artifact(str(imagem), "graficos")
        for extra in args.artifact:
            e = Path(extra)
            (mlflow.log_artifacts if e.is_dir() else mlflow.log_artifact)(str(e), e.name if e.is_dir() else "anexos")
        summary = summary_metrics(args.kind, base)
        if summary:
            mlflow.log_metrics(summary)
        log_model(mlflow, args.kind, base)
        mlflow.set_tags(tags)
        print(f"rodada {run.info.run_id} registrada no MLflow: experimento {experiment}, {len(reports)} relatório(s)")


if __name__ == "__main__":
    main()
