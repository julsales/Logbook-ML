#!/usr/bin/env python3
"""Model Registry dos dois modelos do Logbook: versões, promoção e previsão.

Segue o fluxo da atividade de versionamento da disciplina:
  melhor     escolhe a melhor rodada de treino de um modelo
  registrar  registra o modelo dessa rodada (nova versão no Registry)
  promover   leva uma versão a Staging ou Production, só se passar na regra
  versoes    lista as versões com estágio, rodada e métricas
  prever     carrega models:/<nome>/Production e prevê (o cliente nunca muda)
  release    prepara a release do Hugging Face a partir da versão em Production
             (não envia nada: copia o classificador e imprime os comandos para
             o Logbook empacotar o modelo e você publicar com a sua conta)

Regras de promoção (metas de docs/specs/ml-track.md):
  ENEM      Staging:    supera os baselines no teste 2024 e recall da classe inválida ≥ 0,80
                        (com o limiar pela taxa de aceite, ADR 0029: aceita ao menos metade no teste)
            Production: além disso, serve menos questões inválidas com o modelo do que sem
  socrático Staging:    nota cega de duas pessoas (src/socratic/nota_cega.py, ADR 0030): média do modelo ≥ 3,5
                        e cada pessoa deu ao modelo média maior que à resposta sem ele
            Production: além disso, teste do sinal p < 0,05 nessas notas e avaliação com e sem com
                        McNemar p < 0,05 a favor do modelo

Uso:
  python3 src/mlflow/registry.py registrar enem
  python3 src/mlflow/registry.py promover enem 1 Production
  python3 src/mlflow/registry.py prever enem data/features.jsonl
  python3 src/mlflow/registry.py release enem

Da versão em Production até o app:
  Registry (Production, versão N, rodada R)
    -> release grava data/releases/<modelo>-<tag>/release.json
       (tag, versão do Registry, rodada, commit) e marca a versão com a tag;
       no ENEM, copia o validity-model.json da rodada para a mesma pasta
    -> o Logbook empacota o modelo (enem-model-pack) e você envia ao Hugging
       Face com os comandos impressos
    -> o app fixa a tag e o sha256 (enemmodel.HFRevision e enemmodel.Published)
"""

import argparse
import hashlib
import json
import re
import shlex
import shutil
import sys
from pathlib import Path

from common import ENEM_MODEL, EXPERIMENTS, SOCRATIC_MODEL, setup

RELEASES = EXPERIMENTS / "releases"
HF_REPOS = {"enem": "julsales/logbook-enem-model", "socratico": "julsales/logbook-socratic-qwen3-1.7b"}

MODELS = {
    "enem": {"name": ENEM_MODEL, "experiment": "logbook-modelo-enem", "kind": "enem-train", "metric": "teste_f1"},
    "socratico": {"name": SOCRATIC_MODEL, "experiment": "logbook-modelo-socratico", "kind": "socratic-train",
                  "metric": "eval_loss", "desc": False},
}


def silver_bloqueia(tags, stage):
    """Modelo treinado com rótulos silver (ADR 0015) nunca vai para Production."""
    return stage == "Production" and tags.get("label_source") == "silver"


def rule(model, stage, metrics):
    """Devolve (passou, motivo) para levar uma versão ao estágio."""
    m = metrics
    if model == "enem":
        checks = [("supera os baselines no teste 2024", m.get("supera_baselines") == 1)]
        if m.get("limiar_por_aceite") == 1:  # ADR 0029: o limiar sai da taxa de aceite, não do recall
            checks.append(("aceita ao menos metade das questões no teste 2024", (m.get("teste_aceite") or 0) >= 0.5))
        else:
            checks.append(("recall da classe inválida ≥ 0,80", m.get("atinge_recall") == 1))
        if stage == "Production":
            com, sem = m.get("invalidas_servidas_com_modelo"), m.get("invalidas_servidas_sem_modelo")
            checks.append(("serve menos inválidas com o modelo do que sem",
                           com is not None and sem is not None and com < sem))
    else:
        checks = [("nota cega de duas pessoas atinge a meta (média ≥ 3,5 e as duas preferem o modelo)",
                   m.get("nota_cega_atinge_meta") == 1 and m.get("nota_cega_avaliadores") == 2)]
        if stage == "Production":
            sinal = m.get("nota_cega_sinal_p")
            checks.append(("teste do sinal p < 0,05 a favor do modelo nas notas cegas", sinal is not None and sinal < 0.05))
            p, com, sem = m.get("mcnemar_p"), m.get("turno_valido_com_modelo"), m.get("turno_valido_sem_modelo")
            checks.append(("McNemar p < 0,05 a favor do modelo",
                           p is not None and p < 0.05 and com is not None and sem is not None and com > sem))
    failed = [name for name, ok in checks if not ok]
    return not failed, "ok" if not failed else "falhou: " + "; ".join(failed)


def best_run(mlflow, model):
    """Q1: a rodada de treino com a melhor métrica do modelo."""
    spec = MODELS[model]
    exp = mlflow.get_experiment_by_name(spec["experiment"])
    if exp is None:
        sys.exit(f"erro: experimento {spec['experiment']} vazio; rode log_run.py {spec['kind']}")
    runs = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.`logbook.kind` = '{spec['kind']}'",
                              order_by=[f"metrics.{spec['metric']} {'DESC' if spec.get('desc', True) else 'ASC'}"],
                              max_results=1)
    if runs.empty:
        sys.exit(f"erro: nenhuma rodada {spec['kind']} em {spec['experiment']}")
    return runs.iloc[0]


def run_metrics(client, model, run_id):
    """Métricas da rodada de treino e, para a promoção, da última avaliação com e sem."""
    metrics = dict(client.get_run(run_id).data.metrics)
    if model == "socratico":
        import mlflow

        exp = mlflow.get_experiment_by_name(MODELS[model]["experiment"])
        ev = mlflow.search_runs([exp.experiment_id], filter_string="tags.`logbook.kind` = 'socratic-eval'",
                                order_by=["start_time DESC"])
        if not ev.empty:
            auto_keys = ("mcnemar_p", "turno_valido_com_modelo", "turno_valido_sem_modelo")
            cega_keys = ("nota_cega_atinge_meta", "nota_cega_avaliadores", "nota_cega_sinal_p",
                         "nota_cega_com_modelo", "nota_cega_sem_modelo")
            fonte_auto = ev[ev["metrics.mcnemar_p"].notna()] if "metrics.mcnemar_p" in ev.columns else ev
            fonte_cega = (ev[ev["metrics.nota_cega_atinge_meta"].notna()]
                          if "metrics.nota_cega_atinge_meta" in ev.columns else ev)
            for fonte, chaves in ((fonte_auto if not fonte_auto.empty else ev, auto_keys),
                                  (fonte_cega if not fonte_cega.empty else ev, cega_keys)):
                for k in chaves:
                    if f"metrics.{k}" in fonte.columns:
                        val = fonte.iloc[0][f"metrics.{k}"]
                        if val is not None and val == val:  # ignora None/NaN
                            metrics[k] = val
    return metrics


def next_tag(model, releases=RELEASES):
    """v1, v2, ...: uma a mais que a maior release já preparada deste modelo."""
    used = [int(m.group(1)) for d in releases.glob(f"{model}-v*")
            if (m := re.fullmatch(rf"{model}-v(\d+)", d.name))]
    return f"v{max(used, default=0) + 1}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_release(mlflow, client, model, tag=None):
    spec = MODELS[model]
    prod = client.get_latest_versions(spec["name"], stages=["Production"])
    if not prod:
        sys.exit(f"erro: {spec['name']} não tem versão em Production; promova uma antes")
    version = prod[0]
    run = client.get_run(version.run_id)
    tag = tag or next_tag(model)
    out = RELEASES / f"{model}-{tag}"
    if out.exists():
        sys.exit(f"erro: {out} já existe; uma tag publicada não muda")
    out.mkdir(parents=True)
    repo = HF_REPOS[model]
    info = {"model": spec["name"], "tag": tag, "huggingFace": repo,
            "registryVersion": version.version, "runId": version.run_id,
            "logbookMlCommit": run.data.tags.get("logbook-ml.commit", ""),
            "dados": run.data.tags.get("logbook.dados", "")}
    if model == "enem":
        # O modelo que o app baixa é montado pelo Logbook (enem-model-pack), que
        # junta este classificador às questões do ENEM e roda a inferência em Go.
        local = mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path="anexos/validity-model.json",
                                                    dst_path=str(out / ".download"))
        classifier = out / "validity-model.json"
        shutil.move(local, classifier)
        shutil.rmtree(out / ".download", ignore_errors=True)
        info["classifier"] = classifier.name
        info["classifierSha256"] = sha256(classifier)
        target = out / "enem-model.json.gz"
        info["file"] = target.name
        info["url"] = f"https://huggingface.co/{repo}/resolve/{tag}/{target.name}"
        commands = [
            f"# no Logbook: go run ./cmd/logbook-ml enem-model-pack -classifier {shlex.quote(str(classifier.resolve()))} -out {shlex.quote(str(target.resolve()))}",
            f"hf repos create {shlex.quote(repo)} --public --exist-ok",
            f"hf upload {shlex.quote(repo)} {shlex.quote(str(target.resolve()))} {shlex.quote(target.name)}",
            f"hf repos tag create {shlex.quote(repo)} {shlex.quote(tag)}",
            f'# no Logbook: enemmodel.HFRevision = "{tag}" e '
            f'enemmodel.Published = HuggingFace(HFRepo, HFRevision, "<sha256 que o enem-model-pack imprimir>")',
        ]
    else:
        info["ollama"] = f"hf.co/{repo}:Q4_K_M"
        commands = [
            "src/socratic/export.sh --publish   # GGUF desta rodada (adaptador em data/model/socratic)",
            f"hf repos tag create {shlex.quote(repo)} {shlex.quote(tag)}",
            "# no Logbook: socratic.Published = true",
        ]
    info["commands"] = commands
    (out / "release.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    client.set_model_version_tag(spec["name"], version.version, "release", f"{repo}@{tag}")
    if info.get("classifierSha256"):
        client.set_model_version_tag(spec["name"], version.version, "classifier_sha256", info["classifierSha256"])
    print(f"release {tag} preparada em {out} (versão {version.version}, rodada {version.run_id})")
    print("Nada foi enviado. Para publicar com a sua conta do Hugging Face:")
    for c in commands:
        print("  " + c)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("melhor", "registrar", "versoes"):
        sub.add_parser(cmd).add_argument("modelo", choices=MODELS)
    pr = sub.add_parser("promover")
    pr.add_argument("modelo", choices=MODELS)
    pr.add_argument("versao")
    pr.add_argument("estagio", choices=["Staging", "Production"])
    pv = sub.add_parser("prever")
    pv.add_argument("modelo", choices=MODELS)
    pv.add_argument("entrada", help="features.jsonl (enem) ou CSV com enunciado,aluno (socrático)")
    pv.add_argument("--estagio", default="Production")
    rl = sub.add_parser("release")
    rl.add_argument("modelo", choices=MODELS)
    rl.add_argument("--tag", help="padrão: a próxima (v1, v2, ...)")
    args = p.parse_args(argv)

    mlflow = setup()
    from mlflow import MlflowClient

    client = MlflowClient()
    spec = MODELS[args.modelo]

    if args.cmd == "melhor":
        run = best_run(mlflow, args.modelo)
        print(f"{run.run_id}  {spec['metric']}={run.get('metrics.' + spec['metric'])}")
    elif args.cmd == "registrar":
        run = best_run(mlflow, args.modelo)
        version = mlflow.register_model(f"runs:/{run.run_id}/modelo", spec["name"])
        print(f"{spec['name']} versão {version.version} (rodada {run.run_id})")
    elif args.cmd == "promover":
        version = client.get_model_version(spec["name"], args.versao)
        if silver_bloqueia(client.get_run(version.run_id).data.tags, args.estagio):
            sys.exit(f"não promovi a versão {args.versao} para Production: foi treinada com rótulos silver "
                     "(veredito do verificador), que só testam o pipeline (ADR 0015)")
        ok, why = rule(args.modelo, args.estagio, run_metrics(client, args.modelo, version.run_id))
        if not ok:
            sys.exit(f"não promovi a versão {args.versao} para {args.estagio}: {why}")
        client.transition_model_version_stage(spec["name"], args.versao, args.estagio,
                                              archive_existing_versions=args.estagio == "Production")
        client.set_model_version_tag(spec["name"], args.versao, "regra_de_promocao", why)
        print(f"{spec['name']} versão {args.versao} agora em {args.estagio}")
    elif args.cmd == "versoes":
        for v in sorted(client.search_model_versions(f"name='{spec['name']}'"), key=lambda v: int(v.version)):
            m = client.get_run(v.run_id).data.metrics
            print(f"v{v.version}  {v.current_stage:<10}  rodada {v.run_id}  {spec['metric']}={m.get(spec['metric'])}")
    elif args.cmd == "release":
        prepare_release(mlflow, client, args.modelo, args.tag)
    elif args.cmd == "prever":
        import pandas as pd

        model = mlflow.pyfunc.load_model(f"models:/{spec['name']}/{args.estagio}")
        if args.modelo == "enem":
            with open(args.entrada, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            out = model.predict(pd.DataFrame({"features": [r["features"] for r in rows]}))
            out.insert(0, "itemId", [r.get("itemId", "") for r in rows])
        else:
            out = pd.DataFrame({"pergunta": model.predict(pd.read_csv(args.entrada))})
        print(out.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
