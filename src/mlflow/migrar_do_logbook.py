"""Copia os dados locais da trilha de ML de um clone do Logbook para este repositório.

Até 2026-11-16 a trilha de ML ficava na pasta ml/ do Logbook. O que está no git
já veio para cá; este script traz o que ficou só na sua máquina (fora do git):
o workspace de experimento, downloads, modelos, pacotes do RAG e o banco do
MLflow. Ele COPIA, não move: nada é apagado do Logbook.

    python3 src/mlflow/migrar_do_logbook.py --logbook ~/Github/Logbook

Origens aceitas (as duas estruturas antigas do Logbook):
    ml/experiments/  ou  ml/data/           -> data/
    ml/experiments/mlflow  ou  ml/mlruns    -> mlruns/
    ml/experiments/mlflow-exemplo           -> mlruns/exemplo/

Arquivos que já existem aqui não são sobrescritos; os que têm conteúdo
diferente são listados no fim para você decidir. O MLflow grava no banco o
caminho absoluto dos artefatos, então depois de copiar o banco o script troca o
prefixo antigo pelo novo nessas colunas.
"""

import argparse
import filecmp
import shutil
import sqlite3
from pathlib import Path

# Colunas com caminhos de artefatos, por tabela (as que não existirem são puladas).
COLUMNS = {
    "experiments": ["artifact_location"],
    "runs": ["artifact_uri"],
    "model_versions": ["source", "storage_location"],
}

REPO = Path(__file__).resolve().parents[2]


def rewrite(db: Path, old: Path, new: Path) -> int:
    """Troca o prefixo old por new nos caminhos gravados no banco. Devolve as linhas alteradas."""
    pairs = [(old.as_uri(), new.as_uri()), (str(old), str(new))]
    changed = 0
    with sqlite3.connect(db) as conn:
        for table, columns in COLUMNS.items():
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for column in columns:
                if column not in existing:
                    continue
                for before, after in pairs:
                    cur = conn.execute(
                        f"UPDATE {table} SET {column} = ? || substr({column}, ?) WHERE substr({column}, 1, ?) = ?",
                        (after, len(before) + 1, len(before), before),
                    )
                    changed += cur.rowcount
    return changed


def copy_tree(src: Path, dst: Path, skip=(), differ=None) -> int:
    """Copia src para dst sem sobrescrever. Devolve quantos arquivos copiou."""
    copied = 0
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if any(rel == Path(s) or Path(s) in rel.parents for s in skip):
            continue
        if path.is_dir() or path.is_symlink():
            continue
        target = dst / rel
        if target.exists():
            if differ is not None and not filecmp.cmp(path, target, shallow=False):
                differ.append(target)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied += 1
    return copied


def copy_store(old: Path, new: Path) -> None:
    if not (old / "mlflow.db").exists():
        return
    if (new / "mlflow.db").exists():
        print(f"pulei {old}: {new / 'mlflow.db'} já existe (não misturo bancos)")
        return
    copied = copy_tree(old, new, skip=["exemplo"] if new.name == "mlruns" else [])
    db = new / "mlflow.db"
    print(f"{old} -> {new}: {copied} arquivos, {rewrite(db, old.resolve(), new.resolve())} caminhos atualizados")


def migrate(logbook: Path, repo: Path) -> list:
    ml = logbook / "ml"
    if not ml.is_dir():
        raise SystemExit(f"{ml} não existe; passe --logbook com o caminho do clone do Logbook")
    differ = []
    stores = ["mlflow", "mlflow-exemplo"]
    for name in ("experiments", "data"):
        src = ml / name
        if src.is_dir():
            n = copy_tree(src, repo / "data", skip=stores, differ=differ)
            print(f"{src} -> {repo / 'data'}: {n} arquivos copiados")
    copy_store(ml / "experiments" / "mlflow-exemplo", repo / "mlruns" / "exemplo")
    copy_store(ml / "mlruns" / "exemplo", repo / "mlruns" / "exemplo")
    copy_store(ml / "experiments" / "mlflow", repo / "mlruns")
    copy_store(ml / "mlruns", repo / "mlruns")
    if differ:
        print("\nJá existiam aqui com conteúdo diferente (não mexi):")
        for path in differ:
            print(f"  {path.relative_to(repo)}")
    return differ


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logbook", type=Path, default=REPO.parent / "Logbook", help="clone do Logbook")
    parser.add_argument("--repo", type=Path, default=REPO, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    return migrate(args.logbook.expanduser().resolve(), args.repo.resolve())


if __name__ == "__main__":
    main()
