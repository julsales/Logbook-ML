"""Imprime o commit em que está um repositório git, sem precisar do git instalado.

Usado pelo treino dentro do Docker para registrar de qual commit (deste
repositório e do submódulo logbook/) saiu cada modelo.
Uso: python3 src/git_head.py [pasta]
"""

import sys
from pathlib import Path


def git_dir(repo: Path) -> Path:
    dot = repo / ".git"
    if dot.is_file():  # submódulo: ".git" aponta para .git/modules/<nome>
        return (repo / dot.read_text().split("gitdir:", 1)[1].strip()).resolve()
    return dot


def head(repo: Path) -> str:
    gd = git_dir(repo)
    ref = (gd / "HEAD").read_text().strip()
    if not ref.startswith("ref:"):
        return ref
    name = ref.split(":", 1)[1].strip()
    common = gd
    if (gd / "commondir").exists():
        common = (gd / (gd / "commondir").read_text().strip()).resolve()
    for base in (gd, common):
        if (base / name).exists():
            return (base / name).read_text().strip()
        packed = base / "packed-refs"
        if packed.exists():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + name):
                    return line.split()[0]
    raise SystemExit(f"não achei {name} em {gd}")


if __name__ == "__main__":
    try:
        print(head(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()))
    except (OSError, IndexError, SystemExit):
        print("desconhecido")
