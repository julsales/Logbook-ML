#!/usr/bin/env python3
"""Checks the Architecture Decision Records in docs/decisions/.

Fails (exit 1) when an ADR:
- is not named NNNN-short-title.md or does not start with "# NNNN. Title";
- misses "- Status:" (Proposed, Accepted, Deprecated or Superseded by [NNNN](file.md)),
  "- Date: YYYY-MM-DD", "## Context" or "## Decision";
- has a number that is repeated or leaves a gap from 0001;
- links (in its status or text) to an ADR file that does not exist;
- is missing from docs/decisions/README.md.

Usage: python3 src/check_decisions.py [decisions dir]
"""
import re
import sys
from pathlib import Path

NOME = re.compile(r"^(\d{4})-[a-z0-9]+(?:-[a-z0-9]+)*\.md$")
STATUS = re.compile(r"^- Status: (Proposed|Accepted|Deprecated|Superseded by \[(\d{4})\]\(([^)]+)\))$", re.M)
DATA = re.compile(r"^- Date: \d{4}-\d{2}-\d{2}$", re.M)
LINK = re.compile(r"\]\(([^)#/]+\.md)\)")


def verificar(pasta):
    erros = []
    indice = (pasta / "README.md").read_text(encoding="utf-8") if (pasta / "README.md").exists() else ""
    if not indice:
        erros.append("docs/decisions/README.md is missing")
    numeros = {}
    for arq in sorted(pasta.glob("*.md")):
        if arq.name in ("README.md", "template.md"):
            continue
        m = NOME.match(arq.name)
        if not m:
            erros.append(f"{arq.name}: ADR files are named NNNN-short-title.md")
            continue
        n = int(m.group(1))
        if n in numeros:
            erros.append(f"ADR {n:04d} is used by {numeros[n]} and {arq.name}")
        numeros[n] = arq.name
        texto = arq.read_text(encoding="utf-8")
        if not texto.startswith(f"# {n:04d}. "):
            erros.append(f'{arq.name}: first line must be "# {n:04d}. Title"')
        st = STATUS.search(texto)
        if not st:
            erros.append(f'{arq.name}: missing "- Status:" (Proposed, Accepted, Deprecated or Superseded by [NNNN](file.md))')
        elif st.group(3) and not st.group(3).startswith(st.group(2) + "-"):
            erros.append(f"{arq.name}: superseded by {st.group(2)} but links {st.group(3)}")
        if not DATA.search(texto):
            erros.append(f'{arq.name}: missing "- Date: YYYY-MM-DD"')
        for titulo in ("\n## Context\n", "\n## Decision\n"):
            if titulo not in texto:
                erros.append(f"{arq.name}: missing {titulo.strip()!r} section")
        for alvo in LINK.findall(texto):
            if not (pasta / alvo).exists():
                erros.append(f"{arq.name}: link to missing {alvo}")
        if f"({arq.name})" not in indice:
            erros.append(f"docs/decisions/README.md does not list {arq.name}")
    for n in range(1, len(numeros) + 1):
        if n not in numeros:
            erros.append(f"ADR {n:04d} is missing: numbers must run from 0001 without gaps")
    return erros


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    pasta = Path(argv[0]) if argv else Path(__file__).resolve().parents[1] / "docs" / "decisions"
    erros = verificar(pasta)
    for e in erros:
        print("erro:", e, file=sys.stderr)
    if erros:
        return 1
    print(f"==> {len([p for p in pasta.glob('[0-9]*.md')])} ADRs ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
