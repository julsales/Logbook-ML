#!/usr/bin/env python3
"""Junta as planilhas cegas de varias rodadas congeladas numa so, com o idioma de cada linha.

Cada rodada (`data/evals/socratic/<rodada>/`) tem `socratic-blind.csv` e a chave
local `socratic-blind-key.csv`. Este script escreve uma pasta nova com:
  - socratic-blind.csv: as linhas de todas as rodadas, com as colunas `idioma`
    (Português, Inglês ou "Inglês (questão em português)") e `formato` (Nota ou
    Busca), que o app de rotulagem mostra em cada cenario;
  - socratic-blind-key.csv: a chave junta (fora do git, como as outras);
  - NOTES.md: de quais rodadas veio cada linha.
O `cenario` vira `<variante>/<cenario>` (por exemplo `en-busca/2024-questao_31`),
entao `nota_cega.py --rodada <pasta nova>` desembaralha sem mudar nada e ainda
separa o resultado por idioma.

As linhas ficam agrupadas por questao: a mesma questao aparece em seguida em
cada variante, para a pessoa ler o enunciado uma vez so.

Uso (so biblioteca padrao do Python):
  python3 src/socratic/juntar_cegas.py --saida data/evals/socratic/<nova> \\
      data/evals/socratic/<rodada-1> data/evals/socratic/<rodada-2> ...
"""

import argparse
import csv
import json
import sys
from pathlib import Path

NOMES = {"pt": "Português", "en": "Inglês"}
COLUNAS = ["cenario", "idioma", "formato", "area", "enunciado", "aluno",
           "resposta_a", "resposta_b", "nota_a", "nota_b"]


def ler_csv(caminho):
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def escrever_csv(caminho, colunas, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas, extrasaction="ignore")
        w.writeheader()
        w.writerows(linhas)


def variante(manifesto):
    """(rotulo curto, idioma para a pessoa, formato) a partir do manifest da rodada."""
    lingua = manifesto.get("language", "pt")
    nota = manifesto.get("noteLanguage", lingua)
    busca = manifesto.get("mode") == "retrieval"
    formato = "Busca" if busca else "Nota"
    rotulo = f"{lingua}-{'busca' if busca else 'nota'}"
    idioma = NOMES.get(lingua, lingua)
    if nota != lingua:
        rotulo += f"-questao-{nota}"
        idioma += f" (questão em {NOMES.get(nota, nota).lower()})"
    return rotulo, idioma, formato


def juntar(rodadas):
    """Devolve (planilha, chave, origem) com as linhas de todas as rodadas."""
    por_questao, chave, origem, vistos = {}, [], [], set()
    for pasta in rodadas:
        pasta = Path(pasta)
        manifesto = json.loads((pasta / "socratic-eval.json").read_text(encoding="utf-8"))["manifest"]
        rotulo, idioma, formato = variante(manifesto)
        if rotulo in vistos:
            sys.exit(f"erro: duas rodadas da mesma variante ({rotulo})")
        vistos.add(rotulo)
        lado = {k["cenario"]: k for k in ler_csv(pasta / "socratic-blind-key.csv")}
        linhas = ler_csv(pasta / "socratic-blind.csv")
        for linha in linhas:
            c = linha["cenario"]
            if c not in lado:
                sys.exit(f"erro: {pasta.name}: {c} não está na chave")
            novo = f"{rotulo}/{c}"
            por_questao.setdefault(c, []).append(
                dict(linha, cenario=novo, idioma=idioma, formato=formato, nota_a="", nota_b=""))
            chave.append({"cenario": novo, "a": lado[c]["a"], "b": lado[c]["b"]})
        origem.append((rotulo, idioma, formato, pasta.name, len(linhas)))
    planilha = [linha for c in por_questao for linha in por_questao[c]]
    return planilha, chave, origem


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("rodadas", nargs="+", help="pastas das rodadas congeladas")
    p.add_argument("--saida", required=True, help="pasta nova para a planilha junta")
    a = p.parse_args(argv)

    planilha, chave, origem = juntar(a.rodadas)
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    escrever_csv(saida / "socratic-blind.csv", COLUNAS, planilha)
    escrever_csv(saida / "socratic-blind-key.csv", ["cenario", "a", "b"], chave)
    notas = ["# Planilha cega junta do modelo socrático", "",
             "Feita por `src/socratic/juntar_cegas.py`. Cada linha diz o idioma e o formato do cenário.",
             "A chave (`socratic-blind-key.csv`) fica fora do git.", "",
             "| Variante | Idioma | Formato | Rodada | Cenários |", "|---|---|---|---|---|"]
    notas += [f"| {r} | {i} | {f} | {n} | {q} |" for r, i, f, n, q in origem]
    (saida / "NOTES.md").write_text("\n".join(notas) + "\n", encoding="utf-8")
    print(f"escreveu {len(planilha)} linhas em {saida / 'socratic-blind.csv'}")


if __name__ == "__main__":
    main()
