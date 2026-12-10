#!/usr/bin/env python3
"""Nota cega de duas pessoas para o modelo socratico (criterio de promocao).

Cada pessoa recebe uma copia da planilha cega de uma rodada congelada
(`socratic-blind.csv`), preenche `nota_a` e `nota_b` (1 a 5, sem saber qual
resposta e do modelo) e devolve. Este script desembaralha com a chave, junta as
duas pessoas e escreve `socratic-human.json`, que o Registry (`registry.py`) e o
painel leem.

A chave (`socratic-blind-key.csv`) nao e versionada: fica so na maquina de quem
rodou a avaliacao (o .gitignore a deixa fora do git) ate as duas pessoas
avaliarem. Este script precisa desse arquivo local, na pasta da rodada ou em
--chave.

Uso (so biblioteca padrao do Python):
  python3 src/socratic/nota_cega.py --rodada data/evals/socratic/<rodada> \\
      --planilha ana.csv bia.csv [--nomes Ana Bia] [--media-minima 3.5]
  python3 src/mlflow/log_run.py socratic-eval --dir data/evals/socratic/<rodada>

Regra (ADR 0030): o modelo atinge a meta quando
  - duas pessoas diferentes avaliaram os mesmos cenarios;
  - a nota media do modelo e pelo menos --media-minima (3,5 por padrao);
  - cada pessoa deu ao modelo nota media maior do que a da resposta sem o modelo.
O teste do sinal exato (cenarios em que o modelo ganha contra os em que perde) e
a concordancia entre as pessoas (kappa quadratico) saem no relatorio; a promocao
a Production tambem exige sinalP < 0,05 (veja registry.py).

Se a planilha tem a coluna `idioma` (a planilha junta de `juntar_cegas.py`), o
relatorio tambem traz `porIdioma`, o mesmo resumo para cada idioma; a meta
continua sendo a do conjunto todo.
"""

import argparse
import csv
import json
import sys
from math import comb
from pathlib import Path

MEDIA_MINIMA = 3.5


def ler_csv(caminho):
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def notas_da_planilha(planilha, chave):
    """{cenario: (nota_com_modelo, nota_sem_modelo)} so dos cenarios com as duas notas de 1 a 5."""
    lado = {linha["cenario"]: (linha["a"].strip(), linha["b"].strip()) for linha in chave}
    saida = {}
    for linha in planilha:
        ab = lado.get(linha.get("cenario"))
        if ab is None:
            continue
        try:
            a, b = float(linha.get("nota_a", "")), float(linha.get("nota_b", ""))
        except ValueError:
            continue
        if not (1 <= a <= 5 and 1 <= b <= 5):
            continue
        por_lado = {ab[0]: a, ab[1]: b}
        if "with" in por_lado and "without" in por_lado:
            saida[linha["cenario"]] = (por_lado["with"], por_lado["without"])
    return saida


def media(valores):
    return sum(valores) / len(valores) if valores else None


def teste_do_sinal(ganha, perde):
    """p bilateral exato; os empates ficam de fora."""
    n = ganha + perde
    if n == 0:
        return 1.0
    cauda = sum(comb(n, k) for k in range(min(ganha, perde) + 1)) / 2 ** n
    return min(1.0, 2 * cauda)


def kappa_quadratico(pares, categorias=(1, 2, 3, 4, 5)):
    """Concordancia entre duas pessoas em notas ordinais (1.0 = igual; 0 = acaso). None se nao ha variacao."""
    n = len(pares)
    if n == 0:
        return None
    k = len(categorias)
    observado = {(i, j): 0 for i in categorias for j in categorias}
    marg_x, marg_y = {i: 0 for i in categorias}, {i: 0 for i in categorias}
    for x, y in pares:
        observado[(int(x), int(y))] += 1
        marg_x[int(x)] += 1
        marg_y[int(y)] += 1
    peso = lambda i, j: (i - j) ** 2 / (k - 1) ** 2
    num = sum(peso(i, j) * observado[(i, j)] for i in categorias for j in categorias)
    den = sum(peso(i, j) * marg_x[i] * marg_y[j] / n for i in categorias for j in categorias)
    return None if den == 0 else 1 - num / den


def resumir(por_pessoa, media_minima=MEDIA_MINIMA):
    """por_pessoa: {nome: {cenario: (com, sem)}}. Conta so os cenarios que todas avaliaram."""
    nomes = list(por_pessoa)
    comuns = sorted(set.intersection(*(set(v) for v in por_pessoa.values()))) if nomes else []
    ganha = perde = empata = 0
    com_todos, sem_todos = [], []
    for c in comuns:
        com = media([por_pessoa[n][c][0] for n in nomes])
        sem = media([por_pessoa[n][c][1] for n in nomes])
        com_todos.append(com)
        sem_todos.append(sem)
        ganha += com > sem
        perde += com < sem
        empata += com == sem
    por = {}
    for n in nomes:
        com = [por_pessoa[n][c][0] for c in comuns]
        sem = [por_pessoa[n][c][1] for c in comuns]
        por[n] = {"comModelo": media(com), "semModelo": media(sem), "cenarios": len(comuns)}
    pares = []
    if len(nomes) == 2:
        a, b = nomes
        for c in comuns:
            pares.append((por_pessoa[a][c][0], por_pessoa[b][c][0]))
            pares.append((por_pessoa[a][c][1], por_pessoa[b][c][1]))
    com_media, sem_media = media(com_todos), media(sem_todos)
    cada_uma_prefere = bool(nomes) and all(
        por[n]["comModelo"] is not None and por[n]["comModelo"] > por[n]["semModelo"] for n in nomes)
    atinge = (len(nomes) == 2 and len(comuns) > 0 and com_media >= media_minima and cada_uma_prefere)
    return {
        "avaliadores": len(nomes), "nomes": nomes, "cenarios": len(comuns),
        "comModelo": {"media": com_media}, "semModelo": {"media": sem_media},
        "diferencaMedia": None if com_media is None else com_media - sem_media,
        "porAvaliador": por, "ganhaCom": ganha, "ganhaSem": perde, "empates": empata,
        "sinalP": teste_do_sinal(ganha, perde),
        "concordancia": {"kappaQuadratico": kappa_quadratico([(int(x), int(y)) for x, y in pares])},
        "mediaMinima": media_minima, "cadaPessoaPrefere": cada_uma_prefere, "atingeMeta": atinge,
    }


def por_idioma(por_pessoa, idiomas, media_minima=MEDIA_MINIMA):
    """O resumo de cada idioma. idiomas: {cenario: idioma}; vazio quando a planilha nao tem a coluna."""
    saida = {}
    for idioma in sorted(set(idiomas.values())):
        parte = {n: {c: v for c, v in notas.items() if idiomas.get(c) == idioma}
                 for n, notas in por_pessoa.items()}
        saida[idioma] = resumir(parte, media_minima)
    return saida


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rodada", required=True, help="pasta da rodada congelada")
    p.add_argument("--planilha", nargs="+", required=True, help="uma copia preenchida da planilha por pessoa")
    p.add_argument("--nomes", nargs="+", help="nome de cada pessoa (padrao: o nome do arquivo)")
    p.add_argument("--chave", help="chave local, fora do git (padrao: socratic-blind-key.csv da rodada)")
    p.add_argument("--media-minima", type=float, default=MEDIA_MINIMA)
    p.add_argument("--saida", help="padrao: socratic-human.json na rodada")
    a = p.parse_args(argv)

    if len(a.planilha) != 2:
        sys.exit("erro: sao duas pessoas, passe duas planilhas preenchidas")
    nomes = a.nomes or [Path(x).stem for x in a.planilha]
    if len(nomes) != 2 or nomes[0] == nomes[1]:
        sys.exit("erro: dê dois nomes diferentes")
    rodada = Path(a.rodada)
    caminho_chave = Path(a.chave) if a.chave else rodada / "socratic-blind-key.csv"
    if not caminho_chave.is_file():
        sys.exit(f"erro: falta a chave {caminho_chave}; ela nao vai para o git, use a copia local de quem rodou a avaliacao")
    chave = ler_csv(caminho_chave)
    por_pessoa = {n: notas_da_planilha(ler_csv(x), chave) for n, x in zip(nomes, a.planilha)}
    for n, v in por_pessoa.items():
        if not v:
            sys.exit(f"erro: {n} nao tem nenhum cenario com as duas notas de 1 a 5")
    relatorio = resumir(por_pessoa, a.media_minima)
    idiomas = {linha["cenario"]: linha["idioma"] for x in a.planilha for linha in ler_csv(x)
               if linha.get("idioma")}
    if idiomas:
        relatorio["porIdioma"] = por_idioma(por_pessoa, idiomas, a.media_minima)
    saida = Path(a.saida) if a.saida else rodada / "socratic-human.json"
    saida.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    print(f"escreveu {saida}")


if __name__ == "__main__":
    main()
