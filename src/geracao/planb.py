"""Pacote do plano B da demonstração (LOG-24): notas Markdown que o app importa pelo seletor de pasta.

Se a geração ao vivo falhar na apresentação, a demonstração segue com 20 questões-base e as
questões derivadas já geradas offline por `qwen/qwen3-14b` (o `qwen3:1.7b` mínimo não passava
nas checagens; ADR 0020), sem chamar modelo nenhum.
Escolhe as questões-base cujo trio gerado tem formato válido e é diverso, estratificadas por
área com semente fixa, e grava uma nota por questão: a questão-base, as alternativas, o
gabarito e os pares Q:/A: marcados como sintéticos. É o antigo `planb-pack` do Logbook.
"""

import json
import pathlib
import re

import amostra

LETRAS = "ABCDE"
MODELO_PLANO_B = "qwen/qwen3-14b"
FORA_DO_NOME = re.compile(r"[^a-z0-9_]+")


def documento(questao):
    """A questão-base como texto: enunciado, alternativas e gabarito."""
    letra = questao["answerKey"]
    correta = questao["alternatives"][LETRAS.index(letra)].strip()
    linhas = "".join(f"{LETRAS[i]}) {a.strip()}\n" for i, a in enumerate(questao["alternatives"]))
    return (f"Questão base (ENEM {questao['year']}, {questao['area']}):\n{questao['stem'].strip()}\n\n"
            f"Alternativas:\n{linhas}\nGabarito: {letra}) {correta}\n")


def nome_do_arquivo(questao):
    return f"{questao['area']}-{FORA_DO_NOME.sub('-', questao['id'].lower()).strip('-')}.md"


def nota(questao, geracao):
    saida = [f"# ENEM {questao['year']} · {questao['area']} · {questao['id']}\n\n{documento(questao)}\n"
             f"## Questões derivadas ({geracao['model']}, conteúdo sintético)\n"]
    for par in geracao["pairs"]:
        saida.append(f"\nQ: {par['question'].strip()}\nA: {par['answer'].strip()}\n")
    return "".join(saida)


def ler_jsonl(caminho):
    caminho = pathlib.Path(caminho)
    if not caminho.exists():
        return []
    return [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]


def escolher(bases, geracoes, modelo, n, semente, min_pares=3):
    """As n questões-base do pacote, com a geração de cada uma."""
    utilizaveis = {g["baseId"]: g for g in geracoes
                   if g["model"] == modelo and g["formatValid"] and g["diverse"] and len(g["pairs"]) >= min_pares}
    elegiveis = [b["question"] for b in bases if b["question"]["id"] in utilizaveis]
    if len(elegiveis) < n:
        raise ValueError(f"só {len(elegiveis)} questões-base elegíveis para {modelo}, são necessárias {n}; "
                         f"gere mais com `geracao.py gerar`")
    return [(q, utilizaveis[q["id"]]) for q in amostra.amostra_estratificada(elegiveis, n, semente)]


def escrever_pacote(bases, geracoes, modelo, n, semente, saida, min_pares=3):
    """Grava as notas em `saida` e devolve os nomes dos arquivos."""
    escolhidas = escolher(bases, geracoes, modelo, n, semente, min_pares)
    saida = pathlib.Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    nomes = []
    for questao, geracao in escolhidas:
        nome = nome_do_arquivo(questao)
        (saida / nome).write_text(nota(questao, geracao), encoding="utf-8", newline="\n")
        nomes.append(nome)
    return nomes
