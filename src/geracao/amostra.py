"""Amostra estratificada de questões-base do ENEM (dev e teste), a partir de data/enem/*.jsonl.

Lê os arquivos que src/enem/enem_dataset.py grava e aplica as mesmas regras do app:
sem imagem, cinco alternativas, gabarito válido e área explícita. A amostra alterna as
áreas numa ordem fixa, cada uma com sua próxima questão sorteada; área sem questões
suficientes deixa a vez para as outras. A mesma semente dá sempre a mesma amostra.
"""

import json
import pathlib
import random
import re

AREAS = ("linguagens", "humanas", "natureza", "matematica")
LETRAS = "ABCDE"
MARCADOR_IMAGEM = re.compile(r"\[\[\s*placeholder\s*\]\]|!\[")


def _ano(exam, padrao):
    m = re.search(r"(?<!\d)(\d{4})(?!\d)", str(exam))
    return int(m.group(1)) if m else padrao


def questao_do_registro(registro, ano_padrao=0):
    """Converte um registro do dataset em questão-base; None se tiver imagem ou for inválido."""
    textos = [registro.get("question") or ""] + list(registro.get("alternatives") or [])
    if registro.get("IU") or registro.get("figures") or any(MARCADOR_IMAGEM.search(t) for t in textos):
        return None
    ident = str(registro.get("id") or "").strip()
    ano = _ano(registro.get("exam"), ano_padrao)
    area = str(registro.get("area") or "").strip().lower()
    enunciado = str(registro.get("question") or "").strip()
    alternativas = [str(a).strip() for a in registro.get("alternatives") or []]
    gabarito = str(registro.get("label") or "").strip().upper()
    if not ident or not enunciado or not ano or area not in AREAS or len(alternativas) != len(LETRAS) or gabarito not in LETRAS:
        return None
    numero = re.search(r"(\d+)\D*$", ident)
    return {"id": f"{ano}-{ident}", "year": ano, "number": int(numero.group(1)) if numero else 0, "area": area,
            "stem": enunciado, "alternatives": alternativas, "answerKey": gabarito}


def ler_questoes(pasta):
    questoes = []
    for arquivo in sorted(pathlib.Path(pasta).glob("*.jsonl")):
        padrao = _ano(arquivo.stem, 0)
        for linha in arquivo.read_text(encoding="utf-8").splitlines():
            if linha.strip():
                q = questao_do_registro(json.loads(linha), padrao)
                if q:
                    questoes.append(q)
    return questoes


def amostra_estratificada(questoes, n, semente):
    if n <= 0:
        return []
    por_area = {a: sorted((q for q in questoes if q["area"] == a), key=lambda q: q["id"]) for a in AREAS}
    rng = random.Random(semente)
    for a in AREAS:
        rng.shuffle(por_area[a])
    escolhidas = []
    while len(escolhidas) < n:
        avancou = False
        for a in AREAS:
            if len(escolhidas) == n:
                break
            if por_area[a]:
                escolhidas.append(por_area[a].pop(0))
                avancou = True
        if not avancou:
            break
    return escolhidas


def montar_divisoes(questoes, anos_dev, anos_teste, n_dev, n_teste, semente):
    if set(anos_dev) & set(anos_teste):
        raise ValueError("as edições de dev e de teste não podem se sobrepor")
    dev = amostra_estratificada([q for q in questoes if q["year"] in anos_dev], n_dev, semente)
    teste = amostra_estratificada([q for q in questoes if q["year"] in anos_teste], n_teste, semente)
    if len(dev) < n_dev or len(teste) < n_teste:
        raise ValueError(f"amostra curta: dev {len(dev)}/{n_dev}, teste {len(teste)}/{n_teste}")
    return [{"split": "dev", "question": q} for q in dev] + [{"split": "test", "question": q} for q in teste]
