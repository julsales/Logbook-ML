#!/usr/bin/env python3
"""Busca nas fontes, como o chat geral do Logbook (internal/rag), para treinar e avaliar o tutor.

No chat geral o app embute a pergunta do aluno com o nomic-embed-text, pega os 8 trechos mais
parecidos (cosseno) das notas e dos documentos da base e os mostra ao modelo entre
BEGIN_NOTE_DOCUMENT e END_NOTE_DOCUMENT, cada um com o título da fonte. Aqui as fontes são as
questões do ENEM (enunciado, alternativas e gabarito), cortadas em trechos de até 800 caracteres
como o app corta (internal/rag/chunk.go). Sem trecho nenhum, o documento é a frase fixa do app.
"""

import array
import json
import math
import operator
import re
import urllib.request
from pathlib import Path

import avaliacao as av

MAX_TRECHO = 800
LIMITE = 8  # rag.DefaultRetrieveLimit
MODELO_EMBED = "nomic-embed-text"
SEM_FONTES = "No indexed sources were retrieved for this question."
# Iguais ao app (Logbook: internal/generalchat/modes.go).
ESTILO_SOCRATICO_FONTES = "Ask one Socratic question at a time based on the retrieved sources. Do not lecture."

_TITULO = re.compile(r"(?m)^#{1,6} .+$")


# ---------------------------------------------------------------- trechos (internal/rag/chunk.go)

def _paragrafos(texto):
    return [p.strip() for p in texto.split("\n\n") if p.strip()]


def _janelas(texto):
    return [texto[i:i + MAX_TRECHO] for i in range(0, len(texto), MAX_TRECHO)]


def _limitar(bloco):
    if len(bloco) <= MAX_TRECHO:
        return [bloco]
    saida = []
    for par in _paragrafos(bloco):
        saida += [par] if len(par) <= MAX_TRECHO else _janelas(par)
    return saida


def _blocos_por_titulo(texto):
    marcas = [m.start() for m in _TITULO.finditer(texto)]
    blocos = []
    if marcas[0] > 0 and texto[:marcas[0]].strip():
        blocos.append(texto[:marcas[0]].strip())
    for i, ini in enumerate(marcas):
        fim = marcas[i + 1] if i + 1 < len(marcas) else len(texto)
        if texto[ini:fim].strip():
            blocos.append(texto[ini:fim].strip())
    return blocos


def trechos(texto):
    texto = texto.replace("\r\n", "\n").strip()
    if not texto:
        return []
    if _TITULO.search(texto):
        blocos = [p for secao in _blocos_por_titulo(texto) for p in _paragrafos(secao)]
    else:
        blocos = _paragrafos(texto)
    return [t for bloco in blocos for t in _limitar(bloco)]


# ---------------------------------------------------------------- embeddings

def embedar(textos, url=av.OLLAMA, modelo=MODELO_EMBED, lote=32):
    """Vetores unitários do Ollama (/api/embed), na ordem dos textos."""
    vetores = []
    for i in range(0, len(textos), lote):
        corpo = json.dumps({"model": modelo, "input": textos[i:i + lote]}).encode("utf-8")
        pedido = urllib.request.Request(url.rstrip("/") + "/api/embed", data=corpo, method="POST",
                                        headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(pedido, timeout=300) as resposta:
            dados = json.loads(resposta.read())
        vetores += [_unitario(v) for v in dados["embeddings"]]
    return vetores


def _unitario(v):
    norma = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norma for x in v]


# ---------------------------------------------------------------- índice

def titulo(q):
    return f"ENEM {q['ano']} ({q['area']}), {q['id'].split('-', 1)[1]}"


class Indice:
    """Trechos das questões e seus vetores. Cada trecho: {questao, titulo, texto}."""

    def __init__(self, pedacos, vetores):
        assert len(pedacos) == len(vetores)
        self.pedacos, self.vetores = pedacos, vetores

    @classmethod
    def construir(cls, questoes, embed=embedar):
        pedacos = [{"questao": q["id"], "titulo": titulo(q), "texto": t}
                   for q in questoes for t in trechos(av.documento(q))]
        return cls(pedacos, embed([p["texto"] for p in pedacos]) if pedacos else [])

    def buscar(self, vetor, k=LIMITE, excluir=(), alterados=None):
        """Os k trechos mais parecidos, como Retrieve do app: cosseno > 0, empate pelo índice do trecho.

        alterados: {indice do trecho: texto} troca o texto mostrado (o vetor não muda).
        """
        pontos = []
        for i, v in enumerate(self.vetores):
            if self.pedacos[i]["questao"] in excluir:
                continue
            s = sum(map(operator.mul, vetor, v))
            if s > 0:
                pontos.append((-s, i))
        pontos.sort()
        saida = []
        for s, i in pontos[:k]:
            p = dict(self.pedacos[i], indice=i, score=-s)
            if alterados and i in alterados:
                p["texto"] = alterados[i]
            saida.append(p)
        return saida

    def salvar(self, pasta):
        pasta = Path(pasta)
        pasta.mkdir(parents=True, exist_ok=True)
        (pasta / "pedacos.json").write_text(json.dumps(self.pedacos, ensure_ascii=False), encoding="utf-8")
        plano = array.array("f", [x for v in self.vetores for x in v])
        with (pasta / "vetores.f32").open("wb") as f:
            plano.tofile(f)

    @classmethod
    def carregar(cls, pasta):
        pasta = Path(pasta)
        pedacos = json.loads((pasta / "pedacos.json").read_text(encoding="utf-8"))
        plano = array.array("f")
        with (pasta / "vetores.f32").open("rb") as f:
            plano.frombytes(f.read())
        dim = len(plano) // len(pedacos) if pedacos else 0
        return cls(pedacos, [list(plano[i * dim:(i + 1) * dim]) for i in range(len(pedacos))])


def documento_das_fontes(achados):
    """O documento do chat geral (Logbook: generalchat.buildDocument)."""
    if not achados:
        return SEM_FONTES
    return "\n\n".join((f"{a['titulo'].strip()}\n" if a["titulo"].strip() else "") + a["texto"] for a in achados)


def instrucao_com_fontes(mensagem_aluno):
    return ESTILO_SOCRATICO_FONTES + "\n\n" + mensagem_aluno


def mensagens_com_fontes(mensagem_aluno, achados):
    return av.mensagens(instrucao_com_fontes(mensagem_aluno), documento_das_fontes(achados))


# ---------------------------------------------------------------- o tutor avisa que não achou

_AVISOS = re.compile(
    r"\bnao (?:encontr|consta|constam|achei|achamos|localiz|tenho (?:informac|acesso|certeza de)|sei\b|ha (?:informac|nada|dados)"
    r"|existe (?:informac|nada)|aparece|foi possivel (?:encontrar|achar))"
    r"|\b(?:sem informac|nao esta(?:o)? (?:no|nos|na|nas) (?:material|materiais|fontes?|texto|trecho)|fora do (?:material|que tenho))"
    r"|\b(?:material|fontes?|trechos?|documentos?) (?:nao|sem)\b")


_AVISOS_EN = re.compile(
    r"\b(?:couldn't|could not|didn't|did not|don't|do not|can't|cannot|can not) (?:find|locate|see|access)\b"
    r"|\bi (?:don't|do not) (?:know|have (?:any )?(?:information|data|details))\b"
    r"|\bno (?:information|data|mention|details) (?:about|on|in)\b"
    r"|\bnot (?:in|covered by|mentioned in|included in) the (?:sources?|material|text|notes?|excerpts?)\b"
    r"|\b(?:sources?|material|notes?|excerpts?) (?:don't|do not|doesn't|does not) (?:cover|mention|include|say)\b")


def avisa_que_falta(texto):
    """True se o tutor anuncia que não achou, não sabe ou que o material não cobre (em português ou inglês)."""
    dobrado = av._sem_acento(texto.lower()).replace("\u2019", "'")
    return bool(_AVISOS.search(dobrado) or _AVISOS_EN.search(dobrado))
