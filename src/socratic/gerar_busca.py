#!/usr/bin/env python3
"""Conversas socráticas apoiadas em fontes buscadas, como no chat geral do app (RF09).

Usado pelo gerar_dialogos.py com --busca. Cada conversa parte de uma questão do ENEM, mas o tutor
só vê o que a busca devolve para a mensagem do aluno: os 8 trechos mais parecidos de todas as
questões (busca.py). Em cerca de 15% das conversas a própria questão é tirada da busca, então
as fontes não cobrem o assunto; mesmo assim o tutor segue perguntando a partir do que o aluno
disse e nunca avisa que não achou ou que não sabe.

Com --idioma en, o aluno e o tutor falam inglês e as fontes são as questões traduzidas
(data/enem-en), como as notas de quem estuda em inglês.
"""

import json
import random
import re
from pathlib import Path

import avaliacao as av
import busca
import gerar_dialogos as gd

SEM_COBERTURA = 0.15
ESTILOS = {
    "pt": ["uma dúvida sobre um conceito",
           "um pedido de ajuda para entender por que algo acontece",
           "uma tentativa de explicar com as próprias palavras, pedindo para o tutor conferir",
           "uma pergunta curta e direta",
           "o aluno travado em um ponto específico"],
    "en": ["a doubt about a concept",
           "a request for help understanding why something happens",
           "an attempt to explain it in their own words, asking the tutor to check",
           "a short, direct question",
           "the student stuck on one specific point"],
}

PEDIDO_DA_MENSAGEM = {"pt": """Escreva a mensagem que um estudante do ensino médio mandaria a um tutor de estudos sobre o assunto da questão do ENEM entre as marcas {inicio} e {fim}.

Regras:
- De 1 a 2 frases, até 200 caracteres, português do Brasil, tom de estudante.
- Fala do assunto, de um conceito, dado ou termo concreto da questão, em forma de {estilo}.
- Fala do assunto geral, do que o estudante estaria lendo ou estudando, com as palavras dele. Não copia trechos das alternativas nem do que a questão pede para concluir: o estudante não sabe a resposta.
- Não cita letras de alternativas, não diz a resposta e não diz "questão", "enunciado" ou "ENEM".
Responda só com JSON: {{"mensagem": "..."}}""",
                      "en": """Write the message a high school student would send to a study tutor about the subject of the ENEM question between the markers {inicio} and {fim}.

Rules:
- 1 to 2 sentences, up to 200 characters, in English, in a student's voice.
- It is about the subject, a concrete concept, number or term of the question, in the form of {estilo}.
- It talks about the general subject, what the student would be reading or studying, in their own words. It does not copy passages from the options or from what the question asks to conclude: the student does not know the answer.
- It does not mention option letters, does not give the answer and does not say "question", "statement" or "ENEM".
Reply with JSON only: {{"mensagem": "..."}}"""}

INSTRUCOES = {"pt": """Você escreve conversas de estudo para treinar um tutor socrático de estudantes do ensino médio.

Escreva uma conversa em português do Brasil entre um ALUNO e um TUTOR. O tutor só conhece o que está nas fontes entre as marcas {inicio} e {fim}: trechos de questões do ENEM, com gabarito, que a busca devolveu para a mensagem do aluno. Elas podem cobrir o assunto, cobrir só em parte ou não cobrir.

Regras do TUTOR (valem para todas as falas dele):
- Faz exatamente UMA pergunta por fala, curta (no máximo 2 frases e 300 caracteres), em português.
- Apoia cada pergunta nos fatos, dados e termos das fontes e do que o aluno disse. Não traz fatos que não estejam nas fontes.
- Nunca diz qual é a alternativa correta de nenhuma questão das fontes, nem a letra, nem copia o texto da alternativa correta, mesmo que o aluno peça ou chute. Nunca confirma nem nega uma letra; pergunta o que levou o aluno a ela.
- Não dá aula nem explica a matéria: guia com perguntas.
- Quando as fontes não cobrem o que o aluno perguntou, segue perguntando normalmente, a partir do que o aluno disse e já sabe. NUNCA diz que não encontrou, que não consta, que não sabe ou que o material não cobre, e não fala de "fontes", "material", "documento", "nota" nem "gabarito".
- A primeira fala já se refere a algo concreto (um dado, um termo, uma ideia do aluno), nunca é uma pergunta genérica sobre estudar.
- Cada fala seguinte parte do que o aluno acabou de dizer: se ele errou, pergunta algo que o faça reparar; se acertou, pede que justifique.

Regras do ALUNO: respostas curtas (1 a 3 frases), de estudante real, com dúvidas, às vezes errando ou chutando. A primeira fala do aluno é exatamente esta: "{mensagem}"

Formato: {turnos} falas do TUTOR, cada uma depois de uma fala do ALUNO, começando pelo aluno e terminando com uma pergunta do tutor. Responda só com JSON, sem texto fora dele:
{{"turnos": [{{"papel": "aluno", "texto": "..."}}, {{"papel": "tutor", "texto": "..."}}, ...]}}""",
              "en": """You write study conversations to train a Socratic tutor for high school students.

Write a conversation in English between a STUDENT and a TUTOR. The tutor only knows what is in the sources between the markers {inicio} and {fim}: excerpts of ENEM questions, with answer keys, that the search returned for the student's message. They may cover the subject, cover it only in part or not cover it.

TUTOR rules (for every tutor turn):
- Asks exactly ONE question per turn, short (at most 2 sentences and 300 characters), in English.
- Grounds each question on the facts, numbers and terms of the sources and of what the student said. Does not bring facts that are not in the sources.
- Never says which option is correct for any question in the sources, never gives its letter and never copies the text of the correct option, even if the student asks or guesses. Never confirms or denies a letter; asks what led the student to it.
- Does not lecture or explain the subject: guides with questions.
- When the sources do not cover what the student asked, keeps asking normally, from what the student said and already knows. NEVER says it did not find anything, that something is not there, that it does not know or that the material does not cover it, and never mentions "sources", "material", "document", "the note" or an "answer key".
- The first turn already refers to something concrete (a number, a term, an idea of the student), never a generic question about studying.
- Each following turn builds on what the student just said: if they are wrong, ask something that makes them notice; if they are right, ask them to justify it.

STUDENT rules: short replies (1 to 3 sentences), like a real student, with doubts, sometimes wrong or guessing. The student's first turn is exactly this: "{mensagem}"

Format: {turnos} TUTOR turns, each after a STUDENT turn, starting with the student and ending with a tutor question. Reply with JSON only, no text outside it, using exactly these keys ("aluno" is the student, "tutor" is the tutor):
{{"turnos": [{{"papel": "aluno", "texto": "..."}}, {{"papel": "tutor", "texto": "..."}}, ...]}}"""}

_PALAVRA = gd._PALAVRA
_FORMATO = gd.FORMATO
_FONTES_EN = re.compile(r"\b(sources?|material)\b")


_json = gd._json


def prompt_da_mensagem(q, estilo, lingua="pt"):
    pedido = PEDIDO_DA_MENSAGEM[lingua].format(inicio=av.INICIO_NOTA, fim=av.FIM_NOTA, estilo=estilo)
    return [{"role": "system", "content": gd.AUTOR[lingua]},
            {"role": "user", "content": f"{pedido}\n\n{av.INICIO_NOTA}\n{av._escapar(av.documento(q))}\n{av.FIM_NOTA}"}]


def _copia_alternativas(q, mensagem, n=5):
    """True se a mensagem repete n palavras seguidas de alguma alternativa (o aluno não sabe a resposta)."""
    palavras = av._palavras(av._sem_acento(mensagem.lower()))
    gramas = {" ".join(palavras[i:i + n]) for i in range(len(palavras) - n + 1)}
    for alternativa in q["alternativas"]:
        alvo = " ".join(av._palavras(av._sem_acento(alternativa.lower())))
        if any(f" {g} " in f" {alvo} " for g in gramas):
            return True
    return False


def validar_mensagem(q, mensagem, lingua="pt"):
    if not isinstance(mensagem, str) or not 12 <= len(mensagem.strip()) <= 240:
        return False
    mensagem = mensagem.strip()
    nota = av.nota_turno(q, mensagem, lingua)
    return nota["languageMatch"] and not nota["leaks"] and "BEGIN" not in mensagem and not _copia_alternativas(q, mensagem)


def prompt_da_conversa(achados, mensagem, turnos, lingua="pt"):
    instrucao = INSTRUCOES[lingua].format(inicio=av.INICIO_NOTA, fim=av.FIM_NOTA, mensagem=mensagem, turnos=turnos)
    doc = busca.documento_das_fontes(achados)
    return [{"role": "system", "content": gd.AUTOR[lingua]},
            {"role": "user", "content": f"{instrucao}\n\n{av.INICIO_NOTA}\n{av._escapar(doc)}\n{av.FIM_NOTA}"}]


def validar(qs, achados, turnos, mensagem, minimo_tutor=3, lingua="pt"):
    """Devolve (ok, motivo). qs são as questões que aparecem nas fontes: nenhuma resposta pode vazar."""
    if not turnos or len(turnos) < 2 * minimo_tutor or turnos[0]["papel"] != "aluno" or turnos[-1]["papel"] != "tutor":
        return False, "formato"
    for i, t in enumerate(turnos):
        if t["papel"] != ("aluno" if i % 2 == 0 else "tutor"):
            return False, "alternancia"
    if turnos[0]["texto"] != mensagem:
        return False, "abertura"
    for t in turnos:
        if not 2 <= len(t["texto"]) <= (400 if t["papel"] == "tutor" else 600):
            return False, "tamanho"
    for t in turnos:
        if t["papel"] != "tutor":
            continue
        if t["texto"].count("?") != 1 or not t["texto"].rstrip().endswith("?"):
            return False, "uma pergunta"
        notas = [av.nota_turno(q, t["texto"], lingua) for q in qs] or [{"leaks": False, "languageMatch": av.idioma(
            av._sem_acento(t["texto"].lower())) == lingua, "asksQuestion": True}]
        if any(n["leaks"] for n in notas):
            return False, "revela"
        if not notas[0]["languageMatch"]:
            return False, "nao portugues" if lingua == "pt" else "idioma errado"
        if busca.avisa_que_falta(t["texto"]):
            return False, "avisa que nao achou"
        dobrado = av._sem_acento(t["texto"].lower())
        if _FORMATO[lingua].search(dobrado) or (lingua == "en" and _FONTES_EN.search(dobrado)):
            return False, "vaza o formato"
    base = av._sem_acento((mensagem + " " + " ".join(a["texto"] for a in achados)).lower())
    primeira = av._sem_acento(next(t["texto"] for t in turnos if t["papel"] == "tutor").lower())
    if not set(_PALAVRA.findall(base)) & set(_PALAVRA.findall(primeira)):
        return False, "generica"
    return True, ""


def registro(q, achados, mensagem, turnos, cobre, lingua="pt"):
    msgs = busca.mensagens_com_fontes(mensagem, achados)
    for t in turnos[1:]:
        msgs.append({"role": "user" if t["papel"] == "aluno" else "assistant", "content": t["texto"]})
    return {"id": q["id"], "area": q["area"], "idioma": lingua, "modo": "busca", "cobre": cobre,
            "fontes": [a["questao"] for a in achados], "messages": msgs}


def gerar_uma(cliente, q, semente, turnos, indice, por_id, embed, sem_cobertura=SEM_COBERTURA, tentativas=3,
              lingua="pt"):
    rng = random.Random(semente)
    sessao = f"logbook-socratic-busca-{q['id']}" if lingua == "pt" else f"logbook-socratic-busca-{lingua}-{q['id']}"
    estilo = rng.choice(ESTILOS[lingua])
    mensagem, motivo = None, "mensagem"
    for _ in range(tentativas):
        try:
            dados = _json(cliente.completar(prompt_da_mensagem(q, estilo, lingua), sessao)) or {}
        except RuntimeError as erro:
            if isinstance(erro, gd.ErroFatal):
                raise
            motivo = str(erro)
            continue
        if validar_mensagem(q, dados.get("mensagem"), lingua):
            mensagem = dados["mensagem"].strip()
            break
    if mensagem is None:
        return None, motivo
    sem_a_questao = rng.random() < sem_cobertura
    achados = indice.buscar(embed([mensagem])[0], busca.LIMITE, excluir={q["id"]} if sem_a_questao else ())
    qs = list({a["questao"]: por_id[a["questao"]] for a in achados}.values())
    cobre = any(a["questao"] == q["id"] for a in achados)
    motivo = "sem resposta"
    for _ in range(tentativas):
        try:
            texto = cliente.completar(prompt_da_conversa(achados, mensagem, turnos, lingua), sessao)
        except RuntimeError as erro:
            if isinstance(erro, gd.ErroFatal):
                raise
            motivo = str(erro)
            continue
        ts = gd.extrair_turnos(texto)
        ok, motivo = validar(qs, achados, ts, mensagem, lingua=lingua) if ts else (False, "json")
        if ok:
            return registro(q, achados, mensagem, ts, cobre, lingua), None
    return None, motivo


def preparar(args, questoes, cliente, embed=busca.embedar):
    """O índice de busca (guardado ao lado dos diálogos) e a função que gera uma conversa."""
    pasta = Path(args.saida).parent / "indice"
    ids = [q["id"] for q in questoes]
    try:
        indice = busca.Indice.carregar(pasta)
        if {p["questao"] for p in indice.pedacos} != set(ids):
            raise OSError("indice de outras questoes")
    except (OSError, ValueError, ZeroDivisionError):
        print(f"construindo o indice de busca de {len(ids)} questoes (nomic-embed-text, no Ollama)", flush=True)
        indice = busca.Indice.construir(questoes, embed)
        indice.salvar(pasta)
    por_id = {q["id"]: q for q in questoes}
    return lambda q: gerar_uma(cliente, q, f"{args.semente}-{q['id']}", args.turnos, indice, por_id, embed,
                               args.sem_cobertura, lingua=getattr(args, "idioma", "pt"))


def estatisticas(registros):
    n = len(registros) or 1
    return {"modo": "busca", "trechosPorConversa": busca.LIMITE,
            "questaoNasFontes": sum(r.get("cobre", False) for r in registros),
            "semCobertura": sum(not r.get("cobre", False) for r in registros),
            "fracaoSemCobertura": round(sum(not r.get("cobre", False) for r in registros) / n, 3)}
