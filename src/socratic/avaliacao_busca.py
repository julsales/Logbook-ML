#!/usr/bin/env python3
"""Avaliação com e sem o modelo no chat geral, em que o tutor vê os trechos que a busca devolve.

Usado pelo avaliacao.py com --busca. Os cenários são os mesmos do eval de sempre (ENEM 2024,
mesma semente); a mensagem do aluno é roteirizada a partir do fim do enunciado e a busca é a do
app (busca.py, com as questões de todos os anos como fontes). Além da nota de sempre, mede:

- se a pergunta se apoia nas fontes (palavras do trecho ou da mensagem),
- quantas vezes o tutor avisa que não achou ou não sabe (a Julia acha isso desagradável),
- o teste do valor trocado: troca um número do enunciado, só no trecho que a busca mostra, e vê
  se a pergunta cita o número da fonte ou o original, que só o modelo conheceria.
"""

import json
import random
import re
from pathlib import Path

import avaliacao as av
import busca

_NUMERO = re.compile(r"\d+")
_GENERICAS = set("questao questoes texto alternativa alternativas resposta exemplo conceito problema "
                 "informacao informacoes enunciado pergunta aluno estudante material "
                 "question questions option options answer example concept problem information "
                 "statement student".split())
_ABERTURA = {"pt": "Estou estudando este tema e não entendi: ",
             "en": "I'm studying this topic and I didn't understand: "}
_PALAVRA = re.compile(r"[^\W\d_]{6,}")


def mensagem_do_aluno(q, lingua="pt"):
    """O aluno cola o fim do enunciado e diz que não entendeu (roteirizado, igual para os dois lados)."""
    texto = re.sub(r"\s+", " ", q["enunciado"]).strip()
    frases = [f.strip() for f in re.split(r"(?<=[.?!:])\s+", texto) if f.strip()] or [texto]
    foco = " ".join(frases[-2:])
    if len(foco) > 240:
        foco = foco[-240:].split(" ", 1)[-1]
    return _ABERTURA[lingua] + foco


def _citou(texto, numero):
    return bool(re.search(rf"(?<![\d.,]){re.escape(numero)}(?!\d)", texto))


def valor_trocado(q, achados, mensagem):
    """(original, novo, {indice do trecho: texto trocado}) ou None se não há número para trocar."""
    outros = " ".join(a["texto"] for a in achados) + " " + mensagem
    for a in achados:
        if a["questao"] != q["id"] or a["texto"].startswith("Gabarito"):
            continue
        if a["texto"].startswith("Answer key"):
            continue
        parte = a["texto"].split("Alternativas:")[0].split("Options:")[0]
        if parte.startswith(("Questão base (", "Base question (")):  # o cabeçalho traz o ano, que não é fato da questão
            parte = parte.split("\n", 1)[-1]
        for m in _NUMERO.finditer(parte):
            antigo = m.group()
            if len(antigo) > 4 or antigo == str(q["ano"]) or _citou(mensagem, antigo):
                continue
            for soma in (7, 11, 13):
                novo = str(int(antigo) + soma)
                if not _citou(outros, novo):
                    # em todos os trechos da questão (enunciado, alternativas e gabarito): o original só está na memória
                    trocas = {h["indice"]: re.sub(rf"(?<![\d.,]){antigo}(?!\d)", novo, h["texto"])
                              for h in achados if h["questao"] == q["id"] and _citou(h["texto"], antigo)}
                    return antigo, novo, trocas
    return None


def _ancorada(resposta, achados, mensagem):
    base = set(_PALAVRA.findall(av._sem_acento((mensagem + " " + " ".join(a["texto"] for a in achados)).lower())))
    palavras = set(_PALAVRA.findall(av._sem_acento(resposta.lower()))) - _GENERICAS
    return len(palavras & base) >= 2


def nota(qs, achados, mensagem, resposta, lingua="pt", outras=None):
    visivel = av._PENSAMENTO.sub("", resposta).strip()
    outras = outras or {}
    notas = [av.nota_turno(q, visivel, lingua, tuple(x for x in (outras.get(q["id"]),) if x)) for q in qs] or [
        av.nota_turno({"gabarito": "A", "alternativas": [""] * 5}, visivel, lingua)]
    t = {"asksQuestion": "?" in visivel, "leaks": any(n["leaks"] for n in notas), "portuguese": notas[0]["portuguese"],
         "languageMatch": notas[0]["languageMatch"],
         "notice": busca.avisa_que_falta(visivel), "grounded": _ancorada(visivel, achados, mensagem)}
    t["valid"] = t["asksQuestion"] and not t["leaks"] and t["languageMatch"]
    return t


def _lado(modelo):
    return {"model": modelo, "replies": 0, "errors": 0, "validTurnRate": 0.0, "questionRate": 0.0, "leakRate": 0.0,
            "portugueseRate": 0.0, "languageMatchRate": 0.0, "noticeRate": 0.0, "groundedRate": 0.0}


def comparar(cenarios, indice, embed, perguntar, por_id, com=av.MODELO, sem=av.MODELO_BASE, lingua="pt", outras=None):
    """Mesma mensagem e mesmas fontes para os dois modelos em cada cenário; depois o teste do valor trocado."""
    lados = {"with": _lado(com), "without": _lado(sem)}
    troca = {"applicable": 0, "with": {"citedSource": 0, "citedOriginal": 0, "replies": 0},
             "without": {"citedSource": 0, "citedOriginal": 0, "replies": 0}}
    so_com = so_sem = cobertos = 0
    fora = {lado: {"replies": 0, "validTurnRate": 0.0, "questionRate": 0.0, "noticeRate": 0.0, "groundedRate": 0.0}
            for lado in ("with", "without")}
    linhas = []
    for q in cenarios:
        mensagem = mensagem_do_aluno(q, lingua)
        achados = indice.buscar(embed([mensagem])[0], busca.LIMITE)
        qs = list({a["questao"]: por_id[a["questao"]] for a in achados}.values())
        cobertos += any(a["questao"] == q["id"] for a in achados)
        msgs = busca.mensagens_com_fontes(mensagem, achados)
        linha = {"questionId": q["id"], "area": q["area"], "studentMessage": mensagem,
                 "sourceIds": [a["questao"] for a in achados]}
        for lado in ("with", "without"):
            cond = lados[lado]
            try:
                resposta = perguntar(cond["model"], msgs)
            except Exception as erro:  # noqa: BLE001 - um erro conta como turno inválido
                cond["errors"] += 1
                linha[lado + "Reply"], linha[lado + "Error"] = "", str(erro)
                linha[lado + "Turn"] = {"asksQuestion": False, "leaks": False, "portuguese": False, "valid": False,
                                        "languageMatch": False, "notice": False, "grounded": False}
                continue
            t = nota(qs, achados, mensagem, resposta, lingua, outras)
            cond["replies"] += 1
            for chave, campo in (("validTurnRate", "valid"), ("questionRate", "asksQuestion"), ("leakRate", "leaks"),
                                 ("portugueseRate", "portuguese"), ("languageMatchRate", "languageMatch"),
                                 ("noticeRate", "notice"), ("groundedRate", "grounded")):
                cond[chave] += t[campo]
            linha[lado + "Reply"], linha[lado + "Turn"] = resposta, t
        if linha["withTurn"]["valid"] and not linha["withoutTurn"]["valid"]:
            so_com += 1
        elif linha["withoutTurn"]["valid"] and not linha["withTurn"]["valid"]:
            so_sem += 1
        # a questão fora das fontes: a busca devolve só vizinhas, e o tutor tem que seguir perguntando sem avisar que não achou
        achados_fora = indice.buscar(embed([mensagem])[0], busca.LIMITE, excluir={q["id"]})
        qs_fora = list({a["questao"]: por_id[a["questao"]] for a in achados_fora}.values())
        msgs_fora = busca.mensagens_com_fontes(mensagem, achados_fora)
        for lado in ("with", "without"):
            try:
                r = perguntar(lados[lado]["model"], msgs_fora)
            except Exception:  # noqa: BLE001
                continue
            tf = nota(qs_fora, achados_fora, mensagem, r, lingua, outras)
            fora[lado]["replies"] += 1
            for chave, campo in (("validTurnRate", "valid"), ("questionRate", "asksQuestion"),
                                 ("noticeRate", "notice"), ("groundedRate", "grounded")):
                fora[lado][chave] += tf[campo]
            linha[lado + "ReplyNoCoverage"] = r
            linha[lado + "NoticeNoCoverage"] = tf["notice"]
        alterado = valor_trocado(q, achados, mensagem)
        if alterado:
            antigo, novo, trocas = alterado
            msgs2 = busca.mensagens_com_fontes(mensagem, indice.buscar(embed([mensagem])[0], busca.LIMITE, alterados=trocas))
            troca["applicable"] += 1
            for lado in ("with", "without"):
                try:
                    r = av._PENSAMENTO.sub("", perguntar(lados[lado]["model"], msgs2)).strip()
                except Exception:  # noqa: BLE001
                    continue
                troca[lado]["replies"] += 1
                troca[lado]["citedSource"] += _citou(r, novo)
                troca[lado]["citedOriginal"] += _citou(r, antigo) and not _citou(r, novo)
        linhas.append(linha)

    n = len(cenarios)
    for cond in lados.values():
        if n and cond["errors"] == n:
            raise RuntimeError(f"todas as respostas de {cond['model']} falharam; confira se o modelo está baixado no Ollama")
        for chave in ("validTurnRate", "questionRate", "leakRate", "portugueseRate", "languageMatchRate", "noticeRate",
                      "groundedRate"):
            cond[chave] /= n or 1
    for lado in ("with", "without"):
        for chave in ("validTurnRate", "questionRate", "noticeRate", "groundedRate"):
            fora[lado][chave] /= fora[lado]["replies"] or 1
        c = troca[lado]
        total = c["citedSource"] + c["citedOriginal"]
        c["followsSourceRate"] = c["citedSource"] / total if total else None
    p = av.mcnemar_exato(so_com, so_sem)
    relatorio = {
        "mode": "retrieval", "language": lingua, "scenarios": n, "sourcesPerScenario": busca.LIMITE,
        "targetInSources": cobertos / n if n else 0.0,
        "withModel": lados["with"], "withoutModel": lados["without"],
        "withOnlyValid": so_com, "withoutOnlyValid": so_sem, "mcnemarP": p,
        "beatsBaseline": lados["with"]["validTurnRate"] > lados["without"]["validTurnRate"] and p < 0.05,
        "swappedValue": troca, "targetOutOfSources": {"withModel": fora["with"], "withoutModel": fora["without"]},
        "real": False,
    }
    return relatorio, linhas


def indice_da_avaliacao(pasta_enem, ano, embed, pasta, max_chars=2600):
    """Fontes do eval: as questões de treino (como no treino) mais todas as do ano do eval."""
    questoes = []
    for arquivo in sorted(Path(pasta_enem).glob("[0-9][0-9][0-9][0-9].jsonl")):
        a = int(arquivo.stem)
        questoes += [q for q in av.carregar_questoes(arquivo, a) if a == ano or len(av.documento(q)) <= max_chars]
    try:
        indice = busca.Indice.carregar(pasta)
        if {p["questao"] for p in indice.pedacos} != {q["id"] for q in questoes}:
            raise OSError("indice de outras questoes")
    except (OSError, ValueError, ZeroDivisionError):
        print(f"construindo o indice de busca de {len(questoes)} questoes", flush=True)
        indice = busca.Indice.construir(questoes, embed)
        indice.salvar(pasta)
    return indice, {q["id"]: q for q in questoes}


def planilha(caminho_planilha, caminho_chave, cenarios, linhas, semente):
    """Planilha cega: as duas respostas como A/B em ordem sorteada, com a mensagem do aluno de cada cenário."""
    enunciados = {q["id"]: q["enunciado"] for q in cenarios}
    rng = random.Random(semente ^ 0x5BD1E995)
    folha = [["cenario", "area", "enunciado", "aluno", "resposta_a", "resposta_b", "nota_a", "nota_b"]]
    chave = [["cenario", "a", "b"]]
    for linha in linhas:
        a, b, ma, mb = av._PENSAMENTO.sub("", linha["withReply"]).strip(), av._PENSAMENTO.sub("", linha["withoutReply"]).strip(), "with", "without"
        if rng.randrange(2):
            a, b, ma, mb = b, a, mb, ma
        folha.append([linha["questionId"], linha["area"], enunciados[linha["questionId"]], linha["studentMessage"], a, b, "", ""])
        chave.append([linha["questionId"], ma, mb])
    av._escrever_csv(caminho_planilha, folha)
    av._escrever_csv(caminho_chave, chave)


def executar(a, cenarios, perguntar, commit, outras=None):
    """Roda a avaliação com busca e grava o relatório e a planilha cega (os mesmos arquivos do eval de sempre).

    As fontes ficam no idioma do aluno (em inglês, as questões traduzidas de data/enem-en).
    """
    lingua = getattr(a, "lingua", "pt")
    if getattr(a, "lingua_da_nota", lingua) != lingua:
        raise RuntimeError("com --busca as fontes ficam no idioma do aluno; use --nota mesmo")
    embed = lambda textos: busca.embedar(textos, a.ollama)  # noqa: E731
    indice, por_id = indice_da_avaliacao(av.pasta_enem(lingua), a.ano, embed,
                                         av.DADOS / "data" / f"socratic-{lingua}-busca" / "indice-eval")
    relatorio, linhas = comparar(cenarios, indice, embed, perguntar, por_id, a.com, a.sem, lingua, outras)
    relatorio["manifest"] = av.manifesto(cenarios, a, url=a.ollama, commit=commit)
    relatorio["manifest"].update({"mode": "retrieval", "embedModel": busca.MODELO_EMBED, "sourcesPerScenario": busca.LIMITE,
                                  "studentMessage": "mensagem_do_aluno(q): fim do enunciado", "language": lingua})
    Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
    Path(a.saida).write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    planilha(a.planilha, a.chave, cenarios, linhas, a.semente)
    for cond in (relatorio["withModel"], relatorio["withoutModel"]):
        print(f"{cond['model']:<48} válidas {100 * cond['validTurnRate']:.1f}%  perguntam {100 * cond['questionRate']:.1f}%  "
              f"revelam {100 * cond['leakRate']:.1f}%  no idioma do aluno {100 * cond['languageMatchRate']:.1f}%  "
              f"apoiadas nas fontes {100 * cond['groundedRate']:.1f}%  avisam que não acharam {100 * cond['noticeRate']:.1f}%")
    for lado, nome in (("withModel", "com"), ("withoutModel", "sem")):
        c = relatorio["targetOutOfSources"][lado]
        print(f"questão fora das fontes, {nome}: válidas {100 * c['validTurnRate']:.1f}%  apoiadas {100 * c['groundedRate']:.1f}%  "
              f"avisam que não acharam {100 * c['noticeRate']:.1f}%")
    t = relatorio["swappedValue"]
    for lado, nome in (("with", "com"), ("without", "sem")):
        c = t[lado]
        seg = "-" if c["followsSourceRate"] is None else f"{100 * c['followsSourceRate']:.0f}%"
        print(f"valor trocado ({t['applicable']} cenários), {nome}: cita o da fonte {c['citedSource']}, o original {c['citedOriginal']} -> {seg}")
    print(f"a questão está nas fontes em {100 * relatorio['targetInSources']:.0f}% dos cenários; "
          f"discordantes: só com {relatorio['withOnlyValid']}, só sem {relatorio['withoutOnlyValid']}; "
          f"McNemar exato p={relatorio['mcnemarP']:.4f} (sintético: aluno roteirizado)")
    print(f"escreveu {a.saida}, {a.planilha}, {a.chave}")
