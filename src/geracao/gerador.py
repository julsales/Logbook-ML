"""Gerador em estágios de questões irmãs de múltipla escolha (A-E) a partir de uma questão-base.

O gabarito sai certo por construção: o modelo escreve cada item com a resposta correta
(a aritmética passa pela calculadora), depois os distratores; o código embaralha as cinco
alternativas e anota o gabarito; checagens determinísticas e uma autoverificação cega
descartam os itens quebrados. O formato do resultado é o mesmo do gerador do app (JSON
com baseId, split, area, model, pairs, rejected...), para as planilhas de rotulagem lerem.
"""

import json
import math
import random
import re
import time

import calculo
import prompts
import texto

LETRAS = "ABCDE"
MOTIVO_SEM_VEREDITO = "self-check gave no verdict"
MOTIVOS_AUTOVERIFICACAO = (
    "self-check chose another letter",
    "self-check saw more than one correct alternative",
    MOTIVO_SEM_VEREDITO,
)


def documento(base):
    """A questão-base como documento: enunciado, alternativas e gabarito."""
    letra = base["answerKey"]
    if letra not in LETRAS or LETRAS.index(letra) >= len(base["alternatives"]):
        raise ValueError(f"questão {base['id']}: gabarito {letra!r} sem alternativa")
    saida = [f"Questão base (ENEM {base['year']}, {base['area']}):\n{base['stem'].strip()}\n\nAlternativas:\n"]
    saida += [f"{LETRAS[i]}) {a.strip()}\n" for i, a in enumerate(base["alternatives"])]
    saida.append(f"\nGabarito: {letra}) {base['alternatives'][LETRAS.index(letra)].strip()}\n")
    return "".join(saida)


class Embedder:
    """Distância entre alternativas pelo Ollama local (nomic-embed-text); opcional."""

    def __init__(self, modelo="nomic-embed-text", url="http://localhost:11434/api/embed", timeout=20):
        self.modelo, self.url, self.timeout, self.indisponivel = modelo, url, timeout, False

    def vetores(self, textos):
        import urllib.request
        if self.indisponivel:
            return None
        corpo = json.dumps({"model": self.modelo, "input": textos}).encode("utf-8")
        pedido = urllib.request.Request(self.url, data=corpo, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(pedido, timeout=self.timeout) as r:
                v = json.loads(r.read())["embeddings"]
        except (OSError, ValueError, KeyError):
            self.indisponivel = True  # sem Ollama: segue sem essa checagem
            return None
        return v if len(v) == len(textos) else None


def cosseno(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


class Gerador:
    def __init__(self, completador, embedder=None, limite_similaridade=0.0, agora=time.monotonic):
        self.completador, self.embedder = completador, embedder
        self.limite_similaridade, self.agora = limite_similaridade, agora

    def gerar(self, base, divisao, modelo):
        """Roda os estágios para uma questão-base. Falhas do modelo ficam na geração;
        só uma questão-base inutilizável levanta exceção."""
        doc = documento(base)
        resultado = {"baseId": base["id"], "split": divisao, "area": base["area"], "model": modelo,
                     "pairs": [], "rejected": [], "formatValid": False, "formatError": "",
                     "diverse": False, "seconds": 0.0, "synthetic": True}
        inicio = self.agora()
        suporte, _ = texto.separar_enunciado(base["stem"])
        try:
            questoes = self._questoes(base["area"], doc)
            pares, rejeitados = self._montar(base, suporte, questoes, modelo)
        except Exception as erro:  # modelo, rede ou formato: registra e segue para a próxima
            resultado["formatError"] = str(erro)
            resultado["seconds"] = self.agora() - inicio
            return resultado
        resultado.update(pairs=pares, rejected=rejeitados, formatValid=True,
                         diverse=texto.diversos(pares + rejeitados))
        resultado["seconds"] = self.agora() - inicio
        return resultado

    # Estágio 1: três comandos com resposta. Uma nova tentativa, porque com o raciocínio
    # ligado a resposta às vezes termina dentro do raciocínio e volta vazia.
    def _questoes(self, area, doc):
        erro = None
        for _ in range(2):
            try:
                return self._pedir_questoes(area, doc)
            except Exception as e:
                erro = e
        raise erro

    def _pedir_questoes(self, area, doc):
        resposta = self.completador.completar_json(prompts.instrucoes_questoes(area), doc, prompts.ESQUEMA_QUESTOES, True)
        questoes = json.loads(resposta)
        if not isinstance(questoes, list) or len(questoes) != prompts.POR_BASE:
            raise ValueError(f"vieram {len(questoes) if isinstance(questoes, list) else 0} questões, esperava {prompts.POR_BASE}")
        for i, q in enumerate(questoes):
            for campo in ("habilidade", "comando", "resposta", "trecho", "justificativa", "expressao", "unidade"):
                q[campo] = str(q.get(campo) or "")
            q["comando"], q["resposta"] = q["comando"].strip(), q["resposta"].strip()
            expressao = q["expressao"].strip()
            if expressao:
                try:
                    q["resposta"] = calculo.com_unidade(calculo.formatar_numero(calculo.avaliar(expressao)), q["unidade"])
                    q["expressao"] = expressao
                    continue
                except calculo.ExpressaoInvalida:
                    pass
            q["expressao"] = ""
            if not q["comando"] or not q["resposta"]:
                raise ValueError(f"a questão {i + 1} está vazia")
        return questoes

    # Estágio 2: distratores (uma nova tentativa se uma checagem estrutural falha),
    # embaralhamento e checagens.
    def _montar(self, base, suporte, questoes, modelo):
        partes = [f"Texto-base:\n{suporte}\n\n"]
        for i, q in enumerate(questoes):
            partes.append(f"Item {i + 1}\nComando: {q['comando']}\nResposta correta: {q['resposta']}\n"
                          f"Por que está certa: {q['justificativa'].strip()}\n\n")
        pedido = "".join(partes)
        itens = motivos = None
        erro = None
        for _ in range(2):
            try:
                resposta = self.completador.completar_json(
                    prompts.instrucoes_distratores(base["area"]), pedido, prompts.ESQUEMA_DISTRATORES, True)
                conjuntos = json.loads(resposta)
                if not isinstance(conjuntos, list) or len(conjuntos) != prompts.POR_BASE:
                    raise ValueError(f"vieram {len(conjuntos) if isinstance(conjuntos, list) else 0} conjuntos de distratores")
                itens, motivos = self._construir(base, suporte, questoes, conjuntos, modelo)
                erro = None
            except Exception as e:
                erro = e
                continue
            if not any(motivos):
                break
        if itens is None:
            raise erro
        aprovados, rejeitados = [], []
        for item, motivo in zip(itens, motivos):
            motivo = motivo or self._similar(item) or self._autoverificar(modelo, suporte, item)
            if motivo:
                rejeitados.append(dict(item, reason=motivo))
            else:
                aprovados.append(item)
        return aprovados, rejeitados

    def _construir(self, base, suporte, questoes, conjuntos, modelo):
        da_prova = {texto.chave(a) for a in base["alternatives"]}
        usadas = set()
        itens, motivos = [], []
        for i, q in enumerate(questoes):
            distratores = conjuntos[i]["distratores"]
            if q["expressao"]:
                distratores = calculo.distratores_numericos(q["expressao"], calculo.avaliar(q["expressao"]), q["unidade"])
            opcoes = [texto.estilo_alternativa(q["resposta"])]
            opcoes += [texto.estilo_alternativa(texto.ROTULO_ALTERNATIVA.sub("", str(d))) for d in distratores]
            motivo = motivo_estrutural(opcoes, da_prova, usadas)
            if not motivo and texto.comando_pendente(q["comando"]):
                motivo = "command ends mid-sentence"
            achada = texto.citacao_em(q["trecho"], suporte)
            if not motivo and prompts.citacao_obrigatoria(base["area"]) and not achada and not q["expressao"]:
                motivo = "cited passage is not in the support text"
            if not motivo and texto.copiada_do_texto(suporte, opcoes):
                motivo = "alternative copies the support text"
            usadas.update(texto.chave(o) for o in opcoes)
            item = embaralhar(modelo, base["id"], i, q, opcoes)
            item["context"] = suporte
            item["signals"].update(skill=q["habilidade"].strip(), quote=q["trecho"].strip(), quoteFound=achada)
            itens.append(item)
            motivos.append(motivo)
        return itens, motivos

    def _similar(self, item):
        if self.embedder is None or self.limite_similaridade <= 0:
            return ""
        vetores = self.embedder.vetores(["search_document: " + a for a in item["alternatives"]])
        if not vetores:
            return ""
        chave = LETRAS.index(item["key"])
        sinais = item["signals"]
        for i, v in enumerate(vetores):
            if i != chave:
                sinais["maxSimilarity"] = max(sinais["maxSimilarity"], cosseno(vetores[chave], v))
        if not sinais["computed"] and sinais["maxSimilarity"] >= self.limite_similaridade:
            return f"distractor nearly identical to the key ({sinais['maxSimilarity']:.2f})"
        return ""

    def _autoverificar(self, modelo, suporte, item):
        """O modelo resolve o item sem o gabarito; outra letra ou 'mais de uma correta' descarta."""
        linhas = "".join(f"{LETRAS[i]}) {a}\n" for i, a in enumerate(item["alternatives"]))
        try:
            veredito = json.loads(self.completador.completar_json(
                prompts.INSTRUCOES_RESOLVER, f"{suporte}\n\n{item['question']}\n{linhas}", prompts.ESQUEMA_RESOLVER, True))
            letra, varias = veredito.get("letra") or "", bool(veredito.get("mais_de_uma_correta"))
        except (ValueError, AttributeError, RuntimeError, OSError):
            return MOTIVO_SEM_VEREDITO
        if not letra:
            return MOTIVO_SEM_VEREDITO
        item["signals"]["solverPick"], item["signals"]["solverMultiple"] = letra, varias
        if letra != item["key"]:
            return "self-check chose another letter"
        if varias:
            return "self-check saw more than one correct alternative"
        return ""


def motivo_estrutural(opcoes, da_prova, usadas):
    if len(opcoes) != prompts.ALTERNATIVAS:
        return f"got {len(opcoes)} alternatives, want {prompts.ALTERNATIVAS}"
    gabarito = texto.chave(opcoes[0])
    vistas = set()
    for o in opcoes:
        k = texto.chave(o)
        if k == "":
            return "empty alternative"
        if k in vistas:
            return "repeated alternative"
        if k != gabarito and k in da_prova:
            return "copied an alternative from the exam"
        if k != gabarito and k in usadas:
            return "reused an alternative from another question"
        vistas.add(k)
    return ""


def embaralhar(modelo, base_id, indice, q, opcoes):
    """Põe a correta (opcoes[0]) numa posição que só depende de modelo, questão e índice."""
    perm = random.Random(f"{modelo}\x00{base_id}\x00{indice}").sample(range(len(opcoes)), len(opcoes))
    alternativas = [""] * len(opcoes)
    for origem, destino in enumerate(perm):
        alternativas[destino] = opcoes[origem]
    return {
        "question": q["comando"], "alternatives": alternativas, "key": LETRAS[perm[0]], "answer": opcoes[0],
        "signals": {"computed": bool(q["expressao"]), "expression": q["expressao"], "maxSimilarity": 0.0,
                    "solverPick": "", "solverMultiple": False, "skill": "", "quote": "", "quoteFound": False,
                    "verifier": "", "verifierCorrect": None, "commandAgrees": None, "keepsArea": None},
        "context": "",
    }
