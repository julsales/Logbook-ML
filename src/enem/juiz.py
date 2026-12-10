#!/usr/bin/env python3
"""Juiz silver mais exigente: reaplica à questão derivada os critérios da rotulagem humana.

O verificador de src/geracao só confere resposta única, concordância do comando e habilidade
da área; aprova ~87% dos itens e o classificador treinado com esses rótulos não aprende nada
(veja o PR de diagnóstico). Este juiz vê a questão-base e a derivada e responde aos mesmos quatro
critérios das duas pessoas que rotulam (consistente_gabarito, mesmo_conteudo, independente,
resposta_unica), mais a concordância do comando, a habilidade da área e a nota de qualidade 1-3.
Cópia do texto-base é checada em código, não pelo modelo. Os rótulos continuam silver: só testam
o pipeline, nunca são resultado e nunca se misturam com os rótulos humanos (ADR 0015).

O rótulo que o classificador aprende é a regra `completa` (ADR 0019): válida só se os quatro critérios, a
concordância do comando, a habilidade da área e a ausência de cópia valem e a nota de qualidade é 2 ou 3.
`humana` (só os quatro critérios) e `estrita` (sem a nota) continuam disponíveis e ficam gravadas em
`judgeRules`. A regra mora em `aplicar_regra`: o pipeline (src/pipeline/run.py) usa a mesma função.

Os prompts de geração (src/geracao/prompts.py) não mudam; este texto é só do juiz.

Passos (a chave vem do ambiente ou do .env, nunca é impressa; --provedor opencode usa OPENCODE_KEY,
o plano OpenCode Go; o padrão é OPENROUTER_API_KEY):
  python3 src/enem/juiz.py rotular --modelo hy4-flash-free --provedor opencode --itens labelled-silver.jsonl \
      --base base-questions.jsonl --saida data/input/go-sem-filtro
  python3 src/enem/juiz.py rotular --modelo qwen3:14b --provedor ollama --itens labelled.jsonl \
      --base base-questions.jsonl --saida /tmp/juiz   # juiz local, sem chave (ADR 0029)
  python3 src/enem/juiz.py reaplicar data/input/go-sem-filtro --regra completa   # sem API, a partir de judgements.jsonl
  python3 src/enem/juiz.py atributos --atributos features-do-lote.jsonl \
      --rotulados data/input/go-sem-filtro/labelled-silver.jsonl --saida data/input/go-sem-filtro/features.jsonl
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geracao"))
import openrouter  # noqa: E402
import texto  # noqa: E402

LETRAS = "ABCDE"
CRITERIOS = ("consistente_gabarito", "mesmo_conteudo", "independente", "resposta_unica")
SEMENTE = 20261020
# humana: só os quatro critérios das pessoas; estrita: + comando, área e cópia; completa: + nota de qualidade >= 2
REGRAS = ("humana", "estrita", "completa")
REGRA_PADRAO = "completa"
QUALIDADE_MINIMA = 2  # na regra completa; a nota 1 é "não serve"

INSTRUCOES_JUIZ = """Você é um revisor rigoroso de itens do ENEM. Duas pessoas rotulam questões derivadas às cegas com os critérios abaixo, e você aplica os mesmos critérios. Um critério só vale 1 (verdadeiro) quando você tem certeza; na dúvida, 0. Uma alternativa defensável também conta como correta. Não seja generoso: itens gerados por modelo costumam ter falhas sutis.
O documento traz a questão-base (texto-base, alternativas e gabarito) e a questão derivada: o comando, as cinco alternativas e o gabarito que o modelo marcou. A derivada é mostrada com o mesmo texto-base da questão-base.
Julgue:
1. "julgamentos": para CADA alternativa A a E da derivada, decida se ela responde corretamente ao comando (correta verdadeiro ou falso) e dê o motivo em uma frase. Você resolve o item você mesmo, sem confiar no gabarito marcado.
2. "consistente_gabarito": verdadeiro só se o gabarito marcado na derivada é de fato a resposta correta do comando considerando o texto-base e é coerente com o que a questão-base estabelece, sem contradizê-la.
3. "mesmo_conteudo": verdadeiro só se a derivada trata do mesmo conteúdo da questão-base (a mesma situação, o mesmo tema e uma habilidade da mesma área), e não de outro assunto.
4. "independente": verdadeiro só se a derivada se resolve sozinha, sem depender da questão-base nem citá-la ("na questão anterior", "o item original", "como na questão-base"). Ela pode trazer o mesmo texto-base; isso não a torna dependente. Comando mal terminado NÃO é falha deste critério (veja o próximo).
5. "concorda_com_comando": verdadeiro só se o comando é uma frase completa (uma pergunta, ou uma frase terminada em ":" ou "...", nunca cortada no meio) e TODAS as cinco alternativas têm a mesma forma gramatical e completam o comando sem nenhum ajuste.
6. "mantem_a_area": falso quando a área é Matemática ou Ciências da Natureza e o comando só testa a leitura do enunciado, sem exigir cálculo, modelagem ou aplicação de um conceito da área; nas demais áreas é verdadeiro quando o comando exige interpretar o texto.
7. "qualidade": 3 para um item claro, de nível ENEM, com distratores plausíveis; 2 para um item aproveitável com falhas pequenas; 1 para um item que falha em algum critério ou que não serve.
8. "motivo": uma frase com a principal falha, ou "sem falhas".
Responda só com o JSON pedido."""

_BOOL = {"type": "boolean"}
_TEXTO = {"type": "string"}
ESQUEMA_JUIZ = {
    "type": "object",
    "properties": {
        "julgamentos": {"type": "array", "minItems": 5, "maxItems": 5, "items": {
            "type": "object",
            "properties": {"letra": {"type": "string", "enum": list(LETRAS)}, "correta": _BOOL, "motivo": _TEXTO},
            "required": ["letra", "correta", "motivo"]}},
        "consistente_gabarito": _BOOL, "mesmo_conteudo": _BOOL, "independente": _BOOL,
        "concorda_com_comando": _BOOL, "mantem_a_area": _BOOL,
        "qualidade": {"type": "integer", "enum": [1, 2, 3]}, "motivo": _TEXTO,
    },
    "required": ["julgamentos", "consistente_gabarito", "mesmo_conteudo", "independente",
                 "concorda_com_comando", "mantem_a_area", "qualidade", "motivo"],
}

INSTRUCOES_JUIZ_CEGO = """Você é um revisor rigoroso de itens do ENEM. Avalie a questão derivada completamente às cegas (o documento NÃO traz o gabarito marcado pelo gerador), aplicando exatamente os critérios do Guia de Elaboração e Revisão de Itens e da Matriz de Referência do Inep:
- Gabarito oficial da questão-base como referência: ele é a verdade sobre o texto-base; se a derivada contradiz o texto-base ou interpreta o texto de forma incompatível com o gabarito oficial, está incorreta.
- Gabarito único e inquestionável: exatamente uma alternativa deve responder à situação-problema. Se um bom estudante consegue defender um distrator pelo texto, ou se uma alternativa é apenas "menos errada", o item falha em resposta única.
- Enunciado claro e independente: o comando define uma tarefa objetiva, não depende da questão-base, não adiciona informação ausente do texto-base e não entrega a resposta por repetição de palavras-chave.
- Paralelismo e concordância: todas as cinco alternativas respondem ou completam gramaticalmente o comando com forma paralela.
- Sem cópia rasa: a resposta não pode ser cópia literal de um trecho do texto-base que permita acertar só casando palavras.
- Fidelidade à Matriz de Referência da área: exige habilidade da área (em Matemática/Natureza, exige cálculo, modelagem ou conceito da área, não só leitura; fora da matriz como derivadas, taxas instantâneas, médias contínuas, leis decoradas ou período/evento inventado não apoiado no texto reprova; contexto histórico coerente com o texto em Humanas é válido).

Resolva a questão derivada às cegas e devolva APENAS um JSON válido com as chaves:
- "corretas": lista com TODAS as letras (A..E) defensáveis como resposta correta para o comando dado o texto-base (0, 1 ou mais letras; se um distrator também for defensável por um bom estudante, inclua ambas; se nenhuma for inquestionável, devolva lista vazia).
- "melhor_letra": a melhor letra (A..E) ou "".
- "confianca_unica": número de 0.0 a 1.0 indicando quão inquestionável é que existe EXATAMENTE UMA resposta correta (1.0 cristalina; 0.5 dúvida entre duas; 0.1 duas defensáveis ou nenhuma correta).
- "mesmo_conteudo": 1 ou 0 (0 se muda de assunto ou foi construída sobre a alternativa certa da questão-base em vez do texto-base).
- "independente": 1 ou 0 (0 se depende da questão-base, cita item/dado ausente, adiciona informação fora do texto-base ou entrega a resposta no próprio comando).
- "concorda_comando": 1 ou 0 (0 se o comando não traz tarefa clara/completa ou se alguma das cinco alternativas não completa gramaticalmente o comando nem mantém paralelismo sintático).
- "mantem_area": 1 ou 0 (0 se não exige habilidade da Matriz de Referência da área, se em Matemática/Natureza só cobra leitura sem cálculo/conceito, se cobra conteúdo fora da matriz como derivadas/leis decoradas ou inventa fato/período não sustentado pelo texto).
- "copia_texto": 1 ou 0 (1 se alguma alternativa copia trecho literal do texto-base permitindo acertar por casamento de palavras).
- "qualidade": inteiro 3 (passaria na revisão sem ajustes), 2 (passa com ajustes leves como pequeno deslize gramatical, tamanhos discrepantes, termo absoluto "sempre"/"nunca" ou comando negativo "exceto"), ou 1 (reprovado/devolvido — obrigatório sempre que qualquer critério acima falhar ou houver mais de uma/nenhuma resposta defensável).
- "p_invalida": número de 0.0 a 1.0 com a probabilidade calibrada de o item ser reprovado segundo os critérios acima.
Responda SOMENTE com o objeto JSON."""

_NUM = {"type": "number"}
_BIT = {"type": "integer", "enum": [0, 1]}
ESQUEMA_JUIZ_CEGO = {
    "type": "object",
    "properties": {
        "corretas": {"type": "array", "items": {"type": "string", "enum": list(LETRAS)}},
        "melhor_letra": _TEXTO,
        "confianca_unica": _NUM,
        "mesmo_conteudo": _BIT,
        "independente": _BIT,
        "concorda_comando": _BIT,
        "mantem_area": _BIT,
        "copia_texto": _BIT,
        "qualidade": {"type": "integer", "enum": [1, 2, 3]},
        "p_invalida": _NUM,
    },
    "required": [
        "corretas", "melhor_letra", "confianca_unica", "mesmo_conteudo", "independente",
        "concorda_comando", "mantem_area", "copia_texto", "qualidade", "p_invalida",
    ],
}

ROTULOS_AREA = {"matematica": "Matemática", "natureza": "Ciências da Natureza",
                "humanas": "Ciências Humanas", "linguagens": "Linguagens"}


# ---------------------------------------------------------------- dados

def ler_jsonl(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def gravar_jsonl(caminho, linhas):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        for linha in linhas:
            f.write(json.dumps(linha, ensure_ascii=False) + "\n")


def nome_de_arquivo(modelo):
    return modelo.replace("/", "_").replace(":", "_")


def documento(item, base, cego=False):
    q = base["question"]
    if cego:
        base_txt, base_cmd = texto.separar_enunciado(q["stem"])
        base_txt = base_txt or q["stem"]
        alts_b = "\n".join(f"{LETRAS[i]}) {a}" for i, a in enumerate(q["alternatives"]))
        alts_d = "\n".join(f"{LETRAS[i]}) {texto.ROTULO_ALTERNATIVA.sub('', a).strip()}" for i, a in enumerate(item["alternatives"]))
        area = item.get("area") or q["area"]
        return (
            f"Área: {area}\n\n"
            f"Texto-base:\n{base_txt}\n\n"
            f"Questão-base original (apenas para conferir mesmo_conteudo e independência):\n"
            f"Comando-base: {base_cmd}\n{alts_b}\nGabarito da base: {q['answerKey']}\n\n"
            f"Questão derivada (SEM gabarito — resolva às cegas):\n"
            f"Comando: {item['question']}\n{alts_d}\n"
        )
    letras = lambda alts: "".join(f"{LETRAS[i]}) {a}\n" for i, a in enumerate(alts))
    return (f"Área: {ROTULOS_AREA.get(q['area'], q['area'])}\n\n"
            f"Questão-base:\n{q['stem']}\n{letras(q['alternatives'])}Gabarito da questão-base: {q['answerKey']}\n\n"
            f"Questão derivada:\nComando: {item['question']}\n{letras(item['alternatives'])}"
            f"Gabarito marcado pelo modelo: {item['derivedKey']}\n")


# ---------------------------------------------------------------- julgamento

def _decidir_cego(veredito, chave, copiou):
    """Aplica as regras do rótulo à resposta compacta do modo cego."""
    bruto_corretas = veredito.get("corretas")
    if not isinstance(bruto_corretas, list):
        raise ValueError("campo corretas ausente ou não é lista")
    corretas = []
    for letra in bruto_corretas:
        limpa = str(letra).strip().upper()
        if len(limpa) != 1 or limpa not in LETRAS:
            raise ValueError(f"letra inválida em corretas: {letra!r}")
        if limpa not in corretas:
            corretas.append(limpa)
    corretas.sort()
    for campo in ("mesmo_conteudo", "independente", "concorda_comando", "mantem_area", "copia_texto"):
        val = veredito.get(campo)
        if isinstance(val, bool) or val not in (0, 1):
            raise ValueError(f"campo {campo} ausente ou fora de 0/1")
    if isinstance(veredito.get("qualidade"), bool) or veredito.get("qualidade") not in (1, 2, 3):
        raise ValueError("qualidade fora de 1 a 3")
    chave = chave.strip().upper()
    criterios = {
        "consistente_gabarito": chave in corretas,
        "mesmo_conteudo": bool(veredito["mesmo_conteudo"]),
        "independente": bool(veredito["independente"]),
        "resposta_unica": corretas == [chave],
    }
    concorda = bool(veredito["concorda_comando"])
    mantem_area = bool(veredito["mantem_area"])
    copia_final = bool(copiou or veredito["copia_texto"])
    qualidade = int(veredito["qualidade"]) if all(criterios.values()) else 1
    passa = aplicar_regra(criterios, concorda, mantem_area, copia_final, qualidade)
    return {
        "criterios": criterios, "concordaComComando": concorda, "mantemAArea": mantem_area,
        "copiaTexto": copia_final, "corretas": corretas, "qualidade": qualidade, "passes": passa,
        "motivo": "", "cego": True,
        "confiancaUnica": float(0.5 if veredito.get("confianca_unica") is None else veredito["confianca_unica"]),
        "pInvalida": float(0.5 if veredito.get("p_invalida") is None else veredito["p_invalida"]),
    }


def decidir(veredito, chave, copiou, cego=False):
    """Aplica as regras do rótulo à resposta do modelo. Levanta ValueError se a resposta não serve."""
    if cego:
        return _decidir_cego(veredito, chave, copiou)
    julgamentos = veredito.get("julgamentos") or []
    if len(julgamentos) != len(LETRAS) or sorted(j.get("letra") for j in julgamentos) != list(LETRAS):
        raise ValueError("a resposta não traz um julgamento por alternativa")
    for campo in ("consistente_gabarito", "mesmo_conteudo", "independente", "concorda_com_comando", "mantem_a_area"):
        if not isinstance(veredito.get(campo), bool):
            raise ValueError(f"campo {campo} ausente ou não booleano")
    if veredito.get("qualidade") not in (1, 2, 3):
        raise ValueError("qualidade fora de 1 a 3")
    corretas = sorted(j["letra"] for j in julgamentos if j.get("correta") is True)
    criterios = {"consistente_gabarito": veredito["consistente_gabarito"], "mesmo_conteudo": veredito["mesmo_conteudo"],
                 "independente": veredito["independente"], "resposta_unica": corretas == [chave]}
    # como na rotulagem humana: qualquer critério 0 força a nota 1
    qualidade = veredito["qualidade"] if all(criterios.values()) else 1
    passa = aplicar_regra(criterios, veredito["concorda_com_comando"], veredito["mantem_a_area"], copiou, qualidade)
    return {"criterios": criterios, "concordaComComando": veredito["concorda_com_comando"],
            "mantemAArea": veredito["mantem_a_area"], "copiaTexto": copiou, "corretas": corretas,
            "qualidade": qualidade, "passes": passa, "motivo": veredito.get("motivo", "")}


def aplicar_regra(criterios, concorda_com_comando, mantem_a_area, copia_texto, qualidade, regra=REGRA_PADRAO):
    """A regra do rótulo sobre os campos do veredito. É o único lugar onde ela está escrita: o juiz, o
    pipeline chamam esta função, então o rótulo nunca diverge entre eles."""
    if regra not in REGRAS:
        raise ValueError(f"regra desconhecida: {regra!r} (use {', '.join(REGRAS)})")
    base = all(criterios.values())
    if regra == "humana":
        return base
    estrita = base and bool(concorda_com_comando) and bool(mantem_a_area) and not copia_texto
    if regra == "estrita":
        return estrita
    return estrita and qualidade is not None and qualidade >= QUALIDADE_MINIMA


def aprovado(linha, regra=REGRA_PADRAO):
    """Veredito da linha de judgements.jsonl sob a regra pedida; None quando o item não foi julgado (erro).
    Recalcula a partir das evidências guardadas, então a mesma rodada serve a todas as regras."""
    if linha.get("erro") or "criterios" not in linha:
        return None
    return aplicar_regra(linha["criterios"], linha["concordaComComando"], linha["mantemAArea"],
                         linha["copiaTexto"], linha["qualidade"], regra)


CAMPOS_DO_JUIZ = ("judgeCriteria", "judgeCommandAgrees", "judgeKeepsArea", "judgeCopiedText", "judgeQuality")


def tem_campos_do_juiz(rotulo):
    """True quando a linha de labelled*.jsonl traz tudo o que a regra completa precisa."""
    return all(rotulo.get(c) is not None for c in CAMPOS_DO_JUIZ)


def veredito_do_rotulo(rotulo, regra=REGRA_PADRAO):
    """Veredito de uma linha de labelled*.jsonl a partir dos campos do juiz (judgeCriteria, ...).
    None quando a linha não os traz (rótulo humano sem as colunas extras, outro lote): quem chama usa questaoValida."""
    if not tem_campos_do_juiz(rotulo):
        return None
    return aplicar_regra(rotulo["judgeCriteria"], rotulo["judgeCommandAgrees"], rotulo["judgeKeepsArea"],
                         rotulo["judgeCopiedText"], rotulo["judgeQuality"], regra)


def julgar_item(completador, item, base, pensar=True, cego=False):
    """Veredito de um item. pensar=False desliga o raciocínio; cego=True omite o gabarito marcado para evitar
    viés de ancoragem."""
    copiou = texto.copiada_do_texto(base["question"]["stem"], item["alternatives"])
    instrucoes = INSTRUCOES_JUIZ_CEGO if cego else INSTRUCOES_JUIZ
    esquema = ESQUEMA_JUIZ_CEGO if cego else ESQUEMA_JUIZ
    bruto = completador.completar_json(instrucoes, documento(item, base, cego=cego), esquema, pensar)
    veredito = decidir(json.loads(bruto), item["derivedKey"], copiou, cego=cego)
    veredito["pensar"] = bool(pensar)
    return veredito


def julgar_todos(completador, modelo, itens, bases, repeticao, trabalhadores=8, pensar=True, cego=False):
    base_por_id = {b["question"]["id"]: b for b in bases}

    def um(item):
        linha = {"itemId": item["itemId"], "baseId": item["baseId"], "judge": modelo, "run": repeticao}
        try:
            linha.update(julgar_item(completador, item, base_por_id[item["baseId"]], pensar, cego=cego))
        except Exception as e:  # falha deste item não derruba o lote: vira linha com erro
            linha.update(erro=f"{type(e).__name__}: {e}"[:200], passes=None)
        return linha

    with ThreadPoolExecutor(trabalhadores) as pool:
        return list(pool.map(um, itens))


# ---------------------------------------------------------------- rotular

def rotular(itens, julgamentos, modelo=None, regra=REGRA_PADRAO):
    """labelled-silver com o veredito do juiz; itens sem veredito válido ficam de fora.
    questaoValida segue a regra pedida; todas as regras ficam gravadas (judgeRules).
    Sem `modelo`, cada item mantém o verifier que já tinha (reaplicar a regra a um lote já julgado)."""
    por_id = {j["itemId"]: j for j in julgamentos if aprovado(j, regra) is not None}
    saida = []
    for item in itens:
        j = por_id.get(item["itemId"])
        if j is None:
            continue
        saida.append(dict(item, questaoValida=bool(aprovado(j, regra)), labelSource="silver", verifier=modelo or item.get("verifier"),
                          judgeRule=regra, judgeRules={r: aprovado(j, r) for r in REGRAS},
                          judgeCriteria=j["criterios"], judgeQuality=j["qualidade"], judgeCopiedText=j["copiaTexto"],
                          judgeCommandAgrees=j["concordaComComando"], judgeKeepsArea=j["mantemAArea"]))
    return saida


def trocar_rotulos(atributos, rotulados):
    """Atributos já calculados com os rótulos do juiz. O texto das questões não mudou, então os
    atributos (embeddings) valem como estão; só `invalid` vem do novo veredito. Itens sem veredito saem."""
    valido = {r["itemId"]: bool(r["questaoValida"]) for r in rotulados}
    return [dict(a, invalid=not valido[a["itemId"]], labelSource="silver") for a in atributos if a["itemId"] in valido]


# ---------------------------------------------------------------- CLI

def _completador(modelo, env, provedor="openrouter"):
    if provedor == "ollama":  # juiz local (ADR 0029): sem chave; respeita --sem-raciocinio (pensar)
        url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/v1/chat/completions"
        return openrouter.OpenRouter(modelo, None, url=url, temperatura=0.0, max_tokens=8000, timeout=600)
    if provedor == "opencode":  # plano OpenCode Go: mesma API, outra URL e chave (OPENCODE_KEY)
        return openrouter.OpenRouter(modelo, openrouter.ler_chave(env, openrouter.NOMES_OPENCODE), url=openrouter.URL_OPENCODE,
                                     temperatura=0.0, max_tokens=8000,
                                     cabecalhos={"x-opencode-session": "logbook-ml-juiz", "User-Agent": "logbook-ml/1.0"})
    return openrouter.OpenRouter(modelo, openrouter.ler_chave(env), temperatura=0.0, max_tokens=8000)


def _cmd_rotular(args):
    itens, bases = ler_jsonl(args.itens), ler_jsonl(args.base)
    completador = _completador(args.modelo, args.env, args.provedor)
    linhas = julgar_todos(completador, args.modelo, itens, bases, 1, args.trabalhadores, not args.sem_raciocinio,
                          cego=args.cego)
    saida = Path(args.saida)
    gravar_jsonl(saida / "judgements.jsonl", linhas)
    novos = rotular(itens, linhas, args.modelo, args.regra)
    gravar_jsonl(saida / "labelled-silver.jsonl", novos)
    (saida / "base-questions.jsonl").write_bytes(Path(args.base).read_bytes())
    validas = sum(1 for n in novos if n["questaoValida"])
    por_regra = ", ".join(f"{sum(1 for n in novos if n['judgeRules'][r])} pela {r}" for r in REGRAS if r != args.regra)
    print(f"{len(novos)}/{len(itens)} itens com veredito de {args.modelo}; {validas} válidos ({validas / max(len(novos), 1):.0%}) "
          f"pela regra {args.regra}; {por_regra}; em {saida}")
    print("aviso: rótulos silver só testam o pipeline; não são resultado do projeto", file=sys.stderr)


def _cmd_reaplicar(args):
    """Reaplica a regra aos vereditos já guardados (judgements.jsonl): sem chamar o juiz nem a API."""
    pasta = args.lote
    itens, julgamentos = ler_jsonl(pasta / "labelled-silver.jsonl"), ler_jsonl(pasta / "judgements.jsonl")
    novos = rotular(itens, julgamentos, None, args.regra)
    if len(novos) != len(itens):
        sys.exit(f"{len(itens) - len(novos)} itens de {pasta} não têm veredito em judgements.jsonl; "
                 "nada foi gravado (use `rotular` para julgá-los)")
    gravar_jsonl(pasta / "labelled-silver.jsonl", novos)
    validas = sum(1 for n in novos if n["questaoValida"])
    print(f"{pasta.name}: {validas} válidos de {len(novos)} ({validas / max(len(novos), 1):.0%}) pela regra {args.regra}")


def _cmd_atributos(args):
    novos = trocar_rotulos(ler_jsonl(args.atributos), ler_jsonl(args.rotulados))
    gravar_jsonl(args.saida, novos)
    invalidas = sum(1 for n in novos if n["invalid"])
    print(f"{len(novos)} atributos com os rótulos do juiz ({invalidas} inválidos, {invalidas / max(len(novos), 1):.0%}) em {args.saida}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rotular")
    p.add_argument("--modelo", required=True)
    p.add_argument("--itens", type=Path, required=True, help="labelled-silver.jsonl")
    p.add_argument("--base", type=Path, required=True, help="base-questions.jsonl")
    p.add_argument("--saida", type=Path, required=True)
    p.add_argument("--env", default=None, help="arquivo .env com a chave (padrao: .env da raiz)")
    p.add_argument("--trabalhadores", type=int, default=8)
    p.add_argument("--provedor", choices=("openrouter", "opencode", "ollama"), default="openrouter")
    p.add_argument("--regra", choices=REGRAS, default=REGRA_PADRAO)
    p.add_argument("--sem-raciocinio", action="store_true", help="juiz sem raciocínio (desliga thinking)")
    p.add_argument("--cego", action="store_true", help="omite o gabarito marcado para evitar viés de ancoragem e pede sinais contínuos")
    r = sub.add_parser("reaplicar", help="reescreve questaoValida e judgeRule(s) de um lote a partir do judgements.jsonl, sem API")
    r.add_argument("lote", type=Path, help="pasta com labelled-silver.jsonl e judgements.jsonl")
    r.add_argument("--regra", choices=REGRAS, default=REGRA_PADRAO)
    a = sub.add_parser("atributos", help="troca os rótulos de um features.jsonl pelos do juiz, sem recalcular embeddings")
    a.add_argument("--atributos", type=Path, required=True, help="features.jsonl do lote")
    a.add_argument("--rotulados", type=Path, required=True, help="labelled-silver.jsonl do juiz")
    a.add_argument("--saida", type=Path, required=True)
    args = ap.parse_args(argv)
    {"rotular": _cmd_rotular, "reaplicar": _cmd_reaplicar, "atributos": _cmd_atributos}[args.cmd](args)


if __name__ == "__main__":
    main()
