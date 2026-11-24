#!/usr/bin/env python3
"""Juiz silver mais exigente: reaplica à questão derivada os critérios da rotulagem humana.

O verificador de src/geracao só confere resposta única, concordância do comando e habilidade
da área; aprova ~87% dos itens e o classificador treinado com esses rótulos não aprende nada
(veja o PR de diagnóstico). Este juiz vê a questão-base e a derivada e responde aos mesmos quatro
critérios das duas pessoas que rotulam (consistente_gabarito, mesmo_conteudo, independente,
resposta_unica), mais a concordância do comando, a habilidade da área e a nota de qualidade 1-3.
Cópia do texto-base é checada em código, não pelo modelo. Os rótulos continuam silver: só testam
o pipeline, nunca são resultado e nunca se misturam com os rótulos humanos (ADR 0014).

Os prompts de geração (src/geracao/prompts.py) não mudam; este texto é só do juiz.

Passos (a chave OPENROUTER_API_KEY ou OPENROUTER_KEY vem do ambiente ou do .env, e nunca é impressa):
  python3 src/enem/juiz.py modelos --max-entrada 0.6 --max-saida 3          # recentes e baratos, da lista ao vivo
  python3 src/enem/juiz.py julgar --modelo M --itens labelled-silver.jsonl --base base-questions.jsonl \
      --amostra 60 --repeticoes 2 --saida data/silver/juizes
  python3 src/enem/juiz.py comparar --pasta data/silver/juizes
  python3 src/enem/juiz.py rotular --modelo M --itens labelled-silver.jsonl --base base-questions.jsonl \
      --saida data/silver/lote-14b-juiz
  python3 src/enem/juiz.py atributos --atributos data/silver/lote-14b/features.jsonl \
      --rotulados data/silver/lote-14b-juiz/labelled-silver.jsonl --saida data/silver/lote-14b-juiz/features.jsonl
"""

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geracao"))
import openrouter  # noqa: E402
import texto  # noqa: E402

LETRAS = "ABCDE"
CRITERIOS = ("consistente_gabarito", "mesmo_conteudo", "independente", "resposta_unica")
SEMENTE = 20261020
REGRAS = ("humana", "estrita")  # humana: só os quatro critérios das pessoas; estrita: + comando, área e cópia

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


def amostrar(itens, n, semente=SEMENTE):
    """n itens estáveis entre juízes, intercalando (área, rótulo do verificador antigo)."""
    grupos = {}
    for item in sorted(itens, key=lambda i: i["itemId"]):
        grupos.setdefault((item["area"], bool(item["questaoValida"])), []).append(item)
    sorteio = random.Random(semente)
    filas = [sorteio.sample(g, len(g)) for _, g in sorted(grupos.items())]
    saida = []
    while len(saida) < n and any(filas):
        for fila in filas:
            if fila and len(saida) < n:
                saida.append(fila.pop())
    return saida


def documento(item, base):
    q = base["question"]
    letras = lambda alts: "".join(f"{LETRAS[i]}) {a}\n" for i, a in enumerate(alts))
    return (f"Área: {ROTULOS_AREA.get(q['area'], q['area'])}\n\n"
            f"Questão-base:\n{q['stem']}\n{letras(q['alternatives'])}Gabarito da questão-base: {q['answerKey']}\n\n"
            f"Questão derivada:\nComando: {item['question']}\n{letras(item['alternatives'])}"
            f"Gabarito marcado pelo modelo: {item['derivedKey']}\n")


# ---------------------------------------------------------------- julgamento

def decidir(veredito, chave, copiou):
    """Aplica as regras do rótulo à resposta do modelo. Levanta ValueError se a resposta não serve."""
    julgamentos = veredito.get("julgamentos") or []
    if len(julgamentos) != len(LETRAS) or sorted(j.get("letra") for j in julgamentos) != list(LETRAS):
        raise ValueError("a resposta não traz um julgamento por alternativa")
    for campo in ("consistente_gabarito", "mesmo_conteudo", "independente", "concorda_com_comando", "mantem_a_area"):
        if not isinstance(veredito.get(campo), bool):
            raise ValueError(f"campo {campo} ausente ou não booleano")
    if veredito.get("qualidade") not in (1, 2, 3):
        raise ValueError("qualidade fora de 1 a 3")
    corretas = sorted(j["letra"] for j in julgamentos if j.get("correta") is True)
    criterios = {c: veredito[c] for c in CRITERIOS[:3]}
    criterios["resposta_unica"] = corretas == [chave]  # exatamente uma correta e é a marcada
    passa = (all(criterios.values()) and veredito["concorda_com_comando"] and veredito["mantem_a_area"]
             and not copiou)
    return {"criterios": criterios, "concordaComComando": veredito["concorda_com_comando"],
            "mantemAArea": veredito["mantem_a_area"], "copiaTexto": copiou, "corretas": corretas,
            # como na rotulagem humana: qualquer critério 0 força a nota 1
            "qualidade": veredito["qualidade"] if all(criterios.values()) else 1,
            "passes": passa, "motivo": veredito.get("motivo", "")}


def aprovado(linha, regra="humana"):
    """Veredito da linha sob a regra pedida; None quando o item não foi julgado (erro).
    Recalcula a partir das evidências guardadas, então a mesma rodada serve às duas regras."""
    if linha.get("erro") or "criterios" not in linha:
        return None
    base = all(linha["criterios"].values())
    if regra == "humana":
        return base
    return base and linha["concordaComComando"] and linha["mantemAArea"] and not linha["copiaTexto"]


def julgar_item(completador, item, base):
    copiou = texto.copiada_do_texto(base["question"]["stem"], item["alternatives"])
    bruto = completador.completar_json(INSTRUCOES_JUIZ, documento(item, base), ESQUEMA_JUIZ, True)
    return decidir(json.loads(bruto), item["derivedKey"], copiou)


def julgar_todos(completador, modelo, itens, bases, repeticao, trabalhadores=8):
    base_por_id = {b["question"]["id"]: b for b in bases}

    def um(item):
        linha = {"itemId": item["itemId"], "baseId": item["baseId"], "judge": modelo, "run": repeticao}
        try:
            linha.update(julgar_item(completador, item, base_por_id[item["baseId"]]))
        except Exception as e:  # falha deste item não derruba o lote: vira linha com erro
            linha.update(erro=f"{type(e).__name__}: {e}"[:200], passes=None)
        return linha

    with ThreadPoolExecutor(trabalhadores) as pool:
        return list(pool.map(um, itens))


# ---------------------------------------------------------------- comparação

def kappa(a, b):
    """Kappa de Cohen entre dois vetores booleanos; None quando indefinido."""
    n = len(a)
    if n == 0:
        return None
    observado = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    acaso = pa * pb + (1 - pa) * (1 - pb)
    return None if acaso == 1 else (observado - acaso) / (1 - acaso)


def comparar(execucoes, regra="humana"):
    """execucoes: {(modelo, repeticao): [linhas]}. Compara taxa de falha, aprovação, estabilidade e kappa."""
    por_modelo = {}
    for (modelo, rep), linhas in sorted(execucoes.items()):
        por_modelo.setdefault(modelo, {})[rep] = {l["itemId"]: l for l in linhas}
    relatorio = {"rule": regra, "models": {}, "kappa": {}}
    primeiros = {}
    for modelo, reps in por_modelo.items():
        todas = [l for r in reps.values() for l in r.values()]
        ok = [l for l in todas if aprovado(l, regra) is not None]
        item = {"calls": len(todas), "failureRate": 1 - len(ok) / len(todas) if todas else 0.0,
                "passRate": sum(aprovado(l, regra) for l in ok) / len(ok) if ok else None}
        if len(reps) >= 2:
            a, b = (reps[k] for k in sorted(reps)[:2])
            comuns = [i for i in a if i in b and aprovado(a[i], regra) is not None and aprovado(b[i], regra) is not None]
            item["stability"] = sum(aprovado(a[i], regra) == aprovado(b[i], regra) for i in comuns) / len(comuns) if comuns else None
        relatorio["models"][modelo] = item
        primeiros[modelo] = reps[sorted(reps)[0]]
    nomes = sorted(primeiros)
    for i, x in enumerate(nomes):
        for y in nomes[i + 1:]:
            ver = lambda m, k: aprovado(primeiros[m][k], regra)
            comuns = [k for k in primeiros[x] if k in primeiros[y] and ver(x, k) is not None and ver(y, k) is not None]
            relatorio["kappa"][f"{x} | {y}"] = {
                "n": len(comuns), "kappa": kappa([ver(x, k) for k in comuns], [ver(y, k) for k in comuns]),
                "agreement": sum(ver(x, k) == ver(y, k) for k in comuns) / len(comuns) if comuns else None}
    # concordância média de cada juiz com os outros: o mais "consensual" entre os candidatos
    for modelo in nomes:
        ks = [v["kappa"] for k, v in relatorio["kappa"].items() if modelo in k.split(" | ") and v["kappa"] is not None]
        relatorio["models"][modelo]["meanKappaWithOthers"] = sum(ks) / len(ks) if ks else None
    return relatorio


def escolher(relatorio, referencia=None, falha_maxima=0.05, estabilidade_minima=0.85):
    """Melhor juiz: válido (poucas falhas), estável entre repetições e o mais concordante com os outros.
    O juiz de referência (o verificador antigo) fica de fora: é o que queremos substituir."""
    candidatos = []
    for modelo, m in relatorio["models"].items():
        if modelo == referencia or m["failureRate"] > falha_maxima:
            continue
        if m.get("stability") is not None and m["stability"] < estabilidade_minima:
            continue
        candidatos.append((m["meanKappaWithOthers"] if m["meanKappaWithOthers"] is not None else -1.0,
                           m.get("stability") or 0.0, modelo))
    return max(candidatos)[2] if candidatos else None


# ---------------------------------------------------------------- rotular

def rotular(itens, julgamentos, modelo, regra="humana"):
    """labelled-silver com o veredito do juiz; itens sem veredito válido ficam de fora.
    questaoValida segue a regra pedida; as duas ficam gravadas (judgeRules)."""
    por_id = {j["itemId"]: j for j in julgamentos if aprovado(j, regra) is not None}
    saida = []
    for item in itens:
        j = por_id.get(item["itemId"])
        if j is None:
            continue
        saida.append(dict(item, questaoValida=bool(aprovado(j, regra)), labelSource="silver", verifier=modelo,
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

def _completador(modelo, env):
    return openrouter.OpenRouter(modelo, openrouter.ler_chave(env), temperatura=0.0, max_tokens=8000)


def _cmd_modelos(args):
    import datetime
    import urllib.request
    dados = json.load(urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=60))["data"]
    linhas = []
    for m in dados:
        try:
            pin, pout = (float(m["pricing"][k]) * 1e6 for k in ("prompt", "completion"))
        except (KeyError, TypeError, ValueError):
            continue
        if pin <= args.max_entrada and pout <= args.max_saida and "text" in (m.get("architecture", {}).get("output_modalities") or ["text"]):
            linhas.append((m.get("created") or 0, m["id"], pin, pout, "structured_outputs" in (m.get("supported_parameters") or [])))
    for criado, i, pin, pout, estruturado in sorted(linhas, reverse=True)[:args.n]:
        data = datetime.datetime.fromtimestamp(criado, datetime.timezone.utc).strftime("%Y-%m-%d")
        print(f"{data} {i:50} entrada {pin:.3f} saida {pout:.3f} schema {'sim' if estruturado else 'nao'}")


def _cmd_julgar(args):
    itens = amostrar(ler_jsonl(args.itens), args.amostra) if args.amostra else ler_jsonl(args.itens)
    bases = ler_jsonl(args.base)
    completador = _completador(args.modelo, args.env)
    for rep in range(1, args.repeticoes + 1):
        linhas = julgar_todos(completador, args.modelo, itens, bases, rep, args.trabalhadores)
        destino = Path(args.saida) / f"juiz-{nome_de_arquivo(args.modelo)}-r{rep}.jsonl"
        gravar_jsonl(destino, linhas)
        ok = [l for l in linhas if aprovado(l) is not None]
        print(f"{args.modelo} r{rep}: {len(ok)}/{len(linhas)} julgados, aprova {sum(aprovado(l) for l in ok)}/{len(ok)} (regra humana), "
              f"{sum(aprovado(l, 'estrita') for l in ok)}/{len(ok)} (estrita) -> {destino}")


def _cmd_comparar(args):
    execucoes = {}
    for arq in sorted(Path(args.pasta).glob("juiz-*-r*.jsonl")):
        linhas = ler_jsonl(arq)
        if linhas:
            execucoes[(linhas[0]["judge"], linhas[0]["run"])] = linhas
    relatorio = comparar(execucoes, args.regra)
    relatorio["chosen"] = escolher(relatorio, args.referencia)
    relatorio["labelSource"] = "silver"
    (Path(args.pasta) / "comparacao.json").write_text(json.dumps(relatorio, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{'juiz':48} {'falha':>6} {'aprova':>7} {'estab.':>7} {'kappa médio':>12}")
    for modelo, m in relatorio["models"].items():
        f = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"{modelo:48} {m['failureRate']:6.2f} {f(m['passRate']):>7} {f(m.get('stability')):>7} {f(m['meanKappaWithOthers']):>12}")
    for par, v in relatorio["kappa"].items():
        print(f"  kappa {par}: {v['kappa'] if v['kappa'] is None else round(v['kappa'], 2)} (concordância {v['agreement']}, n={v['n']})")
    print("escolhido:", relatorio["chosen"])


def _cmd_rotular(args):
    itens, bases = ler_jsonl(args.itens), ler_jsonl(args.base)
    completador = _completador(args.modelo, args.env)
    linhas = julgar_todos(completador, args.modelo, itens, bases, 1, args.trabalhadores)
    saida = Path(args.saida)
    gravar_jsonl(saida / "judgements.jsonl", linhas)
    novos = rotular(itens, linhas, args.modelo, args.regra)
    gravar_jsonl(saida / "labelled-silver.jsonl", novos)
    (saida / "base-questions.jsonl").write_bytes(Path(args.base).read_bytes())
    validas = sum(1 for n in novos if n["questaoValida"])
    estritas = sum(1 for n in novos if n["judgeRules"]["estrita"])
    print(f"{len(novos)}/{len(itens)} itens com veredito de {args.modelo}; {validas} válidos ({validas / max(len(novos), 1):.0%}) "
          f"pela regra {args.regra}; {estritas} pela estrita; em {saida}")
    print("aviso: rótulos silver só testam o pipeline; não são resultado do projeto", file=sys.stderr)


def _cmd_atributos(args):
    novos = trocar_rotulos(ler_jsonl(args.atributos), ler_jsonl(args.rotulados))
    gravar_jsonl(args.saida, novos)
    invalidas = sum(1 for n in novos if n["invalid"])
    print(f"{len(novos)} atributos com os rótulos do juiz ({invalidas} inválidos, {invalidas / max(len(novos), 1):.0%}) em {args.saida}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("modelos", help="lista os modelos mais recentes até um preço")
    m.add_argument("--max-entrada", type=float, default=0.6)
    m.add_argument("--max-saida", type=float, default=3.0)
    m.add_argument("-n", type=int, default=40)
    for nome in ("julgar", "rotular"):
        p = sub.add_parser(nome)
        p.add_argument("--modelo", required=True)
        p.add_argument("--itens", type=Path, required=True, help="labelled-silver.jsonl")
        p.add_argument("--base", type=Path, required=True, help="base-questions.jsonl")
        p.add_argument("--saida", type=Path, required=True)
        p.add_argument("--env", default=None, help="arquivo .env com a chave (padrão: .env da raiz)")
        p.add_argument("--trabalhadores", type=int, default=8)
        if nome == "rotular":
            p.add_argument("--regra", choices=REGRAS, default="humana")
        if nome == "julgar":
            p.add_argument("--amostra", type=int, default=0, help="n itens fixos (0 = todos)")
            p.add_argument("--repeticoes", type=int, default=1)
    a = sub.add_parser("atributos", help="troca os rótulos de um features.jsonl pelos do juiz, sem recalcular embeddings")
    a.add_argument("--atributos", type=Path, required=True, help="features.jsonl do lote")
    a.add_argument("--rotulados", type=Path, required=True, help="labelled-silver.jsonl do juiz")
    a.add_argument("--saida", type=Path, required=True)
    c = sub.add_parser("comparar")
    c.add_argument("--pasta", type=Path, required=True)
    c.add_argument("--referencia", default=None, help="juiz que está sendo substituído; não pode ser escolhido")
    c.add_argument("--regra", choices=REGRAS, default="humana")
    args = ap.parse_args(argv)
    {"modelos": _cmd_modelos, "julgar": _cmd_julgar, "comparar": _cmd_comparar, "rotular": _cmd_rotular,
     "atributos": _cmd_atributos}[args.cmd](args)


if __name__ == "__main__":
    main()
