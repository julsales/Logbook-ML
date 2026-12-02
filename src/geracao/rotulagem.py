"""Rotulagem do lote gerado: planilhas cegas, concordância entre anotadores e dataset final.

Substitui os comandos label-export, label-agreement e label-merge do Logbook (Go). Os
formatos são os mesmos, então o app de rotulagem (tools/rotulagem) e o classify-features
do Logbook leem o que sai daqui: items.jsonl, sheet-<nome>.csv, pilot-<nome>.csv e o
labelled.jsonl com questaoValida.

Só biblioteca padrão. O sorteio usa o gerador do Python, então a ordem das linhas não é a
mesma que o Go dava para a mesma semente; o que importa é que cada anotador receba uma
ordem diferente e o piloto seja o mesmo para todos.
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import gerador

RAIZ = Path(__file__).resolve().parents[2]
PASTA = RAIZ / "data" / "labeling"

CRITERIOS = (
    "consistente_gabarito",  # não contradiz o gabarito da questão-base
    "mesmo_conteudo",  # cobre o mesmo conteúdo da questão-base
    "independente",  # dá para responder sem ver a questão-base
    "resposta_unica",  # só uma alternativa está correta, e é a marcada
)
# As mesmas perguntas que o juiz da IA responde (src/enem/juiz.py). 1 = sim (está bem), 0 = não. Opcionais na leitura:
# uma planilha antiga só com os quatro critérios continua valendo.
EXTRAS = (
    "concorda_com_comando",  # o comando é uma frase completa e todas as alternativas o completam
    "nao_copia_texto",  # as alternativas não copiam trechos do texto-base
    "mantem_a_area",  # ainda exige a habilidade da área (cálculo ou conceito em exatas; interpretar o texto nas demais)
)
QUALIDADE = "qualidade"  # 1 (descartar), 2 (com um ajuste), 3 (pronta); qualquer critério 0 vale nota 1
QUALIDADE_MINIMA = 2  # a regra completa só aprova nota 2 ou 3
CABECALHO = ["item_id", "questao_base", "gabarito", "pergunta_derivada", "alternativas_derivadas", "resposta_derivada",
             *CRITERIOS, *EXTRAS, QUALIDADE]
KAPPA_ALVO = 0.60
SIM = {"1", "sim", "s", "yes", "y", "true", "v"}
NAO = {"0", "nao", "não", "n", "no", "false", "f"}


class Incompleta(Exception):
    """A planilha ainda tem linhas sem rótulo; `rotulos` guarda as já preenchidas."""

    def __init__(self, rotulos, em_branco):
        super().__init__(f"a planilha tem {em_branco} linhas sem rótulo")
        self.rotulos, self.em_branco = rotulos, em_branco


def ler_jsonl(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def gravar_jsonl(caminho, registros):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        for r in registros:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def id_opaco(modelo, base_id, indice):
    """Id sem pista de qual modelo escreveu a questão (12 hex, como no Go)."""
    return hashlib.sha256(f"{modelo}\x00{base_id}\x00{indice}".encode()).hexdigest()[:12]


def montar_itens(geracoes, bases):
    """Expande as gerações de formato válido em itens rotuláveis."""
    por_id = {b["question"]["id"]: b["question"] for b in bases}
    itens = []
    for g in geracoes:
        if not g.get("formatValid"):
            continue
        base = por_id.get(g["baseId"])
        if base is None:
            raise ValueError(f"a geração cita a questão-base desconhecida {g['baseId']}")
        letra = base["answerKey"]
        correta = base["alternatives"][gerador.LETRAS.index(letra)]
        documento = gerador.documento(base)
        for i, par in enumerate(g.get("pairs") or []):
            item = {
                "itemId": id_opaco(g["model"], g["baseId"], i),
                "baseId": g["baseId"],
                "split": g["split"],
                "area": base["area"],
                "year": base["year"],
                "model": g["model"],
                "index": i,
                "base": documento,
                "key": f"{letra}) {correta}",
                "question": par["question"],
            }
            if par.get("alternatives"):
                item["alternatives"] = par["alternatives"]
            if par.get("key"):
                item["derivedKey"] = par["key"]
            item["answer"] = par["answer"]
            itens.append(item)
    return itens


def alternativas_em_linhas(alternativas):
    return "\n".join(f"{gerador.LETRAS[i]}) {a}" for i, a in enumerate(alternativas or []))


def resposta_marcada(item):
    if not item.get("derivedKey"):
        return item["answer"]
    return f"{item['derivedKey']}) {item['answer']}"


def sortear(itens, semente):
    ordem = list(itens)
    random.Random(semente).shuffle(ordem)
    return ordem


def amostra_piloto(itens, n, semente):
    """N itens sorteados só pela semente: o mesmo piloto para todo anotador."""
    return sortear(itens, semente)[: max(0, min(n, len(itens)))]


def gravar_planilha(caminho, itens, semente):
    """CSV cego: sem modelo, split nem área, linhas embaralhadas com a semente."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CABECALHO)
        for it in sortear(itens, semente):
            w.writerow([it["itemId"], it["base"], it["key"], it["question"],
                        alternativas_em_linhas(it.get("alternatives")), resposta_marcada(it),
                        *[""] * (len(CABECALHO) - 6)])


def exportar(base, derivado, saida, anotadores, piloto, semente):
    bases = ler_jsonl(base)
    itens = montar_itens(ler_jsonl(derivado), bases)
    saida = Path(saida)
    gravar_jsonl(saida / "items.jsonl", itens)
    nomes = [n.strip() for n in anotadores.split(",") if n.strip()]
    sorteados = amostra_piloto(itens, piloto, semente)
    for i, nome in enumerate(nomes):
        gravar_planilha(saida / f"sheet-{nome}.csv", itens, semente + i)
        if piloto > 0:
            gravar_planilha(saida / f"pilot-{nome}.csv", sorteados, semente + i)
    return itens, nomes


def interpretar_celula(celula):
    c = celula.strip().lower()
    if c in SIM:
        return True
    if c in NAO:
        return False
    raise ValueError(f"valor inválido {celula!r}")


class Rotulo(list):
    """Os quatro critérios de um item (lista de bool, como sempre) e, quando a planilha os traz, as três perguntas
    extras e a nota de qualidade. `completo` diz se a regra completa se aplica a esta linha."""

    extras = None  # {"concorda_com_comando": bool, "nao_copia_texto": bool, "mantem_a_area": bool} ou None
    qualidade = None  # 1, 2 ou 3, ou None

    @property
    def completo(self):
        return self.extras is not None and self.qualidade is not None


def interpretar_qualidade(celula):
    c = celula.strip()
    if c not in ("1", "2", "3"):
        raise ValueError(f"nota de qualidade inválida {celula!r} (use 1, 2 ou 3)")
    return int(c)


def ler_planilha(caminho):
    """Lê uma planilha preenchida: lista de (item_id, Rotulo). O Rotulo é a lista dos quatro critérios (bool).

    Aceita 1/0, sim/não, s/n, yes/no, true/false. As colunas concorda_com_comando, nao_copia_texto,
    mantem_a_area e qualidade são opcionais: quando a planilha as traz e a linha tem as quatro preenchidas, o
    Rotulo as guarda e vale a regra completa; sem elas (planilha antiga, mesmo com a qualidade, ou células em
    branco), vale só a dos quatro critérios. Uma linha com só parte delas é erro. Linhas sem os quatro critérios levantam Incompleta, com os
    rótulos já lidos.
    """
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        leitor = csv.reader(f)
        cab = [c.strip().lstrip("﻿") for c in next(leitor, [])]
        if not cab or cab[0] != "item_id":
            raise ValueError(f"{Path(caminho).name}: a primeira coluna deve ser item_id")
        faltam = [c for c in CRITERIOS if c not in cab]
        if faltam:
            raise ValueError(f"{Path(caminho).name}: faltam as colunas {', '.join(faltam)}")
        colunas = [cab.index(c) for c in CRITERIOS]
        presentes = [c for c in EXTRAS if c in cab]
        if presentes and len(presentes) != len(EXTRAS):
            raise ValueError(f"{Path(caminho).name}: tem só parte das colunas extras ({', '.join(presentes)}); "
                             f"use as três ({', '.join(EXTRAS)}) ou nenhuma")
        # Planilhas antigas já traziam a qualidade, mas sem as três perguntas extras: ela sozinha não liga a regra completa.
        opcionais = {c: cab.index(c) for c in (*EXTRAS, QUALIDADE) if c in cab} if presentes else {}
        rotulos, branco = [], 0
        for linha, row in enumerate(leitor, start=2):
            if not row:
                continue
            celula = lambda c: row[c].strip() if c < len(row) else ""
            celulas = [celula(c) for c in colunas]
            vazias = sum(1 for c in celulas if not c)
            if vazias == len(colunas):
                branco += 1
                continue
            if vazias:
                raise ValueError(f"{Path(caminho).name}: linha {linha}: o item {row[0].strip()} está com rótulo pela metade")
            try:
                rotulo = Rotulo(interpretar_celula(c) for c in celulas)
                dados = {c: celula(i) for c, i in opcionais.items()}
                preenchidos = [c for c, v in dados.items() if v]
                if preenchidos:
                    if len(preenchidos) != len(EXTRAS) + 1:
                        raise ValueError(f"o item {row[0].strip()} tem só parte das colunas extras ou da nota "
                                         f"({', '.join(preenchidos)}); responda todas ou nenhuma")
                    rotulo.extras = {c: interpretar_celula(dados[c]) for c in EXTRAS}
                    rotulo.qualidade = interpretar_qualidade(dados[QUALIDADE])
            except ValueError as erro:
                raise ValueError(f"{Path(caminho).name}: linha {linha}: {erro}") from None
            rotulos.append((row[0].strip(), rotulo))
    if branco:
        raise Incompleta(rotulos, branco)
    return rotulos


def valido_criterios(valores):
    """A regra dos quatro critérios: todos 1."""
    return all(valores)


def valido_completo(valores, extras, qualidade):
    """A regra completa, a mesma do juiz da IA: os quatro critérios, comando completo, habilidade da área,
    sem cópia do texto-base (nao_copia_texto = 1) e nota de qualidade 2 ou 3."""
    return bool(all(valores) and extras["concorda_com_comando"] and extras["mantem_a_area"]
                and extras["nao_copia_texto"] and qualidade >= QUALIDADE_MINIMA)


def valido(valores, completa=True):
    """Veredito de um Rotulo (ou de uma lista de quatro bool). Com as extras preenchidas usa a regra completa;
    sem elas, ou com completa=False, a dos quatro critérios."""
    if completa and getattr(valores, "completo", False):
        return valido_completo(valores, valores.extras, valores.qualidade)
    return valido_criterios(valores)


def regra_do(valores):
    return "completa" if getattr(valores, "completo", False) else "humana"


def nota_das_regras(nome, rotulos):
    """Aviso em português quando uma planilha tem linhas sem as colunas extras; '' quando tudo está completo."""
    so_criterios = sum(1 for _, v in rotulos if not getattr(v, "completo", False))
    if not so_criterios:
        return ""
    if so_criterios == len(rotulos):
        return (f"{nome}: sem as colunas concorda_com_comando, nao_copia_texto, mantem_a_area e qualidade preenchidas; "
                "vale só a regra dos quatro critérios (gere de novo a planilha para ter as colunas extras)")
    return (f"{nome}: {so_criterios} de {len(rotulos)} linhas sem as colunas extras preenchidas; "
            "nelas vale só a regra dos quatro critérios")


def kappa_cohen(a, b):
    """Kappa de Cohen entre dois juízes binários; None quando a concordância ao acaso é 1."""
    if len(a) != len(b):
        raise ValueError(f"tamanhos diferentes: {len(a)} e {len(b)}")
    if not a:
        raise ValueError("sem julgamentos pareados")
    n = len(a)
    concordam = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    esperado = pa * pb + (1 - pa) * (1 - pb)
    if esperado == 1:
        return None
    return (concordam - esperado) / (1 - esperado)


def kappa_ponderado(a, b, categorias=(1, 2, 3)):
    """Kappa de Cohen com pesos quadráticos para uma nota ordinal (a nota de qualidade, 1 a 3): errar por dois
    pontos pesa mais que errar por um. None quando a concordância ao acaso já é a máxima."""
    if len(a) != len(b):
        raise ValueError(f"tamanhos diferentes: {len(a)} e {len(b)}")
    if not a:
        raise ValueError("sem julgamentos pareados")
    k, n = len(categorias), len(a)
    indice = {c: i for i, c in enumerate(categorias)}
    observado = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observado[indice[x]][indice[y]] += 1 / n
    marg_a = [sum(linha) for linha in observado]
    marg_b = [sum(observado[i][j] for i in range(k)) for j in range(k)]
    peso = lambda i, j: ((i - j) / (k - 1)) ** 2 if k > 1 else 0.0
    obs = sum(peso(i, j) * observado[i][j] for i in range(k) for j in range(k))
    esp = sum(peso(i, j) * marg_a[i] * marg_b[j] for i in range(k) for j in range(k))
    if esp == 0:
        return None
    return 1 - obs / esp


def _kappa_ou_none(a, b):
    return kappa_cohen(a, b) if a else None


def comparar(a, b):
    """Concordância em questao_valida, em cada critério e, nos itens em que os dois responderam as colunas extras,
    em cada pergunta extra e na nota de qualidade. questao_valida usa a regra completa nos itens em que os dois a
    têm e a dos quatro critérios nos demais (`validityRule` diz qual valeu)."""
    por_id = dict(b)
    va, vb, criterios_a, criterios_b = [], [], [[] for _ in CRITERIOS], [[] for _ in CRITERIOS]
    extras_a, extras_b = {c: [] for c in EXTRAS}, {c: [] for c in EXTRAS}
    nota_a, nota_b = [], []
    divergencias = []
    for item_id, valores_a in a:
        valores_b = por_id.get(item_id)
        if valores_b is None:
            continue
        completa = getattr(valores_a, "completo", False) and getattr(valores_b, "completo", False)
        va.append(valido(valores_a, completa))
        vb.append(valido(valores_b, completa))
        if va[-1] != vb[-1]:
            divergencias.append(item_id)
        for i in range(len(CRITERIOS)):
            criterios_a[i].append(valores_a[i])
            criterios_b[i].append(valores_b[i])
        if completa:
            for c in EXTRAS:
                extras_a[c].append(valores_a.extras[c])
                extras_b[c].append(valores_b.extras[c])
            nota_a.append(valores_a.qualidade)
            nota_b.append(valores_b.qualidade)
    kappa = kappa_cohen(va, vb)
    n_completas = len(nota_a)
    regra = "completa" if n_completas == len(va) and va else "humana" if not n_completas else "mista"
    return {
        "paired": len(va),
        "kappa": kappa,
        "criteriaKappa": {nome: kappa_cohen(criterios_a[i], criterios_b[i]) for i, nome in enumerate(CRITERIOS)},
        "validityRule": regra,
        "extrasPaired": n_completas,
        "extrasKappa": {c: _kappa_ou_none(extras_a[c], extras_b[c]) for c in EXTRAS},
        "qualityKappaWeighted": kappa_ponderado(nota_a, nota_b) if nota_a else None,
        "qualityAgreement": sum(x == y for x, y in zip(nota_a, nota_b)) / n_completas if n_completas else None,
        "disagreements": sorted(divergencias),
        "meetsTarget": kappa is not None and kappa >= KAPPA_ALVO,
    }


def campos_do_juiz(la, lb, decisao=None):
    """Os campos de um item rotulado por duas pessoas, com os mesmos nomes das linhas do juiz da IA
    (judgeCriteria, judgeCommandAgrees, judgeKeepsArea, judgeCopiedText, judgeQuality), para o pipeline ler
    rótulo humano e rótulo do juiz do mesmo jeito. Onde as duas concordam em tudo vale a mais exigente (um critério
    só é 1 se as duas disseram 1; a nota é a menor). Se a validade divergiu e uma terceira decisão (adjudicação)
    resolveu, valem os campos de quem a decisão confirma, para o rótulo e os campos nunca se contradizerem.
    Sem as colunas extras nas duas, sai só judgeCriteria."""
    completa = getattr(la, "completo", False) and getattr(lb, "completo", False)
    if decisao is not None:
        fonte = la if valido(la, completa) == decisao else lb
        fontes = [fonte]
    else:
        fontes = [la, lb]
    saida = {"judgeCriteria": {c: all(f[i] for f in fontes) for i, c in enumerate(CRITERIOS)}}
    if completa:
        saida.update({
            "judgeCommandAgrees": all(f.extras["concorda_com_comando"] for f in fontes),
            "judgeKeepsArea": all(f.extras["mantem_a_area"] for f in fontes),
            "judgeCopiedText": any(not f.extras["nao_copia_texto"] for f in fontes),
            "judgeQuality": min(f.qualidade for f in fontes),
        })
    return saida


def juntar(itens, a, b, adjudicadas):
    """Dataset final: onde os dois concordam vale o rótulo; divergência precisa de adjudicação.

    Cada linha leva também `labelRule` (completa ou humana: a regra que valeu) e os campos do juiz da IA
    (campos_do_juiz), então o pipeline a lê como lê um lote julgado pela IA."""
    la, lb = dict(a), dict(b)
    saida, faltam, pendentes = [], [], []
    for item in itens:
        id_ = item["itemId"]
        if id_ not in la or id_ not in lb:
            faltam.append(id_)
            continue
        completa = getattr(la[id_], "completo", False) and getattr(lb[id_], "completo", False)
        va, vb = valido(la[id_], completa), valido(lb[id_], completa)
        registro = dict(item, questaoValida=va, adjudicated=False, synthetic=True)
        decisao = None
        if va != vb:
            if id_ not in adjudicadas:
                pendentes.append(id_)
                continue
            decisao = adjudicadas[id_]
            registro["questaoValida"], registro["adjudicated"] = decisao, True
        registro.update(campos_do_juiz(la[id_], lb[id_], decisao))
        registro["labelRule"] = "completa" if completa else "humana"
        saida.append(registro)
    if faltam:
        raise ValueError(f"{len(faltam)} itens sem rótulo dos dois anotadores (o primeiro: {faltam[0]})")
    if pendentes:
        raise Pendentes(pendentes)
    return saida


class Pendentes(ValueError):
    def __init__(self, ids):
        super().__init__(f"{len(ids)} divergências precisam de adjudicação (a primeira: {ids[0]})")
        self.ids = ids


def ler_adjudicacao(caminho):
    decisoes = {}
    if not caminho:
        return decisoes
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        for n, row in enumerate(csv.reader(f), start=1):
            if n == 1 or len(row) < 2 or not row[1].strip():
                continue
            try:
                decisoes[row[0].strip()] = interpretar_celula(row[1])
            except ValueError:
                raise ValueError(f"adjudicação, linha {n}: valor inválido {row[1]!r}") from None
    return decisoes


def gravar_divergencias(caminho, ids, decididas):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item_id", "questao_valida"])
        for id_ in sorted(ids):
            if id_ not in decididas:
                w.writerow([id_, ""])


def formatar_kappa(k):
    return "indefinido" if k is None else f"{k:.3f}"


def exportar_cmd(args):
    itens, nomes = exportar(args.base, args.derivado, args.saida, args.anotadores, args.piloto, args.semente)
    print(f"{len(itens)} itens e {len(nomes)} planilhas cegas gravados em {args.saida}")


def concordancia_cmd(args):
    lidas = [(n, _ler_permitindo_incompleta(n)) for n in (args.a, args.b)]
    for nome, rotulos in lidas:
        if nota := nota_das_regras(Path(nome).name, rotulos):
            print(f"aviso: {nota}", file=sys.stderr)
    r = comparar(lidas[0][1], lidas[1][1])
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return
    print(f"itens pareados: {r['paired']}")
    print(f"kappa questao_valida: {formatar_kappa(r['kappa'])} {'ok' if r['meetsTarget'] else 'abaixo'} (alvo >= {KAPPA_ALVO:.2f}; "
          f"regra {r['validityRule']})")
    for nome in CRITERIOS:
        print(f"  kappa {nome:<22} {formatar_kappa(r['criteriaKappa'][nome])}")
    if r["extrasPaired"]:
        print(f"perguntas extras e nota, em {r['extrasPaired']} itens que os dois responderam:")
        for nome in EXTRAS:
            print(f"  kappa {nome:<22} {formatar_kappa(r['extrasKappa'][nome])}")
        print(f"  kappa ponderado da {QUALIDADE:<12} {formatar_kappa(r['qualityKappaWeighted'])} "
              f"(concordância exata {r['qualityAgreement']:.0%})")
    else:
        print("sem perguntas extras nas duas planilhas: só os quatro critérios entraram")
    print(f"divergências: {len(r['disagreements'])}")


def _ler_permitindo_incompleta(caminho):
    try:
        return ler_planilha(caminho)
    except Incompleta as e:
        return e.rotulos


def juntar_cmd(args):
    itens = ler_jsonl(args.items)
    a, b = ler_planilha(args.a), ler_planilha(args.b)
    for nome, rotulos in ((args.a, a), (args.b, b)):
        if nota := nota_das_regras(Path(nome).name, rotulos):
            print(f"aviso: {nota}", file=sys.stderr)
    decisoes = ler_adjudicacao(args.adjudicacao)
    try:
        final = juntar(itens, a, b, decisoes)
    except Pendentes as e:
        gravar_divergencias(args.divergencias, e.ids, decisoes)
        print(f"divergências para adjudicar em {args.divergencias}")
        raise
    gravar_jsonl(args.saida, final)
    n_ok = sum(1 for r in final if r["questaoValida"])
    completas = sum(1 for r in final if r["labelRule"] == "completa")
    print(f"{len(final)} questões derivadas rotuladas ({n_ok} válidas, {len(final) - n_ok} inválidas) em {args.saida}; "
          f"regra completa em {completas}, só os quatro critérios em {len(final) - completas}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="comando", required=True)

    e = sub.add_parser("exportar", help="planilhas cegas, uma por anotador (e piloto com --piloto N)")
    e.add_argument("--base", default=str(RAIZ / "data" / "geracao" / "base-questions.jsonl"))
    e.add_argument("--derivado", default=str(RAIZ / "data" / "geracao" / "derived-selected.jsonl"))
    e.add_argument("--saida", default=str(PASTA))
    e.add_argument("--anotadores", default="a,b", help="nomes separados por vírgula, uma planilha cada")
    e.add_argument("--piloto", type=int, default=0, help="N itens sorteados, os mesmos para todos (0 = sem piloto)")
    e.add_argument("--semente", type=int, default=20261020)
    e.set_defaults(funcao=exportar_cmd)

    c = sub.add_parser("concordancia", help="kappa de Cohen entre duas planilhas preenchidas")
    c.add_argument("-a", required=True)
    c.add_argument("-b", required=True)
    c.add_argument("--json", action="store_true")
    c.set_defaults(funcao=concordancia_cmd)

    j = sub.add_parser("juntar", help="dataset final questao_valida, com adjudicação das divergências")
    j.add_argument("--items", default=str(PASTA / "items.jsonl"))
    j.add_argument("-a", required=True)
    j.add_argument("-b", required=True)
    j.add_argument("--adjudicacao", default="", help="CSV item_id,questao_valida das divergências")
    j.add_argument("--divergencias", default=str(PASTA / "disagreements.csv"))
    j.add_argument("--saida", default=str(RAIZ / "data" / "labelled.jsonl"))
    j.set_defaults(funcao=juntar_cmd)

    args = p.parse_args(argv)
    try:
        args.funcao(args)
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
