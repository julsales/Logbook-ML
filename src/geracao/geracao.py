#!/usr/bin/env python3
"""Geração em lote das questões irmãs do dataset de treino (RF02), sem o Logbook.

  python3 src/geracao/geracao.py amostra     # sorteia as questões-base (dev e teste)
  python3 src/geracao/geracao.py gerar       # gera 3 itens A-E por questão-base
  python3 src/geracao/geracao.py verificar   # rejulga os itens com o verificador externo
  python3 src/geracao/geracao.py planb       # notas do plano B da demonstração (LOG-24)
  python3 src/geracao/geracao.py relatorio   # contagens por área e motivo de descarte

Gera com qwen/qwen3-14b e verifica com deepseek/deepseek-v4.1-flash-1017, os dois pela
OpenRouter. A chave vem de OPENROUTER_API_KEY (ou OPENROUTER_KEY) no ambiente ou em .env.
Cada passo é retomável: o que já está no arquivo de saída é pulado.
Só biblioteca padrão. Uso e formatos: docs/README.md, seção "Geração do dataset".
"""

import argparse
import collections
import concurrent.futures
import json
import math
import pathlib
import sys
import threading

import amostra
import gerador
import openrouter
import planb
import verificador

RAIZ = pathlib.Path(__file__).resolve().parents[2]
PASTA = RAIZ / "data" / "geracao"
MODELO_GERADOR = "qwen/qwen3-14b"
MODELO_VERIFICADOR = "deepseek/deepseek-v4.1-flash-1017"
ANOS_DEV = "2009,2010,2011,2012,2013,2014,2015,2016,2017,2022,2023,2025"


def ler_jsonl(caminho):
    caminho = pathlib.Path(caminho)
    if not caminho.exists():
        return []
    return [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]


def aparar_cauda(caminho):
    """Descarta uma última linha incompleta (execução interrompida) para poder anexar."""
    caminho = pathlib.Path(caminho)
    if not caminho.exists():
        return
    dados = caminho.read_bytes()
    if dados and not dados.endswith(b"\n"):
        caminho.write_bytes(dados[:dados.rfind(b"\n") + 1])


def chave(g):
    return (g["model"], g["baseId"])


def anos(texto):
    return [int(x) for x in texto.split(",") if x.strip()]


def amostra_cmd(a):
    divisoes = amostra.montar_divisoes(
        amostra.ler_questoes(a.enem), anos(a.dev_anos), anos(a.teste_anos), a.dev, a.teste, a.semente,
        amostra.interpretar_cotas(a.dev_por_area), amostra.interpretar_cotas(a.teste_por_area))
    pathlib.Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
    with open(a.saida, "w", encoding="utf-8") as f:
        for d in divisoes:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    contagem = collections.Counter((d["split"], d["question"]["area"]) for d in divisoes)
    for (divisao, area), n in sorted(contagem.items()):
        print(f"{divisao:<5}{area:<12}{n}")
    print(f"gravadas {len(divisoes)} questões-base em {a.saida}")


def executar_em_paralelo(tarefas, funcao, trabalhadores):
    """Roda funcao(tarefa) em threads; Ctrl+C para de enfileirar e deixa o arquivo consistente."""
    with concurrent.futures.ThreadPoolExecutor(max(1, trabalhadores)) as pool:
        futuros = [pool.submit(funcao, t) for t in tarefas]
        try:
            for f in concurrent.futures.as_completed(futuros):
                f.result()
        except KeyboardInterrupt:
            for f in futuros:
                f.cancel()
            print("interrompido; o que já foi gravado fica no arquivo", file=sys.stderr)
            raise


def gerar_cmd(a):
    chave_api = "" if openrouter.local(a.url) else openrouter.ler_chave(a.env)
    rotulo = a.rotulo or a.modelo
    bases = ler_jsonl(a.base)
    aparar_cauda(a.saida)
    feitos = {chave(g) for g in ler_jsonl(a.saida)}
    tarefas = [b for b in bases if (rotulo, b["question"]["id"]) not in feitos]
    if a.limite:
        tarefas = tarefas[:a.limite]
    embedder = gerador.Embedder() if a.similaridade > 0 else None
    ger = gerador.Gerador(openrouter.OpenRouter(a.modelo, chave_api, url=a.url), embedder, a.similaridade)
    trava = threading.Lock()
    pathlib.Path(a.saida).parent.mkdir(parents=True, exist_ok=True)

    with open(a.saida, "a", encoding="utf-8") as saida:
        def uma(base):
            g = ger.gerar(base["question"], base["split"], rotulo)
            with trava:
                saida.write(json.dumps(g, ensure_ascii=False) + "\n")
                saida.flush()
                print(f"{rotulo} {g['baseId']} kept={len(g['pairs'])} rejected={len(g['rejected'])} "
                      f"format={g['formatValid']} {g['seconds']:.1f}s", flush=True)
        executar_em_paralelo(tarefas, uma, a.workers)
    print(f"geradas {len(tarefas)} novas gerações em {a.saida}")


def verificar_cmd(a):
    chave_api = openrouter.ler_chave(a.env)
    geracoes = ler_jsonl(a.entrada)
    aparar_cauda(a.saida)
    feitos = {chave(g) for g in ler_jsonl(a.saida)}
    tarefas = [g for g in geracoes if chave(g) not in feitos]
    if a.limite:
        tarefas = tarefas[:a.limite]
    completador = openrouter.OpenRouter(a.modelo, chave_api)
    trava = threading.Lock()
    pathlib.Path(a.saida).parent.mkdir(parents=True, exist_ok=True)

    with open(a.saida, "a", encoding="utf-8") as saida:
        def uma(geracao):
            v = verificador.verificar_geracao(completador, a.modelo, geracao)
            with trava:
                saida.write(json.dumps(v, ensure_ascii=False) + "\n")
                saida.flush()
                print(f"{v['model']} {v['baseId']} kept={len(v['pairs'])} rejected={len(v['rejected'])}", flush=True)
        executar_em_paralelo(tarefas, uma, a.workers)
    print(f"verificadas {len(tarefas)} gerações em {a.saida}")


def planb_cmd(a):
    nomes = planb.escrever_pacote(ler_jsonl(a.base), ler_jsonl(a.entrada), a.modelo, a.n, a.semente, a.saida,
                                  a.min_pares)
    print(f"gravadas {len(nomes)} notas do plano B em {a.saida}")


def selecionar_cmd(a):
    geracoes = ler_jsonl(a.entrada)
    escolhidas = amostra.selecionar_itens(geracoes, a.por_area, a.semente)
    pathlib.Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
    with open(a.saida, "w", encoding="utf-8") as f:
        for g in escolhidas:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    contagem = collections.Counter()
    for g in escolhidas:
        contagem[g["area"]] += len(g["pairs"])
    for area, n in sorted(contagem.items()):
        print(f"{area:<12}{n}")
    print(f"{sum(contagem.values())} itens em {len(escolhidas)} gerações, gravados em {a.saida}")


def relatorio_cmd(a):
    geracoes = ler_jsonl(a.entrada)
    por_area = collections.defaultdict(lambda: [0, 0, 0])
    motivos = collections.Counter()
    for g in geracoes:
        linha = por_area[g["area"]]
        linha[0] += len(g["pairs"])
        linha[1] += len(g["rejected"])
        linha[2] += 0 if g["formatValid"] else 1
        motivos.update(r["reason"] for r in g["rejected"])
    print(f"{len(geracoes)} gerações")
    print(f"{'área':<12}{'aprovados':>10}{'descartados':>13}{'formato inválido':>18}")
    for area, (ok, no, formato) in sorted(por_area.items()):
        print(f"{area:<12}{ok:>10}{no:>13}{formato:>18}")
    for motivo, n in motivos.most_common():
        print(f"  {n:>4}  {motivo}")
    print()
    print(f"{'modelo':<28}{'split':<6}{'n':>5}{'formato(>=95%)':>16}{'diversidade(>=90%)':>20}{'mediana s':>11}{'p90 s':>8}")
    for (modelo, split), linhas in sorted(tabela_por_modelo(geracoes).items()):
        print(f"{modelo:<28}{split:<6}{linhas['n']:>5}{linhas['formato']:>15.1f}%{linhas['diversidade']:>19.1f}%{linhas['mediana']:>11.1f}{linhas['p90']:>8.1f}")


def percentil(valores, p):
    """Posto mais próximo, como o relatório do Go."""
    if not valores:
        return 0.0
    ordenado = sorted(valores)
    return ordenado[max(0, min(math.ceil(p * len(ordenado)) - 1, len(ordenado) - 1))]


def tabela_por_modelo(geracoes):
    """Formato, diversidade e latência por modelo e split (o derive-report do Logbook).

    A diversidade só conta as gerações de formato válido, que são as que têm trio para comparar.
    """
    grupos = collections.defaultdict(list)
    for g in geracoes:
        grupos[(g["model"], g["split"])].append(g)
    saida = {}
    for chave, itens in grupos.items():
        validas = [g for g in itens if g["formatValid"]]
        segundos = [g.get("seconds", 0.0) for g in itens]
        saida[chave] = {
            "n": len(itens),
            "formato": 100 * len(validas) / len(itens),
            "diversidade": 100 * sum(1 for g in validas if g.get("diverse")) / len(validas) if validas else 0.0,
            "mediana": percentil(segundos, 0.5),
            "p90": percentil(segundos, 0.9),
        }
    return saida


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="comando", required=True)

    s = sub.add_parser("amostra", help="sorteia as questões-base de dev e teste")
    s.add_argument("--enem", default=str(RAIZ / "data" / "enem"), help="pasta com <edição>.jsonl")
    s.add_argument("--saida", default=str(PASTA / "base-questions.jsonl"))
    s.add_argument("--dev-anos", default=ANOS_DEV)
    s.add_argument("--teste-anos", default="2024")
    s.add_argument("--dev", type=int, default=100)
    s.add_argument("--teste", type=int, default=48)
    s.add_argument("--semente", type=int, default=20261020)
    s.add_argument("--dev-por-area", default="", help="cotas de dev por área, ex.: humanas=80,linguagens=80,natureza=40,matematica=34 (vale no lugar de --dev)")
    s.add_argument("--teste-por-area", default="", help="cotas de teste por área (vale no lugar de --teste)")
    s.set_defaults(funcao=amostra_cmd)

    g = sub.add_parser("gerar", help="gera 3 itens A-E por questão-base")
    g.add_argument("--base", default=str(PASTA / "base-questions.jsonl"))
    g.add_argument("--saida", default=str(PASTA / "derived.jsonl"), help="JSONL anexado; o que já existe é pulado")
    g.add_argument("--modelo", default=MODELO_GERADOR, help="id do modelo na OpenRouter")
    g.add_argument("--url", default=openrouter.URL,
                   help="endpoint de chat compativel com a OpenAI; um Ollama local (http://127.0.0.1:11434/v1/chat/completions) dispensa a chave")
    g.add_argument("--rotulo", default="", help="nome do modelo gravado na saída (padrão: o id)")
    g.add_argument("--limite", type=int, default=0, help="para após N gerações novas (0 = todas)")
    g.add_argument("--workers", type=int, default=2)
    g.add_argument("--similaridade", type=float, default=0.93,
                   help="descarta item cujo distrator chega a este cosseno do gabarito (nomic-embed-text no Ollama local; 0 = desligado; sem Ollama a checagem é pulada)")
    g.add_argument("--env", default=None, help="arquivo com a chave (padrão: .env na raiz)")
    g.set_defaults(funcao=gerar_cmd)

    v = sub.add_parser("verificar", help="rejulga os itens com o verificador externo")
    v.add_argument("--entrada", default=str(PASTA / "derived.jsonl"))
    v.add_argument("--saida", default=str(PASTA / "derived-verified.jsonl"))
    v.add_argument("--modelo", default=MODELO_VERIFICADOR)
    v.add_argument("--limite", type=int, default=0)
    v.add_argument("--workers", type=int, default=2)
    v.add_argument("--env", default=None)
    v.set_defaults(funcao=verificar_cmd)

    b = sub.add_parser("planb", help="escreve as notas do plano B da demonstracao")
    b.add_argument("--base", default=str(PASTA / "base-questions.jsonl"))
    b.add_argument("--entrada", default=str(PASTA / "derived-planb.jsonl"), help="geracoes que alimentam o pacote")
    b.add_argument("--modelo", default=planb.MODELO_PLANO_B, help="nome do modelo gravado nas geracoes")
    b.add_argument("--n", type=int, default=20)
    b.add_argument("--semente", type=int, default=20261020)
    b.add_argument("--min-pares", type=int, default=3, help="pares aprovados exigidos por questao-base")
    b.add_argument("--saida", default=str(RAIZ / "data" / "plan-b"))
    b.set_defaults(funcao=planb_cmd)

    c = sub.add_parser("selecionar", help="fica com até N itens aprovados por área, para a rotulagem")
    c.add_argument("--entrada", default=str(PASTA / "derived-verified.jsonl"))
    c.add_argument("--saida", default=str(PASTA / "derived-selected.jsonl"))
    c.add_argument("--por-area", type=int, default=100)
    c.add_argument("--semente", type=int, default=20261020)
    c.set_defaults(funcao=selecionar_cmd)

    r = sub.add_parser("relatorio", help="contagens por área e motivo de descarte")
    r.add_argument("--entrada", default=str(PASTA / "derived-verified.jsonl"))
    r.set_defaults(funcao=relatorio_cmd)

    args = p.parse_args(argv)
    try:
        args.funcao(args)
    except (openrouter.SemChave, ValueError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
