"""Rótulos finais do lote-py e o lote humano que o pipeline lê (ADR 0024).

Junta, para os 366 itens do lote-py:
  - os 60 do piloto com os rótulos da pessoa A (`pilot-a.csv`, intactos);
  - os 306 de `pre-rotulos.csv` com o pré-rótulo aceito pela Julia em bloco, depois das correções da revisão
    (`correcoes-revisao.json`: itens fora do escopo do ENEM viram qualidade 1, e os corrigidos trocam critérios e nota).
Grava `rotulos-finais.csv` (uma linha por item, com a coluna `origem`) e a pasta de um lote para o pipeline
(`labelled.jsonl` com labelSource human e os campos da regra completa, `base-questions.jsonl` e o `features.jsonl`
com os atributos de embedding já calculados no lote python-filtrado). Itens sem atributos guardados ficam fora do
lote do pipeline (precisariam do Ollama) e são listados.

Uso:
  python3 src/geracao/rotulos_finais.py
  INPUT_DIR=data/input-humano python3 src/pipeline/run.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
PASTA = RAIZ / "data" / "labeling" / "lote-py"
CRITERIOS = ("consistente_gabarito", "mesmo_conteudo", "independente", "resposta_unica")
EXTRAS = ("concorda_com_comando", "nao_copia_texto", "mantem_a_area")
COLUNAS = ("item_id", *CRITERIOS, *EXTRAS, "qualidade", "origem")


def _ler_csv(caminho):
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _ler_jsonl(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def rotulos_finais(piloto, pre, correcoes):
    """Lista de dicts na ordem de COLUNAS: piloto primeiro, depois os pré-rótulos com as correções."""
    saida = []
    def corrigir(linha):
        c = correcoes.get("corrigidos", {}).get(linha["item_id"])
        if c:
            linha.update({k: str(v) for k, v in c.get("criterios", {}).items()})
            if c.get("qualidade") is not None:
                linha["qualidade"] = str(c["qualidade"])
            linha["origem"] = "corrigido na revisao"

    for r in piloto:
        linha = {"item_id": r["item_id"], **{c: r[c] for c in (*CRITERIOS, *EXTRAS, "qualidade")}, "origem": "piloto A"}
        corrigir(linha)  # a revisão pela régua do Inep também corrige itens do piloto
        if linha["origem"] != "piloto A" and any(linha[c] == "0" for c in CRITERIOS):
            linha["qualidade"] = "1"
        saida.append(linha)
    vistos = {r["item_id"] for r in saida}
    for r in pre:
        i = r["item_id"]
        if i in vistos:
            raise ValueError(f"item {i} está no piloto e nos pré-rótulos")
        linha = {"item_id": i, **{c: r["pre_" + c] for c in (*CRITERIOS, *EXTRAS, "qualidade")}, "origem": "pre-rotulo aceito"}
        corrigir(linha)
        if i in correcoes.get("escopo", {}):
            if correcoes["escopo"][i]:
                linha[correcoes["escopo"][i]] = "0"
            linha["qualidade"], linha["origem"] = "1", "fora do escopo do ENEM"
        if any(linha[c] == "0" for c in CRITERIOS):
            linha["qualidade"] = "1"  # um critério 0 força a nota 1, como no app de rotulagem
        saida.append(linha)
    desconhecidos = (set(correcoes.get("escopo", {})) - {r["item_id"] for r in pre}) \
        | (set(correcoes.get("corrigidos", {})) - {r["item_id"] for r in (*pre, *piloto)})
    if desconhecidos:
        raise ValueError(f"correções para itens fora dos pré-rótulos: {', '.join(sorted(desconhecidos))}")
    for linha in saida:
        if any(linha[c] not in ("0", "1") for c in (*CRITERIOS, *EXTRAS)) or linha["qualidade"] not in ("1", "2", "3"):
            raise ValueError(f"item {linha['item_id']} com rótulo incompleto")
    return saida


def linha_do_pipeline(item, rotulo):
    """A linha de labelled.jsonl: o item com os campos da regra completa (os mesmos nomes que o juiz usa)."""
    um = lambda c: rotulo[c] == "1"
    criterios = {c: um(c) for c in CRITERIOS}
    qualidade = int(rotulo["qualidade"])
    valida = all(criterios.values()) and um("concorda_com_comando") and um("mantem_a_area") and um("nao_copia_texto") \
        and qualidade >= 2
    return dict(item, questaoValida=valida, labelSource="human", labelRule="completa", labelOrigin=rotulo["origem"],
                judgeCriteria=criterios, judgeCommandAgrees=um("concorda_com_comando"), judgeKeepsArea=um("mantem_a_area"),
                judgeCopiedText=not um("nao_copia_texto"), judgeQuality=qualidade)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pasta", type=Path, default=PASTA)
    ap.add_argument("--atributos", type=Path, default=RAIZ / "data" / "input" / "python-filtrado",
                    help="lote com base-questions.jsonl e features.jsonl já calculados para estes itens")
    ap.add_argument("--saida-lote", type=Path, default=RAIZ / "data" / "input-humano" / "lote-py")
    a = ap.parse_args(argv)
    correcoes = json.loads((a.pasta / "correcoes-revisao.json").read_text(encoding="utf-8"))
    finais = rotulos_finais(_ler_csv(a.pasta / "pilot-a.csv"), _ler_csv(a.pasta / "pre-rotulos.csv"), correcoes)
    with open(a.pasta / "rotulos-finais.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS, lineterminator="\n")
        w.writeheader()
        w.writerows(finais)
    por_id = {r["item_id"]: r for r in finais}
    itens = _ler_jsonl(a.pasta / "items.jsonl")
    if {i["itemId"] for i in itens} != set(por_id):
        raise SystemExit("items.jsonl e os rótulos finais não têm os mesmos itens")
    cache = {l["itemId"]: l for l in _ler_jsonl(a.atributos / "features.jsonl")}
    linhas = [linha_do_pipeline(i, por_id[i["itemId"]]) for i in itens if i["itemId"] in cache]
    fora = sorted(i["itemId"] for i in itens if i["itemId"] not in cache)
    bases_usadas = {l["baseId"] for l in linhas}
    a.saida_lote.mkdir(parents=True, exist_ok=True)
    escrever = lambda nome, regs: (a.saida_lote / nome).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in regs), encoding="utf-8", newline="\n")
    escrever("labelled.jsonl", linhas)
    escrever("base-questions.jsonl", [b for b in _ler_jsonl(a.atributos / "base-questions.jsonl")
                                      if b["question"]["id"] in bases_usadas])
    escrever("features.jsonl", [cache[l["itemId"]] for l in linhas])
    validas = sum(1 for r in linhas if r["questaoValida"])
    print(f"{len(finais)} rótulos finais em {a.pasta / 'rotulos-finais.csv'}; lote {a.saida_lote}: {len(linhas)} itens "
          f"({validas} válidos, {len(linhas) - validas} inválidos)"
          + (f"; fora do lote, sem atributos guardados: {', '.join(fora)}" if fora else ""))


if __name__ == "__main__":
    sys.exit(main())
