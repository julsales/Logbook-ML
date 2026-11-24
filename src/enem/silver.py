#!/usr/bin/env python3
"""Rótulos silver: os vereditos do verificador (DeepSeek) como rótulo provisório.

Serve só para TESTAR o pipeline (atributos, treino, MLflow, exportação) enquanto
os rótulos humanos (duas pessoas, às cegas) não chegam. Um modelo treinado com
silver aprende a imitar o verificador, não o julgamento das pessoas: nunca é
resultado do projeto e nunca se mistura com rótulos humanos.

Junta, por (baseId, index), a geração (geracao-*.jsonl: texto da questão e das
alternativas) com o veredito (verificacao-*.jsonl: `passes`) e escreve um
`labelled-silver.jsonl` no formato que `logbook-ml classify-features -labelled`
lê, com `labelSource: "silver"` em cada linha.

Uso:
  python3 src/enem/silver.py --geracao G.jsonl --verificacao V.jsonl \
      --base base-questions.jsonl --saida data/silver/lote-14b

Depois, no Logbook:
  go run ./cmd/logbook-ml classify-features -labelled data/silver/lote-14b/labelled-silver.jsonl \
      -base data/silver/lote-14b/base-questions.jsonl -out data/silver/lote-14b/features.jsonl
e aqui:
  python3 src/enem/treino.py --label-source silver --features data/silver/lote-14b/features.jsonl \
      --modelo data/silver/lote-14b/validity-model.json --relatorio data/silver/lote-14b/validity-report.json \
      --avaliacao data/silver/lote-14b/enem-eval.json
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

LETRAS = "ABCDE"


def ler_jsonl(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def id_do_item(base_id, modelo, indice):
    """Id opaco e estável, como os ids das planilhas de rotulagem."""
    return hashlib.sha1(f"silver|{modelo}|{base_id}|{indice}".encode()).hexdigest()[:12]


def montar(geracoes, verificacoes, bases):
    """Devolve as linhas de labelled-silver. Falha se geração e veredito não casarem."""
    base_por_id = {b["question"]["id"]: b for b in bases}
    veredito = {(v["baseId"], v["index"]): v for v in verificacoes}
    linhas = []
    for g in geracoes:
        base = base_por_id.get(g["baseId"])
        if base is None:
            raise ValueError(f"base desconhecida: {g['baseId']}")
        for indice, item in enumerate(g["items"]):
            v = veredito.get((g["baseId"], indice))
            if v is None:
                raise ValueError(f"sem veredito para {g['baseId']} #{indice}")
            if v["key"] != item["key"]:
                raise ValueError(f"veredito e geração discordam do gabarito em {g['baseId']} #{indice}")
            letra = item["key"]
            if letra not in LETRAS or LETRAS.index(letra) >= len(item["alternatives"]):
                raise ValueError(f"gabarito inválido em {g['baseId']} #{indice}: {letra!r}")
            q = base["question"]
            linhas.append({
                "itemId": id_do_item(g["baseId"], g["model"], indice),
                "baseId": g["baseId"], "split": base["split"], "area": q["area"], "year": q["year"],
                "model": g["model"], "index": indice, "key": q["answerKey"],
                "question": item["question"], "alternatives": item["alternatives"],
                "derivedKey": letra, "answer": item["alternatives"][LETRAS.index(letra)],
                "questaoValida": bool(v["passes"]), "adjudicated": False, "synthetic": True,
                "labelSource": "silver", "verifier": v["verifier"],
            })
    return linhas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--geracao", type=Path, required=True)
    ap.add_argument("--verificacao", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True, help="base-questions.jsonl do lote")
    ap.add_argument("--saida", type=Path, required=True, help="pasta de saída (fica fora dos rótulos humanos)")
    args = ap.parse_args(argv)

    linhas = montar(ler_jsonl(args.geracao), ler_jsonl(args.verificacao), ler_jsonl(args.base))
    args.saida.mkdir(parents=True, exist_ok=True)
    destino = args.saida / "labelled-silver.jsonl"
    with open(destino, "w", encoding="utf-8") as f:
        for linha in linhas:
            f.write(json.dumps(linha, ensure_ascii=False) + "\n")
    shutil.copyfile(args.base, args.saida / "base-questions.jsonl")
    validas = sum(1 for linha in linhas if linha["questaoValida"])
    print(f"{len(linhas)} itens silver ({validas} válidos, {len(linhas) - validas} inválidos) em {destino}")
    print("aviso: rótulos silver só testam o pipeline; não são resultado do projeto", file=sys.stderr)


if __name__ == "__main__":
    main()
