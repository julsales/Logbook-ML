"""Inferência em lote pela API: lê arquivos novos de uma caixa de entrada e grava os resultados.

Usado pela DAG inferencia_enem. Cada linha de entrada é {"itemId": "...", "features": [8 números]} (e, se o modelo usa os atributos lexicais,
"item" e "base" com o texto do item e da questão-base, de onde a API os calcula),
o que o `classify-features` do Logbook escreve. O arquivo processado vai para `processados/`,
para não ser lido duas vezes. Só biblioteca padrão (a DAG roda no Airflow, que não precisa do scikit-learn aqui).
"""

import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path


def postar_http(api, caminho, corpo, timeout=30):
    pedido = urllib.request.Request(api.rstrip("/") + caminho, data=json.dumps(corpo).encode(),
                                    headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=timeout) as r:
        return json.load(r)


def processar(caixa, saida, api, postar=postar_http):
    """Devolve {arquivo: (inferências, erros)}. Falha de uma linha não derruba as outras."""
    caixa, saida = Path(caixa), Path(saida)
    feitos = caixa / "processados"
    saida.mkdir(parents=True, exist_ok=True)
    feitos.mkdir(parents=True, exist_ok=True)
    resumo = {}
    for arquivo in sorted(caixa.glob("*.jsonl")):
        linhas, erros = [], 0
        for n, texto in enumerate(arquivo.read_text(encoding="utf-8").splitlines(), 1):
            if not texto.strip():
                continue
            try:
                item = json.loads(texto)
                corpo = {"itemId": item.get("itemId"), "features": item["features"]}
                corpo.update({k: item[k] for k in ("item", "base") if item.get(k) is not None})
                resp = postar(api, "/predict", corpo)
                linhas.append(resp)
            except (OSError, ValueError, KeyError, urllib.error.URLError) as erro:
                erros += 1
                linhas.append({"line": n, "error": str(erro)})
        (saida / arquivo.name).write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in linhas),
                                          encoding="utf-8")
        shutil.move(str(arquivo), str(feitos / arquivo.name))
        resumo[arquivo.name] = (len(linhas) - erros, erros)
    return resumo
