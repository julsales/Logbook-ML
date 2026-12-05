"""Atributos lexicais do item derivado, sem LLM e sem usar nenhum sinal do juiz.

Complementam os 8 atributos de embedding do `classify-features` (Logbook): olham a forma do
comando, o comprimento e a sobreposição das alternativas, e o quanto a resposta se apoia no
texto-base. Tudo sai só do texto do item e da questão-base, então vale para qualquer rótulo
(humano ou silver) sem vazar o veredito.

Uso:
  python3 src/enem/atributos_lexicais.py --lote data/input/go-sem-filtro --lote data/input/python-filtrado \
      --saida data/silver/lote-14b-py-juiz/features.jsonl --nomes data/silver/lote-14b-py-juiz/feature-names.txt
Acrescenta os atributos ao vetor `features` de cada linha (depois dos 8 do classify-features).
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geracao"))
import texto  # noqa: E402

LETRAS = "ABCDE"
NEGACOES = {"nao", "exceto", "incorreta", "incorreto", "falsa", "falso", "inadequada", "inadequado"}
ABSOLUTOS = {"sempre", "nunca", "somente", "apenas", "todos", "todas", "nenhum", "nenhuma", "unico", "unica", "exclusivamente"}
REFERENCIAS = {"figura", "grafico", "tabela", "imagem", "charge", "mapa", "tirinha", "quadro"}
AREAS = ("matematica", "natureza", "humanas")  # linguagens é a referência

NOMES = (
    "cmd_log_palavras", "cmd_termina_pergunta", "cmd_termina_dois_pontos", "cmd_termina_reticencias",
    "cmd_pendente", "cmd_tem_negacao", "cmd_cita_imagem", "cmd_igual_ao_da_base",
    "resp_log_palavras", "resp_mais_longa", "resp_razao_comprimento", "alt_cv_comprimento",
    "resp_jaccard_comando", "alt_max_jaccard_comando", "resp_apoio_no_texto", "alt_apoio_no_texto",
    "resp_apoio_diferenca", "resp_max_jaccard_distrator", "alt_media_jaccard_pares", "alt_duplicadas",
    "resp_jaccard_resposta_base", "resp_maior_trecho_do_texto", "alt_termina_ponto", "alt_inicia_maiuscula",
    "alt_numericas", "resp_tem_absoluto", "alt_absolutos_distratores", "alt_todas_nenhuma",
    "item_copia_texto", "texto_log_palavras", "posicao_gabarito", "area_matematica", "area_natureza", "area_humanas",
)


def _jacc(a, b):
    return texto.jaccard(set(a), set(b))


def _maior_trecho(resposta, base):
    """Maior sequência de palavras da resposta que aparece seguida no texto-base, em fração da resposta."""
    if not resposta or not base:
        return 0.0
    posicoes = {}
    for i, p in enumerate(base):
        posicoes.setdefault(p, []).append(i)
    melhor = 0
    for i in range(len(resposta)):
        for j in posicoes.get(resposta[i], ()):
            k = 0
            while i + k < len(resposta) and j + k < len(base) and resposta[i + k] == base[j + k]:
                k += 1
            melhor = max(melhor, k)
    return melhor / len(resposta)


def _media(xs):
    return sum(xs) / len(xs) if xs else 0.0


def atributos(item, base):
    """Vetor na ordem de NOMES. `base` é a `question` da questão-base (stem, alternatives, answerKey)."""
    comando = item["question"].strip()
    alts = [texto.ROTULO_ALTERNATIVA.sub("", a).strip() for a in item["alternatives"]]
    gab = LETRAS.index(item["derivedKey"])
    palavras_alts = [texto.palavras(a) for a in alts]
    resposta, distratores = palavras_alts[gab], [w for i, w in enumerate(palavras_alts) if i != gab]
    cmd_w = texto.palavras(comando)
    cmd_set = set(cmd_w)
    stem = base["stem"]
    stem_w = texto.palavras(stem)
    stem_set = set(stem_w)
    _, cmd_base = texto.separar_enunciado(stem)
    cmd_base_w = texto.palavras(cmd_base)
    comprimentos = [len(w) for w in palavras_alts]
    media = _media(comprimentos) or 1.0
    ds = [len(w) for w in distratores]
    apoio = lambda w: (sum(x in stem_set for x in w) / len(w)) if w else 0.0
    resp_apoio, dist_apoio = apoio(resposta), _media([apoio(w) for w in distratores])
    pares = [_jacc(palavras_alts[i], palavras_alts[j]) for i in range(5) for j in range(i + 1, 5)]
    chave_base = ""
    try:
        chave_base = base["alternatives"][LETRAS.index(base["answerKey"])]
    except (KeyError, ValueError, IndexError):
        pass
    ultimo = comando[-1:] if comando else ""
    return [
        math.log1p(len(cmd_w)), float(ultimo == "?"), float(ultimo == ":"), float(comando.endswith("...") or comando.endswith("…")),
        float(texto.comando_pendente(comando)), float(bool(cmd_set & NEGACOES)), float(bool(cmd_set & REFERENCIAS) and not (stem_set & REFERENCIAS)),
        float(bool(cmd_base_w) and _jacc(cmd_w, cmd_base_w) >= 0.8),
        math.log1p(len(resposta)), float(len(resposta) >= max(comprimentos)), len(resposta) / (_media(ds) or 1.0),
        (math.sqrt(_media([(c - media) ** 2 for c in comprimentos])) / media),
        _jacc(resposta, cmd_w), max(_jacc(w, cmd_w) for w in distratores), resp_apoio, dist_apoio,
        resp_apoio - dist_apoio, max(_jacc(resposta, w) for w in distratores), _media(pares),
        float(len({texto.chave(a) for a in alts}) < 5),
        _jacc(resposta, texto.palavras(chave_base)), _maior_trecho(resposta, stem_w),
        _media([float(a.rstrip().endswith(".")) for a in alts]), _media([float(a[:1].isupper()) for a in alts]),
        _media([float(bool(texto.ALTERNATIVA_NUMERICA.match(a))) for a in alts]),
        float(bool(set(resposta) & ABSOLUTOS)), _media([float(bool(set(w) & ABSOLUTOS)) for w in distratores]),
        float(any(re.search(r"\b(todas|nenhuma) as (alternativas|anteriores)\b", texto.dobrar(a)) for a in alts)),
        float(texto.copiada_do_texto(stem, alts)), math.log1p(len(stem_w)), gab / 4,
        *[float(item["area"] == a) for a in AREAS],
    ]


def atributos_do_app(item, base):
    """O que o app calcula (Logbook, internal/ml/validity/lexical.go): o mesmo vetor, depois de dar às
    alternativas o estilo que o gerador deste repositório dá a todo item de treino (inicial maiúscula e
    ponto final, números intactos). O gerador do app não aplica esse estilo; sem ele os atributos de forma
    das alternativas sairiam da distribuição em que o modelo foi treinado. Nos itens do lote-py, já estilizados, dá o mesmo vetor que `atributos`; nos do lote-14b, de um gerador antigo, 8 de 438 mudam."""
    alts = [texto.estilo_alternativa(texto.ROTULO_ALTERNATIVA.sub("", a)) for a in item["alternatives"]]
    return atributos(dict(item, alternatives=alts), base)


def aumentar(linhas, itens, bases, lote=""):
    """Junta, por itemId, os atributos lexicais ao vetor de cada linha e marca o lote de origem.
    Linhas sem item saem. O lote nao entra no vetor: serve ao baseline area x lote e ao relatorio por lote."""
    por_item = {i["itemId"]: i for i in itens}
    por_base = {b["question"]["id"]: b["question"] for b in bases}
    saida = []
    for linha in linhas:
        item = por_item.get(linha["itemId"])
        if item is None:
            continue
        novo = dict(linha)
        novo["lote"] = lote
        novo["features"] = list(linha["features"]) + atributos(item, por_base[item["baseId"]])
        saida.append(novo)
    return saida


def _ler(caminho):
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lote", type=Path, action="append", required=True,
                    help="pasta com features.jsonl, labelled-silver.jsonl e base-questions.jsonl; repita para juntar lotes")
    ap.add_argument("--saida", type=Path, required=True, help="features.jsonl dos lotes juntos, com os atributos acrescentados")
    ap.add_argument("--nomes", type=Path, required=True, help="grava os nomes dos atributos, um por linha (para treino.py --nomes)")
    a = ap.parse_args()
    from exportar import FEATURE_NAMES
    linhas = []
    for pasta in a.lote:
        linhas += aumentar(_ler(pasta / "features.jsonl"), _ler(pasta / "labelled-silver.jsonl"), _ler(pasta / "base-questions.jsonl"), pasta.name)
    with open(a.saida, "w", encoding="utf-8", newline="\n") as f:
        for linha in linhas:
            f.write(json.dumps(linha, ensure_ascii=False) + "\n")
    a.nomes.write_text("\n".join([*FEATURE_NAMES, *NOMES]) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(linhas)} linhas, {len(FEATURE_NAMES) + len(NOMES)} atributos -> {a.saida}")


if __name__ == "__main__":
    main()
