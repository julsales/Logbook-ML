"""Flags por tipo de erro que os rótulos humanos do lote-py pegam (LOG-69).

Cada flag mira um erro mapeado nos 115 itens inválidos do lote-py: chave numérica errada ou duplicada por
arredondamento, chave que é uma figura de linguagem discutível, comando fora do escopo da Matriz de Referência
do ENEM (Inep), contexto de época que o texto-base não traz, premissa do comando ausente do texto e chave
copiada do comando. São só texto, sem LLM e sem sinal do juiz. Entram no treino quando o pipeline roda com
ATRIBUTOS_ERROS=1; o app (Go) ainda não as calcula, então um modelo treinado com elas é só de estudo.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geracao"))
import texto  # noqa: E402
from atributos_lexicais import LETRAS, _maior_trecho  # noqa: E402

NUMERO = re.compile(r"-?\d+(?:[.,]\d+)*")
FIGURAS = re.compile(r"\b(ironi|metafor|oximor|paradox|antitese|hiperbol|metonimi|eufemism|personifica|prosopopei)")
FORA_DO_ESCOPO = re.compile(
    r"(derivad|instantane|taxa de (crescimento|variacao)|valor medio|integral|(media|medio)\b.*\bentre\b.*\b[tx] ?="
    r"|lei de [a-z]+|centrifug|velocidade de escape|horizonte de eventos)")
EPOCA = re.compile(r"\b(seculo|decada|[12][0-9]{3}|idade media|pos-guerra|republica|imperio|ditadura|redemocratiza)\w*")
VAZIAS = set("a o as os de da do das dos e em no na nos nas um uma que para por com se ao aos como mais sua seu ou "
             "ser sobre pelo pela".split())

NOMES_ERROS = (
    "err_numero_duplicado_arredondado", "err_chave_zero", "err_chave_figura", "err_alts_figura",
    "err_cmd_fora_do_escopo", "err_cmd_epoca_ausente", "err_alts_epoca_ausente", "err_cmd_premissa_ausente",
    "err_chave_trecho_do_comando", "err_chave_trecho_do_comando_original", "err_alts_pares_parecidos",
)


def numero(alternativa):
    """O primeiro número da alternativa (vírgula decimal ou ponto), ou None."""
    m = NUMERO.search(alternativa.replace(" ", ""))
    if not m:
        return None
    s = m.group(0)
    s = s.replace(".", "").replace(",", ".") if "," in s else (s.replace(".", "") if s.count(".") > 1 else s)
    try:
        return float(s)
    except ValueError:
        return None


def duplicado_por_arredondamento(valores):
    """Duas alternativas em que uma é a outra arredondada a menos casas decimais (146,41 e 146,4): as duas
    estão certas. Inteiros não contam (0,04 e 0 não são a mesma resposta)."""
    for i, a in enumerate(valores):
        for j, b in enumerate(valores):
            if i != j and a != b:
                casas = len(repr(b).split(".")[1]) if "." in repr(b) and not repr(b).endswith(".0") else 0
                if casas and abs(round(a, casas) - b) < 1e-9:
                    return True
    return False


def atributos(item, base):
    """Vetor na ordem de NOMES_ERROS. `base` é a `question` da questão-base (stem, alternatives, answerKey)."""
    comando = item["question"]
    alts = [texto.ROTULO_ALTERNATIVA.sub("", a).strip() for a in item["alternatives"]]
    chave = alts[LETRAS.index(item["derivedKey"])]
    stem = base["stem"]
    stem_dobrado = texto.dobrar(stem)
    _, comando_original = texto.separar_enunciado(stem)
    numeros = [numero(a) if texto.ALTERNATIVA_NUMERICA.match(a) else None for a in alts]
    valor_chave = numeros[LETRAS.index(item["derivedKey"])]

    def epoca_ausente(t):
        return any(m.group(0) not in stem_dobrado for m in EPOCA.finditer(texto.dobrar(t)))

    palavras_cmd = [w for w in texto.palavras(comando) if len(w) > 3 and w not in VAZIAS]
    do_texto = set(texto.palavras(stem))
    palavras_chave = texto.palavras(chave)
    conjuntos = [set(texto.palavras(a)) for a in alts]
    parecidos = sum(texto.jaccard(conjuntos[i], conjuntos[j]) >= 0.4 for i in range(5) for j in range(i + 1, 5))
    return [
        float(duplicado_por_arredondamento([v for v in numeros if v is not None])),
        float(valor_chave is not None and abs(valor_chave) < 1e-12),
        float(bool(FIGURAS.search(texto.dobrar(chave)))),
        sum(bool(FIGURAS.search(texto.dobrar(a))) for a in alts) / 5,
        float(bool(FORA_DO_ESCOPO.search(texto.dobrar(comando)))),
        float(epoca_ausente(comando)),
        sum(epoca_ausente(a) for a in alts) / 5,
        (sum(w not in do_texto for w in palavras_cmd) / len(palavras_cmd)) if palavras_cmd else 0.0,
        _maior_trecho(palavras_chave, texto.palavras(comando)),
        _maior_trecho(palavras_chave, texto.palavras(comando_original)),
        parecidos / 10,
    ]
