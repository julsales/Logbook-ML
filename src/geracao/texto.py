"""Funções de texto da geração: comparação sem acento, Jaccard, citação, estilo.

Só biblioteca padrão. Mesmas regras do gerador em lote do app (Go), para os dois
produzirem os mesmos descartes.
"""

import re
import unicodedata

# Rótulo de alternativa no começo de uma resposta ("B) ...").
ROTULO_ALTERNATIVA = re.compile(r"^\s*[A-Ea-e]\s*[).:-]\s+")
ALTERNATIVA_NUMERICA = re.compile(r"^-?[0-9]")
LIMIAR_QUASE_IGUAL = 0.8
# Quantas palavras seguidas uma alternativa pode repetir do texto-base. Paráfrases
# reais repetem poucas (nomes, termos); oito seguidas é uma frase copiada.
PALAVRAS_COPIA = 8

# Palavras funcionais que não terminam uma frase em português.
PALAVRAS_PENDENTES = {
    "a", "o", "as", "os", "um", "uma", "de", "da", "do", "das", "dos",
    "em", "na", "no", "nas", "nos", "para", "por", "pela", "pelo", "com",
    "que", "e", "ou", "ao", "à",
}


def dobrar(texto):
    """Minúsculas e sem acentos."""
    sem = unicodedata.normalize("NFD", texto.lower())
    return unicodedata.normalize("NFC", "".join(c for c in sem if unicodedata.category(c) != "Mn"))


def palavras(texto):
    """Palavras em ordem, minúsculas e sem acentos (letras e dígitos)."""
    return re.findall(r"[^\W_]+", dobrar(texto))


def conjunto(texto):
    return set(palavras(texto))


def chave(texto):
    """Chave de comparação: palavras dobradas em ordem estável."""
    return " ".join(sorted(conjunto(texto)))


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def diversos(pares):
    """Verdadeiro se nenhum par do trio é quase duplicado (pergunta ou resposta)."""
    perguntas = [conjunto(p["question"]) for p in pares]
    respostas = [conjunto(ROTULO_ALTERNATIVA.sub("", p["answer"])) for p in pares]
    for i in range(len(pares)):
        for j in range(i + 1, len(pares)):
            if jaccard(perguntas[i], perguntas[j]) >= LIMIAR_QUASE_IGUAL:
                return False
            if respostas[i] and respostas[j] and jaccard(respostas[i], respostas[j]) >= LIMIAR_QUASE_IGUAL:
                return False
    return True


def citacao_em(citacao, texto):
    """A citação (3 palavras ou mais) aparece no texto, sem contar caixa, acento e pontuação."""
    q = " ".join(palavras(citacao))
    return len(q.split()) >= 3 and f" {q} " in f" {' '.join(palavras(texto))} "


def estilo_alternativa(alternativa):
    """Mesma forma para toda alternativa (inicial maiúscula, um ponto final); números ficam como estão."""
    a = alternativa.strip().rstrip(".; ").strip()
    if not a or ALTERNATIVA_NUMERICA.match(a):
        return a
    return a[0].upper() + a[1:] + "."


def comando_pendente(comando):
    """O comando termina numa palavra funcional sem pontuação final (foi cortado)."""
    comando = comando.strip()
    if not comando or comando[-1] in "?:.!…":
        return False
    ultima = comando.lower().split()[-1].strip(",;()\"'“”‘’«»")
    return ultima in PALAVRAS_PENDENTES


def copiada_do_texto(texto_base, opcoes):
    """Alguma opção repete PALAVRAS_COPIA palavras seguidas do texto-base."""
    base = palavras(texto_base)
    if len(base) < PALAVRAS_COPIA:
        return False
    trechos = {" ".join(base[i:i + PALAVRAS_COPIA]) for i in range(len(base) - PALAVRAS_COPIA + 1)}
    for opcao in opcoes:
        w = palavras(opcao)
        for i in range(len(w) - PALAVRAS_COPIA + 1):
            if " ".join(w[i:i + PALAVRAS_COPIA]) in trechos:
                return True
    return False


def separar_enunciado(enunciado):
    """Separa texto-base e comando: o comando é o último parágrafo (ou a última frase)."""
    enunciado = enunciado.strip()
    i = enunciado.rfind("\n")
    if i > 0 and len(enunciado) - i < 500:
        return enunciado[:i].strip(), enunciado[i + 1:].strip()
    j = enunciado.rstrip(". ").rfind(". ")
    if j > 0:
        return enunciado[:j + 1].strip(), enunciado[j + 2:].strip()
    return enunciado, ""
