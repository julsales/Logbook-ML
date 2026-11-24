"""Calculadora da geração: o modelo escreve a conta, o código calcula.

Só números, + - * / e parênteses são aceitos; nada do que o modelo escreve é
executado. Também gera os distratores numéricos a partir de erros típicos de
cálculo.
"""

import math
import re

CARACTERES = re.compile(r"[0-9.+\-*/() ]+")
NUMERO = re.compile(r"[0-9]+(?:\.[0-9]+)?")


class ExpressaoInvalida(ValueError):
    pass


def avaliar(expressao):
    if not CARACTERES.fullmatch(expressao):
        raise ExpressaoInvalida(expressao)
    p = _Parser(expressao.replace(" ", ""))
    v = p.soma()
    if p.i != len(p.s) or math.isnan(v) or math.isinf(v):
        raise ExpressaoInvalida(expressao)
    return v


class _Parser:
    def __init__(self, s):
        self.s, self.i = s, 0

    def soma(self):
        v = self.produto()
        while self.i < len(self.s) and self.s[self.i] in "+-":
            op = self.s[self.i]
            self.i += 1
            r = self.produto()
            v = v + r if op == "+" else v - r
        return v

    def produto(self):
        v = self.fator()
        while self.i < len(self.s) and self.s[self.i] in "*/":
            op = self.s[self.i]
            self.i += 1
            r = self.fator()
            if op == "*":
                v *= r
            elif r == 0:
                raise ExpressaoInvalida("divisão por zero")
            else:
                v /= r
        return v

    def fator(self):
        if self.i < len(self.s) and self.s[self.i] == "-":
            self.i += 1
            return -self.fator()
        if self.i < len(self.s) and self.s[self.i] == "(":
            self.i += 1
            v = self.soma()
            if self.i >= len(self.s) or self.s[self.i] != ")":
                raise ExpressaoInvalida("parêntese")
            self.i += 1
            return v
        inicio = self.i
        while self.i < len(self.s) and (self.s[self.i] == "." or self.s[self.i].isdigit()):
            self.i += 1
        if inicio == self.i:
            raise ExpressaoInvalida("número esperado")
        try:
            return float(self.s[inicio:self.i])
        except ValueError as erro:
            raise ExpressaoInvalida(self.s[inicio:self.i]) from erro


def formatar_numero(v):
    """Inteiros sem casas; os demais com duas casas e vírgula."""
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.2f}".replace(".", ",", 1)


def com_unidade(numero, unidade):
    unidade = (unidade or "").strip()
    return f"{numero} {unidade}" if unidade else numero


def distratores_numericos(expressao, correta, unidade):
    """Quatro respostas erradas: fator esquecido, operação invertida, erro de unidade,
    ordem de grandeza e arredondamento. Distintas, positivas e a pelo menos 2% da correta;
    preferem as mais próximas em grandeza."""
    if correta <= 0:
        return []
    e = expressao.replace(" ", "")
    candidatos = []

    def somar(v):
        if v > 0 and not math.isnan(v) and not math.isinf(v):
            candidatos.append(v)

    def tentar(texto):
        try:
            somar(avaliar(texto))
        except ExpressaoInvalida:
            pass

    for m in NUMERO.finditer(e):
        tentar(e[:m.start()] + "1" + e[m.end():])
    for i, c in enumerate(e):
        if c in "*/":
            tentar(e[:i] + ("/" if c == "*" else "*") + e[i + 1:])
    for v in (correta * 60, correta / 60, correta * 10, correta / 10, math.floor(correta * 0.9), math.ceil(correta * 1.1)):
        somar(v)
    candidatos.sort(key=lambda c: abs(math.log(c / correta)))  # estável, como no app

    vistos = {formatar_numero(correta)}
    saida = []

    def pegar(v):
        s = formatar_numero(v)
        if len(saida) < 4 and s not in vistos and abs(v - correta) / correta >= 0.02:
            vistos.add(s)
            saida.append(com_unidade(s, unidade))

    for v in candidatos:
        pegar(v)
    f = 1.25
    while len(saida) < 4:
        pegar(correta * f)
        f += 0.25
    return saida
