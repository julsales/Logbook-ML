"""Verificador externo: outro modelo (em geral maior) rejulga os itens gerados.

Para cada item ele vê o texto-base, o comando e as cinco alternativas, e julga cada
alternativa. O item passa quando exatamente uma alternativa é julgada correta e é o
gabarito. A autoverificação do gerador rejeita muitos itens bons, então os que ela
descartou são julgados de novo; os descartados pelas checagens estruturais continuam
descartados.
"""

import json

import gerador
import prompts

LETRAS = gerador.LETRAS


def verificar_geracao(completador, modelo, geracao):
    """Devolve a geração com pairs trocados pelos itens aprovados e os demais julgados em rejected."""
    if not geracao.get("formatValid"):
        return geracao
    candidatos = list(geracao["pairs"])
    mantidos = []
    for r in geracao.get("rejected", []):
        if r["reason"] in gerador.MOTIVOS_AUTOVERIFICACAO:
            candidatos.append({k: v for k, v in r.items() if k != "reason"})
        else:
            mantidos.append(r)
    saida = dict(geracao, pairs=[], rejected=mantidos)
    for item in candidatos:
        item = dict(item)
        sinais = item["signals"] = dict(item.get("signals") or {})
        try:
            corretas, concorda, mantem = julgar(completador, geracao["area"], item)
            erro = None
        except Exception as e:  # falha do verificador rejeita só este item
            corretas, concorda, mantem, erro = [], None, None, e
        sinais.update(verifier=modelo, verifierCorrect=corretas, commandAgrees=concorda, keepsArea=mantem)
        motivo = _motivo(item, corretas, concorda, mantem, erro)
        if motivo:
            saida["rejected"].append(dict(item, reason=motivo))
        else:
            saida["pairs"].append(item)
    return saida


def _motivo(item, corretas, concorda, mantem, erro):
    if erro is not None:
        return "verifier failed"
    if concorda is False:
        return "command and alternatives do not agree grammatically"
    if mantem is False:
        return "command does not test the skill of the area"
    if len(corretas) == 1 and corretas[0] == item["key"]:
        return ""
    if not corretas:
        return "verifier found no correct alternative"
    if len(corretas) > 1:
        return f"verifier found {len(corretas)} correct alternatives"
    return "verifier disagrees with the key"


def julgar(completador, area, item):
    linhas = "".join(f"{LETRAS[i]}) {a}\n" for i, a in enumerate(item["alternatives"]))
    pedido = f"Área: {prompts.rotulo_area(area)}\n\nTexto-base:\n{item.get('context', '')}\n\nComando: {item['question']}\n{linhas}"
    veredito = json.loads(completador.completar_json(prompts.INSTRUCOES_VERIFICAR, pedido, prompts.ESQUEMA_VERIFICAR, True))
    julgamentos = veredito.get("julgamentos") or []
    if len(julgamentos) != prompts.ALTERNATIVAS:
        raise ValueError("resposta do verificador sem 5 julgamentos")
    corretas = [j["letra"] for j in julgamentos if j.get("correta")]
    return corretas, veredito.get("concorda_com_comando"), veredito.get("mantem_a_area")
