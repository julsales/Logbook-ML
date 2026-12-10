"""Resolvedor: um LLM responde cada questão derivada sem ver o gabarito (sinal de estudo, LOG-69).

Mais da metade dos itens inválidos do lote-py tem a chave errada ou duas alternativas defensáveis, e nenhum
atributo de texto mede isso. Aqui um modelo do plano OpenCode Go lê o que o aluno vê (o texto-base, o comando novo
e as cinco alternativas, sem a questão original e sem o gabarito), julga cada alternativa e escolhe uma letra.
O resultado fica em `resolvedor.jsonl` na pasta do lote; o pipeline transforma em atributos com
ATRIBUTOS_RESOLVEDOR=1 (src/pipeline/run.py). O app não faz essa chamada: é só treino e estudo (ADR 0026).

Uso (a chave vem do ambiente ou do .env, OPENCODE_KEY, e nunca é impressa):
  python3 src/enem/resolvedor.py rodar --lote data/input-humano/lote-py --modelo <modelo do plano Go>
Rodar de novo continua de onde parou: itens que já têm resposta não são chamados.
"""

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geracao"))
import openrouter  # noqa: E402
import texto  # noqa: E402

LETRAS = "ABCDE"
ARQUIVO = "resolvedor.jsonl"
NOMES_RESOLVEDOR = ("res_acerta_chave", "res_chave_correta", "res_n_corretas", "res_outra_correta", "res_sem_resposta")

INSTRUCOES = """Você é um estudante muito bom fazendo o ENEM. Leia o texto-base, o comando e as cinco alternativas.
Para CADA alternativa, decida se ela responde corretamente ao comando, usando o texto-base e o conhecimento escolar.
Seja rigoroso: uma alternativa defensável também conta como correta, e faça as contas quando houver.
Depois escolha a letra que você marcaria na prova.
Responda só com o JSON pedido, com exatamente 5 julgamentos, na ordem A, B, C, D, E."""

_LETRA = {"type": "string", "enum": list(LETRAS)}
ESQUEMA = {"type": "object", "required": ["julgamentos", "letra"], "properties": {
    "julgamentos": {"type": "array", "minItems": 5, "maxItems": 5, "items": {
        "type": "object", "required": ["letra", "correta"],
        "properties": {"letra": _LETRA, "correta": {"type": "boolean"}}}},
    "letra": _LETRA}}


def documento(item, base):
    """O que o aluno vê: o texto-base (sem o comando original), o comando novo e as alternativas. Sem gabarito."""
    texto_base, _ = texto.separar_enunciado(base["question"]["stem"])
    alts = "".join(f"{LETRAS[i]}) {texto.ROTULO_ALTERNATIVA.sub('', a).strip()}\n" for i, a in enumerate(item["alternatives"]))
    return f"Texto-base:\n{texto_base}\n\nComando: {item['question']}\n{alts}"


def interpretar(bruto):
    """{'letra', 'corretas'} a partir da resposta do modelo. Levanta ValueError se ela não serve.

    Alguns modelos ignoram o esquema: devolvem só a lista de julgamentos, chamam a letra de "alternativa" ou não
    dão a letra final. Aceita esses formatos. Sem letra final, usa a única alternativa julgada correta; se o modelo
    julgou nenhuma ou mais de uma correta, a resposta vale com letra "" (é o sinal de chave errada ou ambígua)."""
    v = json.loads(bruto)
    js = v if isinstance(v, list) else (v.get("julgamentos") or [])
    if len(js) != 5 or not all(isinstance(j, dict) for j in js):
        raise ValueError("resposta sem os 5 julgamentos")
    letras = [str(j.get("letra") or j.get("alternativa") or LETRAS[k]).strip().upper()[:1] for k, j in enumerate(js)]
    if sorted(letras) != list(LETRAS):
        raise ValueError("julgamentos sem as letras A a E")
    corretas = sorted(l for l, j in zip(letras, js) if j.get("correta") is True)
    letra = str(v.get("letra") or v.get("resposta") or "").strip().upper()[:1] if isinstance(v, dict) else ""
    if letra not in tuple(LETRAS):
        letra = corretas[0] if len(corretas) == 1 else ""
    return {"letra": letra, "corretas": corretas}


def atributos(resposta, chave):
    """Vetor na ordem de NOMES_RESOLVEDOR. Sem resposta (erro na chamada), tudo 0 e res_sem_resposta = 1."""
    if not resposta or "letra" not in resposta:
        return [0.0, 0.0, 0.0, 0.0, 1.0]
    corretas = resposta["corretas"]
    return [float(resposta["letra"] == chave), float(chave in corretas), len(corretas) / 5,
            float(any(c != chave for c in corretas)), 0.0]


def resolver(completador, modelo, itens, bases, feitos=(), trabalhadores=8, ao_terminar=None):
    """Resolve os itens que ainda não estão em `feitos`. `ao_terminar(linha)` é chamado para cada item assim que
    ele termina (um de cada vez), para gravar o progresso antes do fim do lote."""
    trava = threading.Lock()
    por_base = {b["question"]["id"]: b for b in bases}
    faltam = [i for i in itens if i["itemId"] not in set(feitos)]

    def um(item):
        linha, bruto = {"itemId": item["itemId"], "modelo": modelo}, None
        try:
            bruto = completador.completar_json(INSTRUCOES, documento(item, por_base[item["baseId"]]), ESQUEMA, True)
            linha.update(interpretar(bruto))
        except Exception as e:  # um item com erro não derruba o lote; rodar de novo tenta outra vez
            linha["erro"] = f"{type(e).__name__}: {e}"[:200]
            if bruto is not None:  # guarda a resposta que não serviu, para inspecionar
                linha["bruto"] = str(bruto)[:2000]
        if ao_terminar:
            with trava:
                ao_terminar(linha)
        return linha

    with ThreadPoolExecutor(trabalhadores) as ex:
        return list(ex.map(um, faltam))


def ler_jsonl(caminho):
    caminho = Path(caminho)
    if not caminho.is_file():
        return []
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _cmd_rodar(args):
    lote = Path(args.lote)
    itens = ler_jsonl(lote / "labelled.jsonl") or ler_jsonl(lote / "labelled-silver.jsonl")
    bases = ler_jsonl(lote / "base-questions.jsonl")
    antigas = [l for l in ler_jsonl(lote / ARQUIVO) if "erro" not in l and l.get("modelo") == args.modelo]
    completador = openrouter.OpenRouter(
        args.modelo, openrouter.ler_chave(args.env, openrouter.NOMES_OPENCODE), url=openrouter.URL_OPENCODE,
        temperatura=0.0, max_tokens=8000,
        cabecalhos={"x-opencode-session": "logbook-ml-resolvedor", "User-Agent": "logbook-ml/1.0"})
    arquivo = lote / ARQUIVO
    arquivo.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in antigas), encoding="utf-8")

    def gravar(linha):  # cada resposta boa vai para o arquivo assim que chega; um corte no meio não perde nada
        if "erro" not in linha:
            with open(arquivo, "a", encoding="utf-8") as f:
                f.write(json.dumps(linha, ensure_ascii=False) + "\n")

    novas = resolver(completador, args.modelo, itens, bases, {l["itemId"] for l in antigas}, args.trabalhadores, gravar)
    todas = sorted(antigas + novas, key=lambda l: l["itemId"])
    (lote / ARQUIVO).write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in todas), encoding="utf-8")
    erros = sum(1 for l in todas if "erro" in l)
    chave = {i["itemId"]: i["derivedKey"] for i in itens}
    ok = [l for l in todas if "erro" not in l]
    print(f"{len(todas)} itens em {lote / ARQUIVO} ({len(novas)} chamados agora, {erros} com erro); "
          f"acerta a chave em {sum(l['letra'] == chave[l['itemId']] for l in ok)} de {len(ok)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rodar", help="resolve os itens do lote que ainda não têm resposta")
    r.add_argument("--lote", required=True)
    r.add_argument("--modelo", required=True)
    r.add_argument("--env", default=None, help=".env com OPENCODE_KEY (padrão: o do repositório)")
    r.add_argument("--trabalhadores", type=int, default=8)
    r.set_defaults(funcao=_cmd_rodar)
    a = p.parse_args(argv)
    a.funcao(a)


if __name__ == "__main__":
    main()
