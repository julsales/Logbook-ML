#!/usr/bin/env python3
"""Traduz as questões de texto do ENEM para o inglês, para o tutor socrático em inglês (RF09).

O tutor tem que responder no idioma em que o aluno escreve. Para treinar e avaliar em inglês,
cada questão de data/enem/AAAA.jsonl ganha uma versão em inglês em data/enem-en/AAAA.jsonl, no
mesmo formato (enunciado, alternativas, gabarito, área), e o resto do pipeline lê essa pasta
como lê a original. Textos que já estão em outra língua estrangeira (questões de inglês e de
espanhol) ficam como estão; o comando da questão e as alternativas em português são traduzidos.

Uso (da raiz do repositório; a chave é OPENCODE_KEY, do .env ou do ambiente):
  python3 src/socratic/traduzir_enem.py --anos 2024
  python3 src/socratic/traduzir_enem.py
Pode ser interrompido e rodado de novo: pula as questões já traduzidas.
"""

import argparse
import concurrent.futures
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import avaliacao as av  # noqa: E402
import gerar_dialogos as gd  # noqa: E402

PEDIDO = """Translate this Brazilian ENEM multiple-choice question into English for a study app.

Rules:
- Translate the Portuguese parts (the stimulus text, the command and every option) into natural English.
- Passages that are already in English or Spanish stay exactly as they are.
- Keep every number, unit, formula, name, title and the Markdown formatting. Do not add or drop information.
- Do not answer the question, do not mark the correct option and do not add notes.
- Keep exactly 5 options, in the same order, without letters.

Reply with JSON only:
{{"question": "...", "alternatives": ["...", "...", "...", "...", "..."]}}

QUESTION:
{question}

OPTIONS:
{options}"""

_NUMEROS = re.compile(r"\d+")


def prompt(q):
    opcoes = "\n".join(f"{i + 1}. {a}" for i, a in enumerate(q["alternativas"]))
    return [{"role": "system", "content": "You are a careful translator of Brazilian educational material."},
            {"role": "user", "content": PEDIDO.format(question=q["enunciado"], options=opcoes)}]


def validar(q, dados):
    """(ok, motivo) da tradução de uma questão."""
    if not isinstance(dados, dict):
        return False, "json"
    enunciado, alternativas = dados.get("question"), dados.get("alternatives")
    if not isinstance(enunciado, str) or not enunciado.strip():
        return False, "sem enunciado"
    if not isinstance(alternativas, list) or len(alternativas) != 5 or not all(
            isinstance(a, str) and a.strip() for a in alternativas):
        return False, "alternativas"
    if av.INICIO_NOTA in enunciado or av.FIM_NOTA in enunciado:
        return False, "marcadores"
    texto = av._sem_acento((enunciado + " " + " ".join(alternativas)).lower())
    if av.idioma(texto) != "en":
        return False, "nao ingles"
    original = set(_NUMEROS.findall(q["enunciado"] + " " + " ".join(q["alternativas"])))
    if not original <= set(_NUMEROS.findall(enunciado + " " + " ".join(alternativas))):
        return False, "numeros"
    return True, ""


def traduzir(cliente, q, tentativas=3):
    """O registro traduzido, no formato de data/enem, ou (None, motivo)."""
    motivo = "sem resposta"
    for _ in range(tentativas):
        try:
            texto = cliente.completar(prompt(q), f"logbook-traducao-{q['id']}")
        except RuntimeError as erro:
            if isinstance(erro, gd.ErroFatal):
                raise
            motivo = str(erro)
            continue
        dados = gd._json(texto)
        ok, motivo = validar(q, dados)
        if ok:
            return {"id": q["id"].split("-", 1)[1], "exam": str(q["ano"]), "area": q["area"],
                    "question": dados["question"].strip(), "alternatives": [a.strip() for a in dados["alternatives"]],
                    "label": q["gabarito"], "language": "en", "translatedBy": cliente.modelo}, None
    return None, motivo


def main(argv=None, cliente=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--enem", default=str(av.DADOS / "enem"))
    p.add_argument("--saida", default=str(av.DADOS / "enem-en"))
    p.add_argument("--anos", type=int, nargs="*", help="so estes anos (padrao: todos)")
    p.add_argument("--modelo", default=gd.MODELO)
    p.add_argument("--url", default=gd.URL)
    p.add_argument("--env", default=None, help="arquivo .env com OPENCODE_KEY (padrao: .env da raiz)")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--raciocinio", default="none", help="reasoning_effort (none desliga o raciocinio); vazio usa o padrao")
    p.add_argument("--permitir-saldo", action="store_true",
                   help="segue quando a cota do plano Go acaba e a API passa a cobrar do saldo avulso")
    args = p.parse_args(argv)

    if cliente is None:
        chave = gd.ler_chave(args.env)
        if not args.permitir_saldo:
            gd.conferir_cota(chave)
        cliente = gd.OpenCode(chave, args.modelo, args.url, temperatura=0.2, max_tokens=4000,
                              raciocinio=args.raciocinio or None, permitir_saldo=args.permitir_saldo)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    recusadas = {}
    for arquivo in sorted(Path(args.enem).glob("[0-9][0-9][0-9][0-9].jsonl")):
        ano = int(arquivo.stem)
        if args.anos and ano not in args.anos:
            continue
        destino = saida / arquivo.name
        feitas = {}
        if destino.exists():
            for linha in destino.read_text(encoding="utf-8").splitlines():
                if linha.strip():
                    r = json.loads(linha)
                    feitas[r["id"]] = r
        pendentes = [q for q in av.carregar_questoes(arquivo, ano) if q["id"].split("-", 1)[1] not in feitas]
        print(f"{ano}: {len(feitas)} ja traduzidas, {len(pendentes)} a traduzir", flush=True)
        with destino.open("a", encoding="utf-8") as f, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futuros = [pool.submit(traduzir, cliente, q) for q in pendentes]
            for fut in concurrent.futures.as_completed(futuros):
                try:
                    rec, motivo = fut.result()
                except gd.ErroFatal as erro:
                    for outro in futuros:
                        outro.cancel()
                    raise SystemExit(f"erro: {erro}")
                if rec:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    feitas[rec["id"]] = rec
                else:
                    recusadas[motivo] = recusadas.get(motivo, 0) + 1
        # ordem estavel no git: pela ordem do arquivo original
        ordem = [json.loads(l)["id"].strip() for l in arquivo.read_text(encoding="utf-8").splitlines() if l.strip()]
        linhas = [json.dumps(feitas[i], ensure_ascii=False) for i in ordem if i in feitas]
        destino.write_text("\n".join(linhas) + ("\n" if linhas else ""), encoding="utf-8")
    print(f"recusadas: {recusadas}")


if __name__ == "__main__":
    main()
