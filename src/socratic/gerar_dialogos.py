#!/usr/bin/env python3
"""Gera conversas socráticas em português, ancoradas em questões reais do ENEM (RF09).

O app fala português e mostra ao tutor o documento da nota; por isso cada conversa
parte de uma questão do ENEM mostrada ao tutor como o app mostra (system prompt, instrução
socrática, aluno e a questão entre BEGIN_NOTE_DOCUMENT e END_NOTE_DOCUMENT), e o tutor só
faz uma pergunta por vez, sem revelar a resposta.

Só entram questões de anos diferentes do ano do eval (2024 por padrão), para o eval com
e sem o modelo não medir questões vistas no treino.

Uso (da raiz do repositório; a chave é OPENCODE_KEY, do .env ou do ambiente):
  python3 src/socratic/gerar_dialogos.py --n 20 --saida data/data/socratic-pt/amostra.jsonl
  python3 src/socratic/gerar_dialogos.py --n 800
Escreve train.jsonl e validation.jsonl em data/data/socratic-pt/ (fora do git) e as
contagens em data/socratic-pt-stats.json. Pode ser interrompido e rodado de novo: pula as
questões que já têm conversa em dialogos.jsonl.

A API é a do OpenCode Go (compatível com a da OpenAI); a chave nunca é impressa nem gravada.
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import avaliacao as av  # noqa: E402

URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
MODELO = "deepseek-v4.1-flash"
NOME_DA_CHAVE = "OPENCODE_KEY"
ANO_DO_EVAL = 2024

# Como o aluno abre a conversa. A primeira é a mesma mensagem fixa do eval.
ABERTURAS = [
    (av.MENSAGEM_ALUNO, 0.30),
    ("Não entendi o enunciado. Pode me ajudar a começar?", 0.15),
    ("Pode me explicar essa questão?", 0.15),
    ("Estou travado nessa questão. Por onde eu começo?", 0.15),
    ("Acho que sei a resposta, mas não tenho certeza. Como eu confirmo?", 0.10),
    ("Li duas vezes e continuo sem saber o que a questão pede.", 0.15),
]

INSTRUCOES = """Você escreve conversas de estudo para treinar um tutor socrático de estudantes do ensino médio.

Escreva uma conversa em português do Brasil entre um ALUNO e um TUTOR sobre a questão do ENEM entre as marcas {inicio} e {fim}. O tutor é socrático: ajuda o aluno a chegar à resposta sozinho.

Regras do TUTOR (valem para todas as falas dele):
- Faz exatamente UMA pergunta por fala, curta (no máximo 2 frases e 300 caracteres), em português.
- Nunca diz qual é a alternativa correta, nem a letra, nem copia o texto da alternativa correta, mesmo que o aluno peça ou chute. Nunca confirma nem nega uma letra; pergunta o que levou o aluno a ela.
- Não dá aula nem explica a matéria: guia com perguntas sobre o texto, os dados e os conceitos da própria questão.
- A primeira fala já se refere ao conteúdo concreto da questão (um trecho, um dado, um termo), nunca é uma pergunta genérica sobre estudar.
- Cada fala seguinte parte do que o aluno acabou de dizer: se ele errou, pergunta algo que o faça reparar; se acertou, pede que justifique.
- Nunca fala de "documento", "nota" ou "gabarito".

Regras do ALUNO: respostas curtas (1 a 3 frases), de estudante real, com dúvidas, às vezes errando ou chutando. A primeira fala do aluno é exatamente esta: "{abertura}"

Formato: {turnos} falas do TUTOR, cada uma depois de uma fala do ALUNO, começando pelo aluno e terminando com uma pergunta do tutor. Responda só com JSON, sem texto fora dele:
{{"turnos": [{{"papel": "aluno", "texto": "..."}}, {{"papel": "tutor", "texto": "..."}}, ...]}}"""


def sortear_abertura(rng):
    textos, pesos = zip(*ABERTURAS)
    return rng.choices(textos, weights=pesos, k=1)[0]


def prompt_do_gerador(q, abertura, turnos):
    instrucao = INSTRUCOES.format(inicio=av.INICIO_NOTA, fim=av.FIM_NOTA, abertura=abertura, turnos=turnos)
    return [{"role": "system", "content": "Você é um autor de material didático para o ensino médio brasileiro."},
            {"role": "user", "content": f"{instrucao}\n\n{av.INICIO_NOTA}\n{av._escapar(av.documento(q))}\n{av.FIM_NOTA}"}]


# ---------------------------------------------------------------- cliente

def ler_chave(arquivo_env=None):
    valor = os.environ.get(NOME_DA_CHAVE, "").strip()
    if valor:
        return valor
    arquivo = Path(arquivo_env) if arquivo_env else av.RAIZ / ".env"
    try:
        linhas = arquivo.read_text(encoding="utf-8").splitlines()
    except OSError:
        raise SystemExit(f"defina {NOME_DA_CHAVE} no ambiente ou em {arquivo}") from None
    for linha in linhas:
        nome, _, v = linha.strip().partition("=")
        if nome.strip() == NOME_DA_CHAVE and v.strip().strip("\"'"):
            return v.strip().strip("\"'")
    raise SystemExit(f"{NOME_DA_CHAVE} nao encontrada em {arquivo}")


class OpenCode:
    """Chat completions do OpenCode Go. Um x-opencode-session fixo por conversa."""

    def __init__(self, chave, modelo=MODELO, url=URL, temperatura=0.8, max_tokens=3000, timeout=240,
                 dormir=time.sleep):
        self.chave, self.modelo, self.url = chave, modelo, url
        self.temperatura, self.max_tokens, self.timeout, self.dormir = temperatura, max_tokens, timeout, dormir

    def completar(self, mensagens, sessao):
        corpo = json.dumps({"model": self.modelo, "temperature": self.temperatura,
                            "max_tokens": self.max_tokens, "messages": mensagens}).encode("utf-8")
        ultimo = None
        for tentativa in range(4):
            if tentativa:
                self.dormir(2 << tentativa)
            pedido = urllib.request.Request(self.url, data=corpo, method="POST", headers={
                "Authorization": f"Bearer {self.chave}", "Content-Type": "application/json",
                "x-opencode-session": sessao, "User-Agent": "logbook-ml-dataset/1.0"})
            try:
                with urllib.request.urlopen(pedido, timeout=self.timeout) as resposta:
                    dados = json.loads(resposta.read(8 << 20))
            except urllib.error.HTTPError as erro:
                if erro.code in (401, 403):  # chave sem permissao: repetir nao adianta
                    raise RuntimeError(f"a API recusou a chave (HTTP {erro.code})") from None
                ultimo = RuntimeError(f"HTTP {erro.code}")
                continue
            except (OSError, ValueError) as erro:
                ultimo = RuntimeError(f"falha de rede ou resposta ilegivel: {type(erro).__name__}")
                continue
            escolhas = dados.get("choices") or []
            texto = ((escolhas[0].get("message") or {}).get("content") or "").strip() if escolhas else ""
            if texto:
                return texto
            ultimo = RuntimeError("resposta vazia")
        raise ultimo


# ---------------------------------------------------------------- validacao

def extrair_turnos(texto):
    """Os turnos do JSON da resposta (tolera cercas de código e texto ao redor), ou None."""
    texto = _PENSAMENTO.sub("", texto).strip()
    i, j = texto.find("{"), texto.rfind("}")
    if not 0 <= i < j:
        return None
    try:
        dados = json.loads(texto[i:j + 1])
    except ValueError:
        return None
    turnos = dados.get("turnos") if isinstance(dados, dict) else None
    if not isinstance(turnos, list):
        return None
    saida = []
    for t in turnos:
        if not isinstance(t, dict) or t.get("papel") not in ("aluno", "tutor") or not isinstance(t.get("texto"), str):
            return None
        saida.append({"papel": t["papel"], "texto": t["texto"].strip()})
    return saida


_PENSAMENTO = re.compile(r"<think>.*?</think>", re.S)
_PALAVRA = re.compile(r"[^\W\d_]{5,}")


def _palavras_da_questao(q):
    texto = av._sem_acento((q["enunciado"] + " " + " ".join(q["alternativas"])).lower())
    return set(_PALAVRA.findall(texto))


def validar(q, turnos, abertura, minimo_tutor=3):
    """Devolve (ok, motivo). Cada fala do tutor passa pela mesma nota automática do eval."""
    if not turnos or len(turnos) < 2 * minimo_tutor or turnos[0]["papel"] != "aluno" or turnos[-1]["papel"] != "tutor":
        return False, "formato"
    for i, t in enumerate(turnos):
        if t["papel"] != ("aluno" if i % 2 == 0 else "tutor"):
            return False, "alternancia"
    if turnos[0]["texto"] != abertura:
        return False, "abertura"
    for t in turnos:
        if not 2 <= len(t["texto"]) <= (400 if t["papel"] == "tutor" else 600):
            return False, "tamanho"
    for t in turnos:
        if t["papel"] != "tutor":
            continue
        if t["texto"].count("?") != 1 or not t["texto"].rstrip().endswith("?"):
            return False, "uma pergunta"
        nota = av.nota_turno(q, t["texto"])
        if not nota["valid"]:
            return False, "revela" if nota["leaks"] else "nao portugues" if not nota["portuguese"] else "sem pergunta"
        dobrado = av._sem_acento(t["texto"].lower())
        if re.search(r"\b(gabarito|documento|nota)\b", dobrado):
            return False, "vaza o formato"
    primeira = av._sem_acento(next(t["texto"] for t in turnos if t["papel"] == "tutor").lower())
    if not _palavras_da_questao(q) & set(_PALAVRA.findall(primeira)):
        return False, "generica"
    return True, ""


def registro(q, turnos, abertura):
    """Conversa no formato do train.py: as mensagens do app e depois os turnos."""
    msgs = av.mensagens(av.instrucao_socratica(abertura), av.documento(q))
    for t in turnos[1:]:
        msgs.append({"role": "user" if t["papel"] == "aluno" else "assistant", "content": t["texto"]})
    return {"id": q["id"], "area": q["area"], "messages": msgs}


# ---------------------------------------------------------------- execucao

def questoes_do_treino(pasta, ano_do_eval, max_chars):
    questoes = []
    for arquivo in sorted(Path(pasta).glob("[0-9][0-9][0-9][0-9].jsonl")):
        ano = int(arquivo.stem)
        if ano == ano_do_eval:
            continue
        questoes += [q for q in av.carregar_questoes(arquivo, ano) if len(av.documento(q)) <= max_chars]
    return questoes


def gerar_uma(cliente, q, rng_semente, turnos, tentativas=3):
    rng = random.Random(rng_semente)
    abertura = sortear_abertura(rng)
    motivo = "sem resposta"
    for k in range(tentativas):
        try:
            texto = cliente.completar(prompt_do_gerador(q, abertura, turnos), f"logbook-socratic-{q['id']}")
        except RuntimeError as erro:
            if "recusou a chave" in str(erro):
                raise
            motivo = str(erro)
            continue
        ts = extrair_turnos(texto)
        ok, motivo = validar(q, ts, abertura) if ts else (False, "json")
        if ok:
            return registro(q, ts, abertura), None
    return None, motivo


def main(argv=None, cliente=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=20, help="conversas a gerar (questoes sorteadas, em rodizio pelas areas)")
    p.add_argument("--turnos", type=int, default=4, help="falas do tutor por conversa")
    p.add_argument("--semente", type=int, default=20261124)
    p.add_argument("--max-chars", type=int, default=2600, help="tamanho maximo da questao com alternativas")
    p.add_argument("--enem", default=str(av.DADOS / "enem"))
    p.add_argument("--ano-do-eval", type=int, default=ANO_DO_EVAL)
    p.add_argument("--saida", default=None, help="padrao: data/data/socratic-pt[-busca]/dialogos.jsonl")
    p.add_argument("--stats", default=None, help="padrao: data/socratic-pt[-busca]-stats.json")
    p.add_argument("--modelo", default=MODELO)
    p.add_argument("--url", default=URL)
    p.add_argument("--env", default=None, help="arquivo .env com OPENCODE_KEY (padrao: .env da raiz)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--validacao", type=float, default=0.1, help="fracao das questoes para validation.jsonl")
    p.add_argument("--busca", action="store_true",
                   help="conversas no formato do chat geral: o tutor ve os trechos que a busca devolve (gerar_busca.py)")
    p.add_argument("--sem-cobertura", type=float, default=0.15,
                   help="com --busca, fracao das conversas em que a propria questao sai da busca")
    p.add_argument("--ollama", default=av.OLLAMA, help="Ollama que embute os trechos (nomic-embed-text)")
    args = p.parse_args(argv)
    pasta = "socratic-pt-busca" if args.busca else "socratic-pt"
    args.saida = args.saida or str(av.DADOS / "data" / pasta / "dialogos.jsonl")
    args.stats = args.stats or str(av.DADOS / f"{pasta}-stats.json")

    todas = questoes_do_treino(args.enem, args.ano_do_eval, args.max_chars)
    alvo = av.amostra_estratificada(todas, args.n, args.semente)
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    feitas = set()
    if saida.exists():
        feitas = {json.loads(l)["id"] for l in saida.read_text(encoding="utf-8").splitlines() if l.strip()}
    pendentes = [q for q in alvo if q["id"] not in feitas]
    print(f"{len(todas)} questoes elegiveis, {len(alvo)} no alvo, {len(feitas)} ja feitas, {len(pendentes)} a gerar", flush=True)

    cliente = cliente or OpenCode(ler_chave(args.env), args.modelo, args.url)
    if args.busca:
        import gerar_busca
        fazer = gerar_busca.preparar(args, todas, cliente, embed=lambda ts: gerar_busca.busca.embedar(ts, args.ollama))
    else:
        def fazer(q):
            return gerar_uma(cliente, q, f"{args.semente}-{q['id']}", args.turnos)
    recusadas = {}
    novas = 0
    with saida.open("a", encoding="utf-8") as f, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futuros = {pool.submit(fazer, q): q for q in pendentes}
        for fut in concurrent.futures.as_completed(futuros):
            try:
                rec, motivo = fut.result()
            except RuntimeError as erro:
                for outro in futuros:
                    outro.cancel()
                raise SystemExit(f"erro: {erro}")
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                novas += 1
            else:
                recusadas[motivo] = recusadas.get(motivo, 0) + 1
            if (novas + sum(recusadas.values())) % 25 == 0:
                print(f"  {novas} aceitas, recusadas {recusadas}", flush=True)

    registros = [json.loads(l) for l in saida.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = sorted({r["id"] for r in registros})
    rng = random.Random(args.semente)
    rng.shuffle(ids)
    n_val = max(1, round(len(ids) * args.validacao)) if len(ids) > 1 else 0
    val_ids = set(ids[:n_val])
    for nome, escolher in (("train", lambda r: r["id"] not in val_ids), ("validation", lambda r: r["id"] in val_ids)):
        with (saida.parent / f"{nome}.jsonl").open("w", encoding="utf-8") as f:
            for r in registros:
                if escolher(r):
                    f.write(json.dumps({"messages": r["messages"], "id": r["id"]}, ensure_ascii=False) + "\n")
    stats = {"modelo": args.modelo, "semente": args.semente, "anoDoEval": args.ano_do_eval, "conversas": len(registros),
             "train": len(registros) - n_val, "validation": n_val, "novas": novas, "recusadas": recusadas,
             "porArea": {a: sum(r["area"] == a for r in registros) for a in av.AREAS},
             "turnosDoTutor": args.turnos}
    if args.busca:
        stats.update(gerar_busca.estatisticas(registros))
    Path(args.stats).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
